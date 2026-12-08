// Native WebGPU timings; these are compute measurements, not browser FPS.
// deno run --unstable-webgpu --allow-read scripts/benchmark-solver.mjs --count=960000 --frames=120
// --root=/absolute/reference/repo selects a saved baseline. --profile=true adds
// stage timings in separate passes; default timings use the app's real execute().
const options = Object.fromEntries(Deno.args.map(arg => arg.replace(/^--/, '').split('=')));
const root = options.root ? new URL(`file://${options.root.replace(/\/$/, '')}/`) : new URL('../', import.meta.url);
const count = Number(options.count || 400000);
const frames = Number(options.frames || 120);
const warmup = Number(options.warmup || 40);
const substeps = Number(options.substeps || 1);
const profile = options.profile === 'true';
if (!Number.isInteger(count) || count < 5 || count > 1000000 || !Number.isInteger(frames) || frames < 1 || ![1, 2].includes(substeps)) throw new Error('Invalid benchmark arguments.');
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter?.features.has('timestamp-query')) throw new Error('GPU timestamp queries required.');
const gpu = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'], requiredLimits: {
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
} });
const errors = [];
gpu.addEventListener('uncapturederror', event => errors.push(event.error.message));
const device = new Proxy(gpu, { get(target, name) {
    if (name === 'createComputePipelineAsync') return async descriptor => target.createComputePipeline(descriptor);
    const value = Reflect.get(target, name, target);
    return typeof value === 'function' ? value.bind(target) : value;
} });
const nativeFetch = globalThis.fetch;
async function createWorld(root, label) {
    const { MLSMPMSimulator } = await import(new URL('mls-mpm/mls-mpm.js', root));
    const particles = gpu.createBuffer({ size: 80000000, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const positions = gpu.createBuffer({ size: 32000000, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    const sim = new MLSMPMSimulator(particles, positions, 1.5, device, 100, 190, 220);
    globalThis.fetch = async (input, init) => {
        const url = new URL(input instanceof Request ? input.url : String(input), root);
        if (url.protocol !== 'file:') return nativeFetch(input, init);
        url.search = '';
        return new Response(await Deno.readFile(url));
    };
    try { await sim.initialize(); } finally { globalThis.fetch = nativeFetch; }
    sim.setInitialFluidDepth(100);
    sim.reset(count, [100, 190, 220]);
    return { label, sim, particles, positions };
}
const worlds = [await createWorld(root, 'candidate')];
if (options['compare-root']) worlds.push(await createWorld(new URL(`file://${options['compare-root'].replace(/\/$/, '')}/`), 'reference'));
const querySet = gpu.createQuerySet({ type: 'timestamp', count: 32 });
const resolve = gpu.createBuffer({ size: 256, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
const readback = gpu.createBuffer({ size: 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
const samples = {};
function descriptor(index) {
    return { timestampWrites: { querySet, beginningOfPassWriteIndex: index * 2, endOfPassWriteIndex: index * 2 + 1 } };
}
for (let frame = 0; frame < warmup + frames; frame++) {
    const totals = {};
    for (const { label, sim } of frame % 2 ? worlds.toReversed() : worlds) {
        // Finish each world before starting the other. Independent buffers can
        // otherwise overlap on the GPU and corrupt per-world timing comparisons.
        const encoder = gpu.createCommandEncoder();
        const begin = performance.now();
        const names = [];
        if (profile) {
            sim.writePistonState(0);
            for (const [name, work] of [['clearGrid', sim.gridCount], ['p2g1', count], ['p2g2', count], ['updateGrid', sim.gridCount], ['g2p', count], ['copyPosition', count]]) {
                if (!sim[`${name}Pipeline`]) continue;
                const pass = encoder.beginComputePass(descriptor(names.length));
                pass.setPipeline(name === 'g2p' ? sim.g2pOutputPipeline ?? sim.g2pPipeline : sim[`${name}Pipeline`]);
                pass.setBindGroup(0, sim[`${name}BindGroup`]);
                pass.dispatchWorkgroups(Math.ceil(work / 64));
                pass.end();
                names.push(`${label}/${name}`);
            }
        } else {
            sim.execute(encoder, substeps, null, { compute: descriptor });
            for (let i = 0; i < substeps; i++) names.push(`${label}/step${i}`);
        }
        encoder.resolveQuerySet(querySet, 0, names.length * 2, resolve, 0);
        encoder.copyBufferToBuffer(resolve, 0, readback, 0, names.length * 16);
        gpu.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const timestamps = new BigUint64Array(readback.getMappedRange());
        if (frame >= warmup) {
            let total = 0;
            names.forEach((name, index) => {
                const ms = Number(timestamps[index * 2 + 1] - timestamps[index * 2]) / 1e6;
                (samples[name] ??= []).push(ms);
                total += ms;
            });
            totals[label] = total;
            (samples[`${label}/total`] ??= []).push(total);
            (samples[`${label}/completion`] ??= []).push(performance.now() - begin);
        }
        readback.unmap();
    }
    if (totals.reference) (samples['candidate/reference'] ??= []).push(totals.candidate / totals.reference);
}
const summary = Object.fromEntries(Object.entries(samples).map(([name, values]) => {
    values.sort((a, b) => a - b);
    return [name, { medianMs: values[Math.floor(values.length * 0.5)], p95Ms: values[Math.floor(values.length * 0.95)], meanMs: values.reduce((sum, value) => sum + value, 0) / values.length }];
}));
let comparison;
if (options.verify === 'true' && worlds.length === 2) {
    const arrays = [];
    for (const world of worlds) {
        const staging = gpu.createBuffer({ size: count * 80, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const encoder = gpu.createCommandEncoder();
        encoder.copyBufferToBuffer(world.particles, 0, staging, 0, count * 80);
        gpu.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        arrays.push(new Float32Array(staging.getMappedRange()).slice());
        staging.unmap();
        staging.destroy();
    }
    let maxAbsoluteDifference = 0, unequalComponents = 0, nonFinite = 0;
    for (let i = 0; i < arrays[0].length; i++) {
        if (!Number.isFinite(arrays[0][i]) || !Number.isFinite(arrays[1][i])) nonFinite++;
        const diff = Math.abs(arrays[0][i] - arrays[1][i]);
        if (diff) unequalComponents++;
        maxAbsoluteDifference = Math.max(maxAbsoluteDifference, diff);
    }
    comparison = { maxAbsoluteDifference, unequalComponents, nonFinite };
}
console.log(JSON.stringify({ adapter: adapter.info.description, root: root.href, compareRoot: options['compare-root'], count, frames, warmup, substeps, profile, summary, comparison, errors }));
gpu.destroy();
if (errors.length) throw new Error(errors.join('\n'));
