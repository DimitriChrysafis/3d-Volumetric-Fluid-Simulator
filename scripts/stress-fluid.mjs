// Real compute-only WebGPU regression/stress check (Deno's Metal backend on macOS).
// deno run --unstable-webgpu --allow-read scripts/stress-fluid.mjs --scenario=burst --frames=120
// This measures submitted-and-completed compute work, not browser/render FPS.
// --piston=off checks settling; --fps=20 --period=1 --minimum=60 stresses slow
// frames and aggressive controls. --initial-count=400005 exercises a partially
// filled workgroup. --require-spawned=true fails if any requested drops remain.

const options = Object.fromEntries(Deno.args.map(arg => arg.replace(/^--/, '').split('=')));
const root = options.root
    ? new URL(`file://${options.root.replace(/\/$/, '')}/`)
    : new URL('../', import.meta.url);
const frames = Number(options.frames || 120);
const reportEvery = Number(options['report-every'] || 20);
const scenario = options.scenario || 'gradual';
const usePiston = options.piston !== 'off';
const initialCount = Number(options['initial-count'] || 400000);
const speedLimit = Number(options['max-speed'] || Infinity);
const affineLimit = Number(options['max-affine'] || Infinity);
if (!['baseline', 'burst', 'gradual'].includes(scenario) || !Number.isInteger(frames) || frames < 1 || !Number.isInteger(reportEvery) || reportEvery < 1) {
    throw new Error('Use --scenario=baseline|burst|gradual and positive integer --frames/--report-every.');
}
const box = [100, 190, 220];
const sampleStart = performance.now();
const emit = (type, value = {}) => console.log(JSON.stringify({ type, elapsedMs: Math.round(performance.now() - sampleStart), ...value }));

const { MLSMPMSimulator, mlsmpmParticleStructSize } = await import(new URL('mls-mpm/mls-mpm.js', root));
const { numParticlesMax } = await import(new URL('common.js', root));
const { SimulationClock, PistonMotion } = await import(new URL('simulationTiming.js', root));
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
if (!adapter) throw new Error('No WebGPU adapter; run Deno with --unstable-webgpu.');
emit('adapter', { adapter: adapter.info.description, scenario, frames, usePiston });
const gpu = await adapter.requestDevice({ requiredLimits: {
    maxBufferSize: adapter.limits.maxBufferSize,
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
} });
// Deno 2.5's onSubmittedWorkDone does not itself drive device polling. A mapped
// fence buffer waits for completion and reliably drives Metal's native poll.
const fence = gpu.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
async function submitAndWait(encoder) {
    encoder.clearBuffer(fence);
    gpu.queue.submit([encoder.finish()]);
    await fence.mapAsync(GPUMapMode.READ);
    fence.unmap();
}
const errors = [];
gpu.addEventListener('uncapturederror', event => { errors.push(event.error.message); emit('gpu-error', { message: event.error.message }); });
let cells;
let fixedPointMultiplier = 1;
// Instrument allocations/pipeline constants without changing the application.
const device = new Proxy(gpu, { get(target, name) {
    if (name === 'createBuffer') return descriptor => {
        const isCells = descriptor.label === 'cells buffer';
        const buffer = target.createBuffer(isCells ? { ...descriptor, usage: descriptor.usage | GPUBufferUsage.COPY_SRC } : descriptor);
        if (isCells) cells = buffer;
        return buffer;
    };
    if (name === 'createComputePipeline') return descriptor => {
        fixedPointMultiplier = descriptor.compute.constants?.fixed_point_multiplier ?? fixedPointMultiplier;
        return target.createComputePipeline(descriptor);
    };
    // Deno 2.5's async wrapper drops the descriptor (also reproducible without
    // this proxy). Compile the same WGSL synchronously in this native harness.
    if (name === 'createComputePipelineAsync') return async descriptor => target.createComputePipeline(descriptor);
    const value = Reflect.get(target, name, target);
    return typeof value === 'function' ? value.bind(target) : value;
} });
const particleBuffer = gpu.createBuffer({ label: 'stress particles', size: mlsmpmParticleStructSize * numParticlesMax,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
const posvelBuffer = gpu.createBuffer({ label: 'stress render positions', size: 32 * numParticlesMax,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
const simulator = new MLSMPMSimulator(particleBuffer, posvelBuffer, 1.5, device, ...box);
const nativeFetch = globalThis.fetch;
globalThis.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input), root);
    if (url.protocol !== 'file:') return nativeFetch(input, init);
    url.search = '';
    return new Response(await Deno.readFile(url));
};
gpu.pushErrorScope('validation');
try { await simulator.initialize(); } finally { globalThis.fetch = nativeFetch; }
const initializationError = await gpu.popErrorScope();
if (initializationError) throw new Error(initializationError.message);
simulator.setPistonPower(0.7);
simulator.setInitialFluidDepth(100);
if (!Number.isInteger(initialCount) || initialCount < 5 || initialCount > numParticlesMax) throw new Error('Invalid initial particle count.');
simulator.reset(initialCount, box);
await submitAndWait(gpu.createCommandEncoder());
emit('initialized', { particles: simulator.numParticles, fixedPointMultiplier });

const staging = gpu.createBuffer({ size: Math.max(particleBuffer.size, cells?.size || 0),
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
async function readback(buffer, byteLength) {
    const encoder = gpu.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, byteLength);
    gpu.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ, 0, byteLength);
    return staging.getMappedRange(0, byteLength);
}
async function report(frame, depth, times) {
    const floats = new Float32Array(await readback(particleBuffer, simulator.numParticles * mlsmpmParticleStructSize));
    const stride = mlsmpmParticleStructSize / 4;
    const bounds = [[Infinity, Infinity, Infinity], [-Infinity, -Infinity, -Infinity]];
    const speeds = new Float32Array(simulator.numParticles);
    let nonFinite = 0, outside = 0, speedSquaredSum = 0, maxAffine = 0, moving = 0;
    for (let i = 0; i < simulator.numParticles; i++) {
        const start = i * stride;
        for (let a = 0; a < 3; a++) {
            const p = floats[start + a];
            bounds[0][a] = Math.min(bounds[0][a], p);
            bounds[1][a] = Math.max(bounds[1][a], p);
            if (p < 0 || p > [100, 190, depth][a]) outside++;
        }
        for (let j = 0; j < stride; j++) if (!Number.isFinite(floats[start + j])) nonFinite++;
        const v2 = floats[start + 4] ** 2 + floats[start + 5] ** 2 + floats[start + 6] ** 2;
        speeds[i] = Math.sqrt(v2);
        speedSquaredSum += v2;
        if (v2 > 0.0001) moving++;
        for (let j = 8; j < stride; j++) maxAffine = Math.max(maxAffine, Math.abs(floats[start + j]));
    }
    staging.unmap();
    speeds.sort();
    const sortedTimes = times.toSorted((a, b) => a - b);
    const particleSummary = { particles: simulator.numParticles, nonFinite, outside,
        maxSpeed: speeds.at(-1), p99Speed: speeds[Math.floor(speeds.length * 0.99)],
        rmsSpeed: Math.sqrt(speedSquaredSum / simulator.numParticles), moving, maxAffine, bounds };
    let grid = {};
    if (cells && options.grid !== 'off') {
        const ints = new Int32Array(await readback(cells, simulator.gridCount * 16));
        let negativeMass = 0, occupied = 0, maxMass = 0, totalMass = 0;
        for (let i = 3; i < ints.length; i += 4) {
            const mass = ints[i] / fixedPointMultiplier;
            if (mass < 0) negativeMass++;
            if (mass > 0) occupied++;
            maxMass = Math.max(maxMass, mass);
            totalMass += mass;
        }
        staging.unmap();
        grid = { negativeMass, occupied, maxMass, totalMass };
    }
    emit('sample', { frame, depth, computeMedianMs: sortedTimes[Math.floor(sortedTimes.length / 2)] ?? 0,
        computeP95Ms: sortedTimes[Math.floor(sortedTimes.length * 0.95)] ?? 0, ...particleSummary, grid });
    const excessiveSpeed = particleSummary.maxSpeed > speedLimit;
    const excessiveAffine = maxAffine > affineLimit;
    if (errors.length || nonFinite || outside || grid.negativeMass || excessiveSpeed || excessiveAffine) {
        emit('failure', { errors, nonFinite, outside, negativeMass: grid.negativeMass, excessiveSpeed, excessiveAffine });
        if (options['keep-going'] !== 'true') throw new Error('GPU stress check detected invalid state.');
    }
}

const clock = new SimulationClock();
const piston = new PistonMotion(220);
const pistonSettings = { pistonEnabled: usePiston, minLength: Number(options.minimum || 120), period: Number(options.period || 8) };
let previousDepth = 220;
let requested = 0;
let times = [];
const frameSeconds = 1 / Number(options.fps || 60);
await report(0, 220, times);
gpu.pushErrorScope('validation');
for (let frame = 1; frame <= frames; frame++) {
    if ((scenario === 'burst' && frame === 1) || (scenario === 'gradual' && (frame - 1) % 20 === 0)) {
        const attempts = scenario === 'burst' ? 7 : 1;
        for (let attempt = 0; attempt < attempts && requested < 7; attempt++) {
            if (simulator.addBunny([100, 190, previousDepth])) requested++;
        }
        emit('spawn', { frame, requested, pending: simulator.pendingBunnies, particles: simulator.numParticles });
    }
    await simulator.processPendingSpawns();
    clock.addTime(frameSeconds);
    const substeps = clock.takeSteps();
    const boundaries = [];
    for (let i = 0; i < substeps; i++) {
        const state = piston.step(220, pistonSettings);
        boundaries.push({ size: [100, 190, state.depth], velocity: state.velocity });
    }
    const depth = boundaries.at(-1)?.size[2] ?? previousDepth;
    const begin = performance.now();
    const encoder = gpu.createCommandEncoder();
    if (substeps) simulator.execute(encoder, substeps, boundaries);
    await submitAndWait(encoder);
    times.push(performance.now() - begin);
    previousDepth = depth;
    if (frame % reportEvery === 0 || frame === frames) { await report(frame, depth, times); times = []; }
}
const executionError = await gpu.popErrorScope();
if (executionError) throw new Error(executionError.message);
if (options['require-spawned'] === 'true' && simulator.pendingBunnies) throw new Error('Queued bunnies did not finish spawning.');
emit('complete', { particles: simulator.numParticles, frames, requested, added: simulator.bunnyDropIndex, pending: simulator.pendingBunnies, errors });
staging.destroy();
gpu.destroy();
