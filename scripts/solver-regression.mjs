// Independent numerical reference + buffer safety tests on the real GPU.
// deno run --unstable-webgpu --allow-read scripts/solver-regression.mjs
import assert from 'node:assert/strict';
import { referenceStep } from './solver-reference.mjs';
import { MLSMPMSimulator } from '../mls-mpm/mls-mpm.js';

const root = new URL('../', import.meta.url);
const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
assert.ok(adapter, 'WebGPU adapter required');
const gpu = await adapter.requestDevice({ requiredLimits: {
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
const particleBuffer = gpu.createBuffer({ size: 80000000, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
const posvelBuffer = gpu.createBuffer({ size: 32000000, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
const sim = new MLSMPMSimulator(particleBuffer, posvelBuffer, 1.5, device, 100, 190, 220);
const nativeFetch = globalThis.fetch;
globalThis.fetch = async input => {
    const url = new URL(input instanceof Request ? input.url : String(input), root);
    url.search = '';
    return new Response(await Deno.readFile(url));
};
try { await sim.initialize(); } finally { globalThis.fetch = nativeFetch; }
sim.setPistonPower(0.7);
gpu.pushErrorScope('validation');
let passed = 0;
async function check(name, test) {
    const result = await test();
    assert.deepEqual(errors, [], 'no uncaptured GPU errors');
    passed++;
    console.log(JSON.stringify({ test: name, passed: true, ...result }));
}
async function read(buffer, offset, size) {
    const staging = gpu.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = gpu.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, offset, staging, 0, size);
    gpu.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(staging.getMappedRange()).slice();
    staging.unmap();
    staging.destroy();
    return result;
}
function seed(count) {
    const data = new Float32Array(count * 20);
    let state = 0x813947ac;
    const random = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 0x100000000; };
    for (let i = 0; i < count; i++) {
        const o = i * 20;
        for (let axis = 0; axis < 3; axis++) data[o + axis] = 2.1 + random() * 3.3;
        data[o + 3] = 0.6 + random() * 0.6;
        for (let axis = 0; axis < 3; axis++) data[o + 4 + axis] = (random() - 0.5) * 2;
        for (let col = 0; col < 3; col++) for (let row = 0; row < 3; row++) data[o + 8 + col * 4 + row] = (random() - 0.5) * 0.4;
    }
    return data;
}
function configure(data, size = [8, 8, 8]) {
    sim.numParticles = data.length / 20;
    sim.gridCount = size.reduce((a, b) => a * b);
    sim.activeBoxSize = [...size];
    gpu.queue.writeBuffer(sim.initBoxSizeBuffer, 0, new Float32Array(size));
    gpu.queue.writeBuffer(sim.realBoxSizeBuffer, 0, new Float32Array(size));
    sim.writePistonState(0);
    sim.uploadParticleState(data);
}
async function run(data, boundaries) {
    configure(data);
    const count = sim.numParticles;
    const particleSentinel = new Float32Array(64 * 20).fill(11.25);
    const positionSentinel = new Float32Array(64 * 8).fill(25.5);
    gpu.queue.writeBuffer(particleBuffer, count * 80, particleSentinel);
    gpu.queue.writeBuffer(posvelBuffer, count * 32, positionSentinel);
    const encoder = gpu.createCommandEncoder();
    sim.execute(encoder, boundaries.length, boundaries);
    gpu.queue.submit([encoder.finish()]);
    const particles = await read(particleBuffer, 0, (count + 64) * 80);
    const positions = await read(posvelBuffer, 0, (count + 64) * 32);
    assert.deepEqual(particles.subarray(count * 20), particleSentinel, 'inactive particle tail unchanged');
    assert.deepEqual(positions.subarray(count * 8), positionSentinel, 'inactive render tail unchanged');
    for (let i = 0; i < count; i++) {
        assert.equal(particles[i * 20 + 3], data[i * 20 + 3], 'mass is preserved');
        for (const component of [0, 1, 2, 4, 5, 6]) assert.equal(positions[i * 8 + component], particles[i * 20 + component], 'render state equals final physics state');
    }
    return particles.subarray(0, count * 20);
}
for (const count of [1, 2, 31, 32, 63, 64, 65, 127, 128, 129]) {
    await check(`scalar reference, partial workgroup and output bounds: ${count} particles`, async () => {
        const input = seed(count);
        const boundaries = [{ size: [8, 8, 8], velocity: 0 }];
        const actual = await run(input, boundaries);
        const expected = referenceStep(input, [8, 8, 8]).particles;
        let maxError = 0;
        for (let i = 0; i < actual.length; i++) {
            assert.ok(Number.isFinite(actual[i]));
            maxError = Math.max(maxError, Math.abs(actual[i] - expected[i]));
        }
        assert.ok(maxError < 0.0002, `GPU differs from scalar reference: ${maxError}`);
        return { maxError };
    });
}
await check('two substeps use distinct moving-wall states and publish the final state', async () => {
    const input = seed(65);
    for (let i = 0; i < 65; i++) input[i * 20 + 2] = 5.95;
    const boundaries = [{ size: [8, 8, 7.9], velocity: -2.5 }, { size: [8, 8, 7.8], velocity: -2.5 }];
    const actual = await run(input, boundaries);
    let expected = input;
    for (const boundary of boundaries) expected = referenceStep(expected, [8, 8, 8], boundary.size, boundary.velocity).particles;
    let maxError = 0;
    for (let i = 0; i < actual.length; i++) maxError = Math.max(maxError, Math.abs(actual[i] - expected[i]));
    assert.ok(maxError < 0.0004, `moving wall differs from reference: ${maxError}`);
    for (let i = 0; i < 65; i++) assert.ok(actual[i * 20 + 2] <= Math.fround(5.8));
    return { maxError };
});
await check('speed and affine limits survive a compressed high-energy fixture', async () => {
    const input = seed(129);
    for (let i = 0; i < 129; i++) {
        const o = i * 20;
        input[o] = 3 + i / 10000;
        input[o + 1] = 3;
        input[o + 2] = 3;
        input.set([40, -35, 30], o + 4);
        input[o + 8] = 30;
        input[o + 13] = -20;
        input[o + 18] = 15;
    }
    const actual = await run(input, [{ size: [8, 8, 8], velocity: -6 }]);
    for (let i = 0; i < 129; i++) {
        const o = i * 20;
        assert.ok(Math.hypot(...actual.subarray(o + 4, o + 7)) <= 8.0001);
        let affineSquared = 0;
        for (let col = 0; col < 3; col++) for (let row = 0; row < 3; row++) affineSquared += actual[o + 8 + col * 4 + row] ** 2;
        assert.ok(Math.sqrt(affineSquared) <= 8.0001);
        for (let axis = 0; axis < 3; axis++) assert.ok(actual[o + axis] >= 1.5 && actual[o + axis] <= 6);
    }
});
for (const count of [400000, 960000, 1000000]) {
    await check(`complete output and finite state at ${count} particles`, async () => {
        sim.reset(count, [100, 190, 220]);
        const encoder = gpu.createCommandEncoder();
        sim.execute(encoder, 2, [{ size: [100, 190, 220], velocity: 0 }, { size: [100, 190, 219.9], velocity: -2.5 }]);
        gpu.queue.submit([encoder.finish()]);
        const particles = await read(particleBuffer, 0, count * 80);
        const positions = await read(posvelBuffer, 0, count * 32);
        for (let i = 0; i < count; i++) {
            const o = i * 20;
            for (let j = 0; j < 20; j++) assert.ok(Number.isFinite(particles[o + j]));
            for (const j of [0, 1, 2, 4, 5, 6]) assert.equal(positions[i * 8 + j], particles[o + j]);
            assert.ok(Math.hypot(...particles.subarray(o + 4, o + 7)) <= 8.0001);
        }
        return { count };
    });
}
await check('reset from one million to 65 does not reactivate the old tail', async () => {
    const input = seed(65);
    await run(input, [{ size: [8, 8, 8], velocity: 0 }]);
});
const validation = await gpu.popErrorScope();
assert.equal(validation, null);
gpu.destroy();
console.log(JSON.stringify({ complete: true, passed, adapter: adapter.info.description, errors }));
