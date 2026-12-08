import test from 'node:test';
import assert from 'node:assert/strict';
import { SimulationClock, PistonMotion, PHYSICS_DT, MAX_SUBSTEPS, MAX_WALL_SPEED, getRenderSize } from '../simulationTiming.js';
import { MLSMPMSimulator } from '../mls-mpm/mls-mpm.js';

function runClock(fps, seconds) {
    const clock = new SimulationClock();
    const piston = new PistonMotion(220);
    let steps = 0;
    for (let i = 0; i < fps * seconds; i++) {
        clock.addTime(1 / fps);
        const count = clock.takeSteps();
        steps += count;
        for (let step = 0; step < count; step++) {
            piston.step(220, { pistonEnabled: true, minLength: 120, period: 8 });
        }
    }
    return { steps, depth: piston.depth, phase: piston.phase };
}

test('60–240 Hz displays advance identical fluid and piston time', () => {
    const expected = runClock(60, 10);
    assert.equal(expected.steps, 1200);
    for (const fps of [75, 90, 120, 144, 240]) assert.deepEqual(runClock(fps, 10), expected);
});

test('slow or stalled frames stay bounded and never accumulate catch-up work', () => {
    const clock = new SimulationClock();
    clock.addTime(120);
    assert.equal(clock.takeSteps(), MAX_SUBSTEPS);
    assert.equal(clock.takeSteps(), 0);
    clock.addTime(1 / 120);
    assert.equal(clock.takeSteps(), 1);
    clock.addTime(10, false);
    assert.equal(clock.takeSteps(), 0);
    assert.deepEqual(runClock(30, 20), runClock(60, 10));
});

test('aggressive piston controls cannot teleport the wall or disagree with contact velocity', () => {
    const piston = new PistonMotion(220);
    for (let i = 0; i < 5000; i++) {
        const before = piston.depth;
        const state = piston.step(220, { pistonEnabled: true, minLength: i < 500 ? 120 : 60, period: 1 });
        assert.ok(Math.abs(state.depth - before) <= MAX_WALL_SPEED * PHYSICS_DT + 1e-10);
        assert.ok(Math.abs(state.velocity) <= MAX_WALL_SPEED + 1e-10);
        assert.ok(Math.abs((state.depth - before) / PHYSICS_DT - state.velocity) < 1e-10);
        assert.ok(state.depth >= 60 && state.depth <= 220);
    }
    assert.deepEqual(piston.step(220, { pistonEnabled: false }), { depth: 220, velocity: 0 });
});

test('render resolution respects native density, the pixel budget and GPU limits', () => {
    assert.deepEqual(getRenderSize(800, 600, 1), [800, 600]);
    assert.deepEqual(getRenderSize(800, 600, 3), [1200, 900]);
    for (const [width, height] of [[1436, 1173], [7680, 4320], [500, 10000], [0, 0]]) {
        const [w, h] = getRenderSize(width, height, 3, 4096);
        assert.ok(w > 0 && h > 0 && w <= 4096 && h <= 4096);
        assert.ok(w * h <= 2560 * 1440);
        if (width && height) assert.ok(Math.abs(w / h - width / height) < 0.01);
    }
});

function spawnFixture() {
    const simulator = new MLSMPMSimulator(null, null, 1.5, null, 100, 190, 220);
    simulator.numParticles = 400000;
    simulator.bunnyParticleCount = 80000;
    simulator.getSpawnCandidates = () => ({ size: [10, 10, 10], origins: [[5, 150, 5]] });
    return simulator;
}

test('rapid drop requests reserve complete bunnies without overflowing capacity', () => {
    const simulator = spawnFixture();
    for (let i = 0; i < 7; i++) assert.equal(simulator.addBunny(), true);
    for (let i = 0; i < 20; i++) assert.equal(simulator.addBunny(), false);
    assert.equal(simulator.pendingBunnies, 7);
    assert.equal(simulator.numParticles, 400000);
    // A sphere must respect capacity already reserved by queued bunnies.
    assert.equal(simulator.addSphere(50, 100, 50, 5, 50000), false);
});

test('a reset during an asynchronous occupancy check cancels the stale drop', async () => {
    const simulator = spawnFixture();
    simulator.addBunny();
    let finish;
    simulator.spawnQueue = { busy: false, chooseClearOrigin: () => new Promise(resolve => { finish = resolve; }) };
    simulator.appendBunny = () => assert.fail('A stale drop must never be uploaded.');
    const pending = simulator.processPendingSpawns();
    simulator.spawnGeneration++;
    simulator.pendingBunnies = 0;
    finish([5, 150, 5]);
    assert.equal(await pending, false);
    assert.equal(simulator.numParticles, 400000);
});

test('blocked drops stay queued and occupancy checks wait for physics to advance', async () => {
    const simulator = spawnFixture();
    simulator.addBunny();
    let checks = 0;
    simulator.spawnQueue = { busy: false, chooseClearOrigin: async () => { checks++; return null; } };
    assert.equal(await simulator.processPendingSpawns(), false);
    for (let i = 0; i < 100; i++) await simulator.processPendingSpawns();
    assert.equal(checks, 1);
    assert.equal(simulator.pendingBunnies, 1);
    simulator.elapsedTime = 1;
    await simulator.processPendingSpawns();
    assert.equal(checks, 2);
});
