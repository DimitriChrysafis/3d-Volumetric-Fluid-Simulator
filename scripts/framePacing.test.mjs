import test from 'node:test';
import assert from 'node:assert/strict';
import { FramePacer, FrameBudget } from '../framePacing.js';
import { SimulationClock } from '../simulationTiming.js';

test('the 60 FPS cap keeps its phase on different display refresh rates', () => {
    for (const refresh of [60, 75, 90, 120, 144, 240]) {
        const pacer = new FramePacer(60);
        const frames = [];
        for (let tick = 0; tick < refresh * 10; tick++) {
            const time = tick * 1000 / refresh;
            if (!pacer.isDue(time)) continue;
            frames.push(time);
            pacer.presented(time);
        }
        assert.ok(Math.abs(frames.length - 600) <= 1, `${refresh} Hz: ${frames.length} frames`);
        for (let i = 1; i < frames.length; i++) {
            assert.ok(frames[i] - frames[i - 1] <= 1000 / 60 + 1000 / refresh + 1e-6);
        }
    }
});

test('a long frame does not create a burst of catch-up frames or physics steps', () => {
    const pacer = new FramePacer(60);
    pacer.presented(0);
    assert.equal(pacer.isDue(1000), true);
    pacer.presented(1000);
    assert.equal(pacer.isDue(1001), false);
    assert.equal(pacer.isDue(1000 + 1000 / 60), true);
    const clock = new SimulationClock();
    clock.addTime(1);
    assert.equal(clock.takeSteps(1), 1);
    assert.equal(clock.takeSteps(1), 0);
    clock.addTime(1 / 60);
    assert.equal(clock.takeSteps(1), 1);
    assert.equal(clock.takeSteps(), 0);
});

test('adding particles immediately lowers work and ignores stale GPU measurements', () => {
    const budget = new FrameBudget();
    budget.setParticleCount(400000, 0);
    for (let i = 1; i <= 100; i++) budget.record({ computeMs: 2, renderMs: 2 }, 1, 400000, i * 100);
    assert.equal(budget.maxSubsteps, 2);
    budget.setParticleCount(960000, 10001);
    assert.equal(budget.maxSubsteps, 1);
    for (let i = 0; i < 100; i++) budget.record({ computeMs: 1, renderMs: 1 }, 1, 400000, 20000);
    assert.equal(budget.maxSubsteps, 1);
    assert.equal(budget.samples.length, 0);
});

test('variable expensive steps do not repeatedly switch physics work or FPS', () => {
    const budget = new FrameBudget();
    budget.setParticleCount(960000, 0);
    for (let i = 1; i <= 400; i++) {
        budget.record({ computeMs: i % 2 ? 5 : 8, renderMs: 3 }, 1, 960000, i * 100);
        assert.equal(budget.maxSubsteps, 1);
        assert.equal(budget.targetFPS, 60);
    }
});

test('an over-budget second step is removed before reducing visual quality', () => {
    const budget = new FrameBudget();
    budget.setParticleCount(960000, 0);
    budget.maxSubsteps = 2;
    budget.record({ computeMs: 14, renderMs: 3 }, 2, 960000, 100);
    assert.equal(budget.maxSubsteps, 1);
    assert.equal(budget.resolutionScale, 1);
    assert.equal(budget.targetFPS, 60);
});

test('GPU latency spikes adapt drawing without falsely lowering the FPS target', () => {
    const budget = new FrameBudget();
    budget.setParticleCount(960000, 0);
    for (let i = 1; i <= 160; i++) budget.record({ computeMs: 10, renderMs: 10 }, 1, 960000, i * 100);
    assert.equal(budget.resolutionScale, 0.7);
    assert.equal(budget.particleBudget, 200000);
    assert.equal(budget.targetFPS, 60);
});

test('only sustained missed frames select a lower target, with a later recovery probe', () => {
    const budget = new FrameBudget();
    budget.setParticleCount(960000, 0);
    for (let frame = 0; frame <= 180; frame++) budget.recordPresentation(frame * 1000 / 60);
    assert.equal(budget.targetFPS, 60);
    for (let frame = 1; frame <= 40; frame++) budget.recordPresentation(3000 + frame * 25);
    assert.equal(budget.targetFPS, 60, 'one slow second is not sustained overload');
    for (let frame = 41; frame <= 200; frame++) budget.recordPresentation(3000 + frame * 25);
    assert.equal(budget.targetFPS, 30);
    const changedAt = budget.lastChange;
    // Even when low-clock GPU timings are pessimistic, retry after 15 seconds.
    for (let i = 1; i <= 20; i++) budget.record({ computeMs: 13, renderMs: 3 }, 1, 960000, changedAt + i * 100);
    assert.equal(budget.targetFPS, 30);
    budget.record({ computeMs: 13, renderMs: 3 }, 1, 960000, changedAt + 15001);
    assert.equal(budget.targetFPS, 60);
});
