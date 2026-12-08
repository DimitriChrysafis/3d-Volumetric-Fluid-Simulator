import { MAX_SUBSTEPS } from './simulationTiming.js?v=20261109f';

export class FramePacer {
    constructor(fps = 60) { this.setRate(fps); }

    setRate(fps) {
        this.interval = 1000 / fps;
        this.reset();
    }

    reset() { this.deadline = null; }

    isDue(time) { return this.deadline === null || time + 0.25 >= this.deadline; }

    presented(time) {
        if (this.deadline === null) this.deadline = time + this.interval;
        else this.deadline += (Math.floor((time + 0.25 - this.deadline) / this.interval) + 1) * this.interval;
    }
}

// Keep headroom for JavaScript, presentation and other GPU users. Downgrade
// promptly, but require sustained spare capacity before increasing work again.
export class FrameBudget {
    constructor(fps = 60) {
        this.setTarget(fps);
    }

    setTarget(fps) {
        this.requestedFPS = fps;
        this.targetFPS = fps;
        this.maxSubsteps = 1;
        this.resolutionScale = 1;
        this.particleBudget = 400000;
        this.samples = [];
        this.lastChange = -Infinity;
        this.particleCount = 0;
        this.resetCadence();
    }

    resetCadence() {
        this.windowStart = null;
        this.windowFrames = 0;
        this.recentRates = [];
    }

    recordPresentation(now) {
        if (this.windowStart === null) { this.windowStart = now; return; }
        this.windowFrames++;
        const elapsed = now - this.windowStart;
        if (elapsed < 1000) return;
        this.recentRates.push(this.windowFrames * 1000 / elapsed);
        if (this.recentRates.length > 3) this.recentRates.shift();
        this.windowFrames = 0;
        this.windowStart = now;
        // Timestamp/readback latency can spike without missing a display frame.
        // Only sustained misses may lower the rate, never one expensive sample.
        if (this.targetFPS > 30 && now - this.lastChange >= 3000 &&
            this.recentRates.length === 3 && this.recentRates.every(rate => rate < this.targetFPS * 0.9)) {
            this.targetFPS = this.targetFPS > 60 ? 60 : 30;
            this.maxSubsteps = 1;
            this.lastChange = now;
            this.samples.length = 0;
            this.resetCadence();
        }
    }

    setParticleCount(count, now) {
        if (count === this.particleCount) return;
        this.particleCount = count;
        this.maxSubsteps = 1;
        this.samples.length = 0;
        this.lastChange = now;
        this.resetCadence();
    }

    record({ computeMs, renderMs, overheadMs = 0 }, substeps, particleCount, now) {
        if (particleCount !== this.particleCount || substeps < 1 ||
            !Number.isFinite(computeMs + renderMs + overheadMs) || computeMs < 0 || renderMs < 0 || overheadMs < 0) return;
        this.samples.push({ step: computeMs / substeps, render: renderMs, overhead: overheadMs });
        if (this.samples.length > 20) this.samples.shift();
        const frameMs = 1000 / this.targetFPS;
        const budgetMs = frameMs * 0.82;
        if (substeps > 1 && computeMs + renderMs + overheadMs > budgetMs) {
            this.maxSubsteps = 1;
            this.lastChange = now;
        }
        if (this.samples.length < 8) return;
        const percentile = key => this.samples.map(s => s[key]).sort((a, b) => a - b)[Math.floor(this.samples.length * 0.9)];
        const step = percentile('step');
        const render = percentile('render');
        const overhead = percentile('overhead');
        const singleStepCost = step + render + overhead;
        if (singleStepCost > budgetMs && now - this.lastChange >= 1000) {
            if (render > frameMs * 0.1 && this.resolutionScale > 0.7) {
                this.resolutionScale = this.resolutionScale > 0.85 ? 0.85 : 0.7;
            } else if (render > frameMs * 0.1 && this.particleBudget > 200000) {
                this.particleBudget = 200000;
            } else {
                return;
            }
            this.maxSubsteps = 1;
            this.lastChange = now;
            this.samples.length = 0;
        } else if (now - this.lastChange >= 6000 && this.samples.length === 20) {
            const nextRate = Math.min(this.requestedFPS, this.targetFPS * 2);
            if (this.targetFPS < this.requestedFPS &&
                (singleStepCost < 1000 / nextRate * 0.8 || now - this.lastChange >= 15000)) {
                // Periodically retry: GPUs may lower their clock at a 30 FPS
                // workload, making its timings too pessimistic for 60 FPS.
                this.targetFPS = nextRate;
                this.maxSubsteps = 1;
                this.resetCadence();
            } else if (this.targetFPS < this.requestedFPS) {
                return;
            } else if (this.resolutionScale < 1 && singleStepCost < budgetMs * 0.55) {
                this.resolutionScale = this.resolutionScale < 0.85 ? 0.85 : 1;
            } else if (this.particleBudget < 400000 && singleStepCost < budgetMs * 0.55) {
                this.particleBudget = 400000;
            } else if (this.maxSubsteps < MAX_SUBSTEPS && step * 2 + render + overhead < budgetMs * 0.85) {
                this.maxSubsteps = 2;
            } else {
                return;
            }
            this.lastChange = now;
            this.samples.length = 0;
        }
    }
}
