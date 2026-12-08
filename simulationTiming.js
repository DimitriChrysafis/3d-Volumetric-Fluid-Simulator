// Grid units per solver step. The frame rate must never change this value.
export const PHYSICS_DT = 0.04;
export const MAX_PARTICLE_SPEED = 8;
export const SIMULATION_RATE = PHYSICS_DT * 120;
export const STEP_SECONDS = PHYSICS_DT / SIMULATION_RATE;
export const MAX_SUBSTEPS = 2;
export const MAX_WALL_SPEED = MAX_PARTICLE_SPEED * 0.75;

export class SimulationClock {
    constructor() {
        this.reset();
    }

    reset() {
        this.accumulator = 0;
    }

    addTime(seconds, running = true) {
        if (!running) return this.reset();
        if (!Number.isFinite(seconds) || seconds <= 0) return;
        // Drop excess wall time under load; never grow dt or build a catch-up
        // backlog. Both fluid and piston slow down by exactly the same amount.
        // Keep a fractional step, including on displays such as 75/90 Hz.
        this.accumulator = Math.min(this.accumulator + seconds, (MAX_SUBSTEPS + 1) * STEP_SECONDS);
    }

    takeSteps(limit = MAX_SUBSTEPS) {
        const available = Math.floor((this.accumulator + 1e-10) / STEP_SECONDS);
        this.accumulator = Math.max(0, this.accumulator - available * STEP_SECONDS);
        return Math.min(MAX_SUBSTEPS, Math.max(0, Math.floor(limit)), available);
    }
}

export class PistonMotion {
    constructor(depth) {
        this.reset(depth);
    }

    reset(depth) {
        this.depth = depth;
        this.phase = 0;
    }

    step(maxDepth, { pistonEnabled, minLength, period }) {
        if (!pistonEnabled) {
            this.reset(maxDepth);
            return { depth: maxDepth, velocity: 0 };
        }
        const minimum = Math.min(maxDepth, minLength);
        const amplitude = (maxDepth - minimum) * 0.5;
        // Limit the actual wall displacement as well as the velocity supplied
        // to contact. Clamping velocity alone still teleports the wall at low FPS.
        const angularSpeed = Math.min(2 * Math.PI / Math.max(period, STEP_SECONDS),
            MAX_WALL_SPEED * SIMULATION_RATE / Math.max(amplitude, 1e-6));
        this.phase = (this.phase + angularSpeed * STEP_SECONDS) % (2 * Math.PI);
        const target = minimum + amplitude * (1 + Math.cos(this.phase));
        const displacement = Math.max(-MAX_WALL_SPEED * PHYSICS_DT,
            Math.min(MAX_WALL_SPEED * PHYSICS_DT, target - this.depth));
        this.depth += displacement;
        return { depth: this.depth, velocity: displacement / PHYSICS_DT };
    }
}

export function getRenderSize(width, height, pixelRatio, maxDimension = 8192, resolutionScale = 1) {
    width = Math.max(1, width);
    height = Math.max(1, height);
    const scale = Math.min(Math.max(1, pixelRatio || 1), 1.5,
        Math.sqrt(2560 * 1440 / (width * height)), maxDimension / width, maxDimension / height) * resolutionScale;
    return [Math.max(1, Math.floor(width * scale)), Math.max(1, Math.floor(height * scale))];
}
