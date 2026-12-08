const MAX_CANDIDATES = 5;
const PARTICLE_STRIDE = 80;
const SPAWN_CLEARANCE = 2;

// Checks queued drops against the live particle buffer. The caller must hold
// simulation advancement between this check and appending the chosen bunny.
export class SpawnQueue {
    constructor(device, particleBuffer) {
        this.device = device;
        this.particleBuffer = particleBuffer;
        this.params = new Uint32Array(4);
        this.candidates = new Float32Array(MAX_CANDIDATES * 8);
        this.zero = new Uint32Array(1);
        this.buffers = [];
        this.busy = false;
        this.disposed = false;
    }

    async initialize() {
        if (this.disposed) throw new Error('SpawnQueue has been disposed.');
        if (this.pipeline) return;
        const response = await fetch(new URL('./checkSpawn.wgsl?v=20261109f', import.meta.url));
        if (!response.ok) throw new Error(`Could not load the spawn check (${response.status}).`);
        const module = this.device.createShaderModule({
            label: 'spawn occupancy shader',
            code: await response.text(),
        });
        this.pipeline = await this.device.createComputePipelineAsync({
            label: 'spawn occupancy pipeline',
            layout: 'auto',
            compute: { module, entryPoint: 'checkSpawn' },
        });
        if (this.disposed) throw new Error('SpawnQueue has been disposed.');
        const createBuffer = (label, size, usage) => {
            const buffer = this.device.createBuffer({ label, size, usage });
            this.buffers.push(buffer);
            return buffer;
        };
        this.paramsBuffer = createBuffer('spawn count uniform', 16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        this.candidatesBuffer = createBuffer('spawn bounds uniform', this.candidates.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        this.occupiedBuffer = createBuffer('spawn occupancy mask', 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
        this.readbackBuffer = createBuffer('spawn occupancy readback', 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
        this.bindGroup = this.device.createBindGroup({
            label: 'spawn occupancy bindings',
            layout: this.pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.particleBuffer } },
                { binding: 1, resource: { buffer: this.paramsBuffer } },
                { binding: 2, resource: { buffer: this.candidatesBuffer } },
                { binding: 3, resource: { buffer: this.occupiedBuffer } },
            ],
        });
    }

    async chooseClearOrigin(origins, size, numParticles) {
        if (this.disposed) throw new Error('SpawnQueue has been disposed.');
        if (!this.bindGroup) throw new Error('SpawnQueue must be initialized before checking a drop.');
        if (this.busy) throw new Error('A spawn occupancy check is already in progress.');
        if (origins.length > MAX_CANDIDATES) throw new Error('At most five spawn candidates are supported.');
        if (!Number.isInteger(numParticles) || numParticles < 0 || numParticles * PARTICLE_STRIDE > this.particleBuffer.size) {
            throw new Error('Invalid active particle count for the spawn check.');
        }
        if (size.length !== 3 || !size.every(value => Number.isFinite(value) && value > 0)) {
            throw new Error('Spawn size must contain three positive dimensions.');
        }
        const choices = origins.map(origin => {
            if (origin.length !== 3 || !origin.every(Number.isFinite)) throw new Error('Invalid spawn origin.');
            return [...origin];
        });
        if (!choices.length) return null;
        if (numParticles === 0) return choices[0];

        this.busy = true;
        let mapped = false;
        try {
            this.params[0] = numParticles;
            this.params[1] = choices.length;
            this.candidates.fill(0);
            for (let candidate = 0; candidate < choices.length; candidate++) {
                for (let axis = 0; axis < 3; axis++) {
                    this.candidates[candidate * 8 + axis] = choices[candidate][axis] - SPAWN_CLEARANCE;
                    this.candidates[candidate * 8 + 4 + axis] = choices[candidate][axis] + size[axis] + SPAWN_CLEARANCE;
                }
            }
            const queue = this.device.queue;
            queue.writeBuffer(this.paramsBuffer, 0, this.params);
            queue.writeBuffer(this.candidatesBuffer, 0, this.candidates);
            queue.writeBuffer(this.occupiedBuffer, 0, this.zero);

            const encoder = this.device.createCommandEncoder({ label: 'check bunny spawn space' });
            const pass = encoder.beginComputePass();
            pass.setPipeline(this.pipeline);
            pass.setBindGroup(0, this.bindGroup);
            pass.dispatchWorkgroups(Math.ceil(numParticles / 64));
            pass.end();
            encoder.copyBufferToBuffer(this.occupiedBuffer, 0, this.readbackBuffer, 0, 4);
            queue.submit([encoder.finish()]);

            await this.readbackBuffer.mapAsync(GPUMapMode.READ, 0, 4);
            mapped = true;
            const mask = new Uint32Array(this.readbackBuffer.getMappedRange(0, 4))[0];
            return choices.find((_, index) => (mask & (1 << index)) === 0) ?? null;
        } finally {
            if (mapped) this.readbackBuffer.unmap();
            this.busy = false;
        }
    }

    dispose() {
        this.disposed = true;
        for (const buffer of this.buffers) buffer.destroy();
        this.buffers.length = 0;
    }
}
