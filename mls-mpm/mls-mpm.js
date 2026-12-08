import { numParticlesMax, renderUniformsViews } from '../common.js?v=20261109f';
import { BUNNY_MARGIN, INITIAL_BUNNY_COUNT, createBunnyPositions, getBunnyLayout } from './bunnySeed.js?v=20261109f';
import { SpawnQueue } from './spawnQueue.js?v=20261109f';
import { PHYSICS_DT, MAX_PARTICLE_SPEED, MAX_SUBSTEPS } from '../simulationTiming.js?v=20261109f';
export { PHYSICS_DT, MAX_PARTICLE_SPEED, SIMULATION_RATE } from '../simulationTiming.js?v=20261109f';

export const mlsmpmParticleStructSize = 80

export class MLSMPMSimulator {
    constructor (particleBuffer, posvelBuffer, renderDiameter, device, boxWidth, boxHeight, boxDepth) 
    {
        this.max_x_grids = Math.ceil(boxWidth);
        this.max_y_grids = Math.ceil(boxHeight);
        this.max_z_grids = Math.ceil(boxDepth);
        this.cellStructSize = 16;
        this.numParticles = 0
        this.gridCount = 0
        this.renderDiameter = renderDiameter
        this.device = device
        this.particleBuffer = particleBuffer
        this.posvelBuffer = posvelBuffer
        this.boundaryCouplingWidth = 3.0
        this.pistonPower = 1.0
        this.initialFluidDepth = Math.min(boxDepth, 100)
        this.pistonState = new ArrayBuffer(16);
        this.pistonFloats = new Float32Array(this.pistonState);
        this.pistonInts = new Uint32Array(this.pistonState);
        this.boxValues = new Float32Array(3);
        this.activeBoxSize = [boxWidth, boxHeight, boxDepth];
        this.elapsedTime = 0;
        this.pendingBunnies = 0;
        this.spawnGeneration = 0;
        this.nextSpawnCheck = 0;
        this.stepState = new ArrayBuffer(MAX_SUBSTEPS * 32);
        this.stepFloats = new Float32Array(this.stepState);
        this.stepInts = new Uint32Array(this.stepState);
    }

    async initialize() {
        this.device.pushErrorScope("validation");
        const bunnyResponse = await fetch(new URL('../assets/stanford-bunny-volume.json', import.meta.url));
        if (!bunnyResponse.ok) {
            throw new Error(`Could not load the Stanford bunny (${bunnyResponse.status}).`);
        }
        this.bunnyVolume = await bunnyResponse.json();
        const clearGrid = await fetch('mls-mpm/clearGrid.wgsl?v=20261109f').then(r => r.text());
        const p2g_1 = await fetch('mls-mpm/p2g_1.wgsl?v=20261109f').then(r => r.text());
        const p2g_2 = await fetch('mls-mpm/p2g_2.wgsl?v=20261109f').then(r => r.text());
        const updateGrid = await fetch('mls-mpm/updateGrid.wgsl?v=20261109f').then(r => r.text());
        const g2p = await fetch('mls-mpm/g2p.wgsl?v=20261109f').then(r => r.text());

        const clearGridModule = this.device.createShaderModule({ code: clearGrid });
        const p2g1Module = this.device.createShaderModule({ code: p2g_1 });
        const p2g2Module = this.device.createShaderModule({ code: p2g_2 });
        const updateGridModule = this.device.createShaderModule({ code: updateGrid });
        const g2pModule = this.device.createShaderModule({ code: g2p });

        const constants = {
            stiffness: 3., 
            restDensity: 4., 
            dynamic_viscosity: 0.1, 
            dt: PHYSICS_DT,
            fixed_point_multiplier: 65536,
        }

        this.clearGridPipeline = this.device.createComputePipeline({
            label: "clear grid pipeline", 
            layout: 'auto', 
            compute: { module: clearGridModule }
        })
        this.p2g1Pipeline = this.device.createComputePipeline({
            label: "p2g 1 pipeline", 
            layout: 'auto', 
            compute: {
                module: p2g1Module, 
                constants: { 'fixed_point_multiplier': constants.fixed_point_multiplier }
            }
        })
        this.p2g2Pipeline = this.device.createComputePipeline({
            label: "p2g 2 pipeline", 
            layout: 'auto', 
            compute: {
                module: p2g2Module, 
                constants: {
                    'fixed_point_multiplier': constants.fixed_point_multiplier, 
                    'stiffness': constants.stiffness, 
                    'rest_density': constants.restDensity, 
                    'dynamic_viscosity': constants.dynamic_viscosity, 
                    'dt': constants.dt
                }
            }
        })
        this.updateGridPipeline = this.device.createComputePipeline({
            label: "update grid pipeline", 
            layout: 'auto', 
            compute: {
                module: updateGridModule, 
                constants: {
                    'fixed_point_multiplier': constants.fixed_point_multiplier, 
                    'dt': constants.dt,
                    'max_speed': MAX_PARTICLE_SPEED
                }
            }
        });
        const g2pBindings = this.device.createBindGroupLayout({ entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        ] });
        const g2pLayout = this.device.createPipelineLayout({ bindGroupLayouts: [g2pBindings] });
        const g2pPipeline = writePositions => this.device.createComputePipeline({
            label: writePositions ? 'g2p and render positions' : 'g2p intermediate step',
            layout: g2pLayout,
            compute: { module: g2pModule, constants: {
                fixed_point_multiplier: constants.fixed_point_multiplier,
                dt: constants.dt, max_speed: MAX_PARTICLE_SPEED,
                write_positions: Number(writePositions),
            } },
        });
        this.g2pPipeline = g2pPipeline(false);
        this.g2pOutputPipeline = g2pPipeline(true);

        const maxGridCount = this.max_x_grids * this.max_y_grids * this.max_z_grids;
        const realBoxSizeValues = new ArrayBuffer(12);
        const initBoxSizeValues = new ArrayBuffer(12);
        const pistonStateValues = new ArrayBuffer(16);

        const cellBuffer = this.device.createBuffer({ 
            label: 'cells buffer', 
            size: this.cellStructSize * maxGridCount,  
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        })
        this.realBoxSizeBuffer = this.device.createBuffer({
            label: 'real box size buffer', 
            size: realBoxSizeValues.byteLength, 
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
        this.initBoxSizeBuffer = this.device.createBuffer({
            label: 'init box size buffer', 
            size: initBoxSizeValues.byteLength, 
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
        this.pistonStateBuffer = this.device.createBuffer({
            label: 'piston state buffer',
            size: pistonStateValues.byteLength,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
        this.stepStateBuffer = this.device.createBuffer({
            label: 'per-step boundary upload',
            size: this.stepState.byteLength,
            usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.initBoxSizeBuffer, 0, initBoxSizeValues);
        this.device.queue.writeBuffer(this.realBoxSizeBuffer, 0, realBoxSizeValues);
        this.device.queue.writeBuffer(this.pistonStateBuffer, 0, pistonStateValues);

        this.clearGridBindGroup = this.device.createBindGroup({
            layout: this.clearGridPipeline.getBindGroupLayout(0), 
            entries: [
                { binding: 0, resource: { buffer: cellBuffer }},
                { binding: 1, resource: { buffer: this.realBoxSizeBuffer }},
                { binding: 2, resource: { buffer: this.initBoxSizeBuffer }}
            ]
        })
        this.p2g1BindGroup = this.device.createBindGroup({
            layout: this.p2g1Pipeline.getBindGroupLayout(0), 
            entries: [
                { binding: 0, resource: { buffer: this.particleBuffer }}, 
                { binding: 1, resource: { buffer: cellBuffer }}, 
                { binding: 2, resource: { buffer: this.initBoxSizeBuffer }},
                { binding: 3, resource: { buffer: this.pistonStateBuffer }}
            ]
        })
        this.p2g2BindGroup = this.device.createBindGroup({
            layout: this.p2g2Pipeline.getBindGroupLayout(0), 
            entries: [
                { binding: 0, resource: { buffer: this.particleBuffer }}, 
                { binding: 1, resource: { buffer: cellBuffer }}, 
                { binding: 2, resource: { buffer: this.initBoxSizeBuffer }},
                { binding: 3, resource: { buffer: this.pistonStateBuffer }}
            ]
        })
        this.updateGridBindGroup = this.device.createBindGroup({
            layout: this.updateGridPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: cellBuffer }},
                { binding: 1, resource: { buffer: this.realBoxSizeBuffer }},
                { binding: 2, resource: { buffer: this.initBoxSizeBuffer }},
                { binding: 3, resource: { buffer: this.pistonStateBuffer }}
            ]
        })
        this.g2pBindGroup = this.device.createBindGroup({
            layout: this.g2pPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.particleBuffer }},
                { binding: 1, resource: { buffer: cellBuffer }},
                { binding: 2, resource: { buffer: this.realBoxSizeBuffer }},
                { binding: 3, resource: { buffer: this.initBoxSizeBuffer }},
                { binding: 4, resource: { buffer: this.pistonStateBuffer }},
                { binding: 5, resource: { buffer: this.posvelBuffer }}
            ]
        })
        this.spawnQueue = new SpawnQueue(this.device, this.particleBuffer);
        await this.spawnQueue.initialize();
        const spawnShader = await fetch('mls-mpm/spawnBunny.wgsl?v=20261109f').then(r => r.text());
        this.spawnPipeline = this.device.createComputePipeline({
            label: 'append cached bunny', layout: 'auto',
            compute: { module: this.device.createShaderModule({ code: spawnShader }) },
        });
        this.bunnySeedBuffer = this.device.createBuffer({
            label: 'cached bunny seed',
            size: Math.floor(numParticlesMax / INITIAL_BUNNY_COUNT) * mlsmpmParticleStructSize,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.spawnState = new ArrayBuffer(32);
        this.spawnFloats = new Float32Array(this.spawnState);
        this.spawnInts = new Uint32Array(this.spawnState);
        this.spawnBuffer = this.device.createBuffer({
            size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.spawnBindGroup = this.device.createBindGroup({
            layout: this.spawnPipeline.getBindGroupLayout(0),
            entries: [this.bunnySeedBuffer, this.particleBuffer, this.posvelBuffer, this.spawnBuffer]
                .map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
        const error = await this.device.popErrorScope();
        if (error) throw new Error(error.message);
    }

    initBunnies(initBoxSize, numParticles) {
        this.numParticles = Math.max(0, Math.min(numParticlesMax, Math.floor(numParticles)));
        const { scale, origins, quarterTurn } = getBunnyLayout(this.bunnyVolume, initBoxSize, this.initialFluidDepth);
        this.bunnyScale = scale;
        // A size change changes volume, not density. Byte12 was padding.
        const referenceScale = Math.min(88 / this.bunnyVolume.size[0], 178 / this.bunnyVolume.size[1], 88 / this.bunnyVolume.size[2]) / Math.cbrt(5);
        this.particleMass = (scale / referenceScale) ** 3 * 400000 / Math.max(1, this.numParticles);
        this.bunnyQuarterTurn = quarterTurn;
        this.bunnyParticleCount = Math.floor(this.numParticles / INITIAL_BUNNY_COUNT);
        this.bunnyDropIndex = 0;
        this.bunnySeeds = new Map();
        const stride = mlsmpmParticleStructSize / Float32Array.BYTES_PER_ELEMENT;
        const particles = new Float32Array(this.numParticles * stride);
        for (let bunny = 0; bunny < INITIAL_BUNNY_COUNT; bunny++) {
            const first = Math.floor(bunny * this.numParticles / INITIAL_BUNNY_COUNT);
            const end = Math.floor((bunny + 1) * this.numParticles / INITIAL_BUNNY_COUNT);
            particles.set(this.getBunnySeed(end - first), first * stride);
            for (let i = first; i < end; i++) {
                for (let axis = 0; axis < 3; axis++) {
                    particles[i * stride + axis] += origins[bunny][axis];
                }
            }
        }
        this.uploadParticleState(particles);
        // Upload the relative seed once per reset. A drop only uploads its
        // origin and count, avoiding megabytes of allocations on the UI thread.
        this.device.queue.writeBuffer(this.bunnySeedBuffer, 0, this.getBunnySeed(this.bunnyParticleCount));
    }

    getBunnySeed(count) {
        if (this.bunnySeeds.has(count)) return this.bunnySeeds.get(count);
        const positions = createBunnyPositions(this.bunnyVolume, count, this.bunnyScale, [0, 0, 0], this.bunnyQuarterTurn);
        const particles = new Float32Array(count * 20);
        for (let i = 0; i < count; i++) {
            particles[i * 20] = positions[i * 3];
            particles[i * 20 + 1] = positions[i * 3 + 1];
            particles[i * 20 + 2] = positions[i * 3 + 2];
            particles[i * 20 + 3] = this.particleMass;
        }
        this.bunnySeeds.set(count, particles);
        return particles;
    }

    getSpawnCandidates(realBoxSize) {
        const dimensions = this.bunnyVolume.size;
        const orientedSize = this.bunnyQuarterTurn ? [dimensions[2], dimensions[1], dimensions[0]] : dimensions;
        const size = orientedSize.map(length => length * this.bunnyScale);
        const margin = 2;
        if (size.some((length, axis) => length > realBoxSize[axis] - 2 * BUNNY_MARGIN)) return { size, origins: [] };
        const lanes = [0.5, 0.05, 0.95, 0.25, 0.75];
        const origins = lanes.map((_, i) => {
            const lane = lanes[(i + this.bunnyDropIndex) % lanes.length];
            return [
                margin + lane * (realBoxSize[0] - 2 * margin - size[0]),
                realBoxSize[1] - BUNNY_MARGIN - size[1],
                margin + (1 - lane) * (realBoxSize[2] - 2 * margin - size[2]),
            ];
        });
        return { size, origins };
    }

    addBunny(realBoxSize = this.activeBoxSize) {
        const count = this.bunnyParticleCount;
        // Keep each drop complete; don't truncate its ears at the buffer limit.
        if (!count || this.numParticles + (this.pendingBunnies + 1) * count > numParticlesMax) return false;
        if (!this.getSpawnCandidates(realBoxSize).origins.length) return false;
        this.pendingBunnies++;
        this.nextSpawnCheck = 0;
        return true;
    }

    async processPendingSpawns() {
        if (!this.pendingBunnies || this.spawnQueue.busy || this.elapsedTime < this.nextSpawnCheck) return false;
        const generation = this.spawnGeneration;
        const count = this.bunnyParticleCount;
        const { size, origins } = this.getSpawnCandidates(this.activeBoxSize);
        const origin = await this.spawnQueue.chooseClearOrigin(origins, size, this.numParticles);
        // Reset can run while mapAsync is pending. Its new particles must never
        // receive a drop authorized using the old scene's occupancy.
        if (generation !== this.spawnGeneration) return false;
        this.nextSpawnCheck = this.elapsedTime + PHYSICS_DT * 15;
        if (!origin) return false;

        this.appendBunny(origin, count);
        this.numParticles += count;
        this.bunnyDropIndex++;
        this.pendingBunnies--;
        return true;
    }

    appendBunny(origin, count) {
        this.spawnFloats.set(origin);
        this.spawnInts[3] = this.numParticles;
        this.spawnInts[4] = count;
        this.device.queue.writeBuffer(this.spawnBuffer, 0, this.spawnState);
        const encoder = this.device.createCommandEncoder({ label: 'append bunny' });
        const pass = encoder.beginComputePass();
        pass.setPipeline(this.spawnPipeline);
        pass.setBindGroup(0, this.spawnBindGroup);
        pass.dispatchWorkgroups(Math.ceil(count / 64));
        pass.end();
        this.device.queue.submit([encoder.finish()]);
    }

    uploadParticleState(particles, firstParticle = 0) {
        const particleStride = mlsmpmParticleStructSize / Float32Array.BYTES_PER_ELEMENT;
        const count = particles.length / particleStride;
        const posvel = new Float32Array(count * 8);
        for (let i = 0; i < count; i++) {
            for (let component = 0; component < 8; component++) {
                posvel[i * 8 + component] = particles[i * particleStride + component];
            }
        }
        // Both buffers must be populated before the first physics step so the
        // bunnies and spheres are visible immediately, even while paused.
        this.device.queue.writeBuffer(this.particleBuffer, firstParticle * mlsmpmParticleStructSize, particles);
        this.device.queue.writeBuffer(this.posvelBuffer, firstParticle * 32, posvel);
    }

    reset(numParticles, gridBoxSize, seedBoxSize = gridBoxSize) {
        this.spawnGeneration++;
        renderUniformsViews.sphere_size.set([this.renderDiameter, this.renderDiameter])
        this.initBunnies(seedBoxSize, numParticles);
        this.elapsedTime = 0;
        this.pendingBunnies = 0;
        this.nextSpawnCheck = 0;
        this.activeBoxSize = [...seedBoxSize];
        const maxGridCount = this.max_x_grids * this.max_y_grids * this.max_z_grids;
        this.gridCount = Math.ceil(gridBoxSize[0]) * Math.ceil(gridBoxSize[1]) * Math.ceil(gridBoxSize[2]);
        if (this.gridCount > maxGridCount) {
            throw new Error("gridCount should be equal to or less than maxGridCount")
        }
        const realBoxSizeValues = new ArrayBuffer(12);
        const realBoxSizeViews = new Float32Array(realBoxSizeValues);
        const initBoxSizeValues = new ArrayBuffer(12);
        const initBoxSizeViews = new Float32Array(initBoxSizeValues);
        initBoxSizeViews.set(gridBoxSize);    
        realBoxSizeViews.set(seedBoxSize); 
        this.device.queue.writeBuffer(this.initBoxSizeBuffer, 0, initBoxSizeValues);
        this.device.queue.writeBuffer(this.realBoxSizeBuffer, 0, realBoxSizeValues);
        this.writePistonState(0);
    }

    execute(commandEncoder, substeps = 2, boundaries = null, timing = null) {
        if (!Number.isInteger(substeps) || substeps < 1 || substeps > MAX_SUBSTEPS) {
            throw new Error(`Expected 1–${MAX_SUBSTEPS} fixed physics steps.`);
        }
        if (boundaries) {
            if (boundaries.length !== substeps) throw new Error('Each physics step needs its own boundary state.');
            for (let i = 0; i < substeps; i++) {
                this.stepFloats.set(boundaries[i].size, i * 8);
                this.stepFloats[i * 8 + 4] = boundaries[i].velocity;
                this.stepFloats[i * 8 + 5] = this.boundaryCouplingWidth;
                this.stepInts[i * 8 + 6] = this.numParticles;
                this.stepFloats[i * 8 + 7] = this.pistonPower;
            }
            this.device.queue.writeBuffer(this.stepStateBuffer, 0, this.stepState, 0, substeps * 32);
            this.activeBoxSize = [...boundaries.at(-1).size];
        } else {
            this.pistonInts[2] = this.numParticles;
            this.device.queue.writeBuffer(this.pistonStateBuffer, 0, this.pistonState);
        }
        for (let i = 0; i < substeps; i++) {
            if (boundaries) {
                // Queue.writeBuffer inside this loop would make every dispatch
                // see the final wall. Ordered GPU copies preserve each step.
                commandEncoder.copyBufferToBuffer(this.stepStateBuffer, i * 32, this.realBoxSizeBuffer, 0, 12);
                commandEncoder.copyBufferToBuffer(this.stepStateBuffer, i * 32 + 16, this.pistonStateBuffer, 0, 16);
            }
            const computePass = commandEncoder.beginComputePass(timing?.compute(i));
            computePass.setBindGroup(0, this.clearGridBindGroup);
            computePass.setPipeline(this.clearGridPipeline);
            computePass.dispatchWorkgroups(Math.ceil(this.gridCount / 64))
            computePass.setBindGroup(0, this.p2g1BindGroup)
            computePass.setPipeline(this.p2g1Pipeline)
            computePass.dispatchWorkgroups(Math.ceil(this.numParticles / 64))
            computePass.setBindGroup(0, this.p2g2BindGroup)
            computePass.setPipeline(this.p2g2Pipeline)
            computePass.dispatchWorkgroups(Math.ceil(this.numParticles / 64)) 
            computePass.setBindGroup(0, this.updateGridBindGroup)
            computePass.setPipeline(this.updateGridPipeline)
            computePass.dispatchWorkgroups(Math.ceil(this.gridCount / 64)) 
            computePass.setBindGroup(0, this.g2pBindGroup)
            // Only the final substep publishes render positions. Its fused
            // write avoids scanning every particle again in a copy dispatch.
            computePass.setPipeline(i === substeps - 1 ? this.g2pOutputPipeline : this.g2pPipeline)
            computePass.dispatchWorkgroups(Math.ceil(this.numParticles / 64)) 
            computePass.end()
        }
        this.elapsedTime += PHYSICS_DT * substeps;
    }

    writePistonState(pistonVelocity) {
        this.pistonFloats[0] = Math.max(-MAX_PARTICLE_SPEED, Math.min(MAX_PARTICLE_SPEED, pistonVelocity));
        this.pistonFloats[1] = this.boundaryCouplingWidth;
        this.pistonInts[2] = this.numParticles;
        this.pistonFloats[3] = this.pistonPower;
        this.device.queue.writeBuffer(this.pistonStateBuffer, 0, this.pistonState);
    }

    setInitialFluidDepth(value) {
        this.initialFluidDepth = value;
    }

    setBoundaryCouplingWidth(value) {
        this.boundaryCouplingWidth = value;
    }

    setPistonPower(value) {
        this.pistonPower = value;
    }

    changeBoxSize(realBoxSize, pistonVelocity = 0) {
        this.activeBoxSize = [...realBoxSize];
        this.boxValues.set(realBoxSize);
        this.device.queue.writeBuffer(this.realBoxSizeBuffer, 0, this.boxValues);
        this.writePistonState(pistonVelocity);
    }

    addSphere(centerX, centerY, centerZ, radius, count) {
        if (this.numParticles + count + this.pendingBunnies * this.bunnyParticleCount > numParticlesMax) return false;
        this.spawnGeneration++;
        const density = 2.68;
        radius = Math.max(radius, Math.cbrt(count * this.particleMass / (density * 4 / 3 * Math.PI)));
        const center = [centerX, centerY, centerZ].map((value, axis) =>
            Math.max(radius + 2, Math.min(this.activeBoxSize[axis] - radius - 2, value)));
        const data = new Float32Array(count * 20);
        for (let i = 0; i < count; i++) {
            const cosTheta = 1 - 2 * Math.random();
            const phi = Math.random() * 2 * Math.PI;
            const r = radius * Math.cbrt((i + 0.5) / count);
            const sinTheta = Math.sqrt(1 - cosTheta * cosTheta);
            data[i * 20] = center[0] + r * sinTheta * Math.cos(phi);
            data[i * 20 + 1] = center[1] + r * cosTheta;
            data[i * 20 + 2] = center[2] + r * sinTheta * Math.sin(phi);
            data[i * 20 + 3] = this.particleMass;
        }
        this.uploadParticleState(data, this.numParticles);
        this.numParticles += count;
        return true;
    }
}
