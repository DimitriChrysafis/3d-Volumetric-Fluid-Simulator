import { numParticlesMax, renderUniformsViews } from '../common.js?v=20261212f';

export const mlsmpmParticleStructSize = 36

export class MLSMPMSimulator {
    constructor (particleBuffer, posvelBuffer, renderDiameter, device, boxWidth, boxHeight, boxDepth)
    {
        this.boxWidth = Math.trunc(boxWidth);
        this.boxHeight = Math.trunc(boxHeight);
        this.boxDepth = Math.trunc(boxDepth);
        this.blocksX = Math.ceil(this.boxWidth / 8);
        this.blocksY = Math.ceil(this.boxHeight / 8);
        this.blocksZ = Math.ceil(this.boxDepth / 8);
        this.totalBlocks = this.blocksX * this.blocksY * this.blocksZ;
        this.b6X = Math.ceil(this.boxWidth / 6);
        this.b6Y = Math.ceil(this.boxHeight / 6);
        this.b6Z = Math.ceil(this.boxDepth / 6);
        this.numB6 = this.b6X * this.b6Y * this.b6Z;
        this.numB6Groups = Math.ceil(this.numB6 / 256);
        this.max_x_grids = Math.ceil(boxWidth * 1.1);
        this.max_y_grids = Math.ceil(boxHeight * 1.1);
        this.max_z_grids = Math.ceil(boxDepth * 1.1);
        this.cellStructSize = 16;
        this.numParticles = 0;
        this.gridCount = 0;
        this.renderDiameter = renderDiameter;
        this.device = device;
        this.particleBuffer = particleBuffer;
        this.posvelBuffer = posvelBuffer;
        this.boundaryCouplingWidth = 3.0;
        this.pistonPower = 1.0;
        this.initialFluidDepth = Math.min(boxDepth, 100);

        this.simUniformsBufferData = new ArrayBuffer(32);
        this.simUniformsFloats = new Float32Array(this.simUniformsBufferData);
        this.simUniformsUints = new Uint32Array(this.simUniformsBufferData);
        this.sortParamsData = new Uint32Array(4);
        this.lastSortedCount = -1;
        this.lastPistonVelocity = 0;
        this.needsFullClear = true;
        this.sortPending = true;
        this.framesSinceSort = 0;
        this.sortInterval = 2;
    }

    async initialize() {
        const [sortB6, resetIndirect, clearGrid, p2g_1, p2g_2, updateGrid, g2p] = await Promise.all([
            fetch('mls-mpm/sortB6.wgsl?v=20261212f').then(r => r.text()),
            fetch('mls-mpm/resetIndirect.wgsl?v=20261212f').then(r => r.text()),
            fetch('mls-mpm/clearGrid.wgsl?v=20261212f').then(r => r.text()),
            fetch('mls-mpm/p2g_1.wgsl?v=20261212f').then(r => r.text()),
            fetch('mls-mpm/p2g_2.wgsl?v=20261212f').then(r => r.text()),
            fetch('mls-mpm/updateGrid.wgsl?v=20261212f').then(r => r.text()),
            fetch('mls-mpm/g2p.wgsl?v=20261212f').then(r => r.text()),
        ]);

        const sortB6Module = this.device.createShaderModule({ label: 'sortB6', code: sortB6 });
        const resetIndirectModule = this.device.createShaderModule({ label: 'resetIndirect', code: resetIndirect });
        const clearGridModule = this.device.createShaderModule({ label: 'clearGrid', code: clearGrid });
        const p2g1Module = this.device.createShaderModule({ label: 'p2g_1', code: p2g_1 });
        const p2g2Module = this.device.createShaderModule({ label: 'p2g_2', code: p2g_2 });
        const updateGridModule = this.device.createShaderModule({ label: 'updateGrid', code: updateGrid });
        const g2pModule = this.device.createShaderModule({ label: 'g2p', code: g2p });

        const constants = {
            stiffness: 3.,
            restDensity: 4.,
            dynamic_viscosity: 0.1,
            dt: 0.20,
            fixed_point_multiplier: 1e7,
        };
        const sortConstants = {
            b6_y: this.b6Y,
            b6_z: this.b6Z,
            max_x: this.boxWidth - 1,
            max_y: this.boxHeight - 1,
            max_z: this.boxDepth - 1,
        };

        this.histPipeline = this.device.createComputePipeline({
            label: 'b6 histogram pipeline',
            layout: 'auto',
            compute: { module: sortB6Module, entryPoint: 'histogram', constants: sortConstants },
        });
        this.scanBlocksPipeline = this.device.createComputePipeline({
            label: 'b6 scan blocks pipeline',
            layout: 'auto',
            compute: { module: sortB6Module, entryPoint: 'scan_blocks' },
        });
        this.scanGroupsPipeline = this.device.createComputePipeline({
            label: 'b6 scan groups pipeline',
            layout: 'auto',
            compute: { module: sortB6Module, entryPoint: 'scan_groups' },
        });
        this.finalizeBinsPipeline = this.device.createComputePipeline({
            label: 'b6 finalize bins pipeline',
            layout: 'auto',
            compute: { module: sortB6Module, entryPoint: 'finalize_bins' },
        });
        this.scatterPipeline = this.device.createComputePipeline({
            label: 'b6 scatter pipeline',
            layout: 'auto',
            compute: { module: sortB6Module, entryPoint: 'scatter', constants: sortConstants },
        });

        this.resetIndirectPipeline = this.device.createComputePipeline({
            label: 'reset indirect pipeline',
            layout: 'auto',
            compute: { module: resetIndirectModule },
        });
        this.clearGridPipeline = this.device.createComputePipeline({
            label: 'clear grid pipeline',
            layout: 'auto',
            compute: {
                module: clearGridModule,
                constants: {
                    box_x: this.boxWidth,
                    box_y: this.boxHeight,
                    box_z: this.boxDepth,
                    blocks_y: this.blocksY,
                    blocks_z: this.blocksZ,
                },
            },
        });
        this.p2g1Pipeline = this.device.createComputePipeline({
            label: 'p2g 1 tiled pipeline',
            layout: 'auto',
            compute: {
                module: p2g1Module,
                constants: {
                    fixed_point_multiplier: constants.fixed_point_multiplier,
                    box_x: this.boxWidth,
                    box_y: this.boxHeight,
                    box_z: this.boxDepth,
                    blocks_y: this.blocksY,
                    blocks_z: this.blocksZ,
                    total_blocks: this.totalBlocks,
                    b6_y: this.b6Y,
                    b6_z: this.b6Z,
                },
            },
        });
        this.p2g2Pipeline = this.device.createComputePipeline({
            label: 'p2g 2 tiled pipeline',
            layout: 'auto',
            compute: {
                module: p2g2Module,
                constants: {
                    fixed_point_multiplier: constants.fixed_point_multiplier,
                    stiffness: constants.stiffness,
                    rest_density: constants.restDensity,
                    dynamic_viscosity: constants.dynamic_viscosity,
                    dt: constants.dt,
                    box_x: this.boxWidth,
                    box_y: this.boxHeight,
                    box_z: this.boxDepth,
                    b6_y: this.b6Y,
                    b6_z: this.b6Z,
                },
            },
        });
        this.updateGridPipeline = this.device.createComputePipeline({
            label: 'update grid pipeline',
            layout: 'auto',
            compute: {
                module: updateGridModule,
                constants: {
                    fixed_point_multiplier: constants.fixed_point_multiplier,
                    dt: constants.dt,
                    box_x: this.boxWidth,
                    box_y: this.boxHeight,
                    box_z: this.boxDepth,
                    max_x: Math.ceil(this.boxWidth) - 3,
                    max_y: Math.ceil(this.boxHeight) - 3,
                },
            },
        });
        this.g2pPipeline = this.device.createComputePipeline({
            label: 'g2p pipeline',
            layout: 'auto',
            compute: {
                module: g2pModule,
                constants: {
                    fixed_point_multiplier: constants.fixed_point_multiplier,
                    dt: constants.dt,
                    box_y: this.boxHeight,
                    box_z: this.boxDepth,
                },
            },
        });

        const maxGridCount = this.max_x_grids * this.max_y_grids * this.max_z_grids;

        this.cellBuffer = this.device.createBuffer({
            label: 'cells buffer',
            size: this.cellStructSize * maxGridCount,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.dirtyBuffer = this.device.createBuffer({
            label: 'dirty blocks buffer',
            size: this.totalBlocks * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.activeBlocksBuffer = this.device.createBuffer({
            label: 'active blocks buffer',
            size: this.totalBlocks * 4,
            usage: GPUBufferUsage.STORAGE,
        });
        this.indirectArgsBuffer = this.device.createBuffer({
            label: 'active blocks indirect args',
            size: 12,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.indirectArgsBuffer, 0, new Uint32Array([0, 1, 1]));

        this.posvelScratchBuffer = this.device.createBuffer({
            label: 'posvel sort scratch',
            size: 32 * numParticlesMax,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.cScratchBuffer = this.device.createBuffer({
            label: 'cmat sort scratch',
            size: mlsmpmParticleStructSize * numParticlesMax,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        this.b6CountsBuffer = this.device.createBuffer({
            label: 'b6 counts buffer',
            size: this.numB6 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.b6GroupSumsBuffer = this.device.createBuffer({
            label: 'b6 group sums buffer',
            size: 256 * 4,
            usage: GPUBufferUsage.STORAGE,
        });
        this.b6BinRangesBuffer = this.device.createBuffer({
            label: 'b6 bin ranges buffer',
            size: this.numB6 * 8,
            usage: GPUBufferUsage.STORAGE,
        });
        this.activeB6Buffer = this.device.createBuffer({
            label: 'active b6 blocks buffer',
            size: this.numB6 * 4,
            usage: GPUBufferUsage.STORAGE,
        });
        this.b6IndirectBuffer = this.device.createBuffer({
            label: 'b6 indirect args',
            size: 12,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.b6IndirectBuffer, 0, new Uint32Array([0, 1, 1]));

        this.sortParamsBuffer = this.device.createBuffer({
            label: 'sort params buffer',
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.simUniformsBuffer = this.device.createBuffer({
            label: 'sim uniforms buffer',
            size: 32,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        this.histBindGroup = this.device.createBindGroup({
            layout: this.histPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posvelBuffer } },
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
            ],
        });
        this.scanBlocksBindGroup = this.device.createBindGroup({
            layout: this.scanBlocksPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 5, resource: { buffer: this.b6GroupSumsBuffer } },
                { binding: 6, resource: { buffer: this.b6BinRangesBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
            ],
        });
        this.scanGroupsBindGroup = this.device.createBindGroup({
            layout: this.scanGroupsPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 5, resource: { buffer: this.b6GroupSumsBuffer } },
                { binding: 8, resource: { buffer: this.b6IndirectBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
            ],
        });
        this.finalizeBinsBindGroup = this.device.createBindGroup({
            layout: this.finalizeBinsPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 5, resource: { buffer: this.b6GroupSumsBuffer } },
                { binding: 6, resource: { buffer: this.b6BinRangesBuffer } },
                { binding: 7, resource: { buffer: this.activeB6Buffer } },
                { binding: 8, resource: { buffer: this.b6IndirectBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
            ],
        });
        this.scatterBindGroup = this.device.createBindGroup({
            layout: this.scatterPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posvelBuffer } },
                { binding: 1, resource: { buffer: this.particleBuffer } },
                { binding: 2, resource: { buffer: this.posvelScratchBuffer } },
                { binding: 3, resource: { buffer: this.cScratchBuffer } },
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
            ],
        });

        this.resetIndirectBindGroup = this.device.createBindGroup({
            layout: this.resetIndirectPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.indirectArgsBuffer } },
            ],
        });
        this.clearGridBindGroup = this.device.createBindGroup({
            layout: this.clearGridPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.cellBuffer } },
                { binding: 1, resource: { buffer: this.dirtyBuffer } },
                { binding: 2, resource: { buffer: this.activeBlocksBuffer } },
            ],
        });
        this.p2g1BindGroup = this.device.createBindGroup({
            layout: this.p2g1Pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posvelBuffer } },
                { binding: 1, resource: { buffer: this.cellBuffer } },
                { binding: 2, resource: { buffer: this.dirtyBuffer } },
                { binding: 3, resource: { buffer: this.activeBlocksBuffer } },
                { binding: 4, resource: { buffer: this.indirectArgsBuffer } },
                { binding: 5, resource: { buffer: this.activeB6Buffer } },
                { binding: 6, resource: { buffer: this.b6BinRangesBuffer } },
            ],
        });
        this.p2g2BindGroup = this.device.createBindGroup({
            layout: this.p2g2Pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posvelBuffer } },
                { binding: 1, resource: { buffer: this.particleBuffer } },
                { binding: 2, resource: { buffer: this.cellBuffer } },
                { binding: 3, resource: { buffer: this.activeB6Buffer } },
                { binding: 4, resource: { buffer: this.b6BinRangesBuffer } },
            ],
        });
        this.updateGridBindGroup = this.device.createBindGroup({
            layout: this.updateGridPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.cellBuffer } },
                { binding: 1, resource: { buffer: this.simUniformsBuffer } },
                { binding: 2, resource: { buffer: this.activeBlocksBuffer } },
            ],
        });
        this.g2pBindGroup = this.device.createBindGroup({
            layout: this.g2pPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posvelBuffer } },
                { binding: 1, resource: { buffer: this.particleBuffer } },
                { binding: 2, resource: { buffer: this.cellBuffer } },
                { binding: 3, resource: { buffer: this.simUniformsBuffer } },
            ],
        });
    }

    clearCMatRange(offsetBytes, sizeBytes) {
        if (sizeBytes <= 0) return;
        const enc = this.device.createCommandEncoder();
        enc.clearBuffer(this.particleBuffer, offsetBytes, sizeBytes);
        this.device.queue.submit([enc.finish()]);
    }

    initDambreak(initBoxSize, numParticles) {
        const posvelData = new Float32Array(numParticles * 8);
        const spacing = 0.95;
        const fluidStartZ = Math.max(3, initBoxSize[2] - this.initialFluidDepth + 3);

        this.numParticles = 0;

        for (let j = 0; j < initBoxSize[1] * 1.6 && this.numParticles < numParticles; j += spacing) {
            for (let i = 3; i < initBoxSize[0] - 4 && this.numParticles < numParticles; i += spacing) {
                for (let k = fluidStartZ; k < initBoxSize[2] - 4 && this.numParticles < numParticles; k += spacing) {
                    const base = this.numParticles * 8;
                    const jitter = Math.random();
                    posvelData[base] = i + jitter;
                    posvelData[base + 1] = j + jitter;
                    posvelData[base + 2] = k + jitter;
                    this.numParticles++;
                }
                if (this.numParticles >= numParticles) break;
            }
            if (this.numParticles >= numParticles) break;
        }

        this.device.queue.writeBuffer(this.posvelBuffer, 0, posvelData.buffer, 0, this.numParticles * 32);
        this.clearCMatRange(0, this.numParticles * mlsmpmParticleStructSize);
    }

    reset(numParticles, gridBoxSize, seedBoxSize = gridBoxSize) {
        renderUniformsViews.sphere_size.set([this.renderDiameter, this.renderDiameter]);
        this.initDambreak(seedBoxSize, numParticles);
        const maxGridCount = this.max_x_grids * this.max_y_grids * this.max_z_grids;
        this.gridCount = Math.ceil(gridBoxSize[0]) * Math.ceil(gridBoxSize[1]) * Math.ceil(gridBoxSize[2]);
        if (this.gridCount > maxGridCount) {
            throw new Error('gridCount should be equal to or less than maxGridCount');
        }
        this.simUniformsFloats[0] = seedBoxSize[0];
        this.simUniformsFloats[1] = seedBoxSize[1];
        this.simUniformsFloats[2] = seedBoxSize[2];
        this.writePistonState(0);
        this.needsFullClear = true;
        this.sortPending = true;
        this.framesSinceSort = 0;
    }

    execute(commandEncoder) {
        if (this.needsFullClear) {
            commandEncoder.clearBuffer(this.cellBuffer, 0, this.gridCount * this.cellStructSize);
            commandEncoder.clearBuffer(this.dirtyBuffer);
            commandEncoder.clearBuffer(this.indirectArgsBuffer, 0, 4);
            this.needsFullClear = false;
        }

        const particleGroups = Math.ceil(this.numParticles / 128);
        if (particleGroups === 0) return;

        if (this.sortPending || this.framesSinceSort >= this.sortInterval) {
            if (this.numParticles !== this.lastSortedCount) {
                this.sortParamsData[0] = this.numParticles;
                this.sortParamsData[1] = this.numB6;
                this.sortParamsData[2] = this.numB6Groups;
                this.sortParamsData[3] = 0;
                this.device.queue.writeBuffer(this.sortParamsBuffer, 0, this.sortParamsData);
                this.lastSortedCount = this.numParticles;
            }
            commandEncoder.clearBuffer(this.b6CountsBuffer, 0, this.numB6 * 4);
            const sortPass = commandEncoder.beginComputePass();
            sortPass.setPipeline(this.histPipeline);
            sortPass.setBindGroup(0, this.histBindGroup);
            sortPass.dispatchWorkgroups(particleGroups);
            sortPass.setPipeline(this.scanBlocksPipeline);
            sortPass.setBindGroup(0, this.scanBlocksBindGroup);
            sortPass.dispatchWorkgroups(this.numB6Groups);
            sortPass.setPipeline(this.scanGroupsPipeline);
            sortPass.setBindGroup(0, this.scanGroupsBindGroup);
            sortPass.dispatchWorkgroups(1);
            sortPass.setPipeline(this.finalizeBinsPipeline);
            sortPass.setBindGroup(0, this.finalizeBinsBindGroup);
            sortPass.dispatchWorkgroups(this.numB6Groups);
            sortPass.setPipeline(this.scatterPipeline);
            sortPass.setBindGroup(0, this.scatterBindGroup);
            sortPass.dispatchWorkgroups(particleGroups);
            sortPass.end();

            commandEncoder.copyBufferToBuffer(this.posvelScratchBuffer, 0, this.posvelBuffer, 0, this.numParticles * 32);
            commandEncoder.copyBufferToBuffer(this.cScratchBuffer, 0, this.particleBuffer, 0, this.numParticles * mlsmpmParticleStructSize);

            this.sortPending = false;
            this.framesSinceSort = 0;
        }
        this.framesSinceSort++;

        const computePass = commandEncoder.beginComputePass();
        for (let i = 0; i < 2; i++) {
            computePass.setBindGroup(0, this.clearGridBindGroup);
            computePass.setPipeline(this.clearGridPipeline);
            computePass.dispatchWorkgroupsIndirect(this.indirectArgsBuffer, 0);

            computePass.setBindGroup(0, this.resetIndirectBindGroup);
            computePass.setPipeline(this.resetIndirectPipeline);
            computePass.dispatchWorkgroups(1);

            computePass.setBindGroup(0, this.p2g1BindGroup);
            computePass.setPipeline(this.p2g1Pipeline);
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);

            computePass.setBindGroup(0, this.p2g2BindGroup);
            computePass.setPipeline(this.p2g2Pipeline);
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);

            computePass.setBindGroup(0, this.updateGridBindGroup);
            computePass.setPipeline(this.updateGridPipeline);
            computePass.dispatchWorkgroupsIndirect(this.indirectArgsBuffer, 0);

            computePass.setBindGroup(0, this.g2pBindGroup);
            computePass.setPipeline(this.g2pPipeline);
            computePass.dispatchWorkgroups(particleGroups);
        }
        computePass.end();
    }

    writePistonState(pistonVelocity) {
        this.lastPistonVelocity = pistonVelocity;
        this.simUniformsUints[3] = 0;
        this.simUniformsFloats[4] = pistonVelocity * this.pistonPower;
        this.simUniformsFloats[5] = this.boundaryCouplingWidth;
        this.simUniformsUints[6] = this.numParticles;
        this.simUniformsUints[7] = 0;
        this.device.queue.writeBuffer(this.simUniformsBuffer, 0, this.simUniformsBufferData);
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
        this.simUniformsFloats[0] = realBoxSize[0];
        this.simUniformsFloats[1] = realBoxSize[1];
        this.simUniformsFloats[2] = realBoxSize[2];
        this.writePistonState(pistonVelocity);
    }

    addSphere(centerX, centerY, centerZ, radius, numSphereParticles) {
        if (this.numParticles + numSphereParticles > numParticlesMax) {
            return;
        }

        const posvelData = new Float32Array(numSphereParticles * 8);
        const spacing = 0.35;
        let sphereParticleCount = 0;

        for (let x = -radius; x <= radius && sphereParticleCount < numSphereParticles; x += spacing) {
            for (let y = -radius; y <= radius && sphereParticleCount < numSphereParticles; y += spacing) {
                for (let z = -radius; z <= radius && sphereParticleCount < numSphereParticles; z += spacing) {
                    const distance = Math.sqrt(x * x + y * y + z * z);
                    if (distance <= radius) {
                        const base = sphereParticleCount * 8;
                        posvelData[base] = centerX + x;
                        posvelData[base + 1] = centerY + y;
                        posvelData[base + 2] = centerZ + z;
                        sphereParticleCount++;
                    }
                }
            }
        }

        const posOffset = this.numParticles * 32;
        const cOffset = this.numParticles * mlsmpmParticleStructSize;
        this.device.queue.writeBuffer(this.posvelBuffer, posOffset, posvelData.buffer, 0, sphereParticleCount * 32);
        this.clearCMatRange(cOffset, sphereParticleCount * mlsmpmParticleStructSize);

        this.numParticles += sphereParticleCount;
        this.sortPending = true;
        this.writePistonState(this.lastPistonVelocity);
    }
}
