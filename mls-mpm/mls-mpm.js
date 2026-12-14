import { numParticlesMax } from '../common.js?v=20261214a';
import { DUCK_STRIDE_FLOATS } from '../scenes.js?v=20261214a';

export const mlsmpmParticleStructSize = 16;

export class MLSMPMSimulator {
    constructor(posBuffer, velBuffer, particleBuffer, obstacleBuffer, duckBuffer, renderDiameter, device, boxWidth, boxHeight, boxDepth, particleCapacity = numParticlesMax) {
        this.particleCapacity = Math.min(numParticlesMax, Math.max(1, particleCapacity));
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
        this.numB6Groups = Math.ceil(this.numB6 / 1024);
        if (this.numB6Groups > 1024) {
            throw new Error(`numB6Groups (${this.numB6Groups}) exceeds 1024 scan limit`);
        }
        this.max_x_grids = this.boxWidth;
        this.max_y_grids = this.boxHeight;
        this.max_z_grids = this.boxDepth;
        this.cellStructSize = 16;

        this.numParticles = 0;
        this.targetParticles = 0;
        this.emitRate = 0;
        this.recycleRate = 0;
        this.duckCount = 0;
        this.aliveBabyDucks = 0;
        this.duckSpawnEpoch = 0;
        this.duckReadbackPending = false;
        this.duckReadbackQueued = false;
        this.duckReadbackEpoch = 0;
        this.simTime = 0;
        this.frameCounter = 0;
        this.gridCount = 0;
        this.renderDiameter = renderDiameter;
        this.device = device;
        this.posBuffer = posBuffer;
        this.velBuffer = velBuffer;
        this.particleBuffer = particleBuffer;
        this.obstacleBuffer = obstacleBuffer;
        this.duckBuffer = duckBuffer;

        this.simUniformsBufferData = new ArrayBuffer(32);
        this.simUniformsFloats = new Float32Array(this.simUniformsBufferData);
        this.simUniformsUints = new Uint32Array(this.simUniformsBufferData);
        this.sortParamsData = new Uint32Array(4);
        this.emitParamsBuf = new ArrayBuffer(32);
        this.emitParamsData = new Uint32Array(this.emitParamsBuf);
        this.emitParamsFloats = new Float32Array(this.emitParamsBuf);
        this.flumeCos = Math.cos(10 * Math.PI / 180);
        this.flumeSin = Math.sin(10 * Math.PI / 180);
        this.motherBounce = 0;
        this.duckParamsData = new ArrayBuffer(16);
        this.duckParamsUints = new Uint32Array(this.duckParamsData);
        this.duckParamsFloats = new Float32Array(this.duckParamsData);

        this.lastSortedCount = -1;
        this.lastUploadedParticles = -1;
        this.lastUploadedDt = -1;
        this.timeScale = 1.0;
        this.emitCarry = 0;
        this.recycleCarry = 0;
        this.bufIdx = 0;
        this.needsFullClear = true;
        this.sortPending = true;
        this.framesSinceSort = 0;
        this.sortInterval = 2;
        this.initialBurstPending = 0;
    }

    async initialize() {
        const v = '20261214a';
        const [sceneSdf, emitSrc, sortB6, clearGrid, p2g_1, p2g_2, updateGrid, g2p, ducksSrc] = await Promise.all([
            fetch(`mls-mpm/sceneSdf.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/emit.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/sortB6.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/clearGrid.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/p2g_1.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/p2g_2.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/updateGrid.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/g2p.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/ducks.wgsl?v=${v}`).then(r => r.text()),
        ]);

        const emitModule = this.device.createShaderModule({ label: 'emit', code: emitSrc });
        const sortB6Module = this.device.createShaderModule({ label: 'sortB6', code: sortB6 });
        const clearGridModule = this.device.createShaderModule({ label: 'clearGrid', code: clearGrid });
        const p2g1Module = this.device.createShaderModule({ label: 'p2g_1', code: p2g_1 });
        const p2g2Module = this.device.createShaderModule({ label: 'p2g_2', code: p2g_2 });
        const updateGridModule = this.device.createShaderModule({ label: 'updateGrid', code: sceneSdf + '\n' + updateGrid });
        const g2pModule = this.device.createShaderModule({ label: 'g2p', code: sceneSdf + '\n' + g2p });
        const ducksModule = this.device.createShaderModule({ label: 'ducks', code: sceneSdf + '\n' + ducksSrc });

        const constants = {
            stiffness: 3.0,
            restDensity: 4.0,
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
        const p2g1Constants = {
            fixed_point_multiplier: constants.fixed_point_multiplier,
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            blocks_y: this.blocksY,
            blocks_z: this.blocksZ,
            total_blocks: this.totalBlocks,
            b6_y: this.b6Y,
            b6_z: this.b6Z,
        };
        const p2g2Constants = {
            fixed_point_multiplier: constants.fixed_point_multiplier,
            stiffness: constants.stiffness,
            rest_density: constants.restDensity,
            dynamic_viscosity: constants.dynamic_viscosity,
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            b6_y: this.b6Y,
            b6_z: this.b6Z,
        };
        const g2pBaseConstants = {
            fixed_point_multiplier: constants.fixed_point_multiplier,
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            b6_y: this.b6Y,
            b6_z: this.b6Z,
        };

        this.emitPipeline = this.device.createComputePipeline({
            label: 'emit pipeline',
            layout: 'auto',
            compute: { module: emitModule, entryPoint: 'emit' },
        });
        this.emitHistPipeline = this.device.createComputePipeline({
            label: 'b6 fused emit+histogram pipeline',
            layout: 'auto',
            compute: { module: sortB6Module, entryPoint: 'emit_histogram', constants: sortConstants },
        });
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

        this.clearGridPipeline = this.device.createComputePipeline({
            label: 'clear grid pipeline',
            layout: 'auto',
            compute: {
                module: clearGridModule,
                entryPoint: 'clearGrid',
                constants: {
                    box_x: this.boxWidth,
                    box_y: this.boxHeight,
                    box_z: this.boxDepth,
                    blocks_y: this.blocksY,
                    blocks_z: this.blocksZ,
                },
            },
        });
        this.p2g1Sub0Pipeline = this.device.createComputePipeline({
            label: 'p2g 1 sub0 pipeline',
            layout: 'auto',
            compute: { module: p2g1Module, entryPoint: 'p2g_1_sub0', constants: p2g1Constants },
        });
        this.p2g1Sub1Pipeline = this.device.createComputePipeline({
            label: 'p2g 1 sub1 10x10x10 pipeline',
            layout: 'auto',
            compute: { module: p2g1Module, entryPoint: 'p2g_1_sub1', constants: p2g1Constants },
        });
        this.p2g2Sub0Pipeline = this.device.createComputePipeline({
            label: 'p2g 2 sub0 pipeline',
            layout: 'auto',
            compute: { module: p2g2Module, entryPoint: 'p2g_2_sub0', constants: p2g2Constants },
        });
        this.p2g2Sub1Pipeline = this.device.createComputePipeline({
            label: 'p2g 2 sub1 pipeline',
            layout: 'auto',
            compute: { module: p2g2Module, entryPoint: 'p2g_2_sub1', constants: p2g2Constants },
        });
        this.updateGridPipeline = this.device.createComputePipeline({
            label: 'update grid pipeline',
            layout: 'auto',
            compute: {
                module: updateGridModule,
                entryPoint: 'updateGrid',
                constants: {
                    fixed_point_multiplier: constants.fixed_point_multiplier,
                    dt: constants.dt,
                    box_x: this.boxWidth,
                    box_y: this.boxHeight,
                    box_z: this.boxDepth,
                    max_x: this.boxWidth - 3,
                    max_y: this.boxHeight - 3,
                    max_z: this.boxDepth - 3,
                },
            },
        });
        this.g2pSub0Pipeline = this.device.createComputePipeline({
            label: 'g2p sub0 pipeline',
            layout: 'auto',
            compute: {
                module: g2pModule,
                entryPoint: 'g2p',
                constants: { ...g2pBaseConstants, in_tile_only: 1 },
            },
        });
        this.g2pSub1Pipeline = this.device.createComputePipeline({
            label: 'g2p sub1 pipeline',
            layout: 'auto',
            compute: {
                module: g2pModule,
                entryPoint: 'g2p',
                constants: { ...g2pBaseConstants, in_tile_only: 0 },
            },
        });
        this.ducksPipeline = this.device.createComputePipeline({
            label: 'ducks buoyancy pipeline',
            layout: 'auto',
            compute: {
                module: ducksModule,
                entryPoint: 'updateDucks',
                constants: {
                    fixed_point_multiplier: constants.fixed_point_multiplier,
                    box_x: this.boxWidth,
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
        // Ping-pong active-blocks indirect args (eliminates both resetIndirect dispatches & GPU drains!)
        this.indirectArgsBufs = [0, 1].map((idx) => {
            const buf = this.device.createBuffer({
                label: `active blocks indirect args ${idx}`,
                size: 12,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
            });
            this.device.queue.writeBuffer(buf, 0, new Uint32Array([0, 1, 1]));
            return buf;
        });

        // Split 40B zero-copy ping-pong buffers (16B pos+speed, 8B pack2x16float vel+c8, 16B packed c0..c7)
        this.posScratchBuffer = this.device.createBuffer({
            label: 'pos ping-pong',
            size: 16 * this.particleCapacity,
            usage: GPUBufferUsage.STORAGE,
        });
        this.velScratchBuffer = this.device.createBuffer({
            label: 'vel ping-pong',
            size: 8 * this.particleCapacity,
            usage: GPUBufferUsage.STORAGE,
        });
        this.cScratchBuffer = this.device.createBuffer({
            label: 'cmat ping-pong',
            size: mlsmpmParticleStructSize * this.particleCapacity,
            usage: GPUBufferUsage.STORAGE,
        });
        this.posBufs = [this.posBuffer, this.posScratchBuffer];
        this.velBufs = [this.velBuffer, this.velScratchBuffer];
        this.cBufs = [this.particleBuffer, this.cScratchBuffer];

        this.b6CountsBuffer = this.device.createBuffer({
            label: 'b6 counts buffer',
            size: this.numB6 * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.b6GroupSumsBuffer = this.device.createBuffer({
            label: 'b6 group sums vec4 buffer',
            size: 1025 * 16,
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
        this.emitParamsBuffer = this.device.createBuffer({
            label: 'emit params buffer',
            size: 32,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.recycleCounterBuffer = this.device.createBuffer({
            label: 'recycle counter buffer',
            size: 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.simUniformsBuffer = this.device.createBuffer({
            label: 'sim uniforms buffer',
            size: 32,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.duckParamsBuffer = this.device.createBuffer({
            label: 'duck sim params buffer',
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.duckStatsBuffer = this.device.createBuffer({
            label: 'duck alive stats buffer',
            size: 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        this.duckStatsReadbackBuffer = this.device.createBuffer({
            label: 'duck alive stats readback',
            size: 4,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });

        this.emitBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.emitPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.velBufs[idx] } },
                { binding: 2, resource: { buffer: this.cBufs[idx] } },
                { binding: 3, resource: { buffer: this.recycleCounterBuffer } },
                { binding: 4, resource: { buffer: this.emitParamsBuffer } },
            ],
        }));
        this.emitHistBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.emitHistPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 3, resource: { buffer: this.posBufs[idx] } },
                { binding: 4, resource: { buffer: this.velBufs[idx] } },
                { binding: 5, resource: { buffer: this.cBufs[idx] } },
                { binding: 6, resource: { buffer: this.b6CountsBuffer } },
                { binding: 11, resource: { buffer: this.sortParamsBuffer } },
                { binding: 12, resource: { buffer: this.recycleCounterBuffer } },
                { binding: 13, resource: { buffer: this.emitParamsBuffer } },
            ],
        }));
        this.histBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.histPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 6, resource: { buffer: this.b6CountsBuffer } },
                { binding: 11, resource: { buffer: this.sortParamsBuffer } },
            ],
        }));
        this.scanBlocksBindGroup = this.device.createBindGroup({
            layout: this.scanBlocksPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 6, resource: { buffer: this.b6CountsBuffer } },
                { binding: 7, resource: { buffer: this.b6GroupSumsBuffer } },
                { binding: 8, resource: { buffer: this.b6BinRangesBuffer } },
                { binding: 11, resource: { buffer: this.sortParamsBuffer } },
            ],
        });
        this.scanGroupsBindGroup = this.device.createBindGroup({
            layout: this.scanGroupsPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 7, resource: { buffer: this.b6GroupSumsBuffer } },
                { binding: 10, resource: { buffer: this.b6IndirectBuffer } },
                { binding: 11, resource: { buffer: this.sortParamsBuffer } },
            ],
        });
        this.finalizeBinsBindGroup = this.device.createBindGroup({
            layout: this.finalizeBinsPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 6, resource: { buffer: this.b6CountsBuffer } },
                { binding: 7, resource: { buffer: this.b6GroupSumsBuffer } },
                { binding: 8, resource: { buffer: this.b6BinRangesBuffer } },
                { binding: 9, resource: { buffer: this.activeB6Buffer } },
                { binding: 11, resource: { buffer: this.sortParamsBuffer } },
            ],
        });
        this.scatterBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.scatterPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.velBufs[idx] } },
                { binding: 2, resource: { buffer: this.cBufs[idx] } },
                { binding: 3, resource: { buffer: this.posBufs[idx ^ 1] } },
                { binding: 4, resource: { buffer: this.velBufs[idx ^ 1] } },
                { binding: 5, resource: { buffer: this.cBufs[idx ^ 1] } },
                { binding: 6, resource: { buffer: this.b6CountsBuffer } },
                { binding: 11, resource: { buffer: this.sortParamsBuffer } },
            ],
        }));

        this.clearGridBindGroup = this.device.createBindGroup({
            layout: this.clearGridPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.cellBuffer } },
                { binding: 1, resource: { buffer: this.dirtyBuffer } },
                { binding: 2, resource: { buffer: this.activeBlocksBuffer } },
            ],
        });

        const makeP2G1BG = (pipeline, idx, indIdx) => this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.cellBuffer } },
                { binding: 2, resource: { buffer: this.dirtyBuffer } },
                { binding: 3, resource: { buffer: this.activeBlocksBuffer } },
                { binding: 4, resource: { buffer: this.indirectArgsBufs[indIdx] } },
                { binding: 5, resource: { buffer: this.activeB6Buffer } },
                { binding: 6, resource: { buffer: this.b6BinRangesBuffer } },
            ],
        });
        this.p2g1Sub0BindGroups = [0, 1].map((idx) => [0, 1].map((ind) => makeP2G1BG(this.p2g1Sub0Pipeline, idx, ind)));
        this.p2g1Sub1BindGroups = [0, 1].map((idx) => [0, 1].map((ind) => makeP2G1BG(this.p2g1Sub1Pipeline, idx, ind)));

        const makeP2G2BG = (pipeline, idx, otherInd) => this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.velBufs[idx] } },
                { binding: 2, resource: { buffer: this.cBufs[idx] } },
                { binding: 3, resource: { buffer: this.cellBuffer } },
                { binding: 4, resource: { buffer: this.activeB6Buffer } },
                { binding: 5, resource: { buffer: this.b6BinRangesBuffer } },
                { binding: 6, resource: { buffer: this.indirectArgsBufs[otherInd] } },
                { binding: 7, resource: { buffer: this.simUniformsBuffer } },
            ],
        });
        this.p2g2Sub0BindGroups = [0, 1].map((idx) => [0, 1].map((other) => makeP2G2BG(this.p2g2Sub0Pipeline, idx, other)));
        this.p2g2Sub1BindGroups = [0, 1].map((idx) => [0, 1].map((other) => makeP2G2BG(this.p2g2Sub1Pipeline, idx, other)));

        this._rebuildDuckBoundGroups();
    }

    _rebuildDuckBoundGroups() {
        this.updateGridBindGroup = this.device.createBindGroup({
            layout: this.updateGridPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.cellBuffer } },
                { binding: 2, resource: { buffer: this.activeBlocksBuffer } },
                { binding: 3, resource: { buffer: this.obstacleBuffer } },
                { binding: 4, resource: { buffer: this.duckBuffer } },
                { binding: 5, resource: { buffer: this.duckParamsBuffer } },
            ],
        });

        const makeG2PBG = (pipeline, idx) => this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.velBufs[idx] } },
                { binding: 2, resource: { buffer: this.cBufs[idx] } },
                { binding: 3, resource: { buffer: this.cellBuffer } },
                { binding: 4, resource: { buffer: this.simUniformsBuffer } },
                { binding: 5, resource: { buffer: this.obstacleBuffer } },
                { binding: 6, resource: { buffer: this.activeB6Buffer } },
                { binding: 7, resource: { buffer: this.b6BinRangesBuffer } },
                { binding: 8, resource: { buffer: this.duckBuffer } },
                { binding: 9, resource: { buffer: this.duckParamsBuffer } },
            ],
        });
        this.g2pSub0BindGroups = [0, 1].map((idx) => makeG2PBG(this.g2pSub0Pipeline, idx));
        this.g2pSub1BindGroups = [0, 1].map((idx) => makeG2PBG(this.g2pSub1Pipeline, idx));

        this.ducksBindGroup = this.device.createBindGroup({
            layout: this.ducksPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.duckBuffer } },
                { binding: 1, resource: { buffer: this.cellBuffer } },
                { binding: 2, resource: { buffer: this.obstacleBuffer } },
                { binding: 3, resource: { buffer: this.duckParamsBuffer } },
                { binding: 4, resource: { buffer: this.duckStatsBuffer } },
            ],
        });
    }

    setDuckBuffer(newDuckBuffer) {
        this.duckBuffer = newDuckBuffer;
        this._rebuildDuckBoundGroups();
    }

    uploadDucks(ducksList) {
        const count = ducksList.length;
        this.duckCount = count;
        this.aliveBabyDucks = Math.max(0, count - 1);
        this.duckSpawnEpoch++;
        if (count === 0) return;
        const buf = new ArrayBuffer(count * DUCK_STRIDE_FLOATS * 4);
        const f32 = new Float32Array(buf);
        const u32 = new Uint32Array(buf);
        for (let i = 0; i < count; i++) {
            const d = ducksList[i];
            const o = i * DUCK_STRIDE_FLOATS;
            f32[o + 0] = d.pos[0];
            f32[o + 1] = d.pos[1];
            f32[o + 2] = d.pos[2];
            f32[o + 3] = d.yaw || 0;
            f32[o + 4] = d.vel[0];
            f32[o + 5] = d.vel[1];
            f32[o + 6] = d.vel[2];
            f32[o + 7] = d.angVel || 0;
            f32[o + 8] = d.pitch || 0;
            f32[o + 9] = d.roll || 0;
            f32[o + 10] = d.scale || 3.8;
            u32[o + 11] = d.style || 0;
        }
        this.device.queue.writeBuffer(this.duckBuffer, 0, buf);
    }

    spawnDuckFlock(ducksList) {
        const count = ducksList.length;
        if (count === 0) return this.duckCount;
        const startSlot = this.duckCount;
        const buf = new ArrayBuffer(count * DUCK_STRIDE_FLOATS * 4);
        const f32 = new Float32Array(buf);
        const u32 = new Uint32Array(buf);
        for (let i = 0; i < count; i++) {
            const d = ducksList[i];
            const o = i * DUCK_STRIDE_FLOATS;
            f32[o + 0] = d.pos[0]; f32[o + 1] = d.pos[1]; f32[o + 2] = d.pos[2]; f32[o + 3] = d.yaw || 0;
            f32[o + 4] = d.vel[0]; f32[o + 5] = d.vel[1]; f32[o + 6] = d.vel[2]; f32[o + 7] = d.angVel || 0;
            f32[o + 8] = d.pitch || 0; f32[o + 9] = d.roll || 0; f32[o + 10] = d.scale || 3.8; u32[o + 11] = d.style || 0;
        }
        this.device.queue.writeBuffer(this.duckBuffer, startSlot * DUCK_STRIDE_FLOATS * 4, buf);
        this.duckCount += count;
        this.aliveBabyDucks += count;
        this.duckSpawnEpoch++;
        return this.duckCount;
    }

    pollDuckStats() {
        if (!this.duckReadbackQueued) return;
        this.duckReadbackQueued = false;
        this.duckReadbackPending = true;
        const epoch = this.duckReadbackEpoch;
        this.duckStatsReadbackBuffer.mapAsync(GPUMapMode.READ).then(() => {
            const view = new Uint32Array(this.duckStatsReadbackBuffer.getMappedRange());
            const alive = view[0];
            this.duckStatsReadbackBuffer.unmap();
            this.duckReadbackPending = false;
            if (epoch === this.duckSpawnEpoch) {
                this.aliveBabyDucks = alive;
                if (alive === 0 && this.duckCount > 1) {
                    this.duckCount = 1;
                }
            }
        }).catch(() => {
            this.duckReadbackPending = false;
        });
    }

    resetRiver(config, boxSize) {
        this.simTime = 0;
        this.frameCounter = 0;
        this.targetParticles = Math.min(config.particles, this.particleCapacity);
        this.emitRate = config.emitRate;
        this.recycleRate = config.recycleRate;
        this.numParticles = 0;
        this.initialBurstPending = Math.min(config.initialBurst, this.targetParticles);

        this.gridCount = Math.ceil(boxSize[0]) * Math.ceil(boxSize[1]) * Math.ceil(boxSize[2]);
        this.simUniformsFloats[0] = boxSize[0];
        this.simUniformsFloats[1] = boxSize[1];
        this.simUniformsFloats[2] = boxSize[2];
        this.simUniformsFloats[3] = 0;
        this.simUniformsFloats[4] = 0.20 * this.timeScale;
        this.simUniformsFloats[5] = 3.0;
        this.simUniformsUints[6] = 0;
        this.simUniformsUints[7] = 7;
        this.device.queue.writeBuffer(this.simUniformsBuffer, 0, this.simUniformsBufferData);

        this.needsFullClear = true;
        this.sortPending = true;
        this.framesSinceSort = 0;
        this.lastSortedCount = -1;
        this.lastUploadedParticles = 0;
        this.lastUploadedDt = this.simUniformsFloats[4];
        this.emitCarry = 0;
        this.recycleCarry = 0;
        this.bufIdx = 0;
    }

    execute(commandEncoder, deltaTime = 1 / 60, onBeforeComputePass = null, onBeforeEndComputePass = null) {
        const ts = this.timeScale;
        const simDt = 0.20 * ts;
        this.simTime += Math.min(deltaTime, 0.05) * ts;
        this.frameCounter++;

        const oldCount = this.numParticles;
        let addNow = 0;
        if (this.initialBurstPending > 0) {
            addNow = this.initialBurstPending;
            this.initialBurstPending = 0;
        } else if (oldCount < this.targetParticles) {
            this.emitCarry += this.emitRate * ts;
            addNow = Math.floor(this.emitCarry);
            this.emitCarry -= addNow;
        }
        const newCount = Math.min(this.targetParticles, oldCount + addNow);
        this.numParticles = newCount;

        const particleGroups = Math.ceil(this.numParticles / 128);
        if (particleGroups === 0) return;

        if (newCount !== oldCount) {
            this.sortPending = true;
        }

        const baseRecycleRate = Math.max(
            this.recycleRate,
            Math.ceil(1.15 * this.numParticles * 0.4 * 0.93 * (1.75 + 2.1 * this.flumeSin) / 256)
        );
        let maxRecycle = 0;
        if (oldCount >= this.targetParticles * 0.45) {
            this.recycleCarry += baseRecycleRate * ts;
            maxRecycle = Math.floor(this.recycleCarry);
            this.recycleCarry -= maxRecycle;
        }
        const isSteadyState = (newCount === oldCount);
        const runEmit = !isSteadyState || maxRecycle > 0;
        const sliceStride = isSteadyState ? 8 : 1;
        const emitGroups = isSteadyState ? Math.ceil(oldCount / (8 * 128)) : particleGroups;

        if (runEmit) {
            this.emitParamsData[0] = oldCount;
            this.emitParamsData[1] = newCount;
            this.emitParamsData[2] = sliceStride;
            this.emitParamsData[3] = this.frameCounter;
            this.emitParamsData[4] = maxRecycle;
            this.emitParamsFloats[5] = this.flumeCos;
            this.emitParamsFloats[6] = this.flumeSin;
            this.emitParamsData[7] = 0;
            this.device.queue.writeBuffer(this.emitParamsBuffer, 0, this.emitParamsBuf);
        }

        if (this.numParticles !== this.lastUploadedParticles || simDt !== this.lastUploadedDt) {
            this.simUniformsFloats[4] = simDt;
            this.simUniformsUints[6] = this.numParticles;
            this.device.queue.writeBuffer(this.simUniformsBuffer, 0, this.simUniformsBufferData);
            this.lastUploadedParticles = this.numParticles;
            this.lastUploadedDt = simDt;
        }

        const doSort = this.sortPending || this.framesSinceSort >= this.sortInterval;
        if (doSort && this.numParticles !== this.lastSortedCount) {
            this.sortParamsData[0] = this.numParticles;
            this.sortParamsData[1] = this.numB6;
            this.sortParamsData[2] = this.numB6Groups;
            this.sortParamsData[3] = 0;
            this.device.queue.writeBuffer(this.sortParamsBuffer, 0, this.sortParamsData);
            this.lastSortedCount = this.numParticles;
        }

        this.duckParamsUints[0] = this.duckCount;
        this.duckParamsUints[1] = Math.floor(this.simTime * 60);
        this.duckParamsFloats[2] = 0.36 * ts;
        this.duckParamsFloats[3] = this.motherBounce;
        this.device.queue.writeBuffer(this.duckParamsBuffer, 0, this.duckParamsData);

        // Batch ALL encoder-level buffer clears into ONE single blit session before the mega compute pass
        if (this.needsFullClear) {
            commandEncoder.clearBuffer(this.cellBuffer, 0, this.gridCount * this.cellStructSize);
            commandEncoder.clearBuffer(this.dirtyBuffer);
            commandEncoder.clearBuffer(this.indirectArgsBufs[0], 0, 4);
            commandEncoder.clearBuffer(this.indirectArgsBufs[1], 0, 4);
            this.needsFullClear = false;
        }
        if (runEmit) {
            commandEncoder.clearBuffer(this.recycleCounterBuffer, 0, 4);
        }
        if (doSort) {
            commandEncoder.clearBuffer(this.b6CountsBuffer, 0, this.numB6 * 4);
        }
        if (this.duckCount > 1) {
            commandEncoder.clearBuffer(this.duckStatsBuffer, 0, 4);
        }
        if (onBeforeComputePass) {
            onBeforeComputePass(commandEncoder, this.numParticles);
        }

        // Single Mega Compute Pass: fused emit+sort + 2 substeps (zero resetIndirect!) + ducks + Hi-Z cull
        const computePass = commandEncoder.beginComputePass();

        if (doSort) {
            if (runEmit) {
                computePass.setPipeline(this.emitHistPipeline);
                computePass.setBindGroup(0, this.emitHistBindGroups[this.bufIdx]);
                computePass.dispatchWorkgroups(particleGroups);
            } else {
                computePass.setPipeline(this.histPipeline);
                computePass.setBindGroup(0, this.histBindGroups[this.bufIdx]);
                computePass.dispatchWorkgroups(particleGroups);
            }
            computePass.setPipeline(this.scanBlocksPipeline);
            computePass.setBindGroup(0, this.scanBlocksBindGroup);
            computePass.dispatchWorkgroups(this.numB6Groups);
            computePass.setPipeline(this.scanGroupsPipeline);
            computePass.setBindGroup(0, this.scanGroupsBindGroup);
            computePass.dispatchWorkgroups(1);
            computePass.setPipeline(this.finalizeBinsPipeline);
            computePass.setBindGroup(0, this.finalizeBinsBindGroup);
            computePass.dispatchWorkgroups(this.numB6Groups);
            computePass.setPipeline(this.scatterPipeline);
            computePass.setBindGroup(0, this.scatterBindGroups[this.bufIdx]);
            computePass.dispatchWorkgroups(particleGroups);

            this.bufIdx ^= 1;
            this.sortPending = false;
            this.framesSinceSort = 0;
        } else if (runEmit) {
            computePass.setPipeline(this.emitPipeline);
            computePass.setBindGroup(0, this.emitBindGroups[this.bufIdx]);
            computePass.dispatchWorkgroups(emitGroups);
        }
        this.framesSinceSort++;

        for (let i = 0; i < 2; i++) {
            const curInd = i;
            const prevInd = i ^ 1;
            const isFreshSorted = doSort && (i === 0);

            computePass.setBindGroup(0, this.clearGridBindGroup);
            computePass.setPipeline(this.clearGridPipeline);
            computePass.dispatchWorkgroupsIndirect(this.indirectArgsBufs[prevInd], 0);

            if (isFreshSorted) {
                computePass.setBindGroup(0, this.p2g1Sub0BindGroups[this.bufIdx][curInd]);
                computePass.setPipeline(this.p2g1Sub0Pipeline);
            } else {
                computePass.setBindGroup(0, this.p2g1Sub1BindGroups[this.bufIdx][curInd]);
                computePass.setPipeline(this.p2g1Sub1Pipeline);
            }
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);

            if (isFreshSorted) {
                computePass.setBindGroup(0, this.p2g2Sub0BindGroups[this.bufIdx][prevInd]);
                computePass.setPipeline(this.p2g2Sub0Pipeline);
            } else {
                computePass.setBindGroup(0, this.p2g2Sub1BindGroups[this.bufIdx][prevInd]);
                computePass.setPipeline(this.p2g2Sub1Pipeline);
            }
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);

            computePass.setBindGroup(0, this.updateGridBindGroup);
            computePass.setPipeline(this.updateGridPipeline);
            computePass.dispatchWorkgroupsIndirect(this.indirectArgsBufs[curInd], 0);

            if (i === 1 && this.duckCount > 0) {
                computePass.setBindGroup(0, this.ducksBindGroup);
                computePass.setPipeline(this.ducksPipeline);
                computePass.dispatchWorkgroups(Math.ceil(this.duckCount / 64));
            }

            if (isFreshSorted) {
                computePass.setBindGroup(0, this.g2pSub0BindGroups[this.bufIdx]);
                computePass.setPipeline(this.g2pSub0Pipeline);
            } else {
                computePass.setBindGroup(0, this.g2pSub1BindGroups[this.bufIdx]);
                computePass.setPipeline(this.g2pSub1Pipeline);
            }
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);
        }

        if (onBeforeEndComputePass) {
            onBeforeEndComputePass(computePass, this.numParticles, this.bufIdx);
        }

        computePass.end();

        if (this.duckCount > 1 && !this.duckReadbackPending && !this.duckReadbackQueued && (this.frameCounter % 12 === 0)) {
            commandEncoder.copyBufferToBuffer(this.duckStatsBuffer, 0, this.duckStatsReadbackBuffer, 0, 4);
            this.duckReadbackQueued = true;
            this.duckReadbackEpoch = this.duckSpawnEpoch;
        }
    }
}
