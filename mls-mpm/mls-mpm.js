import { FIXED_POINT_MULTIPLIER, f32ToF16Bits, blockRe, compileFirst, loadShader } from '../common.js?v=20261225b';
import { DUCK_STRIDE_FLOATS } from '../scenes.js?v=20261216b';

const BRICK_MAP_WORDS = 35964;
const BRICK_MAX_POOL = 24576;
const TIMESTEP = 0.20;

export class MLSMPMSimulator {
    constructor(device, obstacleBuffer, duckBuffer, [boxWidth, boxHeight, boxDepth], particleCapacity, gpuCaps) {
        this.device = device;
        this.gpuCaps = gpuCaps;
        this.particleCapacity = particleCapacity;
        this.boxWidth = boxWidth;
        this.boxHeight = boxHeight;
        this.boxDepth = boxDepth;
        this.blocksX = Math.ceil(this.boxWidth / 8);
        this.blocksY = Math.ceil(this.boxHeight / 8);
        this.blocksZ = Math.ceil(this.boxDepth / 8);
        this.totalBlocks = this.blocksX * this.blocksY * this.blocksZ;
        if (this.totalBlocks > BRICK_MAP_WORDS) {
            throw new Error(`totalBlocks (${this.totalBlocks}) exceeds ${BRICK_MAP_WORDS} brick map capacity`);
        }
        this.b6X = Math.ceil(this.boxWidth / 6);
        this.b6Y = Math.ceil(this.boxHeight / 6);
        this.b6Z = Math.ceil(this.boxDepth / 6);
        this.sbX = Math.ceil(this.b6X / 4);
        this.sbY = Math.ceil(this.b6Y / 4);
        this.sbZ = Math.ceil(this.b6Z / 4);
        this.numB6 = this.sbX * this.sbY * this.sbZ * 64;
        this.numB6Groups = Math.ceil(this.numB6 / 1024);
        this.heavyBinThreshold = 512;
        this.maxChunkParticles = particleCapacity >= 4000000 ? 4096 : 1024;
        if (this.numB6Groups > 1024) {
            throw new Error(`numB6Groups (${this.numB6Groups}) exceeds 1024 scan limit`);
        }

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
        this.obstacleBuffer = obstacleBuffer;
        this.duckBuffer = duckBuffer;

        this.simUniformsBufferData = new ArrayBuffer(32);
        this.simUniformsFloats = new Float32Array(this.simUniformsBufferData);
        this.simUniformsUints = new Uint32Array(this.simUniformsBufferData);
        this.simSeedView = this.simUniformsUints.subarray(3, 4);
        this.sortParamsData = new Uint32Array([0, this.numB6, this.numB6Groups, 0]);
        this.emitParamsBuf = new ArrayBuffer(28);
        this.emitParamsData = new Uint32Array(this.emitParamsBuf);
        this.emitParamsFloats = new Float32Array(this.emitParamsBuf);
        this.flumeCos = Math.cos(10 * Math.PI / 180);
        this.flumeSin = Math.sin(10 * Math.PI / 180);
        this.motherBounce = 0;
        this.duckParamsData = new ArrayBuffer(16);
        this.duckParamsUints = new Uint32Array(this.duckParamsData);
        this.duckCountView = this.duckParamsUints.subarray(0, 1);
        this.duckTickView = this.duckParamsUints.subarray(1, 2);
        this.duckParamsFloats = new Float32Array(this.duckParamsData);
        this._vbarSin = NaN;
        this._vbar = 0;

        this.lastUploadedDt = -1;
        this.lastUploadedSingle = -1;
        this._duckW0 = 0;
        this._duckW1 = -1;
        this._duckW2 = -1;
        this._duckW3 = -1;
        this.timeScale = 1.0;
        this.emitCarry = 0;
        this.recycleCarry = 0;
        this.recyclePhase = 0;
        this.bufIdx = 0;
        this.indPhase = 0;
        this.needsFullClear = false;
        this.bricksDirty = false;
        this.sortPending = true;
        this.framesSinceSort = 0;
        this.sortInterval = (this.particleCapacity >= 4000000) ? 4 : 3;
        this.initialBurstPending = 0;
        this.cannonPending = 0;
        this.cannonCarry = 0;
        this.cannonRate = 50000;
        this.recycleThreshold = 0;
        this.preHistValid = false;
        this.preHistBufIdx = -1;
        this.preHistCount = -1;
        this.preHistCos = 0;
        this.preHistSin = 0;

        this._createFixedBuffers();
        this._createBrickBuffers(this._chooseBrickPoolCap(particleCapacity));
        this._createParticleBuffers();
    }

    _chooseBrickPoolCap(capacity) {
        const maxSingleBuf = Math.min(this.device.limits.maxBufferSize, this.device.limits.maxStorageBufferBindingSize);
        if (capacity >= 8000000 && maxSingleBuf >= 24576 * 512 * 12) return 24576;
        if (capacity > 3000000 && maxSingleBuf >= 16384 * 512 * 12) return 16384;
        if (capacity <= 500000) return 8192;
        return 10240;
    }

    _buffer(label, size, usage) {
        return this.device.createBuffer({ label, size, usage });
    }

    _bindGroup(pipeline, bindings) {
        return this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: Object.entries(bindings).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } })),
        });
    }

    _createFixedBuffers() {
        const { STORAGE, UNIFORM, INDIRECT, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
        this.indirectArgsBufs = [0, 1].map((idx) => {
            const buf = this._buffer(`active blocks indirect args ${idx}`, 12, STORAGE | INDIRECT | COPY_DST);
            this.device.queue.writeBuffer(buf, 0, new Uint32Array([0, 1, 1]));
            return buf;
        });
        this.b6CountsBuffer = this._buffer('b6 counts buffer', this.numB6 * 4, STORAGE | COPY_DST);
        this.b6GroupSumsBuffer = this._buffer('b6 group sums vec4 buffer', this.numB6Groups * 16, STORAGE);
        this.b6IndirectBuffer = this._buffer('b6 indirect args', 32, STORAGE | INDIRECT | UNIFORM | COPY_DST);
        this.device.queue.writeBuffer(this.b6IndirectBuffer, 0, new Uint32Array([0, 1, 1, 0, 0, 1, 1, 0]));
        this.sortParamsBuffer = this._buffer('sort params buffer', 16, UNIFORM | COPY_DST);
        this.emitParamsBuffer = this._buffer('emit params buffer', 28, UNIFORM | COPY_DST);
        this.recycleCounterBuffer = this._buffer('recycle counter buffer', 4, STORAGE | COPY_DST);
        this.simUniformsBuffer = this._buffer('sim uniforms buffer', 32, UNIFORM | COPY_DST);
        this.duckParamsBuffer = this._buffer('duck sim params buffer', 16, UNIFORM | COPY_DST);
        this.duckStatsBuffer = this._buffer('duck alive stats buffer', 4, STORAGE | COPY_DST | COPY_SRC);
        this.duckStatsReadbackBuffer = this._buffer('duck alive stats readback', 4, COPY_DST | MAP_READ);
    }

    // Sparse 8x8x8 brick pool (10240 / 16384 / 24576 cap).
    // cellVelF16Buffer payload doubles as SortPidScratch.pid (scatter -> p2g_2_sub0); every pool cap covers 4 B per particle
    _createBrickBuffers(poolCap) {
        const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
        const cells = poolCap * 512;
        this.brickPoolCap = poolCap;
        this.bricksDirty = false;
        this.cellMassBuffer = this._buffer(`sparse brick mass buffer (${poolCap} cap)`, (BRICK_MAP_WORDS + BRICK_MAX_POOL + 4 + cells) * 4, usage);
        this.cellVelBuffer = this._buffer(`sparse brick momentum buffer (${poolCap} cap)`, cells * 12, usage);
        this.cellVelF16Buffer = this._buffer(`sparse brick vel f16 buffer (${poolCap} cap)`, BRICK_MAP_WORDS * 4 + cells * 8, usage);
    }

    // Position-only ping-pong + single shared unified 16B vel+C buffer
    _createParticleBuffers() {
        const { STORAGE, VERTEX, INDIRECT, COPY_SRC, COPY_DST } = GPUBufferUsage;
        const n = this.particleCapacity;
        const usage = STORAGE | COPY_SRC | COPY_DST;
        this.maxActiveBins = this.b6X * this.b6Y * this.b6Z + Math.ceil(n / this.maxChunkParticles) + 1024;
        this.posBufs = [0, 1].map((idx) => this._buffer(`position + speed buffer ${idx} (${n})`, 8 * n, usage | VERTEX));
        this.velCmatBuffer = this._buffer(`unified packed vel + APIC C buffer (${n})`, 16 * n, usage);
        this.groupPermBuffer = this._buffer(`cell-grouped pair permutation (${n})`, 4 * n, STORAGE | VERTEX);
        this.activeBinsBuffer = this._buffer('packed active b6 bins vec4 buffer', this.maxActiveBins * 16, usage);
        this.renderBinBoundsBuffer = this._buffer('exact per-bin render bounds vec2<u32> sidecar', this.maxActiveBins * 8, usage);
        this.recycleBinsBuffer = this._buffer('recycle bins indirect list', (4 + Math.min(this.maxActiveBins, 65535)) * 4, STORAGE | INDIRECT | COPY_DST);
        this.device.queue.writeBuffer(this.recycleBinsBuffer, 0, new Uint32Array([0, 1, 1, 0]));
    }

    async initialize() {
        const useSortSubgroups = this.gpuCaps.subgroups && this.gpuCaps.subgroupsScan256;
        const load = (name) => loadShader(`mls-mpm/${name}`);
        const [sceneSdf, posFns, sortB6, sortB6Sg, clearGrid, allocBricks, p2g_1, p2g_2, updateGrid, g2p, ducks] = await Promise.all([
            load('sceneSdf'),
            load('particlePos'),
            useSortSubgroups ? null : load('sortB6'),
            useSortSubgroups ? load('sortB6_subgroups') : null,
            load('clearGrid'),
            load('allocBricks'),
            load('p2g_1'),
            load('p2g_2'),
            load('updateGrid'),
            load('g2p'),
            load('ducks'),
        ]);

        const createModule = (label, code) => this.device.createShaderModule({ label, code });
        const createPipeline = (label, module, entryPoint, constants) => window.loader.track('shaders', this.device.createComputePipelineAsync({
            label, layout: 'auto', compute: { module, entryPoint, constants },
        }));
        const clearGridModule = createModule('clearGrid', clearGrid);
        const allocBricksModule = createModule('allocBricks', allocBricks);
        const updateGridModule = createModule('updateGrid', sceneSdf + '\n' + updateGrid);
        const ducksModule = createModule('ducks', sceneSdf + '\n' + ducks);

        this.particleScale = this.particleCapacity / 2000000;
        const particleMass = 1.0 / this.particleScale;
        const fp = particleMass > 1.0 ? Math.max(4096, Math.floor(FIXED_POINT_MULTIPLIER / particleMass)) : FIXED_POINT_MULTIPLIER;
        const sortConstants = {
            b6_y: this.sbY,
            b6_z: this.sbZ,
            max_x: this.boxWidth - 1,
            max_y: this.boxHeight - 1,
            max_z: this.boxDepth - 1,
        };
        const scanBlocksConstants = {
            heavy_bin_threshold: this.heavyBinThreshold,
            max_chunk_particles: this.maxChunkParticles,
        };
        const finalizeConstants = {
            b6_y: this.sbY,
            b6_z: this.sbZ,
            heavy_bin_threshold: this.heavyBinThreshold,
            max_chunk_particles: this.maxChunkParticles,
        };
        const allocBricksConstants = {
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            blocks_y: this.blocksY,
            blocks_z: this.blocksZ,
        };
        const p2g1Constants = {
            fixed_point_multiplier: fp * particleMass,
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            blocks_x: this.blocksX,
            blocks_y: this.blocksY,
            blocks_z: this.blocksZ,
        };
        const p2g2Constants = {
            use_quads: this.maxChunkParticles > 1024,
            fixed_point_multiplier: fp,
            fp_momentum: fp * particleMass,
            stiffness: 3.0,
            rest_density: 4.0,
            dynamic_viscosity: 0.02,
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            blocks_x: this.blocksX,
            blocks_y: this.blocksY,
            blocks_z: this.blocksZ,
        };
        const g2pSub1Constants = {
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            blocks_y: this.blocksY,
            blocks_z: this.blocksZ,
        };
        const g2pHistConstants = {
            ...g2pSub1Constants,
            b6_y: this.sbY,
            b6_z: this.sbZ,
        };
        const clearBaseConstants = {
            blocks_y: this.blocksY,
            blocks_z: this.blocksZ,
        };
        const updateBaseConstants = {
            dt: TIMESTEP,
            inv_fixed_point_multiplier: 1.0 / fp,
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            max_x: this.boxWidth - 3,
            max_y: this.boxHeight - 3,
            max_z: this.boxDepth - 3,
        };

        const compileSort = (code, withFixup) => (label) => {
            const mod = createModule(label, code + '\n' + posFns);
            return Promise.all([
                createPipeline(`${label} emit_histogram`, mod, 'emit_histogram', sortConstants),
                createPipeline(`${label} histogram`, mod, 'histogram', sortConstants),
                createPipeline(`${label} scan_blocks`, mod, 'scan_blocks', scanBlocksConstants),
                createPipeline(`${label} finalize_bins`, mod, 'finalize_bins', finalizeConstants),
                createPipeline(`${label} scatter`, mod, 'scatter', sortConstants),
                withFixup ? createPipeline(`${label} emit_histogram_fixup`, mod, 'recycle_fixup', sortConstants) : null,
            ]);
        };

        const compileP2G1 = (sg, half) => (label) => {
            const code = buildP2G1Code(sg, half);
            const mod0 = createModule(`${label}_sub0`, code.replace(blockRe('P2G1_SUB1'), ''));
            const mod1 = createModule(`${label}_sub1`, code.replace(blockRe('P2G1_SUB0'), ''));
            return Promise.all([
                createPipeline(`${label} sub0`, mod0, 'p2g_1_sub0', p2g1Constants),
                createPipeline(`${label} sub1`, mod1, 'p2g_1_sub1', p2g1Constants),
            ]);
        };

        const compileP2G2 = (half) => (label) => Promise.all([0, 1].map((sub) => createPipeline(
            `${label} sub${sub}`, createModule(`${label}_sub${sub}`, buildP2G2Code(half, sub)), `p2g_2_sub${sub}`, p2g2Constants,
        )));

        const compileG2P = (half, sg, hist) => (label) => {
            const sub0Mod = createModule(`${label}_sub0`, buildG2PCode(half, sg, false, 0));
            const sub1Mod = createModule(`${label}_sub1`, buildG2PCode(half, sg, hist, 1));
            return Promise.all([
                createPipeline(`${label} g2p_sub0`, sub0Mod, 'g2p_sub0', g2pSub1Constants),
                createPipeline(`${label} g2p_sub1`, sub1Mod, 'g2p_sub1', { ...g2pSub1Constants, write_speed_sub1: 1 }),
                createPipeline(`${label} g2p_sub1_mid`, sub1Mod, 'g2p_sub1', { ...g2pSub1Constants, write_speed_sub1: 0 }),
                hist ? createPipeline(`${label} g2p_sub1_hist`, sub1Mod, 'g2p_sub1_hist', g2pHistConstants) : null,
            ]);
        };

        let p2g1Base = (p2g_1 + '\n' + posFns).replace(blockRe('P2G1_PERM_WORDS'), String(this.maxChunkParticles >> 1));
        if (this.maxChunkParticles === 4096) {
            p2g1Base = p2g1Base
                .replace(blockRe('P2G1_SUB0_KEYS_DECL'), '')
                .replace(blockRe('P2G1_SUB0_KEYS_PACK'), '')
                .replace(blockRe('P2G1_SUB0_KEYS_UNPACK'), 'let key = cellKey8(loadCell(p), o);');
        }
        const p2g1F16Scale = `
fn scaleZ(z: P1V3) -> P1V3 { return z; }
fn f2iS(x: P1T) -> i32 { return bitcast<i32>(fma(f32(x), fixed_point_multiplier, 8388608.0)) - 0x4B000000; }
fn toF32Scaled(k: P1V3) -> vec3f { return vec3f(k) * fixed_point_multiplier; }`;
        const p2g1SgScanSub0 = `
    var c = 0u;
    if (lid < 216u) {
        c = u32(atomicLoad(&s_mass8[lid]));
    }
    let qps = ((c >> 2u) << 20u) | (((c >> 1u) & 1u) << 10u) | (c & 1u);
    let lane_excl = subgroupExclusiveAdd(qps);
    if (sg_lid == sg_size - 1u) {
        s_sg[sg_id] = lane_excl + qps;
    }
    workgroupBarrier();

    let v_sg = select(0u, s_sg[min(sg_lid, 15u)], sg_lid < num_sg);
    let sg_pref = subgroupExclusiveAdd(v_sg);
    let wg_qps = subgroupAdd(v_sg);
    let my_sg_base = subgroupShuffle(sg_pref, sg_id);
    if (lid == 0u) {
        active_bins[e].x = wg_qps;
        atomicStore(&s_out, 0u);
    }
    if (lid < 216u) {
        s_base8[lid] = my_sg_base + lane_excl;
        atomicStore(&s_mass8[lid], i32((c & 3u) << 16u));
    }
    workgroupBarrier();`;
        const p2g1SgScanSub1 = `
    let k2 = 2u * lid;
    let c0 = u32(atomicLoad(&s_mass10[k2]));
    let c1 = u32(atomicLoad(&s_mass10[k2 + 1u]));
    let qps0 = ((c0 >> 2u) << 20u) | (((c0 >> 1u) & 1u) << 10u) | (c0 & 1u);
    let qps1 = ((c1 >> 2u) << 20u) | (((c1 >> 1u) & 1u) << 10u) | (c1 & 1u);
    let qps = qps0 + qps1;
    let lane_excl = subgroupExclusiveAdd(qps);
    if (sg_lid == sg_size - 1u) {
        s_sg[sg_id] = lane_excl + qps;
    }
    workgroupBarrier();

    let v_sg = select(0u, s_sg[min(sg_lid, 15u)], sg_lid < num_sg);
    let sg_pref = subgroupExclusiveAdd(v_sg);
    let wg_qps = subgroupAdd(v_sg);
    let my_sg_base = subgroupShuffle(sg_pref, sg_id);
    if (lid == 0u) {
        active_bins[e].x = wg_qps;
        atomicStore(&s_out, 0u);
    }
    let base0 = my_sg_base + lane_excl;
    s_base10[k2] = base0;
    s_base10[k2 + 1u] = base0 + qps0;
    atomicStore(&s_mass10[k2], i32((c0 & 3u) << 16u));
    atomicStore(&s_mass10[k2 + 1u], i32((c1 & 3u) << 16u));
    workgroupBarrier();`;
        const p2g1Sub1SparseSg = `
    if (lid == 0u) { s_qps = u32(count <= P2G1_SPARSE); }
    if (workgroupUniformLoad(&s_qps) != 0u) {
        let has_p = sg_id == 0u && sg_lid < count;
        var in_b = true;
        var cell = vec3i(0);
        var d = P1V3(0.0);
        if (has_p) {
            let cs = loadCD(start + sg_lid);
            cell = cs.cell;
            d = cs.d;
            in_b = all(vec3u(cell - o + 1) < vec3u(8u));
        }
        let all_in = subgroupAll(in_b);
        if (sg_id == 0u) {
            if (sg_lid == 0u) {
                active_bins[e].x = select(0u, count, all_in);
            }
            let n_words = (count + 1u) >> 1u;
            if (sg_lid < n_words) {
                group_perm[start + sg_lid] = (2u * sg_lid) | ((2u * sg_lid + 1u) << 16u);
            }
            if (has_p) {
                massGlobal(cell, axisWeights(d));
            }
        }
        return;
    }`;
        const buildP2G1Code = (sg, half) => {
            let src = p2g1Base;
            if (sg) {
                src = src
                    .replace(blockRe('P2G1_SUB0_CLEAR'), '216u')
                    .replace(blockRe('P2G1_SUB1_CLEAR'), '512u')
                    .replace(blockRe('P2G1_SG_DECL'), 'var<workgroup> s_sg: array<u32, 16>;')
                    .replace(blockRe('P2G1_LID_PARAMS'), '@builtin(subgroup_id) sg_id: u32, @builtin(num_subgroups) num_sg: u32, @builtin(subgroup_invocation_id) sg_lid: u32, @builtin(subgroup_size) sg_size: u32,')
                    .replace(blockRe('P2G1_LID_INIT'), 'let lid = sg_id * sg_size + sg_lid;')
                    .replace(blockRe('P2G1_SUB0_SCAN'), p2g1SgScanSub0)
                    .replace(blockRe('P2G1_SUB1_SCAN'), p2g1SgScanSub1)
                    .replace(blockRe('P2G1_SUB1_SPARSE'), p2g1Sub1SparseSg);
            }
            if (half) {
                src = src
                    .replace(blockRe('P2G1_T'), 'f16')
                    .replace(blockRe('P2G1_SCALE'), p2g1F16Scale);
            }
            return (half ? 'enable f16;\n' : '') + (sg ? 'enable subgroups;\nrequires subgroup_id;\n' : '') + src;
        };

        const massH = (n) => `
fn storeMass${n}(si: u32, gi: u32, inv_fp: f32) {
    s_mass${n}[si] = f16(min(f32(brick_mass.cells[gi]) * inv_fp, 65504.0));
}
fn zeroMass${n}(si: u32) { s_mass${n}[si] = 0.0h; }
fn isMassPos${n}(si: u32) -> bool { return s_mass${n}[si] > 0.0h; }`;
        const buildP2G2Code = (half, sub) => {
            let src = (p2g_2 + '\n' + posFns)
                .replace(blockRe(sub === 0 ? 'SUB1' : 'SUB0'), '');
            if (half) {
                src = src
                    .replace(blockRe('P2G2_MASS_T'), 'f16')
                    .replace(blockRe('P2G2_HELPERS'), massH(sub === 0 ? 8 : 10))
                    .replace(blockRe('P2G2_T'), 'f16');
            }
            return (half ? 'enable f16;\n' : '') + src;
        };

        const brickVelStructH = `
struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec4<f16>>,
}`;
        const g2pHelpersH = (n) => `
fn loadBrickVel(gi: u32) -> vec3f { return vec3f(brick_vel_f16.cells[gi].xyz); }
fn storeTile${n}(si: u32, gi: u32) { s_v${n}[si] = brick_vel_f16.cells[gi]; }
fn zeroTile${n}(si: u32) { s_v${n}[si] = vec4<f16>(0.0h); }
fn loadTile${n}(si: u32) -> TileVec { return s_v${n}[si].xyz; }`;
        const bboxSG = `
    let lo = subgroupMin(vec3u(lmin_x, lmin_y, lmin_z));
    let hi = subgroupMax(vec3u(lmax_x, lmax_y, lmax_z));
    if (subgroupElect() && lo.x < 1023u) {
        atomicMin(&wg_min_x, lo.x); atomicMax(&wg_max_x, hi.x);
        atomicMin(&wg_min_y, lo.y); atomicMax(&wg_max_y, hi.y);
        atomicMin(&wg_min_z, lo.z); atomicMax(&wg_max_z, hi.z);
    }`;
        const tileOutH = `
fn packCMatH(b0: vec3<f16>, b1: vec3<f16>, b2: vec3<f16>) -> vec3<u32> {
    let m = max(abs(b0), max(abs(b1), abs(b2)));
    let max_b = max(m.x, max(m.y, m.z));
    let valid = max_b >= 1e-4h;
    let bits = pack2x16float(vec2f(f32(max_b), 0.0));
    let e16 = min((bits + 0x03FFu) >> 10u, 29u);
    let exp = select(0u, e16 + 114u, valid);
    let inv_h = select(0.0h, f16(bitcast<f32>((142u - e16) << 23u)), valid);
    let s0 = b0 * inv_h;
    let s1 = b1 * inv_h;
    let s2 = b2 * inv_h;
    let c8_exp = (exp << 24u) | pack4x8snorm(vec4f(0.0, 0.0, f32(s2.z), 0.0));
    let w2 = pack4x8snorm(vec4f(vec3f(s0), f32(s1.x)));
    let w3 = pack4x8snorm(vec4f(f32(s1.y), f32(s1.z), f32(s2.x), f32(s2.y)));
    return vec3<u32>(c8_exp, w2, w3);
}
fn tileOut(g: Gather, d: vec3f) -> G2POut {
    let td = TileVec(d);
    return G2POut(vec3f(g.v), packCMatH(g.b0 - td.x * g.v, g.b1 - td.y * g.v, g.b2 - td.z * g.v));
}`;
        const buildG2PCode = (half, sg, hist, sub) => {
            const [n, other] = sub === 0 ? [8, 10] : [10, 8];
            let src = (g2p + '\n' + posFns)
                .replace(blockRe(`G2P_TILES${other}`), '')
                .replace(blockRe(`G2P_HELPERS${other}`), '')
                .replace(blockRe(`G2P_SUB${1 - sub}`), '');
            if (!hist) src = src.replace(blockRe('G2P_HIST'), '');
            if (half) {
                src = src
                    .replace(blockRe('G2P_BRICK_VEL_STRUCT'), brickVelStructH)
                    .replace(blockRe('G2P_TILES'), `\nvar<workgroup> s_v${n}: array<vec4<f16>, ${sub === 0 ? 520 : 1010}>;`)
                    .replace(blockRe('G2P_T'), 'f16')
                    .replace(blockRe('G2P_TILE_OUT'), tileOutH)
                    .replace(blockRe('G2P_HELPERS'), g2pHelpersH(n));
            }
            if (sg) {
                src = src
                    .replace(blockRe('G2P_BBOX_REDUCE'), bboxSG)
                    .replace(blockRe('G2P_HIST_STAY'), `
    let sg_stay = subgroupAdd(c_stay);
    if (subgroupElect() && sg_stay > 0u) {
        atomicAdd(&wg_local_hist[13u], sg_stay);
    }`);
            }
            return (half ? 'enable f16;\n' : '') + (sg ? 'enable subgroups;\n' : '') + sceneSdf + '\n' + src;
        };

        const { subgroups, subgroupsScan256, f16 } = this.gpuCaps;
        [
            [
                this.emitHistPipeline,
                this.histPipeline,
                this.scanBlocksPipeline,
                this.finalizeBinsPipeline,
                this.scatterPipeline,
                this.recycleFixupPipeline,
            ],
            [this.p2g1Sub0Pipeline, this.p2g1Sub1Pipeline],
            [this.p2g2Sub0Pipeline, this.p2g2Sub1Pipeline],
            [this.g2pSub0Pipeline, this.g2pSub1Pipeline, this.g2pSub1MidPipeline, this.g2pSub1HistPipeline],
            this.clearMapPipeline,
            this.allocBricksSub0Pipeline,
            this.allocBricksSub1Pipeline,
            this.updateGridPipeline,
            this.ducksPipeline,
        ] = await Promise.all([
            compileFirst(this.device, [
                ...(sortB6Sg ? [['sortB6_sg', compileSort(sortB6Sg, true)]] : []),
                ['sortB6', async (l) => compileSort(sortB6 ?? await load('sortB6'), false)(l)],
            ]),
            compileFirst(this.device, [
                ...(subgroupsScan256 && f16 ? [['p2g_1_sg_f16', compileP2G1(true, true)]] : []),
                ...(subgroupsScan256 ? [['p2g_1_sg', compileP2G1(true, false)]] : []),
                ...(f16 ? [['p2g_1_f16', compileP2G1(false, true)]] : []),
                ['p2g_1', compileP2G1(false, false)],
            ]),
            compileFirst(this.device, [
                ...(f16 ? [['p2g_2_f16', compileP2G2(true)]] : []),
                ['p2g_2', compileP2G2(false)],
            ]),
            compileFirst(this.device, [
                ...(f16 && useSortSubgroups ? [['g2p_f16_sg_hist', compileG2P(true, true, true)]] : []),
                ...(f16 && subgroups ? [['g2p_f16_sg', compileG2P(true, true, false)]] : []),
                ...(f16 ? [['g2p_f16', compileG2P(true, false, false)]] : []),
                ...(useSortSubgroups ? [['g2p_sg_hist', compileG2P(false, true, true)]] : []),
                ...(subgroups ? [['g2p_sg', compileG2P(false, true, false)]] : []),
                ['g2p', compileG2P(false, false, false)],
            ]),
            createPipeline('clear grid map pipeline', clearGridModule, 'clearMap', clearBaseConstants),
            createPipeline('alloc bricks sub0 pipeline', allocBricksModule, 'alloc_bricks_sub0', allocBricksConstants),
            createPipeline('alloc bricks sub1 pipeline', allocBricksModule, 'alloc_bricks_sub1', allocBricksConstants),
            createPipeline('update grid pipeline', updateGridModule, 'updateGrid', updateBaseConstants),
            createPipeline('ducks buoyancy pipeline', ducksModule, 'updateDucks', {
                wet_mass_threshold_f16: f32ToF16Bits(0.3),
                box_x: this.boxWidth,
                box_y: this.boxHeight,
                box_z: this.boxDepth,
                blocks_y: this.blocksY,
                blocks_z: this.blocksZ,
            }),
        ]);
        this.updateGridSlowPipeline = null;
        this.updateGridSlowBindGroup = null;
        this._ensureUpdateGridSlow = () => {
            if (this.updateGridSlowPipeline) return;
            this.updateGridSlowPipeline = this.device.createComputePipeline({
                label: 'update grid slow pipeline',
                layout: 'auto',
                compute: { module: updateGridModule, entryPoint: 'updateGrid', constants: { ...updateBaseConstants, dt: 2 * TIMESTEP } },
            });
            this.updateGridSlowBindGroup = this._bindGroup(this.updateGridSlowPipeline, {
                0: this.cellVelBuffer, 1: this.cellMassBuffer, 2: this.cellVelF16Buffer,
                3: this.obstacleBuffer, 4: this.duckBuffer, 5: this.duckParamsBuffer,
            });
        };
        this.usingG2PHist = !!(this.g2pSub1HistPipeline && this.recycleFixupPipeline);

        this._rebuildAllBindGroups();
    }

    _rebuildAllBindGroups() {
        this.emitHistBindGroups = [0, 1].map((idx) => this._bindGroup(this.emitHistPipeline, {
            2: this.posBufs[idx], 3: this.velCmatBuffer, 4: this.b6CountsBuffer,
            9: this.sortParamsBuffer, 10: this.recycleCounterBuffer, 11: this.emitParamsBuffer,
        }));
        this.histBindGroups = [0, 1].map((idx) => this._bindGroup(this.histPipeline, {
            0: this.posBufs[idx], 4: this.b6CountsBuffer, 9: this.sortParamsBuffer,
        }));
        this.scanBlocksBindGroup = this._bindGroup(this.scanBlocksPipeline, {
            4: this.b6CountsBuffer, 5: this.b6GroupSumsBuffer, 9: this.sortParamsBuffer,
        });
        this.finalizeBinsBindGroup = this._bindGroup(this.finalizeBinsPipeline, {
            4: this.b6CountsBuffer, 5: this.b6GroupSumsBuffer,
            7: this.activeBinsBuffer, 8: this.b6IndirectBuffer, 9: this.sortParamsBuffer,
        });
        this._rebuildScatterBindGroups();
        if (this.recycleFixupPipeline) {
            this.recycleFixupBindGroups = [0, 1].map((idx) => this._bindGroup(this.recycleFixupPipeline, {
                2: this.posBufs[idx], 3: this.velCmatBuffer, 4: this.b6CountsBuffer, 7: this.activeBinsBuffer,
                10: this.recycleCounterBuffer, 11: this.emitParamsBuffer, 12: this.recycleBinsBuffer,
            }));
        }

        this.clearMapBindGroups = [0, 1].map((curInd) => this._bindGroup(this.clearMapPipeline, {
            1: this.cellMassBuffer, 2: this.indirectArgsBufs[curInd],
            3: this.cellVelF16Buffer, 4: this.indirectArgsBufs[curInd ^ 1],
        }));

        this.allocBricksSub0BindGroups = [0, 1].map((curInd) => this._bindGroup(this.allocBricksSub0Pipeline, {
            0: this.activeBinsBuffer, 1: this.cellMassBuffer, 3: this.indirectArgsBufs[curInd],
            4: this.b6IndirectBuffer, 6: this.cellVelF16Buffer,
        }));
        this.allocBricksSub1BindGroups = [0, 1].map((curInd) => this._bindGroup(this.allocBricksSub1Pipeline, {
            1: this.cellMassBuffer, 3: this.indirectArgsBufs[curInd], 4: this.b6IndirectBuffer,
            5: this.renderBinBoundsBuffer, 6: this.cellVelF16Buffer,
        }));

        const makeP2G1BG = (pipeline, idx) => this._bindGroup(pipeline, {
            0: this.posBufs[idx], 1: this.cellMassBuffer, 4: this.activeBinsBuffer,
            5: this.groupPermBuffer, 6: this.b6IndirectBuffer,
        });
        this.p2g1Sub0BindGroups = [0, 1].map((idx) => makeP2G1BG(this.p2g1Sub0Pipeline, idx));
        this.p2g1Sub1BindGroups = [0, 1].map((idx) => makeP2G1BG(this.p2g1Sub1Pipeline, idx));

        const makeP2G2BG = (pipeline, idx, withPid, withBounds) => this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.velCmatBuffer } },
                { binding: 2, resource: { buffer: this.cellVelBuffer } },
                { binding: 3, resource: { buffer: this.cellMassBuffer } },
                { binding: 4, resource: { buffer: this.activeBinsBuffer } },
                ...(withBounds ? [{ binding: 5, resource: { buffer: this.renderBinBoundsBuffer } }] : []),
                { binding: 6, resource: { buffer: this.simUniformsBuffer } },
                { binding: 8, resource: { buffer: this.groupPermBuffer } },
                { binding: 9, resource: { buffer: this.b6IndirectBuffer } },
                ...(withPid ? [{ binding: 7, resource: { buffer: this.cellVelF16Buffer } }] : []),
            ],
        });
        this.p2g2Sub0BindGroups = [0, 1].map((idx) => makeP2G2BG(this.p2g2Sub0Pipeline, idx, true, false));
        this.p2g2Sub1BindGroups = [0, 1].map((idx) => makeP2G2BG(this.p2g2Sub1Pipeline, idx, false, true));

        this._rebuildDuckBoundGroups();
    }

    _rebuildDuckBoundGroups() {
        const makeUpdateGridBG = (pipeline) => this._bindGroup(pipeline, {
            0: this.cellVelBuffer, 1: this.cellMassBuffer, 2: this.cellVelF16Buffer,
            3: this.obstacleBuffer, 4: this.duckBuffer, 5: this.duckParamsBuffer,
        });
        this.updateGridBindGroup = makeUpdateGridBG(this.updateGridPipeline);
        if (this.updateGridSlowPipeline) this.updateGridSlowBindGroup = makeUpdateGridBG(this.updateGridSlowPipeline);

        const g2pBindings = (idx) => ({
            0: this.posBufs[idx], 1: this.velCmatBuffer, 2: this.cellVelF16Buffer,
            3: this.simUniformsBuffer, 4: this.obstacleBuffer, 5: this.activeBinsBuffer,
            6: this.duckBuffer, 7: this.duckParamsBuffer, 9: this.renderBinBoundsBuffer,
            11: this.b6IndirectBuffer,
        });
        const makeG2P = (pipeline) => [0, 1].map((idx) => this._bindGroup(pipeline, g2pBindings(idx)));
        this.g2pSub0BindGroups = makeG2P(this.g2pSub0Pipeline);
        this.g2pSub1BindGroups = makeG2P(this.g2pSub1Pipeline);
        this.g2pSub1MidBindGroups = makeG2P(this.g2pSub1MidPipeline);
        if (this.g2pSub1HistPipeline) {
            this.g2pSub1HistBindGroups = [0, 1].map((idx) => this._bindGroup(this.g2pSub1HistPipeline, {
                ...g2pBindings(idx), 8: this.b6CountsBuffer, 10: this.recycleBinsBuffer,
            }));
        }

        if (this.duckSnapshot?.size !== this.duckBuffer.size) {
            this.duckSnapshot?.destroy();
            this.duckSnapshot = this._buffer('duck snapshot', this.duckBuffer.size, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
        }
        this.ducksBindGroup = this._bindGroup(this.ducksPipeline, {
            0: this.duckBuffer, 1: this.cellVelF16Buffer, 2: this.duckSnapshot,
            3: this.obstacleBuffer, 4: this.duckParamsBuffer, 5: this.duckStatsBuffer,
        });
    }

    setDuckBuffer(newDuckBuffer) {
        this.duckBuffer = newDuckBuffer;
        this._rebuildDuckBoundGroups();
    }

    setVisBuffers(visBitsBufs) {
        this.visBitsBufs = visBitsBufs;
        this._rebuildScatterBindGroups();
    }

    _rebuildScatterBindGroups() {
        if (!this.scatterPipeline || !this.visBitsBufs) return;
        this.scatterBindGroups = [0, 1].map((idx) => [0, 1].map((vi) => this._bindGroup(this.scatterPipeline, {
            0: this.posBufs[idx], 2: this.posBufs[idx ^ 1], 4: this.b6CountsBuffer, 9: this.sortParamsBuffer,
            13: this.cellVelF16Buffer, 14: this.visBitsBufs[vi], 15: this.visBitsBufs[2],
        })));
    }

    growCapacity(newCapacity) {
        if (newCapacity <= this.particleCapacity) return;
        const { posBufs, bufIdx, velCmatBuffer, groupPermBuffer, activeBinsBuffer, renderBinBoundsBuffer, recycleBinsBuffer, maxActiveBins } = this;
        const copiedOld = [posBufs[bufIdx], velCmatBuffer, activeBinsBuffer, renderBinBoundsBuffer];
        const poolCap = this._chooseBrickPoolCap(newCapacity);
        const growBricks = poolCap > this.brickPoolCap;
        posBufs[bufIdx ^ 1].destroy();
        groupPermBuffer.destroy();
        recycleBinsBuffer.destroy();
        if (growBricks) {
            this.cellMassBuffer.destroy();
            this.cellVelBuffer.destroy();
            this.cellVelF16Buffer.destroy();
        }
        this.particleCapacity = newCapacity;
        this.sortInterval = (this.particleCapacity >= 4000000) ? 4 : 3;
        this._createParticleBuffers();
        if (growBricks) {
            this._createBrickBuffers(poolCap);
            this.needsFullClear = false;
        }

        const enc = this.device.createCommandEncoder();
        if (this.numParticles > 0) {
            enc.copyBufferToBuffer(posBufs[bufIdx], 0, this.posBufs[0], 0, this.numParticles * 8);
            enc.copyBufferToBuffer(velCmatBuffer, 0, this.velCmatBuffer, 0, this.numParticles * 16);
        }
        enc.copyBufferToBuffer(activeBinsBuffer, 0, this.activeBinsBuffer, 0, maxActiveBins * 16);
        enc.copyBufferToBuffer(renderBinBoundsBuffer, 0, this.renderBinBoundsBuffer, 0, maxActiveBins * 8);
        if (growBricks) {
            enc.clearBuffer(this.indirectArgsBufs[0], 0, 4);
            enc.clearBuffer(this.indirectArgsBufs[1], 0, 4);
        }
        this.device.queue.submit([enc.finish()]);

        this.bufIdx = 0;
        this.sortPending = true;
        this.preHistValid = false;

        this._rebuildAllBindGroups();
        this.device.queue.onSubmittedWorkDone().then(() => {
            for (const buf of copiedOld) buf.destroy();
        }).catch(() => {});
    }

    queueCannonBurst(count) {
        const room = Math.max(0, this.particleCapacity - this.targetParticles);
        const add = Math.min(Math.max(0, Math.floor(count)), room) & ~1;
        if (add <= 0) return 0;
        this.targetParticles += add;
        this.cannonPending += add;
        return add;
    }

    uploadDucks(ducksList) {
        this.duckCount = 0;
        this.aliveBabyDucks = ducksList.length ? -1 : 0;
        this.spawnDuckFlock(ducksList);
    }

    spawnDuckFlock(ducksList) {
        const count = ducksList.length;
        if (!count) return;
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
        this.device.queue.writeBuffer(this.duckBuffer, this.duckCount * DUCK_STRIDE_FLOATS * 4, buf);
        this.duckCount += count;
        this.aliveBabyDucks += count;
        this.duckSpawnEpoch++;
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
        this.recycleThreshold = Math.round(this.targetParticles * 0.45);
        this.cannonPending = 0;
        this.cannonCarry = 0;
        this.emitRate = config.emitRate;
        this.recycleRate = config.recycleRate;
        this.numParticles = 0;
        this.initialBurstPending = Math.min(config.initialBurst, this.targetParticles);
        this.motherBounce = 0;
        this.duckReadbackQueued = false;

        const singleSubstep = this.timeScale <= 0.5;
        this.simUniformsFloats[0] = boxSize[0];
        this.simUniformsFloats[1] = boxSize[1];
        this.simUniformsFloats[2] = boxSize[2];
        this.simUniformsFloats[3] = 0;
        this.simUniformsFloats[4] = (singleSubstep ? 2 : 1) * TIMESTEP * this.timeScale;
        this.simUniformsUints[5] = singleSubstep ? 1 : 0;
        this.device.queue.writeBuffer(this.simUniformsBuffer, 0, this.simUniformsBufferData);

        this.needsFullClear = this.bricksDirty;
        this.sortPending = true;
        this.framesSinceSort = 0;
        this.lastUploadedDt = this.simUniformsFloats[4];
        this.lastUploadedSingle = singleSubstep ? 1 : 0;
        this.emitCarry = 0;
        this.recycleCarry = 0;
        this.recyclePhase = 0;
        this.bufIdx = 0;
        this.indPhase = 0;
        this.preHistValid = false;
    }

    execute(commandEncoder, onBeforeComputePass = null, onBeforeEndComputePass = null, onAfterFinalMass = null, profiler = null) {
        const ts = this.timeScale;
        const singleSubstep = ts <= 0.5;
        const simDt = (singleSubstep ? 2 : 1) * TIMESTEP * ts;
        const numSubsteps = singleSubstep ? 1 : 2;
        this.simTime += (1 / 60) * ts;
        this.frameCounter++;

        const oldCount = this.numParticles;
        let addNow = 0;
        let emitMode = 0;
        if (this.initialBurstPending > 0) {
            addNow = this.initialBurstPending;
            this.initialBurstPending = 0;
        } else if (this.cannonPending > 0 && oldCount < this.targetParticles) {
            emitMode = 1;
            this.cannonCarry += this.cannonRate * ts;
            addNow = Math.min(this.cannonPending, this.targetParticles - oldCount, Math.floor(this.cannonCarry));
            this.cannonCarry -= addNow;
            this.cannonPending -= addNow;
            if (this.cannonPending === 0) this.cannonCarry = 0;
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

        const effSortInterval = singleSubstep ? this.sortInterval * 2 : this.sortInterval;
        const scheduledSort = this.sortPending || this.framesSinceSort >= effSortInterval;
        const doSort = scheduledSort || (this.sortInterval === 4 && this.framesSinceSort === effSortInterval / 2);
        const flumeSin = this.flumeSin;
        if (flumeSin !== this._vbarSin) {
            this._vbarSin = flumeSin;
            const v0 = 0.93 * (1.75 + 2.1 * flumeSin);
            const downhillA = 0.34 * flumeSin;
            let vbar = v0;
            if (downhillA > 0) {
                const gam = 0.0237;
                const vt = downhillA / gam;
                let T = 256 / Math.max(v0, 0.5 * vt);
                for (let k = 0; k < 6; k++) {
                    const e = Math.exp(-gam * T);
                    T -= (vt * T + (v0 - vt) * (1 - e) / gam - 256) / (vt + (v0 - vt) * e);
                }
                vbar = Math.min(256 / Math.max(T, 1e-3), 4.2);
            }
            this._vbar = vbar;
        }
        const vbar = this._vbar;
        const activeScale = Math.max(this.particleScale, this.numParticles / 2000000);
        const baseRecycleRate = Math.max(
            this.recycleRate,
            Math.ceil(1.15 * this.numParticles * 0.4 * vbar / 256)
        );
        // Defer steady-state recycling exclusively to doSort frames with bounded per-sort burst cap
        const maxSortBurst = Math.max(Math.round(42000 * activeScale), Math.ceil(baseRecycleRate * effSortInterval * ts));
        if (oldCount >= this.recycleThreshold) {
            this.recycleCarry = Math.min(this.recycleCarry + baseRecycleRate * ts, maxSortBurst);
        }
        let maxRecycle = 0;
        if (scheduledSort && oldCount >= this.recycleThreshold) {
            maxRecycle = Math.min(maxSortBurst, Math.floor(this.recycleCarry));
            this.recycleCarry -= maxRecycle;
        }
        const isSteadyState = (newCount === oldCount);
        const runEmit = !isSteadyState || maxRecycle > 0;
        const sliceStride = isSteadyState ? 2 : 1;

        if (runEmit) {
            this.emitParamsData[0] = oldCount;
            this.emitParamsData[1] = sliceStride;
            this.emitParamsData[2] = isSteadyState ? (this.recyclePhase++) : this.frameCounter;
            this.emitParamsData[3] = maxRecycle;
            this.emitParamsFloats[4] = this.flumeCos;
            this.emitParamsFloats[5] = this.flumeSin;
            this.emitParamsData[6] = emitMode;
            this.device.queue.writeBuffer(this.emitParamsBuffer, 0, this.emitParamsBuf);
        }

        const singleFlag = singleSubstep ? 1 : 0;
        const simChanged = simDt !== this.lastUploadedDt || singleFlag !== this.lastUploadedSingle;
        this.simUniformsUints[3] = this.frameCounter;
        if (simChanged) {
            this.simUniformsFloats[4] = simDt;
            this.simUniformsUints[5] = singleFlag;
            this.device.queue.writeBuffer(this.simUniformsBuffer, 0, this.simUniformsBufferData);
            this.lastUploadedDt = simDt;
            this.lastUploadedSingle = singleFlag;
        } else {
            this.device.queue.writeBuffer(this.simUniformsBuffer, 12, this.simSeedView);
        }

        const duckCount = this.duckCount;
        const duckTick = Math.floor(this.simTime * 60);
        const duckDt = 0.36 * ts;
        const duckBounce = this.motherBounce;
        if (duckCount > 0) {
            commandEncoder.copyBufferToBuffer(this.duckBuffer, 0, this.duckSnapshot, 0, duckCount * DUCK_STRIDE_FLOATS * 4);
            if (duckCount !== this._duckW0 || duckDt !== this._duckW2 || duckBounce !== this._duckW3) {
                this.duckParamsUints[0] = duckCount;
                this.duckParamsUints[1] = duckTick;
                this.duckParamsFloats[2] = duckDt;
                this.duckParamsFloats[3] = duckBounce;
                this.device.queue.writeBuffer(this.duckParamsBuffer, 0, this.duckParamsData);
                this._duckW0 = duckCount;
                this._duckW1 = duckTick;
                this._duckW2 = duckDt;
                this._duckW3 = duckBounce;
            } else if (duckTick !== this._duckW1) {
                this.duckParamsUints[1] = duckTick;
                this.device.queue.writeBuffer(this.duckParamsBuffer, 4, this.duckTickView);
                this._duckW1 = duckTick;
            }
        } else if (this._duckW0 !== 0) {
            this.duckParamsUints[0] = 0;
            this.device.queue.writeBuffer(this.duckParamsBuffer, 0, this.duckCountView);
            this._duckW0 = 0;
        }

        const copyDuckStats = duckCount > 1 && !this.duckReadbackPending && !this.duckReadbackQueued && (this.frameCounter % 12 === 0);

        const usePreHist = doSort && isSteadyState && this.preHistValid
            && this.preHistBufIdx === this.bufIdx
            && this.preHistCount === newCount
            && this.preHistCos === this.flumeCos
            && this.preHistSin === this.flumeSin;
        const nextFramesSinceSort = doSort ? 1 : (this.framesSinceSort + 1);
        const runG2PHist = this.usingG2PHist && !doSort && isSteadyState
            && this.numParticles === this.targetParticles
            && (nextFramesSinceSort >= effSortInterval || (this.sortInterval === 4 && nextFramesSinceSort === effSortInterval / 2));

        if (this.needsFullClear) {
            commandEncoder.clearBuffer(this.cellMassBuffer, 0, (BRICK_MAP_WORDS + BRICK_MAX_POOL + 4) * 4);
            commandEncoder.clearBuffer(this.cellVelF16Buffer, 0, BRICK_MAP_WORDS * 4);
            commandEncoder.clearBuffer(this.indirectArgsBufs[0], 0, 4);
            commandEncoder.clearBuffer(this.indirectArgsBufs[1], 0, 4);
            this.needsFullClear = false;
        }
        if (runEmit) {
            commandEncoder.clearBuffer(this.recycleCounterBuffer, 0, 4);
        }
        if ((doSort && !usePreHist) || runG2PHist) {
            commandEncoder.clearBuffer(this.b6CountsBuffer, 0, this.numB6 * 4);
        }
        if (runG2PHist) {
            commandEncoder.clearBuffer(this.recycleBinsBuffer, 0, 4);
        }
        if (copyDuckStats) {
            commandEncoder.clearBuffer(this.duckStatsBuffer, 0, 4);
        }
        let visCarry = null;
        if (onBeforeComputePass) {
            visCarry = onBeforeComputePass(commandEncoder, this.numParticles, doSort);
        }
        const carryFlag = (doSort && visCarry?.carryVis) ? 1 : 0;
        if (doSort && (this.sortParamsData[0] !== this.numParticles || this.sortParamsData[3] !== carryFlag)) {
            this.sortParamsData[0] = this.numParticles;
            this.sortParamsData[3] = carryFlag;
            this.device.queue.writeBuffer(this.sortParamsBuffer, 0, this.sortParamsData);
        }

        // Single Mega Compute Pass: fused emit+sort + Bit-Exact Half-G2P2G 2-substep MPM + ducks + Hi-Z cull
        let computePass = profiler
            ? profiler.beginCompute(commandEncoder, profiler.splitPasses ? (doSort ? 'sort' : 'clearGrid_0') : 'megaCompute')
            : commandEncoder.beginComputePass();

        const pWgX = Math.min(particleGroups, 32768);
        const pWgY = Math.ceil(particleGroups / 32768);
        if (doSort) {
            if (usePreHist) {
                if (runEmit) {
                    computePass.setPipeline(this.recycleFixupPipeline);
                    computePass.setBindGroup(0, this.recycleFixupBindGroups[this.bufIdx]);
                    computePass.dispatchWorkgroupsIndirect(this.recycleBinsBuffer, 0);
                }
            } else if (runEmit) {
                computePass.setPipeline(this.emitHistPipeline);
                computePass.setBindGroup(0, this.emitHistBindGroups[this.bufIdx]);
                computePass.dispatchWorkgroups(pWgX, pWgY, 1);
            } else {
                computePass.setPipeline(this.histPipeline);
                computePass.setBindGroup(0, this.histBindGroups[this.bufIdx]);
                computePass.dispatchWorkgroups(pWgX, pWgY, 1);
            }
            computePass.setPipeline(this.scanBlocksPipeline);
            computePass.setBindGroup(0, this.scanBlocksBindGroup);
            computePass.dispatchWorkgroups(this.numB6Groups);
            computePass.setPipeline(this.finalizeBinsPipeline);
            computePass.setBindGroup(0, this.finalizeBinsBindGroup);
            computePass.dispatchWorkgroups(this.numB6Groups);
            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, 'sort_scatter');
            computePass.setPipeline(this.scatterPipeline);
            const visInIdx = visCarry?.visInIdx ?? 0;
            computePass.setBindGroup(0, this.scatterBindGroups[this.bufIdx][visInIdx]);
            computePass.dispatchWorkgroups(pWgX, pWgY, 1);

            this.bufIdx ^= 1;
            this.sortPending = false;
            if (scheduledSort) this.framesSinceSort = 0;
        }
        this.framesSinceSort++;
        this.preHistValid = false;

        const bi = this.bufIdx;
        for (let i = 0; i < numSubsteps; i++) {
            const curInd = this.indPhase;
            this.indPhase ^= 1;
            const isLast = (i === numSubsteps - 1);
            const isFreshSorted = doSort && (i === 0);

            if (profiler && (doSort || i > 0)) computePass = profiler.nextCompute(commandEncoder, computePass, i === 0 ? 'clearGrid_0' : 'clearGrid_1');
            computePass.setPipeline(this.clearMapPipeline);
            computePass.setBindGroup(0, this.clearMapBindGroups[curInd]);
            computePass.dispatchWorkgroups(64);

            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, i === 0 ? 'allocBricks_0' : 'allocBricks_1');
            if (isFreshSorted) {
                computePass.setPipeline(this.allocBricksSub0Pipeline);
                computePass.setBindGroup(0, this.allocBricksSub0BindGroups[curInd]);
                computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 16);
            } else {
                computePass.setPipeline(this.allocBricksSub1Pipeline);
                computePass.setBindGroup(0, this.allocBricksSub1BindGroups[curInd]);
                computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 16);
            }

            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, isFreshSorted ? 'p2g_1_sub0' : (i === 0 ? 'p2g_1_sub1_0' : 'p2g_1_sub1_1'));
            if (isFreshSorted) {
                computePass.setPipeline(this.p2g1Sub0Pipeline);
                computePass.setBindGroup(0, this.p2g1Sub0BindGroups[bi]);
            } else {
                computePass.setPipeline(this.p2g1Sub1Pipeline);
                computePass.setBindGroup(0, this.p2g1Sub1BindGroups[bi]);
            }
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);

            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, isFreshSorted ? 'p2g_2_sub0' : (i === 0 ? 'p2g_2_sub1_0' : 'p2g_2_sub1_1'));
            if (isFreshSorted) {
                computePass.setPipeline(this.p2g2Sub0Pipeline);
                computePass.setBindGroup(0, this.p2g2Sub0BindGroups[bi]);
            } else {
                computePass.setPipeline(this.p2g2Sub1Pipeline);
                computePass.setBindGroup(0, this.p2g2Sub1BindGroups[bi]);
            }
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);

            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, i === 0 ? 'updateGrid_0' : 'updateGrid_1');
            if (singleSubstep) {
                if (!this.updateGridSlowPipeline) this._ensureUpdateGridSlow();
                computePass.setPipeline(this.updateGridSlowPipeline);
                computePass.setBindGroup(0, this.updateGridSlowBindGroup);
            } else {
                computePass.setPipeline(this.updateGridPipeline);
                computePass.setBindGroup(0, this.updateGridBindGroup);
            }
            computePass.dispatchWorkgroupsIndirect(this.indirectArgsBufs[curInd], 0);

            if (isLast && duckCount > 0) {
                if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, 'ducks');
                computePass.setPipeline(this.ducksPipeline);
                computePass.setBindGroup(0, this.ducksBindGroup);
                computePass.dispatchWorkgroups(duckCount);
            }

            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, isFreshSorted ? 'g2p_sub0' : (isLast && runG2PHist ? 'g2p_sub1_hist' : (i === 0 ? 'g2p_sub1_0' : 'g2p_sub1_1')));
            if (isFreshSorted) {
                computePass.setPipeline(this.g2pSub0Pipeline);
                computePass.setBindGroup(0, this.g2pSub0BindGroups[bi]);
            } else if (isLast && runG2PHist) {
                computePass.setPipeline(this.g2pSub1HistPipeline);
                computePass.setBindGroup(0, this.g2pSub1HistBindGroups[bi]);
                this.preHistValid = true;
                this.preHistBufIdx = bi;
                this.preHistCount = this.numParticles;
                this.preHistCos = this.flumeCos;
                this.preHistSin = this.flumeSin;
            } else if (!isLast) {
                computePass.setPipeline(this.g2pSub1MidPipeline);
                computePass.setBindGroup(0, this.g2pSub1MidBindGroups[bi]);
            } else {
                computePass.setPipeline(this.g2pSub1Pipeline);
                computePass.setBindGroup(0, this.g2pSub1BindGroups[bi]);
            }
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);
        }
        this.bricksDirty = true;

        if (onAfterFinalMass) {
            onAfterFinalMass(computePass);
        }

        if (onBeforeEndComputePass) {
            const ret = onBeforeEndComputePass(computePass, this.numParticles, bi, commandEncoder, profiler);
            if (ret) computePass = ret;
        }

        computePass.end();

        if (copyDuckStats) {
            commandEncoder.copyBufferToBuffer(this.duckStatsBuffer, 0, this.duckStatsReadbackBuffer, 0, 4);
            this.duckReadbackQueued = true;
            this.duckReadbackEpoch = this.duckSpawnEpoch;
        }
    }
}
