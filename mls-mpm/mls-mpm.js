import { numParticlesMax, FIXED_POINT_MULTIPLIER } from '../common.js?v=20261216b';
import { DUCK_STRIDE_FLOATS } from '../scenes.js?v=20261216b';

const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);
function f32ToF16Bits(x) {
    if (!(x > 0)) return 0;
    _f32[0] = x;
    const u = _u32[0];
    const e = ((u >>> 23) & 0xff) - 112;
    if (e >= 31) return 0x7bff;
    if (e <= 0) return Math.round(((u & 0x7fffff) | 0x800000) * Math.pow(2, e - 14));
    const r = (e << 10) | ((u >>> 13) & 0x3ff);
    const rem = u & 0x1fff;
    return Math.min(0x7bff, r + (rem > 0x1000 || (rem === 0x1000 && (r & 1)) ? 1 : 0));
}

export class MLSMPMSimulator {
    constructor(posBuffer, velCmatBuffer, obstacleBuffer, duckBuffer, renderDiameter, device, boxWidth, boxHeight, boxDepth, particleCapacity = numParticlesMax, gpuCaps = null, opts = null) {
        this.device = device;
        this.gpuCaps = gpuCaps || { subgroups: false, subgroupsMax32: false, subgroupsScan256: false, f16: false, transientAttachment: 0 };
        this.alpine = !!opts?.alpine;
        this.particleCapacity = Math.min(numParticlesMax, Math.max(1, particleCapacity));
        this.packedPositions = opts?.packedPositions !== false;
        if (!this.packedPositions && posBuffer.size < 16 * this.particleCapacity) {
            console.warn(`pos buffer (${posBuffer.size} B) too small for 16 B positions, using packed 8 B positions`);
            this.packedPositions = true;
        }
        this.posStride = this.packedPositions ? 8 : 16;
        this.boxWidth = Math.trunc(boxWidth);
        this.boxHeight = Math.trunc(boxHeight);
        this.boxDepth = Math.trunc(boxDepth);
        this.blocksX = Math.ceil(this.boxWidth / 8);
        this.blocksY = Math.ceil(this.boxHeight / 8);
        this.blocksZ = Math.ceil(this.boxDepth / 8);
        this.totalBlocks = this.blocksX * this.blocksY * this.blocksZ;
        this.brickMaxPoolCap = 24576;
        this.brickMapWords = 35964;
        if (this.totalBlocks > this.brickMapWords) {
            throw new Error(`totalBlocks (${this.totalBlocks}) exceeds ${this.brickMapWords} brick map capacity`);
        }
        this.brickMassHeaderWords = this.brickMapWords + this.brickMaxPoolCap + 4;
        this.brickMassMetaOffset = (this.brickMapWords + this.brickMaxPoolCap) * 4;
        this.brickPoolCap = this._chooseBrickPoolCap(this.particleCapacity);
        this._updateBrickByteSizes();
        this.b6X = Math.ceil(this.boxWidth / 6);
        this.b6Y = Math.ceil(this.boxHeight / 6);
        this.b6Z = Math.ceil(this.boxDepth / 6);
        this.sbX = Math.ceil(this.b6X / 4);
        this.sbY = Math.ceil(this.b6Y / 4);
        this.sbZ = Math.ceil(this.b6Z / 4);
        this.numB6 = this.sbX * this.sbY * this.sbZ * 64;
        this.numB6Groups = Math.ceil(this.numB6 / 1024);
        this.heavyBinThreshold = 512;
        const reqMaxChunk = opts?.maxChunkParticles;
        this.p2g2Run = [0, 8, 16, 32].includes(opts?.p2g2Run) ? opts.p2g2Run : 0;
        this.maxChunkParticles = (reqMaxChunk === 1024 || reqMaxChunk === 2048 || (reqMaxChunk === 4096 && !this.p2g2Run))
            ? reqMaxChunk
            : (this.particleCapacity >= 4000000 ? (this.p2g2Run ? 2048 : 4096) : 1024);
        this.p2g1Wg = (!this.p2g2Run && opts?.p2g1Wg === 128) ? 128 : 256;
        this.p2g1Sparse = 16;
        this.p2g1PackPerm = !this.p2g2Run;
        this.p2g2QuadScatter = (typeof opts?.p2g2Quad === 'boolean')
            ? opts.p2g2Quad
            : true;
        const reqP2G2Wg = opts?.p2g2Wg;
        this.p2g2Wg = (reqP2G2Wg === 128 || reqP2G2Wg === 256) ? reqP2G2Wg : 128;
        this.maxActiveBins = this.numB6 + Math.ceil(this.particleCapacity / this.maxChunkParticles) + 1024;
        if (this.numB6Groups > 1024) {
            throw new Error(`numB6Groups (${this.numB6Groups}) exceeds 1024 scan limit`);
        }
        this.max_x_grids = this.boxWidth;
        this.max_y_grids = this.boxHeight;
        this.max_z_grids = this.boxDepth;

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
        this.posBuffer = posBuffer;
        this.velCmatBuffer = velCmatBuffer;
        this.obstacleBuffer = obstacleBuffer;
        this.duckBuffer = duckBuffer;

        this.simUniformsBufferData = new ArrayBuffer(32);
        this.simUniformsFloats = new Float32Array(this.simUniformsBufferData);
        this.simUniformsUints = new Uint32Array(this.simUniformsBufferData);
        this.simSeedView = this.simUniformsUints.subarray(3, 4);
        this.sortParamsData = new Uint32Array(4);
        this.emitParamsBuf = new ArrayBuffer(32);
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

        this.lastSortedCount = -1;
        this.lastUploadedParticles = -1;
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
        this.wasSingleSubstep = false;
        this.needsFullClear = true;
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
    }

    _chooseBrickPoolCap(capacity) {
        const maxSingleBuf = Math.min(this.device.limits.maxBufferSize, this.device.limits.maxStorageBufferBindingSize);
        if (capacity >= 8000000 && maxSingleBuf >= 24576 * 512 * 12) return 24576;
        if (capacity > 3000000 && maxSingleBuf >= 16384 * 512 * 12) return 16384;
        return 10240;
    }

    // cellVelF16Buffer payload doubles as SortPidScratch.pid (scatter -> p2g_2_sub0) when positions are packed
    _updateBrickByteSizes(capacity = this.particleCapacity) {
        const payloadBytes = this.brickPoolCap * 512 * 8;
        const pidBytes = this.packedPositions ? 4 * capacity : 0;
        if (pidBytes > payloadBytes) {
            console.warn(`sort pid scratch (${pidBytes} B) exceeds brick vel f16 payload (${payloadBytes} B), enlarging`);
        }
        this.brickMassBytes = (this.brickMassHeaderWords + this.brickPoolCap * 512) * 4;
        this.brickVelBytes = this.brickPoolCap * 512 * 12;
        this.brickVelF16Bytes = this.brickMapWords * 4 + Math.max(payloadBytes, pidBytes);
    }

    async initialize() {
        const v = '20261220';
        const useSortSubgroups = !!(this.gpuCaps.subgroups && this.gpuCaps.subgroupsScan256);
        const useMaskSubgroups = !!this.gpuCaps.subgroups;
        const [sceneSource, emitSrc, sortB6, sortB6Sg, clearGrid, allocBricksSrc, p2g_1, p2g_2, updateGrid, g2p, ducksSrc] = await Promise.all([
            fetch(`mls-mpm/sceneSdf.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/emit.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/sortB6.wgsl?v=${v}`).then(r => r.text()),
            useSortSubgroups ? fetch(`mls-mpm/sortB6_subgroups.wgsl?v=${v}`).then(r => r.text()) : Promise.resolve(null),
            fetch(`mls-mpm/clearGrid.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/allocBricks.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/p2g_1.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/p2g_2.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/updateGrid.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/g2p.wgsl?v=${v}`).then(r => r.text()),
            fetch(`mls-mpm/ducks.wgsl?v=${v}`).then(r => r.text()),
        ]);

        const sceneSdf = `const ALPINE = ${this.alpine};\n` + sceneSource;
        const blockRe = (name) => new RegExp(`/\\*${name}\\*/[\\s\\S]*?/\\*END_${name}\\*/`, 'g');
        const markerRe = /\/\*(?:END_)?[A-Z][A-Z0-9_]*\*\//g;
        const finalize = (code) => code.replace(markerRe, '');

        // 64-bit pos_buf: 18/18/19-bit 1/1024 fixed-point xyz + 9-bit speed, stochastically rounded (bit-identical to render/*)
        const posPackFns = `
fn packQ(q: vec3<u32>, speed9: u32) -> vec2<u32> {
    return vec2<u32>(
        (q.x & 0x3FFFFu) | ((q.y & 0x3FFFu) << 18u),
        ((q.y >> 14u) & 15u) | ((q.z & 0x7FFFFu) << 4u) | ((speed9 & 511u) << 23u)
    );
}
fn unpackQ(p: vec2<u32>) -> vec3<u32> {
    return vec3<u32>(
        p.x & 0x3FFFFu,
        (p.x >> 18u) | ((p.y & 15u) << 14u),
        (p.y >> 4u) & 0x7FFFFu
    );
}
fn unpackPos(p: vec2<u32>) -> vec3f {
    return vec3f(unpackQ(p)) * (1.0 / 1024.0);
}
fn unpackSpeed9(p: vec2<u32>) -> u32 {
    return p.y >> 23u;
}
fn encodeSpeed9(speed: f32) -> u32 {
    return u32(clamp(round(speed * 89.25), 0.0, 511.0));
}
fn posHash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn quantizePos(position: vec3f, pid: u32, seed: u32) -> vec3<u32> {
    let t = clamp(position * 1024.0, vec3f(0.0), vec3f(262143.0, 262143.0, 524287.0));
    let lo = floor(t);
    let frac = t - lo;
    let r = posHash((pid * 0x9e3779b9u) ^ seed);
    let u = vec3f(f32(r & 0x3FFu), f32((r >> 10u) & 0x3FFu), f32((r >> 20u) & 0x3FFu)) * (1.0 / 1024.0);
    return min(vec3<u32>(lo) + select(vec3<u32>(0u), vec3<u32>(1u), u < frac), vec3<u32>(262143u, 262143u, 524287u));
}`;
        const sortLegacyFns = (sg) => `
alias PosRaw = vec4f;
${sg
        ? 'fn rawBinCoord(raw: PosRaw) -> vec3<u32> { return binCoordOf(raw.xyz); }\nfn rawBinId(raw: PosRaw) -> u32 { return binIdFromCoord(rawBinCoord(raw)); }'
        : 'fn rawBinCoord(raw: PosRaw) -> vec3<u32> { return binCoordOf(raw.xyz); }'}
fn loadOutPos(p: u32) -> vec3f { return pos_out[p].xyz; }
fn storeEmitPos(idx: u32, pos: vec3f, v_len: f32) -> vec3f {
    pos_out[idx] = vec4f(pos, v_len);
    return pos;
}
fn scatterWrite(dst: u32, pid: u32, raw: PosRaw) {
    pos_out[dst] = vec4f(raw.xyz, f32(pid));
}`;
        const legacyPos = {
            emit: {
                POS_DECL: '@group(0) @binding(0) var<storage, read_write> pos_buf: array<vec4f>;',
                POS_FNS: `
fn loadPos(p: u32) -> vec3f { return pos_buf[p].xyz; }
fn storeEmitPos(idx: u32, pos: vec3f, v_len: f32) { pos_buf[idx] = vec4f(pos, v_len); }`,
            },
            sort: {
                POS_DECL: `
@group(0) @binding(0) var<storage, read> pos_in: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> pos_out: array<vec4f>;`,
                POS_FNS: sortLegacyFns(false),
            },
            sortSg: {
                POS_DECL: `
@group(0) @binding(0) var<storage, read> pos_in: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> pos_out: array<vec4f>;`,
                POS_FNS: sortLegacyFns(true),
            },
            p2g1: {
                POS_DECL: '@group(0) @binding(0) var<storage, read> pos_buf: array<vec4f>;',
                POS_FNS: `
fn loadCell(p: u32) -> vec3i { return vec3i(floor(pos_buf[p].xyz)); }
fn loadCD(p: u32) -> PosCD {
    let pos = pos_buf[p].xyz;
    let cell = floor(pos);
    return PosCD(vec3i(cell), P1V3(pos - (cell + 0.5)));
}
fn loadD(p: u32) -> P1V3 {
    let pos = pos_buf[p].xyz;
    return P1V3(pos - (floor(pos) + 0.5));
}
fn loadRunD(p: u32, c05: vec3f) -> vec3f { return pos_buf[p].xyz - c05; }`,
            },
            p2g2: {
                POS_DECL: '@group(0) @binding(0) var<storage, read> pos_buf: array<vec4f>;',
                POS_FNS: `
fn loadPos(p: u32) -> vec3f { return pos_buf[p].xyz; }
fn loadPosPid(p: u32) -> PosPid {
    let pv = pos_buf[p];
    return PosPid(pv.xyz, u32(pv.w));
}
fn loadCellFrac(p: u32) -> CellFrac {
    let pos = pos_buf[p].xyz;
    let cell = floor(pos);
    return CellFrac(vec3i(cell), P2V3(pos - cell));
}
fn loadFrac(p: u32, cf: CellFrac) -> P2V3 {
    return P2V3(pos_buf[p].xyz - vec3f(cf.cell));
}
fn loadSub0Pid(p: u32) -> u32 { return u32(pos_buf[p].w); }`,
            },
            g2p: {
                POS_DECL: '@group(0) @binding(0) var<storage, read_write> pos_buf: array<vec4f>;',
                POS_FNS: `
alias PosRaw = vec4f;
struct PosCellD {
    pos: vec3f,
    cell: vec3i,
    d: vec3f,
}
fn unpackPosCellD(raw: PosRaw) -> PosCellD {
    let cell = floor(raw.xyz);
    return PosCellD(raw.xyz, vec3i(cell), raw.xyz - (cell + 0.5));
}
fn substepSeed(substep_bit: u32) -> u32 { return substep_bit; }
fn storeParticlePos(p: u32, raw: PosRaw, position: vec3f, velocity: vec3f, speed_w: bool, q_seed: u32) -> vec3u {
    var pos_w = 0.0;
    if (speed_w) { pos_w = length(velocity); }
    pos_buf[p] = vec4f(position, pos_w);
    return vec3u(vec3i(floor(position)));
}`,
            },
        };
        const posBlocks = (src, kind) => {
            if (this.packedPositions) return src.replace(blockRe('POS_PACK_FNS'), posPackFns);
            let out = src.replace(blockRe('POS_PACK_FNS'), '');
            for (const [name, code] of Object.entries(legacyPos[kind])) out = out.replace(blockRe(name), code);
            return out;
        };

        const emitModule = this.device.createShaderModule({ label: 'emit', code: finalize(posBlocks(emitSrc, 'emit')) });
        const clearGridModule = this.device.createShaderModule({ label: 'clearGrid', code: clearGrid });
        const allocBricksModule = this.device.createShaderModule({ label: 'allocBricks', code: allocBricksSrc });
        const updateGridModule = this.device.createShaderModule({ label: 'updateGrid', code: sceneSdf + '\n' + updateGrid });
        const ducksModule = this.device.createShaderModule({ label: 'ducks', code: sceneSdf + '\n' + ducksSrc });

        const particleScale = this.particleCapacity / 2000000;
        const particleMass = this.alpine ? 0.5 : 1.0 / particleScale;
        const fp = particleMass > 1.0 ? Math.max(4096, Math.floor(FIXED_POINT_MULTIPLIER / particleMass)) : FIXED_POINT_MULTIPLIER;
        this.particleScale = particleScale;
        this.particleMass = particleMass;
        const constants = {
            stiffness: this.alpine ? 4.5 : 3.0,
            restDensity: 4.0,
            dynamic_viscosity: 0.1,
            dt: 0.20,
            fixed_point_multiplier: fp,
        };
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
            fixed_point_multiplier: fp,
            fp_momentum: fp * particleMass,
            stiffness: constants.stiffness,
            rest_density: constants.restDensity,
            dynamic_viscosity: constants.dynamic_viscosity,
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            blocks_x: this.blocksX,
            blocks_y: this.blocksY,
            blocks_z: this.blocksZ,
        };
        if (!this.p2g2Run) p2g2Constants.p2g2_quad_scatter = this.p2g2QuadScatter ? 1 : 0;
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
            dt: constants.dt,
            inv_fixed_point_multiplier: 1.0 / fp,
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            max_x: this.boxWidth - 3,
            max_y: this.boxHeight - 3,
            max_z: this.boxDepth - 3,
        };

        const compileSort = async (code, label, withFixup = false) => {
            const mod = this.device.createShaderModule({ label, code: finalize(code) });
            return Promise.all([
                this.device.createComputePipelineAsync({ label: `${label} emit_histogram`, layout: 'auto', compute: { module: mod, entryPoint: 'emit_histogram', constants: sortConstants } }),
                this.device.createComputePipelineAsync({ label: `${label} histogram`, layout: 'auto', compute: { module: mod, entryPoint: 'histogram', constants: sortConstants } }),
                this.device.createComputePipelineAsync({ label: `${label} scan_blocks`, layout: 'auto', compute: { module: mod, entryPoint: 'scan_blocks', constants: scanBlocksConstants } }),
                this.device.createComputePipelineAsync({ label: `${label} finalize_bins`, layout: 'auto', compute: { module: mod, entryPoint: 'finalize_bins', constants: finalizeConstants } }),
                this.device.createComputePipelineAsync({ label: `${label} scatter`, layout: 'auto', compute: { module: mod, entryPoint: 'scatter', constants: sortConstants } }),
                withFixup
                    ? this.device.createComputePipelineAsync({ label: `${label} emit_histogram_fixup`, layout: 'auto', compute: { module: mod, entryPoint: 'recycle_fixup', constants: sortConstants } })
                    : Promise.resolve(null),
            ]);
        };

        const compileP2G1 = async (code, label) => {
            const mod0 = this.device.createShaderModule({ label: `${label}_sub0`, code: finalize(code.replace(blockRe('P2G1_SUB1'), '')) });
            const mod1 = this.device.createShaderModule({ label: `${label}_sub1`, code: finalize(code.replace(blockRe('P2G1_SUB0'), '')) });
            return Promise.all([
                this.device.createComputePipelineAsync({ label: `${label} sub0`, layout: 'auto', compute: { module: mod0, entryPoint: 'p2g_1_sub0', constants: p2g1Constants } }),
                this.device.createComputePipelineAsync({ label: `${label} sub1`, layout: 'auto', compute: { module: mod1, entryPoint: 'p2g_1_sub1', constants: p2g1Constants } }),
            ]);
        };

        const compileP2G2 = async (sub0Code, sub1Code, label) => {
            const mod0 = this.device.createShaderModule({ label: `${label}_sub0`, code: finalize(sub0Code) });
            const mod1 = this.device.createShaderModule({ label: `${label}_sub1`, code: finalize(sub1Code) });
            return Promise.all([
                this.device.createComputePipelineAsync({ label: `${label} sub0`, layout: 'auto', compute: { module: mod0, entryPoint: 'p2g_2_sub0', constants: p2g2Constants } }),
                this.device.createComputePipelineAsync({ label: `${label} sub1`, layout: 'auto', compute: { module: mod1, entryPoint: 'p2g_2_sub1', constants: p2g2Constants } }),
            ]);
        };

        const compileG2P = async (sub0Code, sub1Code, label, withHist = false) => {
            const sub0Mod = this.device.createShaderModule({ label: `${label}_sub0`, code: finalize(sub0Code) });
            const sub1Mod = this.device.createShaderModule({ label: `${label}_sub1`, code: finalize(sub1Code) });
            return Promise.all([
                this.device.createComputePipelineAsync({ label: `${label} g2p_sub0`, layout: 'auto', compute: { module: sub0Mod, entryPoint: 'g2p_sub0', constants: g2pSub1Constants } }),
                this.device.createComputePipelineAsync({ label: `${label} g2p_sub1`, layout: 'auto', compute: { module: sub1Mod, entryPoint: 'g2p_sub1', constants: { ...g2pSub1Constants, write_speed_sub1: 1 } } }),
                this.device.createComputePipelineAsync({ label: `${label} g2p_sub1_mid`, layout: 'auto', compute: { module: sub1Mod, entryPoint: 'g2p_sub1', constants: { ...g2pSub1Constants, write_speed_sub1: 0 } } }),
                withHist
                    ? this.device.createComputePipelineAsync({ label: `${label} g2p_sub1_hist`, layout: 'auto', compute: { module: sub1Mod, entryPoint: 'g2p_sub1_hist', constants: g2pHistConstants } })
                    : Promise.resolve(null),
            ]);
        };

        let sortPipes = null;
        this.usingSortSubgroups = false;
        if (sortB6Sg) {
            this.device.pushErrorScope('validation');
            try {
                const candidate = await compileSort(posBlocks(sortB6Sg, 'sortSg'), 'sortB6_sg', true);
                const err = await this.device.popErrorScope();
                if (!err) {
                    sortPipes = candidate;
                    this.usingSortSubgroups = true;
                } else {
                    console.warn('sortB6 subgroups validation fallback:', err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn('sortB6 subgroups fallback:', e);
            }
        }

        const selectP2G = src => src.replace(blockRe(this.p2g2Run ? 'QUAD' : 'RUN'), '');
        const p2g1MaxIters = Math.ceil(this.maxChunkParticles / this.p2g1Wg);
        const makeKeyCode = (nRegs, perReg, shiftMul, mask, varName = 'key') => {
            const decl = Array.from({ length: nRegs }, (_, i) => `var keys${i} = 0u;`).join('\n    ');
            if (nRegs === 1) {
                return {
                    decl,
                    pack: `keys0 |= ${varName} << ${shiftMul === 8 ? '(it << 3u)' : '(it * 10u)'};`,
                    unpack: `${varName} = (keys0 >> ${shiftMul === 8 ? '(it << 3u)' : '(it * 10u)'}) & ${mask}u;`,
                };
            }
            const shiftExpr = (off) => shiftMul === 8
                ? (off ? `((it - ${off}u) << 3u)` : '(it << 3u)')
                : (off ? `((it - ${off}u) * 10u)` : '(it * 10u)');
            let pack = '';
            let unpack = '';
            for (let i = 0; i < nRegs; i++) {
                const lo = i * perReg;
                const hi = (i + 1) * perReg;
                const kw = i === 0 ? 'if' : (i === nRegs - 1 ? 'else' : 'else if');
                const cond = i === nRegs - 1 ? '' : ` (it < ${hi}u)`;
                pack += `${kw}${cond} { keys${i} |= ${varName} << ${shiftExpr(lo)}; } `;
                unpack += `${kw}${cond} { ${varName} = (keys${i} >> ${shiftExpr(lo)}) & ${mask}u; } `;
            }
            return { decl, pack, unpack };
        };
        const sub0Keys = makeKeyCode(Math.ceil(p2g1MaxIters / 4), 4, 8, 255);
        const packedPermCode = `
var<workgroup> s_perm: array<atomic<u32>, ${this.maxChunkParticles >> 1}>;
fn permStore(slot: u32, p: u32, start: u32) {
    atomicOr(&s_perm[slot >> 1u], (p - start) << ((slot & 1u) << 4u));
}
fn permLoad(idx: u32, start: u32) -> u32 {
    let w = atomicLoad(&s_perm[idx >> 1u]);
    return start + select(w & 0xFFFFu, w >> 16u, (idx & 1u) != 0u);
}
fn permLoad2(idx: u32, start: u32) -> vec2u {
    let w = atomicLoad(&s_perm[idx >> 1u]);
    return vec2u(start + (w & 0xFFFFu), start + (w >> 16u));
}
fn permFlush(start: u32, count: u32, n_words: u32, lid: u32) {
    for (var i = lid; i < n_words; i += P2G1_WG) {
        group_perm[start + i] = atomicLoad(&s_perm[i]);
    }
}`;
        let p2g1Base = posBlocks(selectP2G(p2g_1), 'p2g1')
            .replace(blockRe('P2G1_WG'), (m) => m.includes('256u') ? `${this.p2g1Wg}u` : String(this.p2g1Wg))
            .replace(blockRe('P2G1_SPARSE'), `${this.p2g1Sparse}u`)
            .replace(blockRe('P2G1_MAX_CHUNK'), String(this.maxChunkParticles))
            .replace(blockRe('P2G1_SUB0_KEYS_DECL'), this.maxChunkParticles >= 4096 ? '' : sub0Keys.decl)
            .replace(blockRe('P2G1_SUB0_KEYS_PACK'), this.maxChunkParticles >= 4096 ? '' : sub0Keys.pack)
            .replace(blockRe('P2G1_SUB0_KEYS_UNPACK'), this.maxChunkParticles >= 4096 ? 'key = cellKey8(loadCell(p), o);' : sub0Keys.unpack)
            .replace(blockRe('P2G1_SUB1_KEYS_DECL'), '')
            .replace(blockRe('P2G1_SUB1_KEYS_PACK'), '')
            .replace(blockRe('P2G1_SUB1_KEYS_UNPACK'), 'key = cellKey10(loadCell(p), o);');
        if (this.p2g1PackPerm) {
            p2g1Base = p2g1Base.replace(blockRe('P2G1_PERM'), packedPermCode);
        }
        if (!this.p2g1Sparse) {
            p2g1Base = p2g1Base
                .replace(blockRe('P2G1_SUB0_SPARSE'), '')
                .replace(blockRe('P2G1_SUB1_SPARSE'), '');
        }
        const clearCellCounts = src => src
            .replace(blockRe('P2G1_SUB0_CLEAR'), '216u')
            .replace(blockRe('P2G1_SUB1_CLEAR'), '512u');
        if (this.p2g2Run) {
            p2g1Base = clearCellCounts(p2g1Base).replace(blockRe('RUN_SHIFT'), Math.log2(this.p2g2Run) + 'u');
        }
        const f2iFactor = (this.p2g2Run || (this.p2g2QuadScatter ? 4 : 2)) * 0.422 * fp * particleMass;
        const useF2iFast = f2iFactor < 8380000;
        const convert = useF2iFast
            ? 'bitcast<i32>(x + 8388608.0) - 0x4B000000'
            : 'i32(round(x))';
        p2g1Base = p2g1Base.replace(blockRe('P2G1_F2I'), `fn f2i(x: f32) -> i32 { return ${convert}; }`);
        const p2g1F16Scale = `
fn scaleZ(z: P1V3) -> P1V3 { return z; }
fn f2iS(x: P1T) -> i32 { return ${useF2iFast ? 'bitcast<i32>(fma(f32(x), fixed_point_multiplier, 8388608.0)) - 0x4B000000' : 'i32(round(f32(x) * fixed_point_multiplier))'}; }
fn toF32Scaled(k: P1V3) -> vec3f { return vec3f(k) * fixed_point_multiplier; }`;
        const runSgScan = `
fn scanRuns(sg_id: u32, num_sg: u32, sg_lid: u32, sg_size: u32, value: u32) -> vec2u {
    let local = subgroupExclusiveAdd(value);
    if (sg_lid == sg_size - 1u) { s_sg[sg_id] = local + value; }
    workgroupBarrier();
    let total = select(0u, s_sg[min(sg_lid, 15u)], sg_lid < num_sg);
    let base = subgroupAdd(select(0u, total, sg_lid < sg_id));
    return vec2u(base + local, subgroupAdd(total));
}`;
        const p2g1SgScanSub0 = this.p2g1Wg === 128 ? `
    let k2 = 2u * lid;
    let c0 = select(0u, u32(atomicLoad(&s_mass8[min(k2, 215u)])), k2 < 216u);
    let c1 = select(0u, u32(atomicLoad(&s_mass8[min(k2 + 1u, 215u)])), k2 + 1u < 216u);
    let qps0 = ((c0 >> 2u) << 20u) | (((c0 >> 1u) & 1u) << 10u) | (c0 & 1u);
    let qps1 = ((c1 >> 2u) << 20u) | (((c1 >> 1u) & 1u) << 10u) | (c1 & 1u);
    let qps = qps0 + qps1;
    let lane_excl = subgroupExclusiveAdd(qps);
    if (sg_lid == sg_size - 1u) { s_sg[sg_id] = lane_excl + qps; }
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
    if (k2 < 216u) {
        s_base8[k2] = base0;
        atomicStore(&s_mass8[k2], i32((c0 & 3u) << 16u));
    }
    if (k2 + 1u < 216u) {
        s_base8[k2 + 1u] = base0 + qps0;
        atomicStore(&s_mass8[k2 + 1u], i32((c1 & 3u) << 16u));
    }
    workgroupBarrier();` : `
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
        const p2g1SgScanSub1 = this.p2g1Wg === 128 ? `
    let k4 = 4u * lid;
    let c0 = u32(atomicLoad(&s_mass10[k4]));
    let c1 = u32(atomicLoad(&s_mass10[k4 + 1u]));
    let c2 = u32(atomicLoad(&s_mass10[k4 + 2u]));
    let c3 = u32(atomicLoad(&s_mass10[k4 + 3u]));
    let qps0 = ((c0 >> 2u) << 20u) | (((c0 >> 1u) & 1u) << 10u) | (c0 & 1u);
    let qps1 = ((c1 >> 2u) << 20u) | (((c1 >> 1u) & 1u) << 10u) | (c1 & 1u);
    let qps2 = ((c2 >> 2u) << 20u) | (((c2 >> 1u) & 1u) << 10u) | (c2 & 1u);
    let qps3 = ((c3 >> 2u) << 20u) | (((c3 >> 1u) & 1u) << 10u) | (c3 & 1u);
    let qps = qps0 + qps1 + qps2 + qps3;
    let lane_excl = subgroupExclusiveAdd(qps);
    if (sg_lid == sg_size - 1u) { s_sg[sg_id] = lane_excl + qps; }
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
    s_base10[k4] = base0;
    s_base10[k4 + 1u] = base0 + qps0;
    s_base10[k4 + 2u] = base0 + qps0 + qps1;
    s_base10[k4 + 3u] = base0 + qps0 + qps1 + qps2;
    atomicStore(&s_mass10[k4], i32((c0 & 3u) << 16u));
    atomicStore(&s_mass10[k4 + 1u], i32((c1 & 3u) << 16u));
    atomicStore(&s_mass10[k4 + 2u], i32((c2 & 3u) << 16u));
    atomicStore(&s_mass10[k4 + 3u], i32((c3 & 3u) << 16u));
    workgroupBarrier();` : `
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
        if (sg_id == 0u) {
            let has_p = sg_lid < count;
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
            if (sg_lid == 0u) {
                active_bins[e].x = select(0u, ${this.p2g2Run ? 'count << 12u' : 'count'}, all_in);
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
            let src = sg
                ? clearCellCounts(p2g1Base)
                    .replace(blockRe('P2G1_SG_DECL'), 'var<workgroup> s_sg: array<u32, 16>;')
                    .replace(blockRe('P2G1_LID_PARAMS'), '@builtin(subgroup_id) sg_id: u32, @builtin(num_subgroups) num_sg: u32, @builtin(subgroup_invocation_id) sg_lid: u32, @builtin(subgroup_size) sg_size: u32,')
                    .replace(blockRe('P2G1_LID_INIT'), 'let lid = sg_id * sg_size + sg_lid;')
                    .replace(blockRe('RUN_SCAN'), runSgScan)
                    .replace(blockRe('RUN_ARGS'), 'sg_id, num_sg, sg_lid, sg_size')
                    .replace(blockRe('P2G1_SUB0_SCAN'), p2g1SgScanSub0)
                    .replace(blockRe('P2G1_SUB1_SCAN'), p2g1SgScanSub1)
                    .replace(blockRe('P2G1_SUB1_SPARSE'), this.p2g1Sparse ? p2g1Sub1SparseSg : '')
                : p2g1Base;
            if (half) {
                src = src
                    .replace(blockRe('P2G1_T'), 'f16')
                    .replace(blockRe('P2G1_SCALE'), p2g1F16Scale);
            }
            return (half ? 'enable f16;\n' : '') + (sg ? 'enable subgroups;\nrequires subgroup_id;\n' : '') + src;
        };

        let p2g1Pipes = null;
        this.usingP2G1Subgroups = false;
        this.usingP2G1F16 = false;
        const p2g1Variants = [];
        if (this.gpuCaps.subgroupsScan256 && this.gpuCaps.f16) p2g1Variants.push([true, true, 'p2g_1_sg_f16']);
        if (this.gpuCaps.subgroupsScan256) p2g1Variants.push([true, false, 'p2g_1_sg']);
        if (this.gpuCaps.f16) p2g1Variants.push([false, true, 'p2g_1_f16']);
        for (const [sg, half, lbl] of p2g1Variants) {
            this.device.pushErrorScope('validation');
            try {
                const candidate = await compileP2G1(buildP2G1Code(sg, half), lbl);
                const err = await this.device.popErrorScope();
                if (!err) {
                    p2g1Pipes = candidate;
                    this.usingP2G1Subgroups = sg;
                    this.usingP2G1F16 = half;
                    break;
                } else {
                    console.warn(`${lbl} validation fallback:`, err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn(`${lbl} fallback:`, e);
            }
        }

        const massH = (n) => `
fn storeMass${n}(si: u32, gi: u32, inv_fp: f32) {
    s_mass${n}[si] = f16(f32(brick_mass.cells[gi]) * inv_fp);
}
fn zeroMass${n}(si: u32) { s_mass${n}[si] = 0.0h; }
fn isMassPos${n}(si: u32) -> bool { return s_mass${n}[si] > 0.0h; }`;
        const buildP2G2Code = (half, sub) => {
            let src = posBlocks(selectP2G(p2g_2), 'p2g2')
                .replace(blockRe(sub === 0 ? 'SUB1' : 'SUB0'), '')
                .replace(blockRe('P2G2_SUB0_WG'), String(this.p2g2Wg))
                .replace(blockRe('P2G2_SUB1_WG'), String(this.p2g2Wg));
            if (half) {
                src = src
                    .replace(blockRe('P2G2_MASS_T'), 'f16')
                    .replace(blockRe('P2G2_HELPERS'), massH(sub === 0 ? 8 : 10));
                if (!this.p2g2Run) {
                    src = src.replace(blockRe('P2G2_T'), 'f16');
                }
            }
            return (half ? 'enable f16;\n' : '') + src;
        };

        let p2g2Pipes = null;
        this.usingP2G2F16 = false;
        this.usingP2G2Quad = !this.p2g2Run && this.p2g2QuadScatter;
        if (this.gpuCaps.f16) {
            this.device.pushErrorScope('validation');
            try {
                const candidate = await compileP2G2(buildP2G2Code(true, 0), buildP2G2Code(true, 1), 'p2g_2_f16');
                const err = await this.device.popErrorScope();
                if (!err) {
                    p2g2Pipes = candidate;
                    this.usingP2G2F16 = true;
                } else {
                    console.warn('p2g_2_f16 fallback:', err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn('p2g_2_f16 fallback:', e);
            }
        }

        const brickVelStructH = `
struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec4<f16>>,
}`;
        const tilesAoSH8 = `
var<workgroup> s_v8: array<vec4<f16>, 520>;`;
        const tilesAoSH10 = `
var<workgroup> s_v10: array<vec4<f16>, 1010>;`;
        const loadBrickVelH = `
fn loadBrickVel(gi: u32) -> vec3f { return vec3f(brick_vel_f16.cells[gi].xyz); }`;
        const helpersAoSH8 = `
fn storeTile8(si: u32, gi: u32) { s_v8[si] = brick_vel_f16.cells[gi]; }
fn zeroTile8(si: u32) { s_v8[si] = vec4<f16>(0.0h); }
fn loadTile8(si: u32) -> TileVec { return s_v8[si].xyz; }`;
        const helpersAoSH10 = `
fn storeTile10(si: u32, gi: u32) { s_v10[si] = brick_vel_f16.cells[gi]; }
fn zeroTile10(si: u32) { s_v10[si] = vec4<f16>(0.0h); }
fn loadTile10(si: u32) -> TileVec { return s_v10[si].xyz; }`;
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
    let bits = bitcast<u32>(vec2<f16>(max_b, 0.0h));
    let e16 = min((bits + 0x03FFu) >> 10u, 29u);
    let exp = select(0u, e16 + 114u, valid);
    let inv_h = select(0.0h, bitcast<vec2<f16>>((30u - e16) << 10u).x, valid);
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
        const g2pPos = posBlocks(g2p, 'g2p');
        const buildG2PCode = (half, sg, hist = false, stage = 'all', baseSrc = g2pPos) => {
            let src = baseSrc;
            if (stage === 'sub0') {
                src = src
                    .replace(blockRe('G2P_TILES10'), '')
                    .replace(blockRe('G2P_HELPERS10'), '')
                    .replace(blockRe('G2P_SUB1'), '')
                    .replace(blockRe('G2P_HIST'), '');
            } else if (stage === 'sub1') {
                src = src
                    .replace(blockRe('G2P_TILES8'), '')
                    .replace(blockRe('G2P_HELPERS8'), '')
                    .replace(blockRe('G2P_SUB0'), '');
                if (!hist) src = src.replace(blockRe('G2P_HIST'), '');
            } else if (!hist) {
                src = src.replace(blockRe('G2P_HIST'), '');
            }
            if (half) {
                const has8 = src.includes('s_vx8');
                const has10 = src.includes('s_vx10');
                src = src
                    .replace(blockRe('G2P_BRICK_VEL_STRUCT'), brickVelStructH)
                    .replace(blockRe('G2P_TILES'), (has8 ? tilesAoSH8 : '') + (has10 ? tilesAoSH10 : ''))
                    .replace(blockRe('G2P_T'), 'f16')
                    .replace(blockRe('G2P_TILE_OUT'), tileOutH)
                    .replace(blockRe('G2P_HELPERS'), loadBrickVelH + (has8 ? helpersAoSH8 : '') + (has10 ? helpersAoSH10 : ''));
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

        let g2pPipes = null;
        this.usingG2PF16 = false;
        this.usingG2PSubgroups = false;
        const canG2PHist = !!this.usingSortSubgroups;
        const g2pVariants = [];
        if (this.gpuCaps.f16 && useMaskSubgroups) g2pVariants.push([true, true, canG2PHist, 'g2p_f16_sg']);
        if (this.gpuCaps.f16 && useMaskSubgroups && canG2PHist) g2pVariants.push([true, true, false, 'g2p_f16_sg']);
        if (this.gpuCaps.f16) g2pVariants.push([true, false, false, 'g2p_f16']);
        if (useMaskSubgroups) g2pVariants.push([false, true, canG2PHist, 'g2p_sg']);
        if (useMaskSubgroups && canG2PHist) g2pVariants.push([false, true, false, 'g2p_sg']);
        for (const [half, sg, hist, lbl] of g2pVariants) {
            this.device.pushErrorScope('validation');
            try {
                const candidate = await compileG2P(
                    buildG2PCode(half, sg, false, 'sub0'),
                    buildG2PCode(half, sg, hist, 'sub1'),
                    lbl,
                    hist
                );
                const err = await this.device.popErrorScope();
                if (!err) {
                    g2pPipes = candidate;
                    this.usingG2PF16 = half;
                    this.usingG2PSubgroups = sg;
                    break;
                } else {
                    console.warn(`${lbl} fallback:`, err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn(`${lbl} fallback:`, e);
            }
        }

        const [
            finalSort,
            finalP2G1,
            finalP2G2,
            finalG2P,
            emitPipeline,
            clearMapPipeline,
            allocBricksSub0Pipeline,
            allocBricksSub1Pipeline,
            updateGridSub1Pipeline,
            updateGridSlowPipeline,
            ducksPipeline,
        ] = await Promise.all([
            sortPipes ? Promise.resolve(sortPipes) : compileSort(posBlocks(sortB6, 'sort'), 'sortB6'),
            p2g1Pipes ? Promise.resolve(p2g1Pipes) : compileP2G1(buildP2G1Code(false, false), 'p2g_1'),
            p2g2Pipes ? Promise.resolve(p2g2Pipes) : compileP2G2(buildP2G2Code(false, 0), buildP2G2Code(false, 1), 'p2g_2'),
            g2pPipes ? Promise.resolve(g2pPipes) : compileG2P(
                buildG2PCode(false, false, false, 'sub0'),
                buildG2PCode(false, false, false, 'sub1'),
                'g2p'
            ),
            this.device.createComputePipelineAsync({
                label: 'emit pipeline',
                layout: 'auto',
                compute: { module: emitModule, entryPoint: 'emit' },
            }),
            this.device.createComputePipelineAsync({
                label: 'clear grid map pipeline',
                layout: 'auto',
                compute: { module: clearGridModule, entryPoint: 'clearMap', constants: clearBaseConstants },
            }),
            this.device.createComputePipelineAsync({
                label: 'alloc bricks sub0 pipeline',
                layout: 'auto',
                compute: { module: allocBricksModule, entryPoint: 'alloc_bricks_sub0', constants: allocBricksConstants },
            }),
            this.device.createComputePipelineAsync({
                label: 'alloc bricks sub1 pipeline',
                layout: 'auto',
                compute: { module: allocBricksModule, entryPoint: 'alloc_bricks_sub1', constants: allocBricksConstants },
            }),
            this.device.createComputePipelineAsync({
                label: 'update grid pipeline',
                layout: 'auto',
                compute: { module: updateGridModule, entryPoint: 'updateGrid', constants: updateBaseConstants },
            }),
            this.device.createComputePipelineAsync({
                label: 'update grid slow pipeline',
                layout: 'auto',
                compute: { module: updateGridModule, entryPoint: 'updateGrid', constants: { ...updateBaseConstants, dt: 0.40 } },
            }),
            this.device.createComputePipelineAsync({
                label: 'ducks buoyancy pipeline',
                layout: 'auto',
                compute: {
                    module: ducksModule,
                    entryPoint: 'updateDucks',
                    constants: {
                        wet_mass_threshold_f16: f32ToF16Bits(0.3),
                        box_x: this.boxWidth,
                        box_y: this.boxHeight,
                        box_z: this.boxDepth,
                        blocks_y: this.blocksY,
                        blocks_z: this.blocksZ,
                    },
                },
            }),
        ]);

        [
            this.emitHistPipeline,
            this.histPipeline,
            this.scanBlocksPipeline,
            this.finalizeBinsPipeline,
            this.scatterPipeline,
            this.recycleFixupPipeline,
        ] = finalSort;
        [this.p2g1Sub0Pipeline, this.p2g1Sub1Pipeline] = finalP2G1;
        [this.p2g2Sub0Pipeline, this.p2g2Sub1Pipeline] = finalP2G2;
        [this.g2pSub0Pipeline, this.g2pSub1Pipeline, this.g2pSub1MidPipeline, this.g2pSub1HistPipeline] = finalG2P;
        this.usingG2PHist = !!(this.usingSortSubgroups && this.g2pSub1HistPipeline && this.recycleFixupPipeline);
        this.emitPipeline = emitPipeline;
        this.clearMapPipeline = clearMapPipeline;
        this.allocBricksSub0Pipeline = allocBricksSub0Pipeline;
        this.allocBricksSub1Pipeline = allocBricksSub1Pipeline;
        this.updateGridPipeline = updateGridSub1Pipeline;
        this.updateGridSlowPipeline = updateGridSlowPipeline;
        this.ducksPipeline = ducksPipeline;

        // Sparse 8x8x8 brick pool (dynamic 10240 / 16384 / 24576 cap)
        this.cellMassBuffer = this.device.createBuffer({
            label: `sparse brick mass buffer (${this.brickPoolCap} cap)`,
            size: this.brickMassBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        this.cellVelBuffer = this.device.createBuffer({
            label: `sparse brick momentum buffer (${this.brickPoolCap} cap)`,
            size: this.brickVelBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.cellVelF16Buffer = this.device.createBuffer({
            label: `sparse brick vel f16 buffer (${this.brickPoolCap} cap)`,
            size: this.brickVelF16Bytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.indirectArgsBufs = [0, 1].map((idx) => {
            const buf = this.device.createBuffer({
                label: `active blocks indirect args ${idx}`,
                size: 12,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
            });
            this.device.queue.writeBuffer(buf, 0, new Uint32Array([0, 1, 1]));
            return buf;
        });

        // Position-only ping-pong + single shared unified 16B vel+C buffer
        this.posScratchBuffer = this.device.createBuffer({
            label: `pos ping-pong (${this.posStride}B)`,
            size: this.posStride * this.particleCapacity,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.posBufs = [this.posBuffer, this.posScratchBuffer];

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
        this.b6BinStartsBuffer = this.device.createBuffer({
            label: 'b6 bin starts buffer',
            size: this.numB6 * 4,
            usage: GPUBufferUsage.STORAGE,
        });
        this.activeBinsBuffer = this.device.createBuffer({
            label: 'packed active b6 bins vec4 buffer',
            size: this.maxActiveBins * 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.renderBinBoundsBuffer = this.device.createBuffer({
            label: 'exact per-bin render bounds vec2<u32> sidecar',
            size: this.maxActiveBins * 8,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.groupPermBuffer = this.device.createBuffer({
            label: 'cell-grouped pair permutation',
            size: 4 * this.particleCapacity,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
        });
        this.b6IndirectBuffer = this.device.createBuffer({
            label: 'b6 indirect args',
            size: 32,
            usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.b6IndirectBuffer, 0, new Uint32Array([0, 1, 1, 0, 0, 1, 1, 0]));
        this.recycleBinsBuffer = this.device.createBuffer({
            label: 'recycle bins indirect list',
            size: (4 + this.maxActiveBins) * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.recycleBinsBuffer, 0, new Uint32Array([0, 1, 1, 0]));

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

        this._rebuildAllBindGroups();
    }

    _rebuildAllBindGroups() {
        this.emitBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.emitPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.velCmatBuffer } },
                { binding: 3, resource: { buffer: this.recycleCounterBuffer } },
                { binding: 4, resource: { buffer: this.emitParamsBuffer } },
            ],
        }));
        this.emitHistBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.emitHistPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 2, resource: { buffer: this.posBufs[idx] } },
                { binding: 3, resource: { buffer: this.velCmatBuffer } },
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
                { binding: 10, resource: { buffer: this.recycleCounterBuffer } },
                { binding: 11, resource: { buffer: this.emitParamsBuffer } },
            ],
        }));
        this.histBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.histPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
            ],
        }));
        this.scanBlocksBindGroup = this.device.createBindGroup({
            layout: this.scanBlocksPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 5, resource: { buffer: this.b6GroupSumsBuffer } },
                { binding: 6, resource: { buffer: this.b6BinStartsBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
            ],
        });
        this.finalizeBinsBindGroup = this.device.createBindGroup({
            layout: this.finalizeBinsPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 5, resource: { buffer: this.b6GroupSumsBuffer } },
                { binding: 6, resource: { buffer: this.b6BinStartsBuffer } },
                { binding: 7, resource: { buffer: this.activeBinsBuffer } },
                { binding: 8, resource: { buffer: this.b6IndirectBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
            ],
        });
        const savedVis = this.visBitsBufs;
        this.scatterBindGroups = null;
        this.visBitsBufs = savedVis || null;
        this._rebuildScatterBindGroups();
        if (this.recycleFixupPipeline) {
            this.recycleFixupBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
                layout: this.recycleFixupPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 2, resource: { buffer: this.posBufs[idx] } },
                    { binding: 3, resource: { buffer: this.velCmatBuffer } },
                    { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                    { binding: 7, resource: { buffer: this.activeBinsBuffer } },
                    { binding: 10, resource: { buffer: this.recycleCounterBuffer } },
                    { binding: 11, resource: { buffer: this.emitParamsBuffer } },
                    { binding: 12, resource: { buffer: this.recycleBinsBuffer } },
                ],
            }));
        }

        this.clearMapBindGroups = [0, 1].map((curInd) => this.device.createBindGroup({
            layout: this.clearMapPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 1, resource: { buffer: this.cellMassBuffer } },
                { binding: 2, resource: { buffer: this.indirectArgsBufs[curInd] } },
                { binding: 3, resource: { buffer: this.cellVelF16Buffer } },
                { binding: 4, resource: { buffer: this.indirectArgsBufs[curInd ^ 1] } },
            ],
        }));

        this.allocBricksSub0BindGroups = [0, 1].map((curInd) => this.device.createBindGroup({
            layout: this.allocBricksSub0Pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.activeBinsBuffer } },
                { binding: 1, resource: { buffer: this.cellMassBuffer } },
                { binding: 3, resource: { buffer: this.indirectArgsBufs[curInd] } },
                { binding: 4, resource: { buffer: this.b6IndirectBuffer } },
                { binding: 6, resource: { buffer: this.cellVelF16Buffer } },
            ],
        }));
        this.allocBricksSub1BindGroups = [0, 1].map((curInd) => this.device.createBindGroup({
            layout: this.allocBricksSub1Pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 1, resource: { buffer: this.cellMassBuffer } },
                { binding: 3, resource: { buffer: this.indirectArgsBufs[curInd] } },
                { binding: 4, resource: { buffer: this.b6IndirectBuffer } },
                { binding: 5, resource: { buffer: this.renderBinBoundsBuffer } },
                { binding: 6, resource: { buffer: this.cellVelF16Buffer } },
            ],
        }));

        const makeP2G1BG = (pipeline, idx) => this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.cellMassBuffer } },
                { binding: 4, resource: { buffer: this.activeBinsBuffer } },
                { binding: 5, resource: { buffer: this.groupPermBuffer } },
                { binding: 6, resource: { buffer: this.b6IndirectBuffer } },
            ],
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
        this.p2g2Sub0BindGroups = [0, 1].map((idx) => makeP2G2BG(this.p2g2Sub0Pipeline, idx, this.packedPositions, false));
        this.p2g2Sub1BindGroups = [0, 1].map((idx) => makeP2G2BG(this.p2g2Sub1Pipeline, idx, false, true));

        this._rebuildDuckBoundGroups();
    }

    _rebuildDuckBoundGroups() {
        const makeUpdateGridBG = (pipeline) => this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.cellVelBuffer } },
                { binding: 1, resource: { buffer: this.cellMassBuffer } },
                { binding: 2, resource: { buffer: this.cellVelF16Buffer } },
                { binding: 3, resource: { buffer: this.obstacleBuffer } },
                { binding: 4, resource: { buffer: this.duckBuffer } },
                { binding: 5, resource: { buffer: this.duckParamsBuffer } },
            ],
        });
        this.updateGridBindGroup = makeUpdateGridBG(this.updateGridPipeline);
        this.updateGridSlowBindGroup = makeUpdateGridBG(this.updateGridSlowPipeline);

        const makeG2PBG = (pipeline, idx) => this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.velCmatBuffer } },
                { binding: 2, resource: { buffer: this.cellVelF16Buffer } },
                { binding: 3, resource: { buffer: this.simUniformsBuffer } },
                { binding: 4, resource: { buffer: this.obstacleBuffer } },
                { binding: 5, resource: { buffer: this.activeBinsBuffer } },
                { binding: 6, resource: { buffer: this.duckBuffer } },
                { binding: 7, resource: { buffer: this.duckParamsBuffer } },
                { binding: 9, resource: { buffer: this.renderBinBoundsBuffer } },
                { binding: 11, resource: { buffer: this.b6IndirectBuffer } },
            ],
        });
        this.g2pSub0BindGroups = [0, 1].map((idx) => makeG2PBG(this.g2pSub0Pipeline, idx));
        this.g2pSub1BindGroups = [0, 1].map((idx) => makeG2PBG(this.g2pSub1Pipeline, idx));
        this.g2pSub1MidBindGroups = [0, 1].map((idx) => makeG2PBG(this.g2pSub1MidPipeline, idx));
        if (this.g2pSub1HistPipeline) {
            this.g2pSub1HistBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
                layout: this.g2pSub1HistPipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: this.posBufs[idx] } },
                    { binding: 1, resource: { buffer: this.velCmatBuffer } },
                    { binding: 2, resource: { buffer: this.cellVelF16Buffer } },
                    { binding: 3, resource: { buffer: this.simUniformsBuffer } },
                    { binding: 4, resource: { buffer: this.obstacleBuffer } },
                    { binding: 5, resource: { buffer: this.activeBinsBuffer } },
                    { binding: 6, resource: { buffer: this.duckBuffer } },
                    { binding: 7, resource: { buffer: this.duckParamsBuffer } },
                    { binding: 8, resource: { buffer: this.b6CountsBuffer } },
                    { binding: 9, resource: { buffer: this.renderBinBoundsBuffer } },
                    { binding: 10, resource: { buffer: this.recycleBinsBuffer } },
                    { binding: 11, resource: { buffer: this.b6IndirectBuffer } },
                ],
            }));
        }

        this.ducksBindGroup = this.device.createBindGroup({
            layout: this.ducksPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.duckBuffer } },
                { binding: 1, resource: { buffer: this.cellVelF16Buffer } },
                { binding: 3, resource: { buffer: this.obstacleBuffer } },
                { binding: 4, resource: { buffer: this.duckParamsBuffer } },
                { binding: 5, resource: { buffer: this.duckStatsBuffer } },
            ],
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
        this.scatterBindGroups = [0, 1].map((idx) => [0, 1].map((vi) => this.device.createBindGroup({
            layout: this.scatterPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 2, resource: { buffer: this.posBufs[idx ^ 1] } },
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
                ...(this.packedPositions ? [{ binding: 13, resource: { buffer: this.cellVelF16Buffer } }] : []),
                { binding: 14, resource: { buffer: this.visBitsBufs[vi] } },
                { binding: 15, resource: { buffer: this.visBitsBufs[2] } },
            ],
        })));
    }

    growCapacity(newCapacity) {
        const maxSingleBuf = Math.min(this.device.limits.maxBufferSize, this.device.limits.maxStorageBufferBindingSize);
        const gpuMaxCap = Math.min(numParticlesMax, Math.floor(maxSingleBuf / 16)) & ~3;
        const aligned = Math.min(gpuMaxCap, Math.floor(newCapacity)) & ~3;
        if (aligned <= this.particleCapacity) return false;

        const oldBuffers = [
            this.posBufs[0],
            this.posBufs[1],
            this.velCmatBuffer,
            this.groupPermBuffer,
            this.activeBinsBuffer,
            this.renderBinBoundsBuffer,
            this.recycleBinsBuffer,
        ];
        const oldActivePos = this.posBufs[this.bufIdx];
        const oldVelCmat = this.velCmatBuffer;
        const oldActiveBins = this.activeBinsBuffer;
        const oldRenderBinBounds = this.renderBinBoundsBuffer;
        const oldMaxActiveBins = this.maxActiveBins;

        const newMaxActiveBins = this.numB6 + Math.ceil(aligned / this.maxChunkParticles) + 1024;
        const newPosBuffer = this.device.createBuffer({
            label: `position + speed buffer (${this.posStride}B, ${aligned})`,
            size: this.posStride * aligned,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        const newPosScratchBuffer = this.device.createBuffer({
            label: `pos ping-pong (${this.posStride}B, ${aligned})`,
            size: this.posStride * aligned,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        const newVelCmatBuffer = this.device.createBuffer({
            label: `unified packed vel + APIC C buffer (${aligned})`,
            size: 16 * aligned,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        const newGroupPermBuffer = this.device.createBuffer({
            label: `cell-grouped pair permutation (${aligned})`,
            size: 4 * aligned,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX,
        });
        const newActiveBinsBuffer = this.device.createBuffer({
            label: 'packed active b6 bins vec4 buffer',
            size: newMaxActiveBins * 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        const newRenderBinBoundsBuffer = this.device.createBuffer({
            label: 'exact per-bin render bounds vec2<u32> sidecar',
            size: newMaxActiveBins * 8,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        const newRecycleBinsBuffer = this.device.createBuffer({
            label: 'recycle bins indirect list',
            size: (4 + newMaxActiveBins) * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(newRecycleBinsBuffer, 0, new Uint32Array([0, 1, 1, 0]));

        const nextBrickCap = Math.max(this.brickPoolCap, this._chooseBrickPoolCap(aligned));
        const upgradeBricks = nextBrickCap > this.brickPoolCap;
        let newCellMassBuffer = this.cellMassBuffer;
        let newCellVelBuffer = this.cellVelBuffer;
        let newCellVelF16Buffer = this.cellVelF16Buffer;
        if (upgradeBricks) {
            oldBuffers.push(this.cellMassBuffer, this.cellVelBuffer, this.cellVelF16Buffer);
            this.brickPoolCap = nextBrickCap;
            this._updateBrickByteSizes(aligned);
            newCellMassBuffer = this.device.createBuffer({
                label: `sparse brick mass buffer (${this.brickPoolCap} cap)`,
                size: this.brickMassBytes,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            newCellVelBuffer = this.device.createBuffer({
                label: `sparse brick momentum buffer (${this.brickPoolCap} cap)`,
                size: this.brickVelBytes,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            newCellVelF16Buffer = this.device.createBuffer({
                label: `sparse brick vel f16 buffer (${this.brickPoolCap} cap)`,
                size: this.brickVelF16Bytes,
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
        } else if (this.packedPositions) {
            // SortPidScratch.pid lives in the f16 payload: grow it alone (allocBricks rewrites the map every substep)
            this._updateBrickByteSizes(aligned);
            if (this.brickVelF16Bytes > this.cellVelF16Buffer.size) {
                oldBuffers.push(this.cellVelF16Buffer);
                newCellVelF16Buffer = this.device.createBuffer({
                    label: `sparse brick vel f16 buffer (${this.brickPoolCap} cap)`,
                    size: this.brickVelF16Bytes,
                    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                });
            }
        }

        const enc = this.device.createCommandEncoder();
        if (this.numParticles > 0) {
            enc.copyBufferToBuffer(oldActivePos, 0, newPosBuffer, 0, this.numParticles * this.posStride);
            enc.copyBufferToBuffer(oldVelCmat, 0, newVelCmatBuffer, 0, this.numParticles * 16);
        }
        if (oldMaxActiveBins > 0) {
            enc.copyBufferToBuffer(oldActiveBins, 0, newActiveBinsBuffer, 0, oldMaxActiveBins * 16);
            enc.copyBufferToBuffer(oldRenderBinBounds, 0, newRenderBinBoundsBuffer, 0, oldMaxActiveBins * 8);
        }
        if (upgradeBricks) {
            enc.clearBuffer(newCellMassBuffer);
            enc.clearBuffer(newCellVelBuffer);
            enc.clearBuffer(newCellVelF16Buffer);
            enc.clearBuffer(this.indirectArgsBufs[0], 0, 4);
            enc.clearBuffer(this.indirectArgsBufs[1], 0, 4);
        }
        this.device.queue.submit([enc.finish()]);

        this.particleCapacity = aligned;
        this.maxActiveBins = newMaxActiveBins;
        this.posBuffer = newPosBuffer;
        this.posScratchBuffer = newPosScratchBuffer;
        this.posBufs = [newPosBuffer, newPosScratchBuffer];
        this.velCmatBuffer = newVelCmatBuffer;
        this.groupPermBuffer = newGroupPermBuffer;
        this.activeBinsBuffer = newActiveBinsBuffer;
        this.renderBinBoundsBuffer = newRenderBinBoundsBuffer;
        this.recycleBinsBuffer = newRecycleBinsBuffer;
        this.cellMassBuffer = newCellMassBuffer;
        this.cellVelBuffer = newCellVelBuffer;
        this.cellVelF16Buffer = newCellVelF16Buffer;

        this.bufIdx = 0;
        this.sortPending = true;
        this.preHistValid = false;
        this.lastSortedCount = -1;

        this._rebuildAllBindGroups();
        this.device.queue.onSubmittedWorkDone().then(() => {
            for (const buf of oldBuffers) buf.destroy();
        }).catch(() => {});
        return true;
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
        this.recycleThreshold = this.alpine ? Infinity : Math.round(this.targetParticles * 0.45);
        this.cannonPending = 0;
        this.cannonCarry = 0;
        this.emitRate = config.emitRate;
        this.recycleRate = config.recycleRate;
        this.numParticles = 0;
        this.initialBurstPending = Math.min(config.initialBurst, this.targetParticles);

        const singleSubstep = this.timeScale <= 0.5;
        this.gridCount = Math.ceil(boxSize[0]) * Math.ceil(boxSize[1]) * Math.ceil(boxSize[2]);
        this.simUniformsFloats[0] = boxSize[0];
        this.simUniformsFloats[1] = boxSize[1];
        this.simUniformsFloats[2] = boxSize[2];
        this.simUniformsFloats[3] = 0;
        this.simUniformsFloats[4] = (singleSubstep ? 0.40 : 0.20) * this.timeScale;
        this.simUniformsFloats[5] = 3.0;
        this.simUniformsUints[6] = 0;
        this.simUniformsUints[7] = singleSubstep ? 1 : 0;
        this.device.queue.writeBuffer(this.simUniformsBuffer, 0, this.simUniformsBufferData);

        this.needsFullClear = true;
        this.sortPending = true;
        this.framesSinceSort = 0;
        this.lastSortedCount = -1;
        this.lastUploadedParticles = 0;
        this.lastUploadedDt = this.simUniformsFloats[4];
        this.lastUploadedSingle = -1;
        this.emitCarry = 0;
        this.recycleCarry = 0;
        this.recyclePhase = 0;
        this.bufIdx = 0;
        this.indPhase = 0;
        this.wasSingleSubstep = singleSubstep;
        this.preHistValid = false;
    }

    execute(commandEncoder, deltaTime = 1 / 60, onBeforeComputePass = null, onBeforeEndComputePass = null, onAfterFinalMass = null, profiler = null) {
        const ts = this.timeScale;
        const singleSubstep = ts <= 0.5;
        const simDt = (singleSubstep ? 0.40 : 0.20) * ts;
        const numSubsteps = singleSubstep ? 1 : 2;
        if (singleSubstep !== this.wasSingleSubstep) {
            this.needsFullClear = true;
            this.indPhase = 0;
            this.wasSingleSubstep = singleSubstep;
        }
        this.simTime += Math.min(deltaTime, 0.05) * ts;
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
        const doSort = this.sortPending || this.framesSinceSort >= effSortInterval;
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
        const activeScale = Math.max(this.particleScale || 0.5, this.numParticles / 2000000);
        const baseRecycleRate = Math.max(
            this.recycleRate,
            Math.ceil(1.15 * this.numParticles * 0.4 * vbar / 256)
        );
        if (oldCount >= this.recycleThreshold) {
            this.recycleCarry += baseRecycleRate * ts;
        }
        // Defer steady-state recycling exclusively to doSort frames with bounded per-sort burst cap
        const maxSortBurst = Math.round(42000 * activeScale);
        let maxRecycle = 0;
        if (doSort && oldCount >= this.recycleThreshold) {
            maxRecycle = Math.min(maxSortBurst, Math.floor(this.recycleCarry));
            this.recycleCarry -= maxRecycle;
        }
        const isSteadyState = (newCount === oldCount);
        const runEmit = !isSteadyState || (doSort && maxRecycle > 0);
        const sliceStride = isSteadyState ? 2 : 1;
        const emitGroups = isSteadyState ? Math.ceil(oldCount / (2 * 128)) : particleGroups;

        if (runEmit) {
            this.emitParamsData[0] = oldCount;
            this.emitParamsData[1] = newCount;
            this.emitParamsData[2] = sliceStride;
            this.emitParamsData[3] = isSteadyState ? (this.recyclePhase++) : this.frameCounter;
            this.emitParamsData[4] = maxRecycle;
            this.emitParamsFloats[5] = this.flumeCos;
            this.emitParamsFloats[6] = this.flumeSin;
            this.emitParamsData[7] = emitMode;
            this.device.queue.writeBuffer(this.emitParamsBuffer, 0, this.emitParamsBuf);
        }

        const singleFlag = singleSubstep ? 1 : 0;
        const simChanged = this.numParticles !== this.lastUploadedParticles || simDt !== this.lastUploadedDt || singleFlag !== this.lastUploadedSingle;
        if (this.packedPositions) {
            this.simUniformsUints[3] = this.frameCounter >>> 0;
        }
        if (simChanged) {
            this.simUniformsFloats[4] = simDt;
            this.simUniformsUints[6] = this.numParticles;
            this.simUniformsUints[7] = singleFlag;
            this.device.queue.writeBuffer(this.simUniformsBuffer, 0, this.simUniformsBufferData);
            this.lastUploadedParticles = this.numParticles;
            this.lastUploadedDt = simDt;
            this.lastUploadedSingle = singleFlag;
        } else if (this.packedPositions) {
            this.device.queue.writeBuffer(this.simUniformsBuffer, 12, this.simSeedView);
        }

        if (doSort && this.numParticles !== this.lastSortedCount) {
            this.sortParamsData[0] = this.numParticles;
            this.sortParamsData[1] = this.numB6;
            this.sortParamsData[2] = this.numB6Groups;
            this.sortParamsData[3] = 0;
            this.device.queue.writeBuffer(this.sortParamsBuffer, 0, this.sortParamsData);
            this.lastSortedCount = this.numParticles;
        }

        const duckCount = this.duckCount;
        const duckTick = Math.floor(this.simTime * 60);
        const duckDt = 0.36 * ts;
        const duckBounce = this.motherBounce;
        if (duckCount > 0) {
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
            && nextFramesSinceSort >= effSortInterval;

        if (this.needsFullClear) {
            commandEncoder.clearBuffer(this.cellMassBuffer);
            commandEncoder.clearBuffer(this.cellVelBuffer);
            commandEncoder.clearBuffer(this.cellVelF16Buffer);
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
        if (doSort && this.sortParamsData[3] !== carryFlag) {
            this.sortParamsData[3] = carryFlag;
            this.device.queue.writeBuffer(this.sortParamsBuffer, 12, this.sortParamsData.subarray(3, 4));
        }

        // Single Mega Compute Pass: fused emit+sort + Bit-Exact Half-G2P2G 2-substep MPM + ducks + Hi-Z cull
        let computePass = profiler
            ? profiler.beginCompute(commandEncoder, profiler.splitPasses ? (doSort ? 'sort' : (runEmit ? 'emit' : 'clearGrid_0')) : 'megaCompute')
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
            this.framesSinceSort = 0;
        } else if (runEmit) {
            const eWgX = Math.min(emitGroups, 32768);
            const eWgY = Math.ceil(emitGroups / 32768);
            computePass.setPipeline(this.emitPipeline);
            computePass.setBindGroup(0, this.emitBindGroups[this.bufIdx]);
            computePass.dispatchWorkgroups(eWgX, eWgY, 1);
        }
        this.framesSinceSort++;
        this.preHistValid = false;

        const bi = this.bufIdx;
        for (let i = 0; i < numSubsteps; i++) {
            const curInd = singleSubstep ? this.indPhase : i;
            const prevInd = curInd ^ 1;
            const isLast = (i === numSubsteps - 1);
            const isFreshSorted = doSort && (i === 0);

            if (profiler && (doSort || runEmit || i > 0)) computePass = profiler.nextCompute(commandEncoder, computePass, i === 0 ? 'clearGrid_0' : 'clearGrid_1');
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
        if (singleSubstep) {
            this.indPhase ^= 1;
        }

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
