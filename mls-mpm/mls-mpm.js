import { numParticlesMax, FIXED_POINT_MULTIPLIER } from '../common.js?v=20261216a';
import { DUCK_STRIDE_FLOATS } from '../scenes.js?v=20261216a';

export const mlsmpmParticleStructSize = 24;

export class MLSMPMSimulator {
    constructor(posBuffer, velCmatBuffer, obstacleBuffer, duckBuffer, renderDiameter, device, boxWidth, boxHeight, boxDepth, particleCapacity = numParticlesMax, gpuCaps = null) {
        this.device = device;
        this.gpuCaps = gpuCaps || { subgroups: false, subgroupsMax32: false, subgroupsScan256: false, f16: false, transientAttachment: 0 };
        this.particleCapacity = Math.min(numParticlesMax, Math.max(1, particleCapacity));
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
        this.numB6 = this.b6X * this.b6Y * this.b6Z;
        this.numB6Groups = Math.ceil(this.numB6 / 1024);
        this.heavyBinThreshold = 512;
        this.maxChunkParticles = 1024;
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
        this.sortInterval = 3;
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

    _updateBrickByteSizes() {
        this.brickMassBytes = (this.brickMassHeaderWords + this.brickPoolCap * 512) * 4;
        this.brickVelBytes = this.brickPoolCap * 512 * 12;
        this.brickVelF16Bytes = this.brickMapWords * 4 + this.brickPoolCap * 512 * 8;
    }

    async initialize() {
        const v = '20261216a';
        const useSortSubgroups = !!(this.gpuCaps.subgroups && this.gpuCaps.subgroupsScan256);
        const useMaskSubgroups = !!this.gpuCaps.subgroups;
        const [sceneSdf, emitSrc, sortB6, sortB6Sg, clearGrid, allocBricksSrc, p2g_1, p2g_2, updateGrid, g2p, ducksSrc] = await Promise.all([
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

        const emitModule = this.device.createShaderModule({ label: 'emit', code: emitSrc });
        const clearGridModule = this.device.createShaderModule({ label: 'clearGrid', code: clearGrid });
        const allocBricksModule = this.device.createShaderModule({ label: 'allocBricks', code: allocBricksSrc });
        const updateGridModule = this.device.createShaderModule({ label: 'updateGrid', code: sceneSdf + '\n' + updateGrid });
        const ducksModule = this.device.createShaderModule({ label: 'ducks', code: sceneSdf + '\n' + ducksSrc });

        const fp = FIXED_POINT_MULTIPLIER;
        const particleScale = this.particleCapacity / 2000000;
        const particleMass = 1.0 / particleScale;
        this.particleScale = particleScale;
        this.particleMass = particleMass;
        const constants = {
            stiffness: 3.0,
            restDensity: 4.0,
            dynamic_viscosity: 0.1,
            dt: 0.20,
            fixed_point_multiplier: fp,
        };
        const sortConstants = {
            b6_y: this.b6Y,
            b6_z: this.b6Z,
            max_x: this.boxWidth - 1,
            max_y: this.boxHeight - 1,
            max_z: this.boxDepth - 1,
        };
        const scanBlocksConstants = {
            heavy_bin_threshold: this.heavyBinThreshold,
            max_chunk_particles: this.maxChunkParticles,
        };
        const finalizeConstants = {
            b6_y: this.b6Y,
            b6_z: this.b6Z,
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
        const g2pSub1Constants = {
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            blocks_y: this.blocksY,
            blocks_z: this.blocksZ,
        };
        const g2pHistConstants = {
            ...g2pSub1Constants,
            b6_y: this.b6Y,
            b6_z: this.b6Z,
        };
        const clearBaseConstants = {
            blocks_y: this.blocksY,
            blocks_z: this.blocksZ,
        };
        const updateBaseConstants = {
            dt: constants.dt,
            box_x: this.boxWidth,
            box_y: this.boxHeight,
            box_z: this.boxDepth,
            max_x: this.boxWidth - 3,
            max_y: this.boxHeight - 3,
            max_z: this.boxDepth - 3,
        };

        const blockRe = (name) => new RegExp(`/\\*${name}\\*/[\\s\\S]*?/\\*END_${name}\\*/`, 'g');

        const compileSort = async (code, label, withFixup = false) => {
            const mod = this.device.createShaderModule({ label, code });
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
            const mod = this.device.createShaderModule({ label, code });
            return Promise.all([
                this.device.createComputePipelineAsync({ label: `${label} sub0`, layout: 'auto', compute: { module: mod, entryPoint: 'p2g_1_sub0', constants: p2g1Constants } }),
                this.device.createComputePipelineAsync({ label: `${label} sub1`, layout: 'auto', compute: { module: mod, entryPoint: 'p2g_1_sub1', constants: p2g1Constants } }),
            ]);
        };

        const compileP2G2 = async (code, label) => {
            const mod = this.device.createShaderModule({ label, code });
            return Promise.all([
                this.device.createComputePipelineAsync({ label: `${label} sub0`, layout: 'auto', compute: { module: mod, entryPoint: 'p2g_2_sub0', constants: p2g2Constants } }),
                this.device.createComputePipelineAsync({ label: `${label} sub1`, layout: 'auto', compute: { module: mod, entryPoint: 'p2g_2_sub1', constants: p2g2Constants } }),
            ]);
        };

        const compileG2P = async (code, label, withHist = false) => {
            const mod = this.device.createShaderModule({ label, code });
            return Promise.all([
                this.device.createComputePipelineAsync({ label: `${label} g2p_sub0`, layout: 'auto', compute: { module: mod, entryPoint: 'g2p_sub0', constants: g2pSub1Constants } }),
                this.device.createComputePipelineAsync({ label: `${label} g2p_sub1`, layout: 'auto', compute: { module: mod, entryPoint: 'g2p_sub1', constants: { ...g2pSub1Constants, write_speed_sub1: 1 } } }),
                this.device.createComputePipelineAsync({ label: `${label} g2p_sub1_mid`, layout: 'auto', compute: { module: mod, entryPoint: 'g2p_sub1', constants: { ...g2pSub1Constants, write_speed_sub1: 0 } } }),
                withHist
                    ? this.device.createComputePipelineAsync({ label: `${label} g2p_sub1_hist`, layout: 'auto', compute: { module: mod, entryPoint: 'g2p_sub1_hist', constants: g2pHistConstants } })
                    : Promise.resolve(null),
            ]);
        };

        let sortPipes = null;
        this.usingSortSubgroups = false;
        if (sortB6Sg) {
            this.device.pushErrorScope('validation');
            try {
                const candidate = await compileSort(sortB6Sg, 'sortB6_sg', true);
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

        const useMagicF2I = (4 * 0.422 * fp * particleMass) < 3800000;
        const p2g1Base = useMagicF2I
            ? p2g_1.replace(blockRe('P2G1_F2I'), 'fn f2i(x: f32) -> i32 { return bitcast<i32>(x + 12582912.0) - 0x4B400000; }')
            : p2g_1;
        const p2g1SgScan = (arr, baseArr, limit, guard) => `
    let k4 = 4u * lid;
    var c = vec4<u32>(0u);
    ${guard ? `if (lid < ${limit}u) {` : '{'}
        c = vec4<u32>(u32(atomicLoad(&${arr}[k4])), u32(atomicLoad(&${arr}[k4 + 1u])),
                      u32(atomicLoad(&${arr}[k4 + 2u])), u32(atomicLoad(&${arr}[k4 + 3u])));
    }
    let q = c >> vec4<u32>(2u);
    let p = (c >> vec4<u32>(1u)) & vec4<u32>(1u);
    let s = c & vec4<u32>(1u);
    let qps = ((q.x + q.y + q.z + q.w) << 20u) | ((p.x + p.y + p.z + p.w) << 10u) | (s.x + s.y + s.z + s.w);
    let lane_excl = subgroupExclusiveAdd(qps);
    if (sg_lid == sg_size - 1u) {
        s_sg[sg_id] = lane_excl + qps;
    }
    workgroupBarrier();

    let v_sg = select(0u, s_sg[min(sg_lid, 7u)], sg_lid < num_sg);
    let sg_pref = subgroupExclusiveAdd(v_sg);
    let wg_qps = subgroupAdd(v_sg);
    let my_sg_base = subgroupShuffle(sg_pref, sg_id);
    if (lid == 0u) {
        active_bins[e].x = wg_qps;
        atomicStore(&s_out, 0u);
    }
    ${guard ? `if (lid < ${limit}u) {` : '{'}
        let base_qps = my_sg_base + lane_excl;
        var qb = base_qps >> 20u;
        var pb = (base_qps >> 10u) & 1023u;
        var sb = base_qps & 1023u;
        for (var j = 0u; j < 4u; j++) {
            let cj = c[j];
            ${baseArr}[k4 + j] = (qb << 20u) | (pb << 10u) | sb;
            atomicStore(&${arr}[k4 + j], i32((cj & 3u) << 16u));
            qb += cj >> 2u;
            pb += (cj >> 1u) & 1u;
            sb += cj & 1u;
        }
    }
    workgroupBarrier();`;

        let p2g1Pipes = null;
        this.usingP2G1Subgroups = false;
        const p2g1Variants = [];
        if (this.gpuCaps.subgroupsScan256) {
            const p2g1SgScanCode = 'enable subgroups;\nrequires subgroup_id;\n' + p2g1Base
                .replace(blockRe('P2G1_SG_DECL'), 'var<workgroup> s_sg: array<u32, 8>;')
                .replace(blockRe('P2G1_LID_PARAMS'), '@builtin(subgroup_id) sg_id: u32, @builtin(num_subgroups) num_sg: u32, @builtin(subgroup_invocation_id) sg_lid: u32, @builtin(subgroup_size) sg_size: u32,')
                .replace(blockRe('P2G1_LID_INIT'), 'let lid = sg_id * sg_size + sg_lid;')
                .replace(blockRe('P2G1_SUB0_SCAN'), p2g1SgScan('s_mass8', 's_base8', 54, true))
                .replace(blockRe('P2G1_SUB0_CLEAR'), '216u')
                .replace(blockRe('P2G1_SUB1_SCAN'), p2g1SgScan('s_mass10', 's_base10', 128, false))
                .replace(blockRe('P2G1_SUB1_CLEAR'), '512u');
            p2g1Variants.push([p2g1SgScanCode, 'p2g_1_sg']);
        }
        for (const [code, lbl] of p2g1Variants) {
            this.device.pushErrorScope('validation');
            try {
                const candidate = await compileP2G1(code, lbl);
                const err = await this.device.popErrorScope();
                if (!err) {
                    p2g1Pipes = candidate;
                    this.usingP2G1Subgroups = true;
                    break;
                } else {
                    console.warn('p2g_1 subgroups validation fallback:', err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn('p2g_1 subgroups fallback:', e);
            }
        }

        const massH = (n) => `
fn storeMass${n}(si: u32, gi: u32, inv_fp: f32) {
    s_mass${n}[si] = f16(f32(brick_mass.cells[gi]) * inv_fp);
}
fn zeroMass${n}(si: u32) { s_mass${n}[si] = 0.0h; }
fn loadMass${n}(si: u32) -> f32 { return f32(s_mass${n}[si]); }`;
        const quadPairFn = (n, ys, xs) => `
fn scatterQuadPairRow${n}(
    row: u32, do_write: bool, pair_ok: bool,
    wxya: f32, txya: vec3f, t2a: vec3f, wza: vec3f,
    wxyb: f32, txyb: vec3f, t2b: vec3f, wzb: vec3f,
) {
    let f0 = (txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x);
    let m0 = vec3<i32>(i32(f0.x), i32(f0.y), i32(f0.z));
    let p0 = subgroupShuffleXor(m0, 1u);
    if (do_write) {
        let q0 = m0 + select(vec3<i32>(0), p0, pair_ok);
        atomicAdd(&s_vx${n}[row], q0.x);
        atomicAdd(&s_vy${n}[row], q0.y);
        atomicAdd(&s_vz${n}[row], q0.z);
    }

    let f1 = txya * (wxya * wza.y) + txyb * (wxyb * wzb.y);
    let m1 = vec3<i32>(i32(f1.x), i32(f1.y), i32(f1.z));
    let p1 = subgroupShuffleXor(m1, 1u);
    if (do_write) {
        let q1 = m1 + select(vec3<i32>(0), p1, pair_ok);
        atomicAdd(&s_vx${n}[row + 1u], q1.x);
        atomicAdd(&s_vy${n}[row + 1u], q1.y);
        atomicAdd(&s_vz${n}[row + 1u], q1.z);
    }

    let f2 = (txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z);
    let m2 = vec3<i32>(i32(f2.x), i32(f2.y), i32(f2.z));
    let p2 = subgroupShuffleXor(m2, 1u);
    if (do_write) {
        let q2 = m2 + select(vec3<i32>(0), p2, pair_ok);
        atomicAdd(&s_vx${n}[row + 2u], q2.x);
        atomicAdd(&s_vy${n}[row + 2u], q2.y);
        atomicAdd(&s_vz${n}[row + 2u], q2.z);
    }
}

fn scatterQuadPair${n}(lbase: u32, do_write: bool, pair_ok: bool, wa: AxisW, a: Affine, wb: AxisW, b: Affine) {
    let ta0 = a.vc - a.t0;
    let tb0 = b.vc - b.t0;
    scatterQuadPairRow${n}(lbase,            do_write, pair_ok, wa.x.x * wa.y.x, ta0 - a.t1, a.t2, wa.z, wb.x.x * wb.y.x, tb0 - b.t1, b.t2, wb.z);
    scatterQuadPairRow${n}(lbase + ${ys}u,   do_write, pair_ok, wa.x.x * wa.y.y, ta0,        a.t2, wa.z, wb.x.x * wb.y.y, tb0,        b.t2, wb.z);
    scatterQuadPairRow${n}(lbase + ${ys * 2}u, do_write, pair_ok, wa.x.x * wa.y.z, ta0 + a.t1, a.t2, wa.z, wb.x.x * wb.y.z, tb0 + b.t1, b.t2, wb.z);

    let bx1 = lbase + ${xs}u;
    scatterQuadPairRow${n}(bx1,            do_write, pair_ok, wa.x.y * wa.y.x, a.vc - a.t1, a.t2, wa.z, wb.x.y * wb.y.x, b.vc - b.t1, b.t2, wb.z);
    scatterQuadPairRow${n}(bx1 + ${ys}u,   do_write, pair_ok, wa.x.y * wa.y.y, a.vc,        a.t2, wa.z, wb.x.y * wb.y.y, b.vc,        b.t2, wb.z);
    scatterQuadPairRow${n}(bx1 + ${ys * 2}u, do_write, pair_ok, wa.x.y * wa.y.z, a.vc + a.t1, a.t2, wa.z, wb.x.y * wb.y.z, b.vc + b.t1, b.t2, wb.z);

    let bx2 = lbase + ${xs * 2}u;
    let ta2 = a.vc + a.t0;
    let tb2 = b.vc + b.t0;
    scatterQuadPairRow${n}(bx2,            do_write, pair_ok, wa.x.z * wa.y.x, ta2 - a.t1, a.t2, wa.z, wb.x.z * wb.y.x, tb2 - b.t1, b.t2, wb.z);
    scatterQuadPairRow${n}(bx2 + ${ys}u,   do_write, pair_ok, wa.x.z * wa.y.y, ta2,        a.t2, wa.z, wb.x.z * wb.y.y, tb2,        b.t2, wb.z);
    scatterQuadPairRow${n}(bx2 + ${ys * 2}u, do_write, pair_ok, wa.x.z * wa.y.z, ta2 + a.t1, a.t2, wa.z, wb.x.z * wb.y.z, tb2 + b.t1, b.t2, wb.z);
}`;
        const p2g2Sub0SgPairs = `
    if (p2g2_pair_scatter) {
        for (var q_base = 0u; q_base < nq2; q_base += 128u) {
            let pi = q_base + lid;
            let valid = pi < nq2;
            var lbase = 0u;
            var wa = AxisW(vec3f(0.0), vec3f(0.0), vec3f(0.0));
            var wb = AxisW(vec3f(0.0), vec3f(0.0), vec3f(0.0));
            var fa = Affine(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
            var fb = Affine(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0));
            if (valid) {
                let pair = group_perm[start + pi];
                let pa = start + (pair & 0xFFFFu);
                let pb = start + (pair >> 16u);
                let pva = pos_buf[pa];
                let pvb = pos_buf[pb];
                let raw_a = vel_cmat_buf[u32(pva.w)];
                let raw_b = vel_cmat_buf[u32(pvb.w)];
                let cell = floor(pva.xyz);
                let l = vec3u(vec3i(cell) - o);
                lbase = l.x * 71u + l.y * 9u + l.z;
                let da = pva.xyz - (cell + 0.5);
                let db = pvb.xyz - (cell + 0.5);
                wa = axisWeights(da);
                wb = axisWeights(db);
                let dens = densityPair8(lbase, wa, wb);
                fa = particleAffine(unpackVelC(raw_a), da, dens.x, inv_rest, four_dt);
                fb = particleAffine(unpackVelC(raw_b), db, dens.y, inv_rest, four_dt);
            }
            let tag = select(0xFFFFFFFFu, lbase, valid);
            let peer_tag = subgroupShuffleXor(tag, 1u);
        let pair_ok = valid && (peer_tag == tag);
            let do_write = valid && (!pair_ok || (sg_lid & 1u) == 0u);
            scatterQuadPair8(lbase, do_write, pair_ok, wa, fa, wb, fb);
        }
        let p_base_w = start + nq2;
        for (var pi = lid; pi < np; pi += 128u) {
            let pair = group_perm[p_base_w + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let pva = pos_buf[pa];
            let pvb = pos_buf[pb];
            let raw_a = vel_cmat_buf[u32(pva.w)];
            let raw_b = vel_cmat_buf[u32(pvb.w)];
            let cell = floor(pva.xyz);
            let l = vec3u(vec3i(cell) - o);
            let lbase = l.x * 71u + l.y * 9u + l.z;
            let da = pva.xyz - (cell + 0.5);
            let db = pvb.xyz - (cell + 0.5);
            let wa = axisWeights(da);
            let wb = axisWeights(db);
            let dens = densityPair8(lbase, wa, wb);
            let fa = particleAffine(unpackVelC(raw_a), da, dens.x, inv_rest, four_dt);
            let fb = particleAffine(unpackVelC(raw_b), db, dens.y, inv_rest, four_dt);
            scatterPair8(lbase, wa, fa, wb, fb);
        }
    } else {
        for (var pi = lid; pi < np_all; pi += 128u) {
            let pair = group_perm[start + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let pva = pos_buf[pa];
            let pvb = pos_buf[pb];
            let raw_a = vel_cmat_buf[u32(pva.w)];
            let raw_b = vel_cmat_buf[u32(pvb.w)];
            let cell = floor(pva.xyz);
            let l = vec3u(vec3i(cell) - o);
            let lbase = l.x * 71u + l.y * 9u + l.z;
            let da = pva.xyz - (cell + 0.5);
            let db = pvb.xyz - (cell + 0.5);
            let wa = axisWeights(da);
            let wb = axisWeights(db);
            let dens = densityPair8(lbase, wa, wb);
            let fa = particleAffine(unpackVelC(raw_a), da, dens.x, inv_rest, four_dt);
            let fb = particleAffine(unpackVelC(raw_b), db, dens.y, inv_rest, four_dt);
            scatter8(lbase, wa, fa);
            scatter8(lbase, wb, fb);
        }
    }`;
        const buildP2G2Code = (half, sg) => {
            let src = p2g_2;
            if (half) {
                src = src
                    .replace(blockRe('P2G2_MASS_T'), 'f16')
                    .replace(blockRe('P2G2_HELPERS'), massH(8) + massH(10));
            }
            if (sg) {
                src = src
                    .replace(blockRe('P2G2_SG_DECL'), 'var<workgroup> s_nq2: u32;')
                    .replace(blockRe('P2G2_SG_FUNCS'), quadPairFn(8, 9, 71))
                    .replace(blockRe('P2G2_SG_PARAMS'), '@builtin(subgroup_invocation_id) sg_lid: u32,')
                    .replace(blockRe('P2G2_SG_STORE_NQ2'), 'if (lid == 0u) { s_nq2 = 2u * (ab.x >> 20u); }')
                    .replace(blockRe('P2G2_SUB0_SYNC'), 'let nq2 = workgroupUniformLoad(&s_nq2);')
                    .replace(blockRe('P2G2_SUB0_PAIRS'), p2g2Sub0SgPairs);
            }
            return (half ? 'enable f16;\n' : '') + (sg ? 'enable subgroups;\n' : '') + src;
        };

        let p2g2Pipes = null;
        this.usingP2G2F16 = false;
        this.usingP2G2Subgroups = false;
        const p2g2Variants = [];
        if (this.gpuCaps.f16 && useMaskSubgroups) p2g2Variants.push([true, true, 'p2g_2_f16_sg']);
        if (this.gpuCaps.f16) p2g2Variants.push([true, false, 'p2g_2_f16']);
        if (useMaskSubgroups) p2g2Variants.push([false, true, 'p2g_2_sg']);
        for (const [half, sg, lbl] of p2g2Variants) {
            this.device.pushErrorScope('validation');
            try {
                const candidate = await compileP2G2(buildP2G2Code(half, sg), lbl);
                const err = await this.device.popErrorScope();
                if (!err) {
                    p2g2Pipes = candidate;
                    this.usingP2G2F16 = half;
                    this.usingP2G2Subgroups = sg;
                    break;
                } else {
                    console.warn(`${lbl} fallback:`, err.message);
                }
            } catch (e) {
                await this.device.popErrorScope().catch(() => {});
                console.warn(`${lbl} fallback:`, e);
            }
        }

        const brickVelStructH = `
struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec4<f16>>,
}`;
        const tilesAoSH = `
var<workgroup> s_v8: array<vec4<f16>, 520>;
var<workgroup> s_v10: array<vec4<f16>, 1010>;`;
        const helpersAoSH = `
fn loadBrickVel(gi: u32) -> vec3f { return vec3f(brick_vel_f16.cells[gi].xyz); }
fn storeTile8(si: u32, gi: u32) { s_v8[si] = brick_vel_f16.cells[gi]; }
fn zeroTile8(si: u32) { s_v8[si] = vec4<f16>(0.0h); }
fn loadTile8(si: u32) -> TileVec { return s_v8[si].xyz; }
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
        const buildG2PCode = (half, sg, hist = false) => {
            let src = g2p;
            if (!hist) {
                src = src.replace(blockRe('G2P_HIST'), '');
            }
            if (half) {
                src = src
                    .replace(blockRe('G2P_BRICK_VEL_STRUCT'), brickVelStructH)
                    .replace(blockRe('G2P_TILES'), tilesAoSH)
                    .replace(blockRe('G2P_T'), 'f16')
                    .replace(blockRe('G2P_HELPERS'), helpersAoSH);
            }
            if (sg) {
                src = src.replace(blockRe('G2P_BBOX_REDUCE'), bboxSG);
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
                const candidate = await compileG2P(buildG2PCode(half, sg, hist), lbl, hist);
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
            clearGridAllPipeline,
            allocBricksSub0Pipeline,
            allocBricksSub1Pipeline,
            updateGridSub1Pipeline,
            updateGridSlowPipeline,
            ducksPipeline,
        ] = await Promise.all([
            sortPipes ? Promise.resolve(sortPipes) : compileSort(sortB6, 'sortB6'),
            p2g1Pipes ? Promise.resolve(p2g1Pipes) : compileP2G1(p2g1Base, 'p2g_1'),
            p2g2Pipes ? Promise.resolve(p2g2Pipes) : compileP2G2(p2g_2, 'p2g_2'),
            g2pPipes ? Promise.resolve(g2pPipes) : compileG2P(buildG2PCode(false, false), 'g2p'),
            this.device.createComputePipelineAsync({
                label: 'emit pipeline',
                layout: 'auto',
                compute: { module: emitModule, entryPoint: 'emit' },
            }),
            this.device.createComputePipelineAsync({
                label: 'clear grid vel+mass pipeline',
                layout: 'auto',
                compute: { module: clearGridModule, entryPoint: 'clearGrid', constants: clearBaseConstants },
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
                        fixed_point_multiplier: fp,
                        wet_mass_threshold: Math.floor(0.3 * fp),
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
        this.clearGridPipeline = clearGridAllPipeline;
        this.allocBricksSub0Pipeline = allocBricksSub0Pipeline;
        this.allocBricksSub1Pipeline = allocBricksSub1Pipeline;
        this.updateGridPipeline = updateGridSub1Pipeline;
        this.updateGridSlowPipeline = updateGridSlowPipeline;
        this.ducksPipeline = ducksPipeline;

        // Sparse 8x8x8 brick pool (dynamic 10240 / 16384 / 24576 cap)
        this.cellMassBuffer = this.device.createBuffer({
            label: `sparse brick mass buffer (${this.brickPoolCap} cap)`,
            size: this.brickMassBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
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
            label: 'pos ping-pong',
            size: 16 * this.particleCapacity,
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
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(this.b6IndirectBuffer, 0, new Uint32Array([0, 1, 1, 0]));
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
        this.scatterBindGroups = [0, 1].map((idx) => this.device.createBindGroup({
            layout: this.scatterPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 2, resource: { buffer: this.posBufs[idx ^ 1] } },
                { binding: 4, resource: { buffer: this.b6CountsBuffer } },
                { binding: 9, resource: { buffer: this.sortParamsBuffer } },
            ],
        }));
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

        this.clearGridBindGroups = [0, 1].map((curInd) => this.device.createBindGroup({
            layout: this.clearGridPipeline.getBindGroupLayout(0),
            entries: [
                { binding: 1, resource: { buffer: this.cellMassBuffer } },
                { binding: 2, resource: { buffer: this.indirectArgsBufs[curInd] } },
                { binding: 3, resource: { buffer: this.cellVelF16Buffer } },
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

        const makeP2G2BG = (pipeline, idx) => this.device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [
                { binding: 0, resource: { buffer: this.posBufs[idx] } },
                { binding: 1, resource: { buffer: this.velCmatBuffer } },
                { binding: 2, resource: { buffer: this.cellVelBuffer } },
                { binding: 3, resource: { buffer: this.cellMassBuffer } },
                { binding: 4, resource: { buffer: this.activeBinsBuffer } },
                { binding: 6, resource: { buffer: this.simUniformsBuffer } },
                { binding: 8, resource: { buffer: this.groupPermBuffer } },
                { binding: 9, resource: { buffer: this.b6IndirectBuffer } },
            ],
        });
        this.p2g2Sub0BindGroups = [0, 1].map((idx) => makeP2G2BG(this.p2g2Sub0Pipeline, idx));
        this.p2g2Sub1BindGroups = [0, 1].map((idx) => makeP2G2BG(this.p2g2Sub1Pipeline, idx));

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
                { binding: 2, resource: { buffer: this.cellMassBuffer } },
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
            label: `position + speed buffer (${aligned})`,
            size: 16 * aligned,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        const newPosScratchBuffer = this.device.createBuffer({
            label: `pos ping-pong (${aligned})`,
            size: 16 * aligned,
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
            this._updateBrickByteSizes();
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
        }

        const enc = this.device.createCommandEncoder();
        if (this.numParticles > 0) {
            const pBytes = this.numParticles * 16;
            enc.copyBufferToBuffer(oldActivePos, 0, newPosBuffer, 0, pBytes);
            enc.copyBufferToBuffer(oldVelCmat, 0, newVelCmatBuffer, 0, pBytes);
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
        this.recycleThreshold = Math.round(this.targetParticles * 0.45);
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
        if (this.numParticles !== this.lastUploadedParticles || simDt !== this.lastUploadedDt || singleFlag !== this.lastUploadedSingle) {
            this.simUniformsFloats[4] = simDt;
            this.simUniformsUints[6] = this.numParticles;
            this.simUniformsUints[7] = singleFlag;
            this.device.queue.writeBuffer(this.simUniformsBuffer, 0, this.simUniformsBufferData);
            this.lastUploadedParticles = this.numParticles;
            this.lastUploadedDt = simDt;
            this.lastUploadedSingle = singleFlag;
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
            if (duckCount !== this._duckW0 || duckTick !== this._duckW1 || duckDt !== this._duckW2 || duckBounce !== this._duckW3) {
                this.duckParamsUints[0] = duckCount;
                this.duckParamsUints[1] = duckTick;
                this.duckParamsFloats[2] = duckDt;
                this.duckParamsFloats[3] = duckBounce;
                this.device.queue.writeBuffer(this.duckParamsBuffer, 0, this.duckParamsData);
                this._duckW0 = duckCount;
                this._duckW1 = duckTick;
                this._duckW2 = duckDt;
                this._duckW3 = duckBounce;
            }
        } else if (this._duckW0 !== 0) {
            this.duckParamsUints[0] = 0;
            this.device.queue.writeBuffer(this.duckParamsBuffer, 0, this.duckParamsData);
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
        if (onBeforeComputePass) {
            onBeforeComputePass(commandEncoder, this.numParticles);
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
            computePass.setBindGroup(0, this.scatterBindGroups[this.bufIdx]);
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
            computePass.setPipeline(this.clearGridPipeline);
            computePass.setBindGroup(0, this.clearGridBindGroups[curInd]);
            computePass.dispatchWorkgroupsIndirect(this.indirectArgsBufs[prevInd], 0);

            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, i === 0 ? 'allocBricks_0' : 'allocBricks_1');
            if (isFreshSorted) {
                computePass.setPipeline(this.allocBricksSub0Pipeline);
                computePass.setBindGroup(0, this.allocBricksSub0BindGroups[curInd]);
            } else {
                computePass.setPipeline(this.allocBricksSub1Pipeline);
                computePass.setBindGroup(0, this.allocBricksSub1BindGroups[curInd]);
            }
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);

            if (profiler) computePass = profiler.nextCompute(commandEncoder, computePass, isFreshSorted ? 'p2g_1_sub0' : (i === 0 ? 'p2g_1_sub1_0' : 'p2g_1_sub1_1'));
            if (isFreshSorted) {
                computePass.setPipeline(this.p2g1Sub0Pipeline);
                computePass.setBindGroup(0, this.p2g1Sub0BindGroups[bi]);
            } else {
                computePass.setPipeline(this.p2g1Sub1Pipeline);
                computePass.setBindGroup(0, this.p2g1Sub1BindGroups[bi]);
            }
            computePass.dispatchWorkgroupsIndirect(this.b6IndirectBuffer, 0);

            if (isLast && onAfterFinalMass) {
                onAfterFinalMass(computePass);
            }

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
            computePass.setPipeline(singleSubstep ? this.updateGridSlowPipeline : this.updateGridPipeline);
            computePass.setBindGroup(0, singleSubstep ? this.updateGridSlowBindGroup : this.updateGridBindGroup);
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
