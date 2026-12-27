// B6 spatial sort for split particles (8B packed pos + 16B unified vel+C).

struct SortParams {
    particle_count: u32,
    num_bins: u32,
    num_groups: u32,
    _pad: u32,
}

struct EmitParams {
    old_count: u32,
    slice_stride: u32,
    frame_seed: u32,
    max_recycle: u32,
    flume_cos: f32,
    flume_sin: f32,
    emit_mode: u32,
}

const FLUME_MID_Y: f32 = 112.0;
const FLUME_MID_Z: f32 = 169.0;
override heavy_bin_threshold: u32 = 512u;
override max_chunk_particles: u32 = 1024u;

override b6_y: u32 = 11u;
override b6_z: u32 = 14u;
override max_x: i32 = 227;
override max_y: i32 = 245;
override max_z: i32 = 317;

alias PosRaw = vec2<u32>;
fn rawBinCoord(raw: PosRaw) -> vec3<u32> {
    let c = min(unpackQ(raw) >> vec3<u32>(10u), vec3<u32>(u32(max_x), u32(max_y), u32(max_z)));
    return (c * 10923u) >> vec3<u32>(16u);
}
fn storeEmitPos(idx: u32, pos: vec3f, v_len: f32) -> vec3f {
    let q = quantizePos(pos, idx, emit_params.frame_seed ^ 0x51a7c3d1u);
    pos_out[idx] = packQ(q, encodeSpeed9(v_len));
    return vec3f(q) * (1.0 / 1024.0);
}

struct SortPidScratch {
    map: array<u32, 35964>,
    pid: array<u32>,
}
@group(0) @binding(0) var<storage, read> pos_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> pos_out: array<vec2<u32>>;
@group(0) @binding(13) var<storage, read_write> sort_pid: SortPidScratch;
@group(0) @binding(3) var<storage, read_write> vel_cmat_out: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> group_sums: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read_write> active_bins: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> b6_indirect: array<atomic<u32>, 8>;
@group(0) @binding(9) var<uniform> params: SortParams;
@group(0) @binding(14) var<storage, read> vis_in: array<u32>;
@group(0) @binding(15) var<storage, read_write> vis_out: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> recycle_counter: array<atomic<u32>, 1>;
@group(0) @binding(11) var<uniform> emit_params: EmitParams;

fn rand3(seed: u32) -> vec3f {
    let h0 = posHash(seed);
    let h1 = posHash(h0);
    let h2 = posHash(h1);
    return vec3f(f32(h0), f32(h1), f32(h2)) * (1.0 / 4294967296.0);
}

fn writeRiverParticleFused(idx: u32, r: vec3f) -> vec3f {
    let x = 20.5 + r.x * 187.0;
    let c = emit_params.flume_cos;
    let s = emit_params.flume_sin;
    let top_y = FLUME_MID_Y + 138.0 * s;
    let top_z = FLUME_MID_Z - 138.0 * c;
    let lip_y = min(top_y + 76.0, 228.0);
    let wy = min(lip_y + 1.1 + r.y * 8.2, 241.0);
    let wz = max(5.0, top_z - 14.5 + r.z * 14.8);

    let c_prof = 1.0 - 0.12 * abs(r.x * 2.0 - 1.0);
    let vz = (1.18 + s * 0.35) * c_prof;
    let vy = -0.06;
    let v_len = sqrt(vy * vy + vz * vz);
    let qpos = storeEmitPos(idx, vec3f(x, wy, wz), v_len);
    vel_cmat_out[idx] = vec4<u32>(pack2x16float(vec2f(0.0, vy)), pack2x16float(vec2f(vz, 0.0)), 0u, 0u);
    return qpos;
}

fn writeCannonParticleFused(idx: u32, r: vec3f) -> vec3f {
    let x = 36.0 + r.x * 156.0;
    let qz = -90.0 + r.z * 78.0;
    let c = emit_params.flume_cos;
    let s = emit_params.flume_sin;
    let qy_cap = min(62.0, max(24.0, (124.0 + qz * s) / max(c, 0.5)));
    let qy_lo = max(12.0, qy_cap - 24.0);
    let qy = qy_lo + r.y * (qy_cap - qy_lo);
    let wy = FLUME_MID_Y + qy * c - qz * s;
    let wz = FLUME_MID_Z + qy * s + qz * c;
    let vx = (r.x - 0.5) * 0.45;
    let v_qy = -2.20;
    let v_qz = 3.40;
    let vy = v_qy * c - v_qz * s;
    let vz = v_qy * s + v_qz * c;
    let v_len = sqrt(vx * vx + vy * vy + vz * vz);
    let qpos = storeEmitPos(idx, vec3f(x, wy, wz), v_len);
    vel_cmat_out[idx] = vec4<u32>(pack2x16float(vec2f(vx, vy)), pack2x16float(vec2f(vz, 0.0)), 0u, 0u);
    return qpos;
}

fn emitNewParticle(pid: u32) -> vec3f {
    let seed = (pid * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 26699u;
    if (emit_params.emit_mode == 1u) {
        return writeCannonParticleFused(pid, rand3(seed));
    }
    return writeRiverParticleFused(pid, rand3(seed));
}

fn binCoordOf(pos: vec3f) -> vec3<u32> {
    let ix = u32(clamp(pos.x, 0.0, f32(max_x)));
    let iy = u32(clamp(pos.y, 0.0, f32(max_y)));
    let iz = u32(clamp(pos.z, 0.0, f32(max_z)));
    return vec3<u32>((ix * 10923u) >> 16u, (iy * 10923u) >> 16u, (iz * 10923u) >> 16u);
}

fn binIdFromCoord(bc: vec3<u32>) -> u32 {
    let sid = ((bc.x >> 2u) * b6_y + (bc.y >> 2u)) * b6_z + (bc.z >> 2u);
    let lo = ((bc.x & 1u) << 2u) | ((bc.y & 1u) << 1u) | (bc.z & 1u);
    let hi = ((bc.x & 2u) << 4u) | ((bc.y & 2u) << 3u) | ((bc.z & 2u) << 2u);
    return (sid << 6u) | hi | lo;
}

fn packBinOrigin(b: u32) -> u32 {
    let sid = b >> 6u;
    let sz = sid % b6_z;
    let rem = sid / b6_z;
    let sy = rem % b6_y;
    let sx = rem / b6_y;
    let m = b & 63u;
    let bx = (sx << 2u) | ((m >> 2u) & 1u) | ((m >> 4u) & 2u);
    let by = (sy << 2u) | ((m >> 1u) & 1u) | ((m >> 3u) & 2u);
    let bz = (sz << 2u) | (m & 1u) | ((m >> 2u) & 2u);
    return ((bx * 6u) << 20u) | ((by * 6u) << 10u) | (bz * 6u);
}

fn wantRecycle(pid: u32, pos: vec3f, stride: u32) -> bool {
    let dy = pos.y - FLUME_MID_Y;
    let dz = pos.z - FLUME_MID_Z;
    let qy = dy * emit_params.flume_cos + dz * emit_params.flume_sin;
    let qz = -dy * emit_params.flume_sin + dz * emit_params.flume_cos;
    let stray = pos.y < 4.0;
    if (!(qz > 132.0 || stray || pos.x < 16.0 || pos.x > 212.0 || (qy < -1.5 && qz > -136.0))) {
        return false;
    }
    if (stride <= 1u && !stray) {
        let seed = (pid * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 26699u;
        return (posHash(seed ^ 0x9e3779b9u) & 7u) == 0u;
    }
    return true;
}

fn chunks(cnt: u32) -> u32 {
    if (cnt < heavy_bin_threshold) { return 0u; }
    return (cnt + max_chunk_particles - 1u) / max_chunk_particles;
}

struct HL4 {
    ch: vec4<u32>,
    light: vec4<u32>,
    sums: u32,
}

fn loadCounts4(base_idx: u32, nb: u32) -> vec4<u32> {
    var c = vec4<u32>(0u);
    if (base_idx + 0u < nb) { c.x = atomicLoad(&counts[base_idx + 0u]); }
    if (base_idx + 1u < nb) { c.y = atomicLoad(&counts[base_idx + 1u]); }
    if (base_idx + 2u < nb) { c.z = atomicLoad(&counts[base_idx + 2u]); }
    if (base_idx + 3u < nb) { c.w = atomicLoad(&counts[base_idx + 3u]); }
    return c;
}

fn computeHL4(c: vec4<u32>) -> HL4 {
    let ch = vec4<u32>(chunks(c.x), chunks(c.y), chunks(c.z), chunks(c.w));
    let light = vec4<u32>(c > vec4<u32>(0u)) - vec4<u32>(ch > vec4<u32>(0u));
    let sums = ((ch.x + ch.y + ch.z + ch.w) << 16u) | (light.x + light.y + light.z + light.w);
    return HL4(ch, light, sums);
}

fn emitChunks(b: u32, start: u32, cnt: u32, ch: u32, slot: u32, origin: u32) {
    if (ch == 1u) {
        active_bins[slot] = vec4<u32>(b, start, start + cnt, origin);
        return;
    }
    let width = cnt / ch;
    let rem = cnt % ch;
    var cs = start;
    for (var k = 1u; k <= ch; k++) {
        let ce = cs + width + select(0u, 1u, k <= rem);
        active_bins[slot + k - 1u] = vec4<u32>(b, cs, ce, origin);
        cs = ce;
    }
}

fn writeB6Indirect(tot_y: u32, tot_z: u32) {
    let n = tot_y + tot_z;
    let n4 = (n + 3u) >> 2u;
    atomicStore(&b6_indirect[0], min(n, 32768u));
    atomicStore(&b6_indirect[1], (n + 32767u) / 32768u);
    atomicStore(&b6_indirect[2], 1u);
    atomicStore(&b6_indirect[3], n);
    atomicStore(&b6_indirect[4], min(n4, 32768u));
    atomicStore(&b6_indirect[5], (n4 + 32767u) >> 15u);
    atomicStore(&b6_indirect[6], 1u);
    atomicStore(&b6_indirect[7], 0u);
}

fn emitFinalizedBins(
    base_idx: u32, p0: u32, c: vec4<u32>, s01: u32, s012: u32,
    hl4: HL4, sub_orig: u32, lid: u32, hs_in: u32, ls_in: u32,
) {
    let starts = vec4<u32>(p0, p0 + c.x, p0 + s01, p0 + s012);
    if (c.x > 0u) { atomicStore(&counts[base_idx + 0u], starts.x); }
    if (c.y > 0u) { atomicStore(&counts[base_idx + 1u], starts.y); }
    if (c.z > 0u) { atomicStore(&counts[base_idx + 2u], starts.z); }
    if (c.w > 0u) { atomicStore(&counts[base_idx + 3u], starts.w); }

    let orig0 = sub_orig
              + (((((lid & 1u) | ((lid >> 2u) & 2u)) * 6u) << 20u)
              |  ((((lid >> 1u) & 2u) * 6u) << 10u)
              |  ((lid & 2u) * 6u));
    if ((hl4.sums >> 16u) > 0u) {
        var hs = hs_in;
        if (hl4.ch.x > 0u) { emitChunks(base_idx + 0u, starts.x, c.x, hl4.ch.x, hs, orig0); hs += hl4.ch.x; }
        if (hl4.ch.y > 0u) { emitChunks(base_idx + 1u, starts.y, c.y, hl4.ch.y, hs, orig0 + 6u); hs += hl4.ch.y; }
        if (hl4.ch.z > 0u) { emitChunks(base_idx + 2u, starts.z, c.z, hl4.ch.z, hs, orig0 + (6u << 10u)); hs += hl4.ch.z; }
        if (hl4.ch.w > 0u) { emitChunks(base_idx + 3u, starts.w, c.w, hl4.ch.w, hs, orig0 + ((6u << 10u) | 6u)); }
    }
    if ((hl4.sums & 0xFFFFu) > 0u) {
        var ls = ls_in;
        if (hl4.light.x != 0u) { active_bins[ls] = vec4<u32>(base_idx + 0u, starts.x, starts.x + c.x, orig0); ls++; }
        if (hl4.light.y != 0u) { active_bins[ls] = vec4<u32>(base_idx + 1u, starts.y, starts.y + c.y, orig0 + 6u); ls++; }
        if (hl4.light.z != 0u) { active_bins[ls] = vec4<u32>(base_idx + 2u, starts.z, starts.z + c.z, orig0 + (6u << 10u)); ls++; }
        if (hl4.light.w != 0u) { active_bins[ls] = vec4<u32>(base_idx + 3u, starts.w, starts.w + c.w, orig0 + ((6u << 10u) | 6u)); }
    }
}

var<workgroup> wg_anchor: array<vec3<u32>, 4>;
var<workgroup> wg_cnt: array<atomic<u32>, 108>;
var<workgroup> wg_off: array<u32, 108>;
var<workgroup> wg_sb_orig: array<u32, 16>;

/*SORT_PORTABLE*/
fn flushWarpHist(lid: u32, in_range: bool, bc: vec3<u32>) {
    let warp = lid >> 5u;
    if ((lid & 31u) == 16u) {
        wg_anchor[warp] = select(vec3<u32>(1u), bc, in_range);
    }
    workgroupBarrier();

    let anc = wg_anchor[warp];
    let warp_off = warp * 27u;
    if (in_range) {
        let dx = bc.x + 1u - anc.x;
        let dy = bc.y + 1u - anc.y;
        let dz = bc.z + 1u - anc.z;
        if (dx < 3u && dy < 3u && dz < 3u) {
            let slot = (dx * 3u + dy) * 3u + dz;
            atomicAdd(&wg_cnt[warp_off + slot], 1u);
        } else {
            atomicAdd(&counts[binIdFromCoord(bc)], 1u);
        }
    }
    workgroupBarrier();

    if (lid < 108u) {
        let c = atomicLoad(&wg_cnt[lid]);
        if (c > 0u) {
            let w = lid / 27u;
            let s = lid - w * 27u;
            let dx = s / 9u;
            let rem = s - dx * 9u;
            let dy = rem / 3u;
            let dz = rem - dy * 3u;
            let aw = wg_anchor[w];
            atomicAdd(&counts[binIdFromCoord(vec3<u32>(aw.x + dx - 1u, aw.y + dy - 1u, aw.z + dz - 1u))], c);
        }
    }
}

@compute @workgroup_size(128)
fn emit_histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let pid = id.x + (wg.y << 22u);
    let stride = emit_params.slice_stride;
    let phase = emit_params.frame_seed & (max(stride, 1u) - 1u);
    let block_eligible = stride <= 1u || ((pid >> 7u) & (stride - 1u)) == phase;
    let in_range = pid < params.particle_count;
    var bc = vec3<u32>(0u);

    if (in_range) {
        var pos: vec3f;
        if (pid >= emit_params.old_count) {
            pos = emitNewParticle(pid);
        } else {
            pos = unpackPos(pos_out[pid]);
            if (emit_params.max_recycle > 0u && block_eligible && wantRecycle(pid, pos, stride)) {
                if (atomicLoad(&recycle_counter[0]) < emit_params.max_recycle) {
                    let slot = atomicAdd(&recycle_counter[0], 1u);
                    if (slot < emit_params.max_recycle) {
                        let rseed = (pid * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 0x517cc1b7u;
                        pos = writeRiverParticleFused(pid, rand3(rseed));
                    }
                }
            }
        }
        bc = binCoordOf(pos);
    }

    flushWarpHist(lid_v.x, in_range, bc);
}

@compute @workgroup_size(128)
fn histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let pid = id.x + (wg.y << 22u);
    let in_range = pid < params.particle_count;
    var bc = vec3<u32>(0u);
    if (in_range) {
        bc = rawBinCoord(pos_in[pid]);
    }
    flushWarpHist(lid_v.x, in_range, bc);
}

var<workgroup> smem: array<u32, 272>;
var<workgroup> smem_hl: array<u32, 272>;
var<workgroup> blk_sum: array<u32, 16>;
var<workgroup> blk_hl: array<u32, 16>;

@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let c = loadCounts4(wg.x * 1024u + lid * 4u, params.num_bins);
    let sum4 = c.x + c.y + c.z + c.w;
    var hl4 = 0u;
    if (sum4 > 0u) {
        hl4 = computeHL4(c).sums;
    }

    let sidx = lid + (lid >> 4u);
    smem[sidx] = sum4;
    smem_hl[sidx] = hl4;
    workgroupBarrier();

    if (lid < 16u) {
        let base = lid * 17u;
        var s = 0u;
        var h = 0u;
        for (var k = 0u; k < 16u; k++) {
            s += smem[base + k];
            h += smem_hl[base + k];
        }
        blk_sum[lid] = s;
        blk_hl[lid] = h;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var total = 0u;
        var hl_tot = 0u;
        for (var k = 0u; k < 16u; k++) {
            total += blk_sum[k];
            hl_tot += blk_hl[k];
        }
        if (total == 0u) {
            group_sums[wg.x] = vec4<u32>(0u);
        } else {
            group_sums[wg.x] = vec4<u32>(total, hl_tot >> 16u, hl_tot & 0xFFFFu, 1u);
        }
    }
}

var<workgroup> wg_p: array<vec3<u32>, 16>;
var<workgroup> wg_t: array<vec2<u32>, 16>;
var<workgroup> wg_gs_self_w: u32;
var<workgroup> wg_base_p: u32;
var<workgroup> wg_base_h: u32;
var<workgroup> wg_base_l: u32;

@compute @workgroup_size(256)
fn finalize_bins(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let ng = params.num_groups;
    let nb = params.num_bins;
    if (lid == 0u) {
        wg_gs_self_w = group_sums[wg.x].w;
    }
    let self_w = workgroupUniformLoad(&wg_gs_self_w);
    if (wg.x != 0u && self_w == 0u) { return; }

    if (lid < 16u) {
        var p_acc = vec3<u32>(0u);
        var t_acc = vec2<u32>(0u);
        for (var g = lid; g < ng; g += 16u) {
            let group = group_sums[g];
            t_acc += group.yz;
            if (g < wg.x) { p_acc += group.xyz; }
        }
        wg_p[lid] = p_acc;
        wg_t[lid] = t_acc;
        if (self_w != 0u) {
            let sid = wg.x * 16u + lid;
            if (sid < ((nb + 63u) >> 6u)) {
                wg_sb_orig[lid] = packBinOrigin(sid << 6u);
            }
        }
    }

    let base_idx = wg.x * 1024u + lid * 4u;
    let sidx = lid + (lid >> 4u);
    var c = vec4<u32>(0u);
    var s01 = 0u; var s012 = 0u; var sum4 = 0u;
    var hl4 = HL4(vec4<u32>(0u), vec4<u32>(0u), 0u);
    if (self_w != 0u) {
        c = loadCounts4(base_idx, nb);
        s01 = c.x + c.y;
        s012 = s01 + c.z;
        sum4 = s012 + c.w;
        if (sum4 > 0u) {
            hl4 = computeHL4(c);
        }
        smem[sidx] = sum4;
        smem_hl[sidx] = hl4.sums;
    }
    workgroupBarrier();

    if (lid == 64u) {
        var pref = vec3<u32>(0u);
        var tot = vec2<u32>(0u);
        for (var k = 0u; k < 16u; k++) {
            pref += wg_p[k];
            tot += wg_t[k];
        }
        wg_base_p = pref.x;
        wg_base_h = pref.y;
        wg_base_l = tot.x + pref.z;
        if (wg.x == 0u) {
            writeB6Indirect(tot.x, tot.y);
        }
    }
    if (self_w == 0u) { return; }

    if (lid < 16u) {
        let base = lid * 17u;
        var sp = 0u;
        var sh = 0u;
        for (var k = 0u; k < 16u; k++) {
            let vp = smem[base + k];
            smem[base + k] = sp;
            sp += vp;
            let vh = smem_hl[base + k];
            smem_hl[base + k] = sh;
            sh += vh;
        }
        blk_sum[lid] = sp;
        blk_hl[lid] = sh;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var sp = wg_base_p;
        var sh = 0u;
        for (var k = 0u; k < 16u; k++) {
            let vp = blk_sum[k];
            blk_sum[k] = sp;
            sp += vp;
            let vh = blk_hl[k];
            blk_hl[k] = sh;
            sh += vh;
        }
    }
    workgroupBarrier();

    if (sum4 == 0u) { return; }
    let row = lid >> 4u;
    let slot_hl = blk_hl[row] + smem_hl[sidx];
    emitFinalizedBins(
        base_idx,
        blk_sum[row] + smem[sidx],
        c, s01, s012, hl4,
        wg_sb_orig[row], lid,
        wg_base_h + (slot_hl >> 16u),
        wg_base_l + (slot_hl & 0xFFFFu),
    );
}
/*END_SORT_PORTABLE*/

/*SORT_SG*/
fn binIdOf(pos: vec3f) -> u32 {
    return binIdFromCoord(binCoordOf(pos));
}

fn claimRecycle(want_recycle: bool) -> bool {
    let rec_flag = select(0u, 1u, want_recycle);
    let rec_rank = subgroupExclusiveAdd(rec_flag);
    let rec_cnt = subgroupAdd(rec_flag);
    var rec_base_raw = 0xFFFFFFFFu;
    if (subgroupElect() && rec_cnt > 0u) {
        if (atomicLoad(&recycle_counter[0]) < emit_params.max_recycle) {
            rec_base_raw = atomicAdd(&recycle_counter[0], rec_cnt);
        }
    }
    let rec_base = subgroupBroadcastFirst(rec_base_raw);
    return want_recycle && rec_base < emit_params.max_recycle && (rec_base + rec_rank) < emit_params.max_recycle;
}

fn subgroupHistPeel(in_range: bool, my_bin: u32) {
    let is_first = subgroupElect();
    var rem = in_range;
    for (var k = 0u; k < 3u; k++) {
        let b = subgroupMin(select(0xFFFFFFFFu, my_bin, rem));
        let m = rem && (my_bin == b);
        let cnt = subgroupAdd(select(0u, 1u, m));
        if (is_first && b != 0xFFFFFFFFu) {
            atomicAdd(&counts[b], cnt);
        }
        rem = rem && !m;
    }
    if (rem) {
        atomicAdd(&counts[my_bin], 1u);
    }
}

@compute @workgroup_size(128)
fn emit_histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let pid = id.x + (wg.y << 22u);
    let stride = emit_params.slice_stride;
    let phase = emit_params.frame_seed & (max(stride, 1u) - 1u);
    let block_eligible = stride <= 1u || ((pid >> 7u) & (stride - 1u)) == phase;
    let in_range = pid < params.particle_count;

    var pos = vec3f(0.0);
    var want_recycle = false;

    if (in_range) {
        if (pid >= emit_params.old_count) {
            pos = emitNewParticle(pid);
        } else {
            pos = unpackPos(pos_out[pid]);
            if (emit_params.max_recycle > 0u && block_eligible) {
                want_recycle = wantRecycle(pid, pos, stride);
            }
        }
    }

    if (claimRecycle(want_recycle)) {
        let rseed = (pid * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 0x517cc1b7u;
        pos = writeRiverParticleFused(pid, rand3(rseed));
    }

    var my_bin = 0xFFFFFFFFu;
    if (in_range) {
        my_bin = binIdOf(pos);
    }
    subgroupHistPeel(in_range, my_bin);
}

@compute @workgroup_size(128)
fn histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let pid = id.x + (wg.y << 22u);
    let in_range = pid < params.particle_count;
    var my_bin = 0xFFFFFFFFu;
    if (in_range) {
        my_bin = binIdFromCoord(rawBinCoord(pos_in[pid]));
    }
    subgroupHistPeel(in_range, my_bin);
}

var<workgroup> sg_sums: array<u32, 16>;
var<workgroup> sg_hl: array<u32, 16>;
var<workgroup> sg_gs: array<vec3<u32>, 16>;
var<workgroup> wg_gs: vec4<u32>;
var<workgroup> wg_base: vec3<u32>;

@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) num_sg: u32,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let lid = sg_id * sg_size + sg_lid;
    let c = loadCounts4(wg.x * 1024u + lid * 4u, params.num_bins);
    let sum4 = c.x + c.y + c.z + c.w;
    var hl4 = 0u;
    if (sum4 > 0u) {
        hl4 = computeHL4(c).sums;
    }

    let sg_total  = subgroupAdd(sum4);
    let sg_hl_sum = subgroupAdd(hl4);

    if (sg_lid == 0u) {
        sg_sums[sg_id] = sg_total;
        sg_hl[sg_id] = sg_hl_sum;
    }
    workgroupBarrier();

    let v_sum = select(0u, sg_sums[min(sg_lid, 15u)], sg_lid < num_sg);
    let v_hl  = select(0u, sg_hl[min(sg_lid, 15u)], sg_lid < num_sg);
    let wg_total  = subgroupAdd(v_sum);
    let wg_hl_tot = subgroupAdd(v_hl);
    if (sg_id == 0u && sg_lid == 0u) {
        if (wg_total == 0u) {
            group_sums[wg.x] = vec4<u32>(0u);
        } else {
            group_sums[wg.x] = vec4<u32>(wg_total, wg_hl_tot >> 16u, wg_hl_tot & 0xFFFFu, 1u);
        }
    }
}

@compute @workgroup_size(256)
fn finalize_bins(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) num_sg: u32,
    @builtin(subgroup_invocation_id) sg_lid: u32,
    @builtin(subgroup_size) sg_size: u32,
) {
    let lid = sg_id * sg_size + sg_lid;
    let ng = params.num_groups;
    let nb = params.num_bins;
    let base_idx = wg.x * 1024u + lid * 4u;

    var c = vec4<u32>(0u);
    if (group_sums[wg.x].x != 0u) {
        c = loadCounts4(base_idx, nb);
    }
    let s01 = c.x + c.y;
    let s012 = s01 + c.z;
    let sum4 = s012 + c.w;
    var hl4 = HL4(vec4<u32>(0u), vec4<u32>(0u), 0u);
    if (sum4 > 0u) {
        hl4 = computeHL4(c);
    }

    let p_lane = subgroupExclusiveAdd(sum4);
    let hl_lane = subgroupExclusiveAdd(hl4.sums);
    if (sg_lid == sg_size - 1u) {
        sg_sums[sg_id] = p_lane + sum4;
        sg_hl[sg_id] = hl_lane + hl4.sums;
    }
    if (lid < 16u) {
        let sid = wg.x * 16u + lid;
        if (sid < ((nb + 63u) >> 6u)) {
            wg_sb_orig[lid] = packBinOrigin(sid << 6u);
        }
    }

    var v = vec4<u32>(0u);
    if (lid < ng) {
        v = group_sums[lid];
    }
    let px = subgroupExclusiveAdd(v.x);
    let py = subgroupExclusiveAdd(v.y);
    let pz = subgroupExclusiveAdd(v.z);
    if (sg_lid == sg_size - 1u) {
        sg_gs[sg_id] = vec3<u32>(px + v.x, py + v.y, pz + v.z);
    }
    if (lid == wg.x) {
        wg_gs = v;
        wg_base = vec3<u32>(px, py, pz);
    }
    workgroupBarrier();

    let sv = select(vec3<u32>(0u), sg_gs[min(sg_lid, 15u)], sg_lid < num_sg);
    let spx = subgroupExclusiveAdd(sv.x);
    let spy = subgroupExclusiveAdd(sv.y);
    let spz = subgroupExclusiveAdd(sv.z);
    let tot_y = subgroupAdd(sv.y);
    let tot_z = subgroupAdd(sv.z);
    let wg_sg = wg.x / sg_size;
    let base_v = wg_base + vec3<u32>(
        subgroupShuffle(spx, wg_sg),
        subgroupShuffle(spy, wg_sg),
        subgroupShuffle(spz, wg_sg),
    );
    let p_base = base_v.x;
    let h_base = base_v.y;
    let l_base = tot_y + base_v.z;

    let gs = wg_gs;
    if (wg.x == 0u && lid == 0u) {
        writeB6Indirect(tot_y, tot_z);
    }

    let v_sum = select(0u, sg_sums[min(sg_lid, 15u)], sg_lid < num_sg);
    let v_hl  = select(0u, sg_hl[min(sg_lid, 15u)], sg_lid < num_sg);
    let my_p_sg  = subgroupShuffle(subgroupExclusiveAdd(v_sum), sg_id);
    let my_hl_sg = subgroupShuffle(subgroupExclusiveAdd(v_hl), sg_id);

    if (gs.w != 0u && sum4 > 0u) {
        let slot_hl = my_hl_sg + hl_lane;
        emitFinalizedBins(
            base_idx,
            p_base + my_p_sg + p_lane,
            c, s01, s012, hl4,
            wg_sb_orig[lid >> 4u], lid,
            h_base + (slot_hl >> 16u),
            l_base + (slot_hl & 0xFFFFu),
        );
    }
}

struct RecycleBinsRead {
    wg_x: u32,
    wg_y: u32,
    wg_z: u32,
    _pad: u32,
    bins: array<u32>,
}

@group(0) @binding(12) var<storage, read> recycle_bins: RecycleBinsRead;

var<workgroup> rf_iters: u32;

@compute @workgroup_size(128)
fn recycle_fixup(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let idx = wg.x;
    let lid = lid_v.x;
    let valid_wg = idx < recycle_bins.wg_x && idx < arrayLength(&recycle_bins.bins);
    var start = 0u;
    var end = 0u;
    if (valid_wg) {
        let e = recycle_bins.bins[idx];
        let ab = active_bins[e];
        start = ab.y;
        end = ab.z;
    }
    if (lid == 0u) {
        rf_iters = select(0u, (end - start + 127u) >> 7u, valid_wg);
    }
    workgroupBarrier();
    let n_iters = workgroupUniformLoad(&rf_iters);
    let stride = emit_params.slice_stride;
    let phase = emit_params.frame_seed & (max(stride, 1u) - 1u);
    let is_first = subgroupElect();

    for (var it = 0u; it < n_iters; it++) {
        let pid = start + (it << 7u) + lid;
        let in_range = pid < end;
        let block_eligible = stride <= 1u || ((pid >> 7u) & (stride - 1u)) == phase;
        var old_pos = vec3f(0.0);
        var want_recycle = false;

        if (in_range && emit_params.max_recycle > 0u && block_eligible) {
            old_pos = unpackPos(pos_out[pid]);
            want_recycle = wantRecycle(pid, old_pos, stride);
        }

        var did_recycle = false;
        var old_bin = 0xFFFFFFFFu;
        var new_bin = 0xFFFFFFFFu;
        if (claimRecycle(want_recycle)) {
            old_bin = binIdOf(old_pos);
            let rseed = (pid * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 0x517cc1b7u;
            let new_pos = writeRiverParticleFused(pid, rand3(rseed));
            new_bin = binIdOf(new_pos);
            did_recycle = (old_bin != new_bin);
        }

        var orem = did_recycle;
        for (var k = 0u; k < 2u; k++) {
            let ob = subgroupMin(select(0xFFFFFFFFu, old_bin, orem));
            let om = orem && (old_bin == ob);
            let ocnt = subgroupAdd(select(0u, 1u, om));
            if (is_first && ob != 0xFFFFFFFFu) {
                atomicSub(&counts[ob], ocnt);
            }
            orem = orem && !om;
        }
        if (orem) {
            atomicSub(&counts[old_bin], 1u);
        }

        var nrem = did_recycle;
        for (var k = 0u; k < 2u; k++) {
            let nb = subgroupMin(select(0xFFFFFFFFu, new_bin, nrem));
            let nm = nrem && (new_bin == nb);
            let ncnt = subgroupAdd(select(0u, 1u, nm));
            if (is_first && nb != 0xFFFFFFFFu) {
                atomicAdd(&counts[nb], ncnt);
            }
            nrem = nrem && !nm;
        }
        if (nrem) {
            atomicAdd(&counts[new_bin], 1u);
        }
    }
}
/*END_SORT_SG*/

@compute @workgroup_size(128)
fn scatter(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let pid = id.x + (wg.y << 22u);
    let lid = lid_v.x;
    let warp = lid >> 5u;
    let in_range = pid < params.particle_count;
    var pv = PosRaw();
    var bc = vec3<u32>(0u);
    if (in_range) {
        pv = pos_in[pid];
        bc = rawBinCoord(pv);
    }
    if ((lid & 31u) == 16u) {
        wg_anchor[warp] = select(vec3<u32>(1u), bc, in_range);
    }
    workgroupBarrier();

    let anc = wg_anchor[warp];
    let warp_off = warp * 27u;
    var in_nb = false;
    var wslot = 0u;
    var sub_rank = 0u;
    if (in_range) {
        let dx = bc.x + 1u - anc.x;
        let dy = bc.y + 1u - anc.y;
        let dz = bc.z + 1u - anc.z;
        if (dx < 3u && dy < 3u && dz < 3u) {
            in_nb = true;
            wslot = warp_off + (dx * 3u + dy) * 3u + dz;
            sub_rank = atomicAdd(&wg_cnt[wslot], 1u);
        } else {
            sub_rank = atomicAdd(&counts[binIdFromCoord(bc)], 1u);
        }
    }
    workgroupBarrier();

    if (lid < 108u) {
        let c = atomicLoad(&wg_cnt[lid]);
        if (c > 0u) {
            let w = lid / 27u;
            let s = lid - w * 27u;
            let dx = s / 9u;
            let rem = s - dx * 9u;
            let dy = rem / 3u;
            let dz = rem - dy * 3u;
            let aw = wg_anchor[w];
            let bx = aw.x + dx - 1u;
            let by = aw.y + dy - 1u;
            let bz = aw.z + dz - 1u;
            wg_off[lid] = atomicAdd(&counts[binIdFromCoord(vec3<u32>(bx, by, bz))], c);
        }
    }
    workgroupBarrier();

    if (in_range) {
        let dst = select(sub_rank, wg_off[wslot] + sub_rank, in_nb);
        pos_out[dst] = pv;
        sort_pid.pid[dst] = pid;
        if (params._pad != 0u && ((vis_in[pid >> 5u] >> (pid & 31u)) & 1u) != 0u) {
            atomicOr(&vis_out[dst >> 5u], 1u << (dst & 31u));
        }
    }
}
