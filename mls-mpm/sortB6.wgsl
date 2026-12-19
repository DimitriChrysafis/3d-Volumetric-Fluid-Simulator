// Portable high-throughput B6 spatial sort for split particles (8B 18/18/19/9 packed pos or 16B vec4f pos + 16B unified vel+C vec4<u32>):
// - Emits packed active_bins vec4<u32>(bin_id, start, end, packed_origin) eliminating div/mods in P2G/G2P
// - Block-strided fused emit_histogram matching emit.wgsl + per-warp 3x3x3 anchors + 108-lane parallel flush

struct SortParams {
    particle_count: u32,
    num_bins: u32,
    num_groups: u32,
    _pad: u32,
}

struct EmitParams {
    old_count: u32,
    new_count: u32,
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

/*POS_PACK_FNS*//*END_POS_PACK_FNS*/

/*POS_FNS*/
alias PosRaw = vec2<u32>;
fn rawBinCoord(raw: PosRaw) -> vec3<u32> {
    let c = min(unpackQ(raw) >> vec3<u32>(10u), vec3<u32>(u32(max_x), u32(max_y), u32(max_z)));
    return (c * 10923u) >> vec3<u32>(16u);
}
fn loadOutPos(p: u32) -> vec3f { return unpackPos(pos_out[p]); }
fn storeEmitPos(idx: u32, pos: vec3f, v_len: f32) -> vec3f {
    let q = quantizePos(pos, idx, emit_params.frame_seed ^ 0x51a7c3d1u);
    pos_out[idx] = packQ(q, encodeSpeed9(v_len));
    return vec3f(q) * (1.0 / 1024.0);
}
fn scatterWrite(dst: u32, pid: u32, raw: PosRaw) {
    pos_out[dst] = raw;
    sort_pid.pid[dst] = pid;
}
/*END_POS_FNS*/

/*POS_DECL*/
struct SortPidScratch {
    map: array<u32, 35964>,
    pid: array<u32>,
}
@group(0) @binding(0) var<storage, read> pos_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> pos_out: array<vec2<u32>>;
@group(0) @binding(13) var<storage, read_write> sort_pid: SortPidScratch;
/*END_POS_DECL*/
@group(0) @binding(3) var<storage, read_write> vel_cmat_out: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> group_sums: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> bin_starts: array<u32>;
@group(0) @binding(7) var<storage, read_write> active_bins: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> b6_indirect: array<atomic<u32>, 8>;
@group(0) @binding(9) var<uniform> params: SortParams;
@group(0) @binding(14) var<storage, read> vis_in: array<u32>;
@group(0) @binding(15) var<storage, read_write> vis_out: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> recycle_counter: array<atomic<u32>, 1>;
@group(0) @binding(11) var<uniform> emit_params: EmitParams;

fn pcg(v_in: u32) -> u32 {
    let state = v_in * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand3(seed: u32) -> vec3f {
    let h0 = pcg(seed);
    let h1 = pcg(h0);
    let h2 = pcg(h1);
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

var<workgroup> wg_anchor: array<vec3<u32>, 4>;
var<workgroup> wg_cnt: array<atomic<u32>, 108>;
var<workgroup> wg_off: array<u32, 108>;

@compute @workgroup_size(128)
fn emit_histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let pid = id.x + (wg.y << 22u);
    let lid = lid_v.x;
    let warp = lid >> 5u;
    let stride = emit_params.slice_stride;
    let phase = emit_params.frame_seed & (max(stride, 1u) - 1u);
    let block_eligible = stride <= 1u || ((pid >> 7u) & (stride - 1u)) == phase;
    let in_range = pid < params.particle_count;
    var bc = vec3<u32>(0u);

    if (in_range) {
        var pos: vec3f;
        if (pid >= emit_params.old_count) {
            let seed = (pid * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 26699u;
            if (emit_params.emit_mode == 1u) {
                pos = writeCannonParticleFused(pid, rand3(seed));
            } else {
                pos = writeRiverParticleFused(pid, rand3(seed));
            }
        } else {
            pos = loadOutPos(pid);
            if (emit_params.max_recycle > 0u && block_eligible) {
                let dy = pos.y - FLUME_MID_Y;
                let dz = pos.z - FLUME_MID_Z;
                let qy = dy * emit_params.flume_cos + dz * emit_params.flume_sin;
                let qz = -dy * emit_params.flume_sin + dz * emit_params.flume_cos;
                let stray = pos.y < 4.0;
                if (qz > 132.0 || stray || pos.x < 16.0 || pos.x > 212.0 || (qy < -1.5 && qz > -136.0)) {
                    var eligible = true;
                    if (stride <= 1u) {
                        let seed = (pid * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 26699u;
                        let gate = select(pcg(seed ^ 0x9e3779b9u) & 7u, 0u, stray);
                        eligible = gate == 0u;
                    }
                    if (eligible && atomicLoad(&recycle_counter[0]) < emit_params.max_recycle) {
                        let slot = atomicAdd(&recycle_counter[0], 1u);
                        if (slot < emit_params.max_recycle) {
                            let rseed = (pid * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 0x517cc1b7u;
                            pos = writeRiverParticleFused(pid, rand3(rseed));
                        }
                    }
                }
            }
        }
        bc = binCoordOf(pos);
    }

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
            let bx = aw.x + dx - 1u;
            let by = aw.y + dy - 1u;
            let bz = aw.z + dz - 1u;
            atomicAdd(&counts[binIdFromCoord(vec3<u32>(bx, by, bz))], c);
        }
    }
}

@compute @workgroup_size(128)
fn histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let pid = id.x + (wg.y << 22u);
    let lid = lid_v.x;
    let warp = lid >> 5u;
    let in_range = pid < params.particle_count;
    var bc = vec3<u32>(0u);
    if (in_range) {
        bc = rawBinCoord(pos_in[pid]);
    }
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
            let bx = aw.x + dx - 1u;
            let by = aw.y + dy - 1u;
            let bz = aw.z + dz - 1u;
            atomicAdd(&counts[binIdFromCoord(vec3<u32>(bx, by, bz))], c);
        }
    }
}

var<workgroup> smem: array<u32, 256>;
var<workgroup> wg_h_cnt: atomic<u32>;
var<workgroup> wg_total_s: u32;

fn chunks(cnt: u32) -> u32 {
    if (cnt < heavy_bin_threshold) { return 0u; }
    return (cnt + max_chunk_particles - 1u) / max_chunk_particles;
}

@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let base_idx = wg.x * 1024u + lid * 4u;
    let nb = params.num_bins;
    var c0 = 0u; var c1 = 0u; var c2 = 0u; var c3 = 0u;
    if (base_idx + 0u < nb) { c0 = atomicLoad(&counts[base_idx + 0u]); }
    if (base_idx + 1u < nb) { c1 = atomicLoad(&counts[base_idx + 1u]); }
    if (base_idx + 2u < nb) { c2 = atomicLoad(&counts[base_idx + 2u]); }
    if (base_idx + 3u < nb) { c3 = atomicLoad(&counts[base_idx + 3u]); }

    let s01 = c0 + c1;
    let s012 = s01 + c2;
    let sum4 = s012 + c3;
    smem[lid] = sum4;
    if (sum4 > 0u) {
        let h4 = chunks(c0) + chunks(c1) + chunks(c2) + chunks(c3);
        let l4 = u32(c0 > 0u && c0 < heavy_bin_threshold) + u32(c1 > 0u && c1 < heavy_bin_threshold)
               + u32(c2 > 0u && c2 < heavy_bin_threshold) + u32(c3 > 0u && c3 < heavy_bin_threshold);
        atomicAdd(&wg_h_cnt, (h4 << 16u) | l4);
    }
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d >>= 1u) {
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            smem[bi] += smem[ai];
        }
        offset <<= 1u;
        workgroupBarrier();
    }

    if (lid == 0u) {
        let total = smem[255];
        wg_total_s = total;
        if (total == 0u) {
            group_sums[wg.x] = vec4<u32>(0u);
        } else {
            let hl = atomicLoad(&wg_h_cnt);
            group_sums[wg.x] = vec4<u32>(total, hl >> 16u, hl & 0xFFFFu, 1u);
        }
        smem[255] = 0u;
    }
    workgroupBarrier();
    if (workgroupUniformLoad(&wg_total_s) == 0u) { return; }

    for (var d = 1u; d < 256u; d <<= 1u) {
        offset >>= 1u;
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            let t = smem[ai];
            smem[ai] = smem[bi];
            smem[bi] += t;
        }
        workgroupBarrier();
    }

    let p0 = smem[lid];
    if (base_idx + 0u < nb) { bin_starts[base_idx + 0u] = p0; }
    if (base_idx + 1u < nb) { bin_starts[base_idx + 1u] = p0 + c0; }
    if (base_idx + 2u < nb) { bin_starts[base_idx + 2u] = p0 + s01; }
    if (base_idx + 3u < nb) { bin_starts[base_idx + 3u] = p0 + s012; }
}

fn emitChunks(b: u32, start: u32, cnt: u32, ch: u32, slot: u32) {
    let origin = packBinOrigin(b);
    if (ch == 1u) {
        active_bins[slot] = vec4<u32>(b, start, start + cnt, origin);
        return;
    }
    let width = cnt / ch;
    let rem = cnt % ch;
    var cs = start;
    for (var k = 1u; k <= ch; k++) {
        let ce = start + width * k + (rem * k) / ch;
        active_bins[slot + k - 1u] = vec4<u32>(b, cs, ce, origin);
        cs = ce;
    }
}

var<workgroup> wg_gs_pref: array<vec3<u32>, 256>;
var<workgroup> wg_gs_tot: array<vec3<u32>, 256>;
var<workgroup> wg_gs_self: vec4<u32>;
var<workgroup> wg_gs_self_w: u32;

@compute @workgroup_size(256)
fn finalize_bins(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let ng = params.num_groups;
    if (lid == 0u) {
        let sg = group_sums[wg.x];
        wg_gs_self = sg;
        wg_gs_self_w = sg.w;
    }
    let self_w = workgroupUniformLoad(&wg_gs_self_w);
    if (wg.x != 0u && self_w == 0u) { return; }
    var p_acc = vec3<u32>(0u);
    var t_acc = vec3<u32>(0u);
    for (var g = lid; g < ng; g += 256u) {
        let group = group_sums[g];
        t_acc += group.xyz;
        if (g < wg.x) { p_acc += group.xyz; }
    }
    wg_gs_pref[lid] = p_acc;
    wg_gs_tot[lid] = t_acc;
    workgroupBarrier();

    if (ng > 128u) {
        if (lid < 128u) {
            wg_gs_pref[lid] += wg_gs_pref[lid + 128u];
            wg_gs_tot[lid] += wg_gs_tot[lid + 128u];
        }
        workgroupBarrier();
    }
    if (ng > 64u) {
        if (lid < 64u) {
            wg_gs_pref[lid] += wg_gs_pref[lid + 64u];
            wg_gs_tot[lid] += wg_gs_tot[lid + 64u];
        }
        workgroupBarrier();
    }
    if (lid < 32u) {
        wg_gs_pref[lid] += wg_gs_pref[lid + 32u];
        wg_gs_tot[lid] += wg_gs_tot[lid + 32u];
    }
    workgroupBarrier();
    if (lid < 16u) {
        wg_gs_pref[lid] += wg_gs_pref[lid + 16u];
        wg_gs_tot[lid] += wg_gs_tot[lid + 16u];
    }
    workgroupBarrier();
    if (lid < 8u) {
        wg_gs_pref[lid] += wg_gs_pref[lid + 8u];
        wg_gs_tot[lid] += wg_gs_tot[lid + 8u];
    }
    workgroupBarrier();
    if (lid < 4u) {
        wg_gs_pref[lid] += wg_gs_pref[lid + 4u];
        wg_gs_tot[lid] += wg_gs_tot[lid + 4u];
    }
    workgroupBarrier();
    if (lid < 2u) {
        wg_gs_pref[lid] += wg_gs_pref[lid + 2u];
        wg_gs_tot[lid] += wg_gs_tot[lid + 2u];
    }
    workgroupBarrier();
    let pref = wg_gs_pref[0] + wg_gs_pref[1];
    let acc = wg_gs_tot[0] + wg_gs_tot[1];
    let gs = wg_gs_self;
    let p_base = pref.x;
    let h_base = pref.y;
    let local_total = gs.x;
    let l_base = acc.y + pref.z;
    if (wg.x == 0u && lid == 0u) {
        group_sums[ng] = vec4<u32>(acc, 0u);
        let n = acc.y + acc.z;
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
    if (gs.w == 0u) { return; }
    let base_idx = wg.x * 1024u + lid * 4u;
    let nb = params.num_bins;
    var st0 = local_total; var st1 = local_total;
    var st2 = local_total; var st3 = local_total;
    var st4 = local_total;
    if (base_idx + 0u < nb) { st0 = bin_starts[base_idx + 0u]; }
    if (base_idx + 1u < nb) { st1 = bin_starts[base_idx + 1u]; }
    if (base_idx + 2u < nb) { st2 = bin_starts[base_idx + 2u]; }
    if (base_idx + 3u < nb) { st3 = bin_starts[base_idx + 3u]; }
    if (lid < 255u && base_idx + 4u < nb) { st4 = bin_starts[base_idx + 4u]; }
    let local_starts = vec4<u32>(st0, st1, st2, st3);
    let cnt = vec4<u32>(st1, st2, st3, st4) - local_starts;
    let starts = local_starts + vec4<u32>(p_base);
    if (cnt.x > 0u) { atomicStore(&counts[base_idx + 0u], starts.x); }
    if (cnt.y > 0u) { atomicStore(&counts[base_idx + 1u], starts.y); }
    if (cnt.z > 0u) { atomicStore(&counts[base_idx + 2u], starts.z); }
    if (cnt.w > 0u) { atomicStore(&counts[base_idx + 3u], starts.w); }
    let ch = vec4<u32>(chunks(cnt.x), chunks(cnt.y), chunks(cnt.z), chunks(cnt.w));
    let h_cnt = ch.x + ch.y + ch.z + ch.w;
    let light = vec4<u32>(cnt > vec4<u32>(0u)) - vec4<u32>(ch > vec4<u32>(0u));
    let l_cnt = light.x + light.y + light.z + light.w;
    let hl = (h_cnt << 16u) | l_cnt;
    if (hl == 0u) { return; }
    let slot_hl = atomicAdd(&wg_h_cnt, hl);
    if (h_cnt > 0u) {
        var hs = h_base + (slot_hl >> 16u);
        if (ch.x > 0u) { emitChunks(base_idx + 0u, starts.x, cnt.x, ch.x, hs); hs += ch.x; }
        if (ch.y > 0u) { emitChunks(base_idx + 1u, starts.y, cnt.y, ch.y, hs); hs += ch.y; }
        if (ch.z > 0u) { emitChunks(base_idx + 2u, starts.z, cnt.z, ch.z, hs); hs += ch.z; }
        if (ch.w > 0u) { emitChunks(base_idx + 3u, starts.w, cnt.w, ch.w, hs); }
    }
    if (l_cnt > 0u) {
        var ls = l_base + (slot_hl & 0xFFFFu);
        if (light.x != 0u) { active_bins[ls] = vec4<u32>(base_idx + 0u, starts.x, starts.x + cnt.x, packBinOrigin(base_idx + 0u)); ls++; }
        if (light.y != 0u) { active_bins[ls] = vec4<u32>(base_idx + 1u, starts.y, starts.y + cnt.y, packBinOrigin(base_idx + 1u)); ls++; }
        if (light.z != 0u) { active_bins[ls] = vec4<u32>(base_idx + 2u, starts.z, starts.z + cnt.z, packBinOrigin(base_idx + 2u)); ls++; }
        if (light.w != 0u) { active_bins[ls] = vec4<u32>(base_idx + 3u, starts.w, starts.w + cnt.w, packBinOrigin(base_idx + 3u)); }
    }
}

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
        scatterWrite(dst, pid, pv);
        if (params._pad != 0u && ((vis_in[pid >> 5u] >> (pid & 31u)) & 1u) != 0u) {
            atomicOr(&vis_out[dst >> 5u], 1u << (dst & 31u));
        }
    }
}
