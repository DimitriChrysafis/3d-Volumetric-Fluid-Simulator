// High-throughput B6 spatial sort for Split 40B particles (16B pos + 8B pack2x16float vel_c8 + 16B c_mats):
// - Fused emit_histogram eliminates redundant 38.4 MB stride-8 DRAM sweep + dispatch + barrier on sorted frames
// - Bank-conflict-free stride-27 4-warp 3x3x3 shared pre-aggregation (gcd(27,32)=1)
// - Single-buffer 2-bucket heavy-first active_b6 (T=512) with zero global atomics in finalize_bins
// - Empty-group early-out + zero-count write skip (4.7x less scan traffic)
// - Early fallback atomic + hoisted vel_in/c_in loads in scatter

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
    _p2: u32,
}

const FLUME_MID_Y: f32 = 120.0;
const FLUME_MID_Z: f32 = 164.0;
const HEAVY_BIN_THRESHOLD: u32 = 512u;

override b6_y: u32 = 41u;
override b6_z: u32 = 53u;
override max_x: i32 = 227;
override max_y: i32 = 245;
override max_z: i32 = 317;

@group(0) @binding(0) var<storage, read> pos_in: array<vec4f>;
@group(0) @binding(1) var<storage, read> vel_in: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> c_in: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> pos_out: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> vel_out: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> c_out: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> group_sums: array<vec4<u32>>;
@group(0) @binding(8) var<storage, read_write> bin_ranges: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read_write> active_b6: array<u32>;
@group(0) @binding(10) var<storage, read_write> b6_indirect: array<atomic<u32>, 3>;
@group(0) @binding(11) var<uniform> params: SortParams;
@group(0) @binding(12) var<storage, read_write> recycle_counter: array<atomic<u32>, 1>;
@group(0) @binding(13) var<uniform> emit_params: EmitParams;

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
    let qz = -132.0 + r.z * 16.0;
    let qy = 1.6 + r.y * 9.4;
    let c = emit_params.flume_cos;
    let s = emit_params.flume_sin;
    let wy = FLUME_MID_Y + qy * c - qz * s;
    let wz = FLUME_MID_Z + qy * s + qz * c;

    let c_prof = 1.0 - 0.14 * abs(r.x * 2.0 - 1.0);
    let spd = (1.75 + s * 2.1) * c_prof;
    let vy = -spd * s - 0.08;
    let vz = spd * c;
    let v_len = sqrt(vy * vy + vz * vz);
    pos_out[idx] = vec4f(x, wy, wz, v_len);
    vel_out[idx] = vec2<u32>(pack2x16float(vec2f(0.0, vy)), pack2x16float(vec2f(vz, 0.0)));
    c_out[idx] = vec4<u32>(0u);
    return vec3f(x, wy, wz);
}

fn binCoordOf(pos: vec3f) -> vec3<u32> {
    let ix = u32(clamp(pos.x, 0.0, f32(max_x)));
    let iy = u32(clamp(pos.y, 0.0, f32(max_y)));
    let iz = u32(clamp(pos.z, 0.0, f32(max_z)));
    return vec3<u32>((ix * 10923u) >> 16u, (iy * 10923u) >> 16u, (iz * 10923u) >> 16u);
}

fn binIdFromCoord(bc: vec3<u32>) -> u32 {
    return (bc.x * b6_y + bc.y) * b6_z + bc.z;
}

// Bank-conflict-free stride-27 4-warp 3x3x3 pre-aggregation (4 * 27 = 108 u32s, gcd(27,32)=1!)
var<workgroup> wg_anchor: vec3<u32>;
var<workgroup> wg_cnt: array<atomic<u32>, 108>;
var<workgroup> wg_off: array<u32, 108>;

@compute @workgroup_size(128)
fn emit_histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid < 108u) {
        atomicStore(&wg_cnt[lid], 0u);
    }

    let stride = emit_params.slice_stride;
    let phase = emit_params.frame_seed & (max(stride, 1u) - 1u);
    let in_range = id.x < params.particle_count;
    var bc = vec3<u32>(0u);

    if (in_range) {
        var pos: vec3f;
        if (id.x >= emit_params.old_count) {
            let seed = (id.x * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 26699u;
            pos = writeRiverParticleFused(id.x, rand3(seed));
        } else {
            pos = pos_out[id.x].xyz;
            if (emit_params.max_recycle > 0u && (stride <= 1u || (id.x & (stride - 1u)) == phase)) {
                let qz = -(pos.y - FLUME_MID_Y) * emit_params.flume_sin + (pos.z - FLUME_MID_Z) * emit_params.flume_cos;
                let stray = pos.y < 4.0;
                if (qz > 132.0 || stray) {
                    var eligible = true;
                    if (stride <= 1u) {
                        let seed = (id.x * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 26699u;
                        let gate = select(pcg(seed ^ 0x9e3779b9u) & 7u, 0u, stray);
                        eligible = gate == 0u;
                    }
                    if (eligible && atomicLoad(&recycle_counter[0]) < emit_params.max_recycle) {
                        let slot = atomicAdd(&recycle_counter[0], 1u);
                        if (slot < emit_params.max_recycle) {
                            let rseed = (id.x * 1973u) ^ (emit_params.frame_seed * 9277u) ^ 0x517cc1b7u;
                            pos = writeRiverParticleFused(id.x, rand3(rseed));
                        }
                    }
                }
            }
        }
        bc = binCoordOf(pos);
    }

    // Never pick a steady-state recycle-eligible lane as the workgroup anchor!
    let anchor_lid = select(64u, 65u, (stride > 1u) && ((64u & (stride - 1u)) == phase));
    if (lid == anchor_lid) {
        wg_anchor = select(vec3<u32>(1u), bc, in_range);
    }
    workgroupBarrier();

    let anc = wg_anchor;
    let warp_off = (lid >> 5u) * 27u;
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

    if (lid < 27u) {
        let total = atomicLoad(&wg_cnt[lid])
            + atomicLoad(&wg_cnt[27u + lid])
            + atomicLoad(&wg_cnt[54u + lid])
            + atomicLoad(&wg_cnt[81u + lid]);
        if (total > 0u) {
            let dx = lid / 9u;
            let rem = lid - dx * 9u;
            let dy = rem / 3u;
            let dz = rem - dy * 3u;
            let bx = anc.x + dx - 1u;
            let by = anc.y + dy - 1u;
            let bz = anc.z + dz - 1u;
            atomicAdd(&counts[(bx * b6_y + by) * b6_z + bz], total);
        }
    }
}

@compute @workgroup_size(128)
fn histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid < 108u) {
        atomicStore(&wg_cnt[lid], 0u);
    }
    let in_range = id.x < params.particle_count;
    var bc = vec3<u32>(0u);
    if (in_range) {
        bc = binCoordOf(pos_in[id.x].xyz);
    }
    if (lid == 64u) {
        wg_anchor = select(vec3<u32>(1u), bc, in_range);
    }
    workgroupBarrier();

    let anc = wg_anchor;
    let warp_off = (lid >> 5u) * 27u;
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

    if (lid < 27u) {
        let total = atomicLoad(&wg_cnt[lid])
            + atomicLoad(&wg_cnt[27u + lid])
            + atomicLoad(&wg_cnt[54u + lid])
            + atomicLoad(&wg_cnt[81u + lid]);
        if (total > 0u) {
            let dx = lid / 9u;
            let rem = lid - dx * 9u;
            let dy = rem / 3u;
            let dz = rem - dy * 3u;
            let bx = anc.x + dx - 1u;
            let by = anc.y + dy - 1u;
            let bz = anc.z + dz - 1u;
            atomicAdd(&counts[(bx * b6_y + by) * b6_z + bz], total);
        }
    }
}

var<workgroup> smem: array<u32, 256>;
var<workgroup> smem_v3: array<vec3<u32>, 256>;
var<workgroup> wg_h_cnt: atomic<u32>;
var<workgroup> wg_l_cnt: atomic<u32>;

// 4 bins per thread = 1,024 bins per WG; empty-group early-out + zero-count write skip + heavy/light tallies
@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        atomicStore(&wg_h_cnt, 0u);
    }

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
    workgroupBarrier();

    if (sum4 > 0u) {
        let h4 = u32(c0 >= HEAVY_BIN_THRESHOLD) + u32(c1 >= HEAVY_BIN_THRESHOLD)
               + u32(c2 >= HEAVY_BIN_THRESHOLD) + u32(c3 >= HEAVY_BIN_THRESHOLD);
        let l4 = u32(c0 > 0u && c0 < HEAVY_BIN_THRESHOLD) + u32(c1 > 0u && c1 < HEAVY_BIN_THRESHOLD)
               + u32(c2 > 0u && c2 < HEAVY_BIN_THRESHOLD) + u32(c3 > 0u && c3 < HEAVY_BIN_THRESHOLD);
        atomicAdd(&wg_h_cnt, (h4 << 16u) | l4);
    }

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
        if (total == 0u) {
            group_sums[wg.x] = vec4<u32>(0u);
        } else {
            let hl = atomicLoad(&wg_h_cnt);
            group_sums[wg.x] = vec4<u32>(total, hl >> 16u, hl & 0xFFFFu, 1u);
        }
        smem[255] = 0u;
    }
    workgroupBarrier();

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

    // Write local exclusive prefix ONLY for non-empty bins (never touch counts so finalize_bins reads exact cnt!)
    if (sum4 > 0u) {
        let p0 = smem[lid];
        if (c0 > 0u) { bin_ranges[base_idx + 0u].x = p0; }
        if (c1 > 0u) { bin_ranges[base_idx + 1u].x = p0 + c0; }
        if (c2 > 0u) { bin_ranges[base_idx + 2u].x = p0 + s01; }
        if (c3 > 0u) { bin_ranges[base_idx + 3u].x = p0 + s012; }
    }
}

@compute @workgroup_size(256)
fn scan_groups(@builtin(local_invocation_id) lid_v: vec3<u32>) {
    let lid = lid_v.x;
    let ng = params.num_groups;
    let base_g = lid * 4u;
    var g0 = vec4<u32>(0u); var g1 = vec4<u32>(0u);
    var g2 = vec4<u32>(0u); var g3 = vec4<u32>(0u);
    if (base_g + 0u < ng) { g0 = group_sums[base_g + 0u]; }
    if (base_g + 1u < ng) { g1 = group_sums[base_g + 1u]; }
    if (base_g + 2u < ng) { g2 = group_sums[base_g + 2u]; }
    if (base_g + 3u < ng) { g3 = group_sums[base_g + 3u]; }

    let s01 = g0.xyz + g1.xyz;
    let s012 = s01 + g2.xyz;
    smem_v3[lid] = s012 + g3.xyz;
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d >>= 1u) {
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            smem_v3[bi] += smem_v3[ai];
        }
        offset <<= 1u;
        workgroupBarrier();
    }
    if (lid == 0u) {
        let totals = smem_v3[255];
        group_sums[ng] = vec4<u32>(totals.x, totals.y, totals.z, 0u);
        atomicStore(&b6_indirect[0], totals.y + totals.z);
        smem_v3[255] = vec3<u32>(0u);
    }
    workgroupBarrier();
    for (var d = 1u; d < 256u; d <<= 1u) {
        offset >>= 1u;
        if (lid < d) {
            let ai = offset * (2u * lid + 1u) - 1u;
            let bi = offset * (2u * lid + 2u) - 1u;
            let t = smem_v3[ai];
            smem_v3[ai] = smem_v3[bi];
            smem_v3[bi] += t;
        }
        workgroupBarrier();
    }

    let p0 = smem_v3[lid];
    if (base_g + 0u < ng) { group_sums[base_g + 0u] = vec4<u32>(p0, g0.w); }
    if (base_g + 1u < ng) { group_sums[base_g + 1u] = vec4<u32>(p0 + g0.xyz, g1.w); }
    if (base_g + 2u < ng) { group_sums[base_g + 2u] = vec4<u32>(p0 + s01, g2.w); }
    if (base_g + 3u < ng) { group_sums[base_g + 3u] = vec4<u32>(p0 + s012, g3.w); }
}

// Single-barrier, zero-global-atomic heavy-first 2-bucket finalizer with empty-group early-out!
@compute @workgroup_size(256)
fn finalize_bins(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid == 0u) {
        atomicStore(&wg_h_cnt, 0u);
        atomicStore(&wg_l_cnt, 0u);
    }
    workgroupBarrier();

    let gs = group_sums[wg.x];
    if (gs.w == 0u) { return; }

    let base_idx = wg.x * 1024u + lid * 4u;
    let nb = params.num_bins;
    let p_base = gs.x;
    let h_base = gs.y;
    let total_h = group_sums[params.num_groups].y;
    let l_base = total_h + gs.z;

    var h_ids = vec4<u32>(0u);
    var h_cnt = 0u;
    var l_ids = vec4<u32>(0u);
    var l_cnt = 0u;

    for (var k = 0u; k < 4u; k++) {
        let idx = base_idx + k;
        if (idx < nb) {
            let cnt = atomicLoad(&counts[idx]);
            if (cnt > 0u) {
                let s = p_base + bin_ranges[idx].x;
                bin_ranges[idx] = vec2<u32>(s, s + cnt);
                atomicStore(&counts[idx], s);
                if (cnt >= HEAVY_BIN_THRESHOLD) {
                    h_ids[h_cnt] = idx;
                    h_cnt++;
                } else {
                    l_ids[l_cnt] = idx;
                    l_cnt++;
                }
            }
        }
    }

    if (h_cnt > 0u) {
        let h_slot = atomicAdd(&wg_h_cnt, h_cnt);
        for (var k = 0u; k < h_cnt; k++) {
            active_b6[h_base + h_slot + k] = h_ids[k];
        }
    }
    if (l_cnt > 0u) {
        let l_slot = atomicAdd(&wg_l_cnt, l_cnt);
        for (var k = 0u; k < l_cnt; k++) {
            active_b6[l_base + l_slot + k] = l_ids[k];
        }
    }
}

@compute @workgroup_size(128)
fn scatter(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (lid < 108u) {
        atomicStore(&wg_cnt[lid], 0u);
    }

    let in_range = id.x < params.particle_count;
    var pv = vec4f(0.0);
    var bc = vec3<u32>(0u);
    if (in_range) {
        pv = pos_in[id.x];
        bc = binCoordOf(pv.xyz);
    }
    if (lid == 64u) {
        wg_anchor = select(vec3<u32>(1u), bc, in_range);
    }
    workgroupBarrier();

    let anc = wg_anchor;
    let warp_off = (lid >> 5u) * 27u;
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
            // Early fallback global atomic hides latency behind Barriers 2 & 3 and frees bc registers!
            sub_rank = atomicAdd(&counts[binIdFromCoord(bc)], 1u);
        }
    }
    workgroupBarrier();

    if (lid < 27u) {
        let c0 = atomicLoad(&wg_cnt[lid]);
        let c1 = atomicLoad(&wg_cnt[27u + lid]);
        let c2 = atomicLoad(&wg_cnt[54u + lid]);
        let c3 = atomicLoad(&wg_cnt[81u + lid]);
        let total = c0 + c1 + c2 + c3;
        if (total > 0u) {
            let dx = lid / 9u;
            let rem = lid - dx * 9u;
            let dy = rem / 3u;
            let dz = rem - dy * 3u;
            let bx = anc.x + dx - 1u;
            let by = anc.y + dy - 1u;
            let bz = anc.z + dz - 1u;
            let gbase = atomicAdd(&counts[(bx * b6_y + by) * b6_z + bz], total);
            wg_off[lid] = gbase;
            wg_off[27u + lid] = gbase + c0;
            wg_off[54u + lid] = gbase + c0 + c1;
            wg_off[81u + lid] = gbase + c0 + c1 + c2;
        }
    }
    workgroupBarrier();

    if (in_range) {
        let dst = select(sub_rank, wg_off[wslot] + sub_rank, in_nb);
        // Hoist dual reads before writes so Metal overlaps vel_in (8B) & c_in (16B) DRAM streams
        let vv = vel_in[id.x];
        let cv = c_in[id.x];
        pos_out[dst] = pv;
        vel_out[dst] = vv;
        c_out[dst] = cv;
    }
}
