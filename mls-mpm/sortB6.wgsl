struct PosVel {
    position: vec3f,
    v: vec3f,
}
struct CMat {
    c0: f32, c1: f32, c2: f32,
    c3: f32, c4: f32, c5: f32,
    c6: f32, c7: f32, c8: f32,
}
struct SortParams {
    particle_count: u32,
    num_bins: u32,
    num_groups: u32,
    _pad: u32,
}

override b6_y: u32 = 32u;
override b6_z: u32 = 37u;
override max_x: i32 = 99;
override max_y: i32 = 189;
override max_z: i32 = 219;

@group(0) @binding(0) var<storage, read> posvel_in: array<PosVel>;
@group(0) @binding(1) var<storage, read> c_in: array<CMat>;
@group(0) @binding(2) var<storage, read_write> posvel_out: array<PosVel>;
@group(0) @binding(3) var<storage, read_write> c_out: array<CMat>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> group_sums: array<u32>;
@group(0) @binding(6) var<storage, read_write> bin_ranges: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> active_b6: array<u32>;
@group(0) @binding(8) var<storage, read_write> b6_indirect: array<atomic<u32>, 3>;
@group(0) @binding(9) var<uniform> params: SortParams;

fn binOf(pos: vec3f) -> u32 {
    let bx = u32(clamp(i32(floor(pos.x)), 0, max_x)) / 6u;
    let by = u32(clamp(i32(floor(pos.y)), 0, max_y)) / 6u;
    let bz = u32(clamp(i32(floor(pos.z)), 0, max_z)) / 6u;
    return (bx * b6_y + by) * b6_z + bz;
}

@compute @workgroup_size(128)
fn histogram(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.particle_count) { return; }
    atomicAdd(&counts[binOf(posvel_in[id.x].position)], 1u);
}

var<workgroup> smem: array<u32, 256>;
var<workgroup> wg_nonempty: atomic<u32>;
var<workgroup> wg_base: u32;

@compute @workgroup_size(256)
fn scan_blocks(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = wg.x * 256u + lid.x;
    let cnt = select(0u, atomicLoad(&counts[idx]), idx < params.num_bins);
    smem[lid.x] = cnt;
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d >>= 1u) {
        if (lid.x < d) {
            let ai = offset * (2u * lid.x + 1u) - 1u;
            let bi = offset * (2u * lid.x + 2u) - 1u;
            smem[bi] += smem[ai];
        }
        offset <<= 1u;
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        group_sums[wg.x] = smem[255];
        smem[255] = 0u;
    }
    workgroupBarrier();
    for (var d = 1u; d < 256u; d <<= 1u) {
        offset >>= 1u;
        if (lid.x < d) {
            let ai = offset * (2u * lid.x + 1u) - 1u;
            let bi = offset * (2u * lid.x + 2u) - 1u;
            let t = smem[ai];
            smem[ai] = smem[bi];
            smem[bi] += t;
        }
        workgroupBarrier();
    }
    if (idx < params.num_bins) {
        bin_ranges[idx] = vec2<u32>(smem[lid.x], cnt);
        atomicStore(&counts[idx], smem[lid.x]);
    }
}

@compute @workgroup_size(256)
fn scan_groups(@builtin(local_invocation_id) lid: vec3<u32>) {
    let ng = params.num_groups;
    smem[lid.x] = select(0u, group_sums[lid.x], lid.x < ng);
    workgroupBarrier();

    var offset = 1u;
    for (var d = 128u; d > 0u; d >>= 1u) {
        if (lid.x < d) {
            let ai = offset * (2u * lid.x + 1u) - 1u;
            let bi = offset * (2u * lid.x + 2u) - 1u;
            smem[bi] += smem[ai];
        }
        offset <<= 1u;
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        smem[255] = 0u;
        atomicStore(&b6_indirect[0], 0u);
    }
    workgroupBarrier();
    for (var d = 1u; d < 256u; d <<= 1u) {
        offset >>= 1u;
        if (lid.x < d) {
            let ai = offset * (2u * lid.x + 1u) - 1u;
            let bi = offset * (2u * lid.x + 2u) - 1u;
            let t = smem[ai];
            smem[ai] = smem[bi];
            smem[bi] += t;
        }
        workgroupBarrier();
    }
    if (lid.x < ng) {
        group_sums[lid.x] = smem[lid.x];
    }
}

@compute @workgroup_size(256)
fn finalize_bins(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (lid.x == 0u) {
        atomicStore(&wg_nonempty, 0u);
    }
    workgroupBarrier();

    let idx = wg.x * 256u + lid.x;
    var has_p = false;
    var local_slot = 0u;
    if (idx < params.num_bins) {
        let base = group_sums[wg.x];
        let br = bin_ranges[idx];
        let s = br.x + base;
        let cnt = br.y;
        bin_ranges[idx] = vec2<u32>(s, s + cnt);
        if (base != 0u) {
            atomicStore(&counts[idx], s);
        }
        if (cnt > 0u) {
            has_p = true;
            local_slot = atomicAdd(&wg_nonempty, 1u);
        }
    }

    workgroupBarrier();

    if (lid.x == 0u) {
        let n = atomicLoad(&wg_nonempty);
        if (n > 0u) {
            wg_base = atomicAdd(&b6_indirect[0], n);
        }
    }

    workgroupBarrier();

    if (has_p) {
        active_b6[wg_base + local_slot] = idx;
    }
}

@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.particle_count) { return; }
    let pv = posvel_in[id.x];
    let dst = atomicAdd(&counts[binOf(pv.position)], 1u);
    posvel_out[dst] = pv;
    c_out[dst] = c_in[id.x];
}
