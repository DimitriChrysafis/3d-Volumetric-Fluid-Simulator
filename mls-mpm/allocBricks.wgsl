// Spin-free sparse 8x8x8 brick-map allocator (zero spin-wait CAS):
// - Dispatched via b6IndirectBuffer right after clearGrid and before p2g_1
// - Claims every 8x8x8 brick touched by each active bin's +/-1 B-spline footprint

override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;

struct BrickMassAtomic {
    map: array<atomic<i32>, 35964>,
    bricks: array<u32, 24576>,
    hdr: array<atomic<u32>, 4>,
    cells: array<atomic<i32>>,
}

struct BrickVelMapAtomic {
    map: array<atomic<u32>, 35964>,
}

@group(0) @binding(0) var<storage, read> active_bins: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> brick_mass: BrickMassAtomic;
@group(0) @binding(3) var<storage, read_write> cur_indirect: array<atomic<u32>, 3>;
@group(0) @binding(4) var<uniform> b6_indirect: vec4<u32>;
@group(0) @binding(5) var<storage, read> bin_bounds: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> brick_vel_f16: BrickVelMapAtomic;

fn claimBrick(bx: u32, by: u32, bz: u32) {
    let pool_cap = min(arrayLength(&brick_mass.cells) >> 9u, 24576u);
    if (atomicLoad(&brick_mass.hdr[0]) >= pool_cap) { return; }
    let bi = (bx * blocks_y + by) * blocks_z + bz;
    var cur = atomicLoad(&brick_mass.map[bi]);
    while (cur == 0 && atomicLoad(&brick_mass.hdr[0]) < pool_cap) {
        let r = atomicCompareExchangeWeak(&brick_mass.map[bi], 0, -1);
        if (r.exchanged) {
            let slot = atomicAdd(&brick_mass.hdr[0], 1u);
            if (slot < pool_cap) {
                let val = slot + 1u;
                atomicStore(&brick_mass.map[bi], i32(val));
                atomicStore(&brick_vel_f16.map[bi], val);
                brick_mass.bricks[slot] = (bx << 16u) | (by << 8u) | bz;
                atomicAdd(&cur_indirect[0], 1u);
            } else {
                atomicStore(&brick_mass.map[bi], 0);
            }
            break;
        }
        cur = r.old_value;
    }
}

@compute @workgroup_size(32)
fn alloc_bricks_sub0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let e = ((wg.x + wg.y * 32768u) << 2u) + (lid >> 3u);
    if (e >= b6_indirect.w) { return; }
    let sub = lid & 7u;
    let orig = active_bins[e].w;
    let ox = i32(orig >> 20u);
    let oy = i32((orig >> 10u) & 1023u);
    let oz = i32(orig & 1023u);

    let bx0 = u32(clamp(ox - 1, 0, box_x - 1)) >> 3u;
    let bx1 = u32(clamp(ox + 6, 0, box_x - 1)) >> 3u;
    let by0 = u32(clamp(oy - 1, 0, box_y - 1)) >> 3u;
    let by1 = u32(clamp(oy + 6, 0, box_y - 1)) >> 3u;
    let bz0 = u32(clamp(oz - 1, 0, box_z - 1)) >> 3u;
    let bz1 = u32(clamp(oz + 6, 0, box_z - 1)) >> 3u;

    let bx = bx0 + (sub >> 2u);
    let by = by0 + ((sub >> 1u) & 1u);
    let bz = bz0 + (sub & 1u);
    if (bx <= bx1 && by <= by1 && bz <= bz1) {
        claimBrick(bx, by, bz);
    }
}

@compute @workgroup_size(32)
fn alloc_bricks_sub1(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let e = ((wg.x + wg.y * 32768u) << 2u) + (lid >> 3u);
    if (e >= b6_indirect.w) { return; }
    let sub = lid & 7u;
    let bb = bin_bounds[e];
    let mnx = i32((bb.x >> 20u) & 1023u);
    let mny = i32((bb.x >> 10u) & 1023u);
    let mnz = i32(bb.x & 1023u);
    let mxx = i32((bb.y >> 20u) & 1023u);
    let mxy = i32((bb.y >> 10u) & 1023u);
    let mxz = i32(bb.y & 1023u);
    if (mnx > mxx || mny > mxy || mnz > mxz) { return; }

    let bx0 = u32(clamp(mnx - 1, 0, box_x - 1)) >> 3u;
    let bx1 = u32(clamp(mxx + 1, 0, box_x - 1)) >> 3u;
    let by0 = u32(clamp(mny - 1, 0, box_y - 1)) >> 3u;
    let by1 = u32(clamp(mxy + 1, 0, box_y - 1)) >> 3u;
    let bz0 = u32(clamp(mnz - 1, 0, box_z - 1)) >> 3u;
    let bz1 = u32(clamp(mxz + 1, 0, box_z - 1)) >> 3u;

    let nx = bx1 - bx0 + 1u;
    let ny = by1 - by0 + 1u;
    let nz = bz1 - bz0 + 1u;
    if (nx <= 2u && ny <= 2u && nz <= 2u) {
        let bx = bx0 + (sub >> 2u);
        let by = by0 + ((sub >> 1u) & 1u);
        let bz = bz0 + (sub & 1u);
        if (bx <= bx1 && by <= by1 && bz <= bz1) {
            claimBrick(bx, by, bz);
        }
        return;
    }

    let nyz = ny * nz;
    let total = nx * nyz;
    for (var i = sub; i < total; i += 8u) {
        let dx = i / nyz;
        let rem = i - dx * nyz;
        let dy = rem / nz;
        let dz = rem - dy * nz;
        claimBrick(bx0 + dx, by0 + dy, bz0 + dz);
    }
}
