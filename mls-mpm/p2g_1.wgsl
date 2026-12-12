struct PosVel {
    position: vec3f,
    v: vec3f,
}
struct Cell {
    vx: atomic<i32>,
    vy: atomic<i32>,
    vz: atomic<i32>,
    mass: atomic<i32>,
}

override fixed_point_multiplier: f32 = 1e7;
override box_x: i32 = 100;
override box_y: i32 = 190;
override box_z: i32 = 220;
override blocks_y: u32 = 24u;
override blocks_z: u32 = 28u;
override total_blocks: u32 = 8736u;
override b6_y: u32 = 32u;
override b6_z: u32 = 37u;

@group(0) @binding(0) var<storage, read> posvel: array<PosVel>;
@group(0) @binding(1) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage, read_write> dirty: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> active_blocks: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect_args: array<atomic<u32>, 3>;
@group(0) @binding(5) var<storage, read> active_b6: array<u32>;
@group(0) @binding(6) var<storage, read> bin_ranges: array<vec2<u32>>;

var<workgroup> s_mass: array<atomic<i32>, 512>;

fn markDirtyBox(x0: i32, x1: i32, y0: i32, y1: i32, z0: i32, z1: i32) {
    let bx0 = u32(clamp(x0, 0, box_x - 1)) >> 3u;
    let bx1 = u32(clamp(x1, 0, box_x - 1)) >> 3u;
    let by0 = u32(clamp(y0, 0, box_y - 1)) >> 3u;
    let by1 = u32(clamp(y1, 0, box_y - 1)) >> 3u;
    let bz0 = u32(clamp(z0, 0, box_z - 1)) >> 3u;
    let bz1 = u32(clamp(z1, 0, box_z - 1)) >> 3u;
    for (var bx = bx0; bx <= bx1; bx++) {
        let bx_off = bx * blocks_y;
        let bx_pk = bx << 16u;
        for (var by = by0; by <= by1; by++) {
            let bxy_off = (bx_off + by) * blocks_z;
            let bxy_pk = bx_pk | (by << 8u);
            for (var bz = bz0; bz <= bz1; bz++) {
                let bi = bxy_off + bz;
                if (atomicLoad(&dirty[bi]) == 0u) {
                    if (atomicExchange(&dirty[bi], 1u) == 0u) {
                        let slot = atomicAdd(&indirect_args[0], 1u);
                        if (slot < total_blocks) {
                            active_blocks[slot] = bxy_pk | bz;
                        }
                    }
                }
            }
        }
    }
}

@compute @workgroup_size(128)
fn p2g_1(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let b = active_b6[wg.x];
    let bz = b % b6_z;
    let rem = b / b6_z;
    let by = rem % b6_y;
    let bx = rem / b6_y;
    let ox = i32(bx * 6u);
    let oy = i32(by * 6u);
    let oz = i32(bz * 6u);

    for (var i = lid; i < 512u; i += 128u) {
        atomicStore(&s_mass[i], 0);
    }
    if (lid == 0u) {
        markDirtyBox(ox - 1, ox + 6, oy - 1, oy + 6, oz - 1, oz + 6);
    }
    workgroupBarrier();

    let range = bin_ranges[b];
    let start = range.x;
    let end = range.y;
    let stride_y = box_z;
    let stride_x = box_y * box_z;

    for (var p = start + lid; p < end; p += 128u) {
        let pos = posvel[p].position;
        let cell_idx = floor(pos);
        let d = pos - (cell_idx + 0.5);
        let w0 = 0.5 * (0.5 - d) * (0.5 - d);
        let w1 = 0.75 - d * d;
        let w2 = 0.5 * (0.5 + d) * (0.5 + d);

        let ix = i32(cell_idx.x);
        let iy = i32(cell_idx.y);
        let iz = i32(cell_idx.z);

        let lx = ix - ox;
        let ly = iy - oy;
        let lz = iz - oz;

        let wx0 = w0.x; let wx1 = w1.x; let wx2 = w2.x;
        let wy0 = w0.y; let wy1 = w1.y; let wy2 = w2.y;
        let wz0 = w0.z * fixed_point_multiplier;
        let wz1 = w1.z * fixed_point_multiplier;
        let wz2 = w2.z * fixed_point_multiplier;

        if (u32(lx) < 6u && u32(ly) < 6u && u32(lz) < 6u) {
            let lbase = (u32(lx) << 6u) | (u32(ly) << 3u) | u32(lz);
            {
                let wxy0 = wx0 * wy0;
                atomicAdd(&s_mass[lbase], i32(wxy0 * wz0));
                atomicAdd(&s_mass[lbase + 1u], i32(wxy0 * wz1));
                atomicAdd(&s_mass[lbase + 2u], i32(wxy0 * wz2));
                let wxy1 = wx0 * wy1; let r1 = lbase + 8u;
                atomicAdd(&s_mass[r1], i32(wxy1 * wz0));
                atomicAdd(&s_mass[r1 + 1u], i32(wxy1 * wz1));
                atomicAdd(&s_mass[r1 + 2u], i32(wxy1 * wz2));
                let wxy2 = wx0 * wy2; let r2 = lbase + 16u;
                atomicAdd(&s_mass[r2], i32(wxy2 * wz0));
                atomicAdd(&s_mass[r2 + 1u], i32(wxy2 * wz1));
                atomicAdd(&s_mass[r2 + 2u], i32(wxy2 * wz2));
            }
            {
                let b1 = lbase + 64u;
                let wxy0 = wx1 * wy0;
                atomicAdd(&s_mass[b1], i32(wxy0 * wz0));
                atomicAdd(&s_mass[b1 + 1u], i32(wxy0 * wz1));
                atomicAdd(&s_mass[b1 + 2u], i32(wxy0 * wz2));
                let wxy1 = wx1 * wy1; let r1 = b1 + 8u;
                atomicAdd(&s_mass[r1], i32(wxy1 * wz0));
                atomicAdd(&s_mass[r1 + 1u], i32(wxy1 * wz1));
                atomicAdd(&s_mass[r1 + 2u], i32(wxy1 * wz2));
                let wxy2 = wx1 * wy2; let r2 = b1 + 16u;
                atomicAdd(&s_mass[r2], i32(wxy2 * wz0));
                atomicAdd(&s_mass[r2 + 1u], i32(wxy2 * wz1));
                atomicAdd(&s_mass[r2 + 2u], i32(wxy2 * wz2));
            }
            {
                let b2 = lbase + 128u;
                let wxy0 = wx2 * wy0;
                atomicAdd(&s_mass[b2], i32(wxy0 * wz0));
                atomicAdd(&s_mass[b2 + 1u], i32(wxy0 * wz1));
                atomicAdd(&s_mass[b2 + 2u], i32(wxy0 * wz2));
                let wxy1 = wx2 * wy1; let r1 = b2 + 8u;
                atomicAdd(&s_mass[r1], i32(wxy1 * wz0));
                atomicAdd(&s_mass[r1 + 1u], i32(wxy1 * wz1));
                atomicAdd(&s_mass[r1 + 2u], i32(wxy1 * wz2));
                let wxy2 = wx2 * wy2; let r2 = b2 + 16u;
                atomicAdd(&s_mass[r2], i32(wxy2 * wz0));
                atomicAdd(&s_mass[r2 + 1u], i32(wxy2 * wz1));
                atomicAdd(&s_mass[r2 + 2u], i32(wxy2 * wz2));
            }
        } else {
            markDirtyBox(ix - 1, ix + 1, iy - 1, iy + 1, iz - 1, iz + 1);
            let base = (ix - 1) * stride_x + (iy - 1) * stride_y + (iz - 1);
            for (var gx = 0; gx < 3; gx++) {
                let wx = select(select(wx0, wx1, gx == 1), wx2, gx == 2);
                let gbx = base + gx * stride_x;
                let wxy0 = wx * wy0;
                atomicAdd(&cells[gbx].mass, i32(wxy0 * wz0));
                atomicAdd(&cells[gbx + 1].mass, i32(wxy0 * wz1));
                atomicAdd(&cells[gbx + 2].mass, i32(wxy0 * wz2));
                let wxy1 = wx * wy1; let r1 = gbx + stride_y;
                atomicAdd(&cells[r1].mass, i32(wxy1 * wz0));
                atomicAdd(&cells[r1 + 1].mass, i32(wxy1 * wz1));
                atomicAdd(&cells[r1 + 2].mass, i32(wxy1 * wz2));
                let wxy2 = wx * wy2; let r2 = gbx + 2 * stride_y;
                atomicAdd(&cells[r2].mass, i32(wxy2 * wz0));
                atomicAdd(&cells[r2 + 1].mass, i32(wxy2 * wz1));
                atomicAdd(&cells[r2 + 2].mass, i32(wxy2 * wz2));
            }
        }
    }

    workgroupBarrier();

    for (var i = lid; i < 512u; i += 128u) {
        let m = atomicLoad(&s_mass[i]);
        if (m != 0) {
            let tx = i32(i >> 6u);
            let ty = i32((i >> 3u) & 7u);
            let tz = i32(i & 7u);
            let gx = ox + tx - 1;
            let gy = oy + ty - 1;
            let gz = oz + tz - 1;
            if (gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z) {
                atomicAdd(&cells[gx * stride_x + gy * stride_y + gz].mass, m);
            }
        }
    }
}
