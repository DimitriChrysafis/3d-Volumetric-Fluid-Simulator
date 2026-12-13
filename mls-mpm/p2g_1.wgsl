// B6 shared-memory tiled P2G mass scatter:
// - p2g_1_sub0: branchless 8x8x8 [600] tile (2.4 KB) + exact-nonzero 8-bit flush-time active_blocks marking
// - p2g_1_sub1: 10x10x10 [1198] tile (4.8 KB, captures 99.9%+ advected Substep-1 particles!) + exact-nonzero 27-bit marking
// - Warp-cyclic loop start separates the 4 warps across distinct Z-slices with 100% coalesced loads

struct Cell {
    vx: atomic<i32>,
    vy: atomic<i32>,
    vz: atomic<i32>,
    mass: atomic<i32>,
}

override fixed_point_multiplier: f32 = 1e7;
override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override total_blocks: u32 = 35960u;
override b6_y: u32 = 41u;
override b6_z: u32 = 53u;

@group(0) @binding(0) var<storage, read> pos_buf: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(2) var<storage, read_write> dirty: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> active_blocks: array<u32>;
@group(0) @binding(4) var<storage, read_write> indirect_args: array<atomic<u32>, 3>;
@group(0) @binding(5) var<storage, read> active_b6: array<u32>;
@group(0) @binding(6) var<storage, read> bin_ranges: array<vec2<u32>>;

// Separate per-entry-point workgroup tiles (WGSL allocates only statically referenced TG vars per entry point!)
var<workgroup> s_mass8: array<atomic<i32>, 600>;
var<workgroup> s_mass10: array<atomic<i32>, 1198>;
var<workgroup> wg_blk_mask: atomic<u32>;

fn markOneBlock(bx: u32, by: u32, bz: u32) {
    let bi = (bx * blocks_y + by) * blocks_z + bz;
    if (atomicLoad(&dirty[bi]) == 0u) {
        if (atomicExchange(&dirty[bi], 1u) == 0u) {
            let slot = atomicAdd(&indirect_args[0], 1u);
            if (slot < total_blocks) {
                active_blocks[slot] = (bx << 16u) | (by << 8u) | bz;
            }
        }
    }
}

fn markDirtyBox(x0: i32, x1: i32, y0: i32, y1: i32, z0: i32, z1: i32) {
    let bx0 = u32(max(x0, 0)) >> 3u;
    let bx1 = u32(min(x1, box_x - 1)) >> 3u;
    let by0 = u32(max(y0, 0)) >> 3u;
    let by1 = u32(min(y1, box_y - 1)) >> 3u;
    let bz0 = u32(max(z0, 0)) >> 3u;
    let bz1 = u32(min(z1, box_z - 1)) >> 3u;
    for (var bx = bx0; bx <= bx1; bx++) {
        for (var by = by0; by <= by1; by++) {
            for (var bz = bz0; bz <= bz1; bz++) {
                markOneBlock(bx, by, bz);
            }
        }
    }
}

@compute @workgroup_size(128)
fn p2g_1_sub0(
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

    for (var i = lid; i < 600u; i += 128u) {
        atomicStore(&s_mass8[i], 0);
    }
    if (lid == 0u) {
        atomicStore(&wg_blk_mask, 0u);
    }
    workgroupBarrier();

    let range = bin_ranges[b];
    let start = range.x;
    let end = range.y;
    let count = end - start;
    let n_iters = (count + 127u) >> 7u;
    let warp = lid >> 5u;
    let w_step = max(n_iters >> 2u, 1u);
    let iter0 = (warp * w_step) % max(n_iters, 1u);

    for (var it = 0u; it < n_iters; it++) {
        let k = it + iter0;
        let real_it = select(k, k - n_iters, k >= n_iters);
        let p = start + (real_it << 7u) + lid;
        if (p >= end) { continue; }

        let pos = pos_buf[p].xyz;
        let cell_idx = floor(pos);
        let d = pos - (cell_idx + 0.5);
        let w0 = 0.5 * (0.5 - d) * (0.5 - d);
        let w1 = 0.75 - d * d;
        let w2 = 0.5 * (0.5 + d) * (0.5 + d);

        let lx = u32(i32(cell_idx.x) - ox);
        let ly = u32(i32(cell_idx.y) - oy);
        let lz = u32(i32(cell_idx.z) - oz);

        let wx0 = w0.x; let wx1 = w1.x; let wx2 = w2.x;
        let wy0 = w0.y; let wy1 = w1.y; let wy2 = w2.y;
        let wz0 = w0.z * fixed_point_multiplier;
        let wz1 = w1.z * fixed_point_multiplier;
        let wz2 = w2.z * fixed_point_multiplier;

        let lbase = lx * 75u + ly * 9u + lz;
        {
            let wxy0 = wx0 * wy0;
            atomicAdd(&s_mass8[lbase], i32(wxy0 * wz0));
            atomicAdd(&s_mass8[lbase + 1u], i32(wxy0 * wz1));
            atomicAdd(&s_mass8[lbase + 2u], i32(wxy0 * wz2));
            let wxy1 = wx0 * wy1; let r1 = lbase + 9u;
            atomicAdd(&s_mass8[r1], i32(wxy1 * wz0));
            atomicAdd(&s_mass8[r1 + 1u], i32(wxy1 * wz1));
            atomicAdd(&s_mass8[r1 + 2u], i32(wxy1 * wz2));
            let wxy2 = wx0 * wy2; let r2 = lbase + 18u;
            atomicAdd(&s_mass8[r2], i32(wxy2 * wz0));
            atomicAdd(&s_mass8[r2 + 1u], i32(wxy2 * wz1));
            atomicAdd(&s_mass8[r2 + 2u], i32(wxy2 * wz2));
        }
        {
            let bx1_o = lbase + 75u;
            let wxy0 = wx1 * wy0;
            atomicAdd(&s_mass8[bx1_o], i32(wxy0 * wz0));
            atomicAdd(&s_mass8[bx1_o + 1u], i32(wxy0 * wz1));
            atomicAdd(&s_mass8[bx1_o + 2u], i32(wxy0 * wz2));
            let wxy1 = wx1 * wy1; let r1 = bx1_o + 9u;
            atomicAdd(&s_mass8[r1], i32(wxy1 * wz0));
            atomicAdd(&s_mass8[r1 + 1u], i32(wxy1 * wz1));
            atomicAdd(&s_mass8[r1 + 2u], i32(wxy1 * wz2));
            let wxy2 = wx1 * wy2; let r2 = bx1_o + 18u;
            atomicAdd(&s_mass8[r2], i32(wxy2 * wz0));
            atomicAdd(&s_mass8[r2 + 1u], i32(wxy2 * wz1));
            atomicAdd(&s_mass8[r2 + 2u], i32(wxy2 * wz2));
        }
        {
            let bx2_o = lbase + 150u;
            let wxy0 = wx2 * wy0;
            atomicAdd(&s_mass8[bx2_o], i32(wxy0 * wz0));
            atomicAdd(&s_mass8[bx2_o + 1u], i32(wxy0 * wz1));
            atomicAdd(&s_mass8[bx2_o + 2u], i32(wxy0 * wz2));
            let wxy1 = wx2 * wy1; let r1 = bx2_o + 9u;
            atomicAdd(&s_mass8[r1], i32(wxy1 * wz0));
            atomicAdd(&s_mass8[r1 + 1u], i32(wxy1 * wz1));
            atomicAdd(&s_mass8[r1 + 2u], i32(wxy1 * wz2));
            let wxy2 = wx2 * wy2; let r2 = bx2_o + 18u;
            atomicAdd(&s_mass8[r2], i32(wxy2 * wz0));
            atomicAdd(&s_mass8[r2 + 1u], i32(wxy2 * wz1));
            atomicAdd(&s_mass8[r2 + 2u], i32(wxy2 * wz2));
        }
    }

    workgroupBarrier();

    let stride_y = box_z;
    let stride_x = box_y * box_z;
    let bx0 = u32(max(ox - 1, 0)) >> 3u;
    let by0 = u32(max(oy - 1, 0)) >> 3u;
    let bz0 = u32(max(oz - 1, 0)) >> 3u;
    var my_mask = 0u;

    for (var i = lid; i < 512u; i += 128u) {
        let tx = i >> 6u;
        let ty = (i >> 3u) & 7u;
        let tz = i & 7u;
        let si = tx * 75u + ty * 9u + tz;
        let m = atomicLoad(&s_mass8[si]);
        if (m != 0) {
            let gx = ox + i32(tx) - 1;
            let gy = oy + i32(ty) - 1;
            let gz = oz + i32(tz) - 1;
            if (gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z) {
                atomicAdd(&cells[gx * stride_x + gy * stride_y + gz].mass, m);
                let ob = (((u32(gx) >> 3u) - bx0) << 2u) | (((u32(gy) >> 3u) - by0) << 1u) | ((u32(gz) >> 3u) - bz0);
                my_mask |= (1u << ob);
            }
        }
    }

    if (my_mask != 0u && (atomicLoad(&wg_blk_mask) & my_mask) != my_mask) {
        atomicOr(&wg_blk_mask, my_mask);
    }
    workgroupBarrier();

    if (lid < 8u) {
        if (((atomicLoad(&wg_blk_mask) >> lid) & 1u) != 0u) {
            markOneBlock(bx0 + ((lid >> 2u) & 1u), by0 + ((lid >> 1u) & 1u), bz0 + (lid & 1u));
        }
    }
}

@compute @workgroup_size(128)
fn p2g_1_sub1(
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

    for (var i = lid; i < 1198u; i += 128u) {
        atomicStore(&s_mass10[i], 0);
    }
    if (lid == 0u) {
        atomicStore(&wg_blk_mask, 0u);
    }
    workgroupBarrier();

    let range = bin_ranges[b];
    let start = range.x;
    let end = range.y;
    let count = end - start;
    let n_iters = (count + 127u) >> 7u;
    let warp = lid >> 5u;
    let w_step = max(n_iters >> 2u, 1u);
    let iter0 = (warp * w_step) % max(n_iters, 1u);
    let stride_y = box_z;
    let stride_x = box_y * box_z;

    for (var it = 0u; it < n_iters; it++) {
        let k = it + iter0;
        let real_it = select(k, k - n_iters, k >= n_iters);
        let p = start + (real_it << 7u) + lid;
        if (p >= end) { continue; }

        let pos = pos_buf[p].xyz;
        let cell_idx = floor(pos);
        let d = pos - (cell_idx + 0.5);
        let w0 = 0.5 * (0.5 - d) * (0.5 - d);
        let w1 = 0.75 - d * d;
        let w2 = 0.5 * (0.5 + d) * (0.5 + d);

        let ix = i32(cell_idx.x);
        let iy = i32(cell_idx.y);
        let iz = i32(cell_idx.z);

        let plx = ix - ox + 1;
        let ply = iy - oy + 1;
        let plz = iz - oz + 1;

        let wx0 = w0.x; let wx1 = w1.x; let wx2 = w2.x;
        let wy0 = w0.y; let wy1 = w1.y; let wy2 = w2.y;
        let wz0 = w0.z * fixed_point_multiplier;
        let wz1 = w1.z * fixed_point_multiplier;
        let wz2 = w2.z * fixed_point_multiplier;

        // 10x10x10 padded tile covers ix in [ox-1..ox+6] (|v|*dt <= 0.84 < 1.0 -> 99.9%+ in-tile on Substep 1!)
        if (u32(plx) < 8u && u32(ply) < 8u && u32(plz) < 8u) {
            let lbase = u32(plx) * 121u + u32(ply) * 11u + u32(plz);
            {
                let wxy0 = wx0 * wy0;
                atomicAdd(&s_mass10[lbase], i32(wxy0 * wz0));
                atomicAdd(&s_mass10[lbase + 1u], i32(wxy0 * wz1));
                atomicAdd(&s_mass10[lbase + 2u], i32(wxy0 * wz2));
                let wxy1 = wx0 * wy1; let r1 = lbase + 11u;
                atomicAdd(&s_mass10[r1], i32(wxy1 * wz0));
                atomicAdd(&s_mass10[r1 + 1u], i32(wxy1 * wz1));
                atomicAdd(&s_mass10[r1 + 2u], i32(wxy1 * wz2));
                let wxy2 = wx0 * wy2; let r2 = lbase + 22u;
                atomicAdd(&s_mass10[r2], i32(wxy2 * wz0));
                atomicAdd(&s_mass10[r2 + 1u], i32(wxy2 * wz1));
                atomicAdd(&s_mass10[r2 + 2u], i32(wxy2 * wz2));
            }
            {
                let bx1_o = lbase + 121u;
                let wxy0 = wx1 * wy0;
                atomicAdd(&s_mass10[bx1_o], i32(wxy0 * wz0));
                atomicAdd(&s_mass10[bx1_o + 1u], i32(wxy0 * wz1));
                atomicAdd(&s_mass10[bx1_o + 2u], i32(wxy0 * wz2));
                let wxy1 = wx1 * wy1; let r1 = bx1_o + 11u;
                atomicAdd(&s_mass10[r1], i32(wxy1 * wz0));
                atomicAdd(&s_mass10[r1 + 1u], i32(wxy1 * wz1));
                atomicAdd(&s_mass10[r1 + 2u], i32(wxy1 * wz2));
                let wxy2 = wx1 * wy2; let r2 = bx1_o + 22u;
                atomicAdd(&s_mass10[r2], i32(wxy2 * wz0));
                atomicAdd(&s_mass10[r2 + 1u], i32(wxy2 * wz1));
                atomicAdd(&s_mass10[r2 + 2u], i32(wxy2 * wz2));
            }
            {
                let bx2_o = lbase + 242u;
                let wxy0 = wx2 * wy0;
                atomicAdd(&s_mass10[bx2_o], i32(wxy0 * wz0));
                atomicAdd(&s_mass10[bx2_o + 1u], i32(wxy0 * wz1));
                atomicAdd(&s_mass10[bx2_o + 2u], i32(wxy0 * wz2));
                let wxy1 = wx2 * wy1; let r1 = bx2_o + 11u;
                atomicAdd(&s_mass10[r1], i32(wxy1 * wz0));
                atomicAdd(&s_mass10[r1 + 1u], i32(wxy1 * wz1));
                atomicAdd(&s_mass10[r1 + 2u], i32(wxy1 * wz2));
                let wxy2 = wx2 * wy2; let r2 = bx2_o + 22u;
                atomicAdd(&s_mass10[r2], i32(wxy2 * wz0));
                atomicAdd(&s_mass10[r2 + 1u], i32(wxy2 * wz1));
                atomicAdd(&s_mass10[r2 + 2u], i32(wxy2 * wz2));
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

    let bx0 = u32(max(ox - 2, 0)) >> 3u;
    let by0 = u32(max(oy - 2, 0)) >> 3u;
    let bz0 = u32(max(oz - 2, 0)) >> 3u;
    var my_mask = 0u;

    for (var i = lid; i < 1000u; i += 128u) {
        let tx = (i * 41u) >> 12u;
        let rem10 = i - tx * 100u;
        let ty = (rem10 * 205u) >> 11u;
        let tz = rem10 - ty * 10u;
        let si = tx * 121u + ty * 11u + tz;
        let m = atomicLoad(&s_mass10[si]);
        if (m != 0) {
            let gx = ox + i32(tx) - 2;
            let gy = oy + i32(ty) - 2;
            let gz = oz + i32(tz) - 2;
            if (gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z) {
                atomicAdd(&cells[gx * stride_x + gy * stride_y + gz].mass, m);
                let bit = ((u32(gx) >> 3u) - bx0) * 9u + ((u32(gy) >> 3u) - by0) * 3u + ((u32(gz) >> 3u) - bz0);
                my_mask |= (1u << bit);
            }
        }
    }

    if (my_mask != 0u && (atomicLoad(&wg_blk_mask) & my_mask) != my_mask) {
        atomicOr(&wg_blk_mask, my_mask);
    }
    workgroupBarrier();

    if (lid < 27u) {
        if (((atomicLoad(&wg_blk_mask) >> lid) & 1u) != 0u) {
            let dx = lid / 9u;
            let rem3 = lid - dx * 9u;
            let dy = rem3 / 3u;
            let dz = rem3 - dy * 3u;
            markOneBlock(bx0 + dx, by0 + dy, bz0 + dz);
        }
    }
}
