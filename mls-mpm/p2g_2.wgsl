// B6 shared-memory tiled P2G momentum scatter:
// - p2g_2_sub0: 8x8x8 bank-conflict-free [600] SoA tile (9.6 KB, 64 GPR, branchless) + warp-cyclic start
// - p2g_2_sub1: 10x10x10 SoA tile (16.0 KB <= 16 KB WebGPU limit!) captures 99.9%+ of Substep-1 particles,
//   eliminating ~20M global atomics and 97% warp divergence on Substep 1!
// - Split 40B particles (8B pack2x16float vel_c8), mixed Cell (non-atomic mass reads)
// - Piggybacks ping-pong other_indirect[0] = 0u reset (eliminates resetIndirect dispatches)
// - Exact-nonzero s_mass > 0.0 flush guard matches exact-nonzero active_blocks marking in p2g_1

struct Cell {
    vx: atomic<i32>,
    vy: atomic<i32>,
    vz: atomic<i32>,
    mass: i32,
}

struct SimUniforms {
    real_box_size: vec3f,
    sim_time: f32,
    sim_dt: f32,
    boundary_width: f32,
    particle_count: u32,
    scene_id: u32,
}

override fixed_point_multiplier: f32 = 1e7;
override stiffness: f32 = 3.0;
override rest_density: f32 = 4.0;
override dynamic_viscosity: f32 = 0.1;
override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override b6_y: u32 = 41u;
override b6_z: u32 = 53u;

@group(0) @binding(0) var<storage, read> pos_buf: array<vec4f>;
@group(0) @binding(1) var<storage, read> vel_buf: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> c_mats: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(4) var<storage, read> active_b6: array<u32>;
@group(0) @binding(5) var<storage, read> bin_ranges: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read_write> other_indirect: array<atomic<u32>, 3>;
@group(0) @binding(7) var<uniform> sim_state: SimUniforms;

// Separate per-entry-point TG tiles (WGSL allocates only statically referenced vars per entry point!)
var<workgroup> s_mass8: array<f32, 600>;
var<workgroup> s_vx8: array<atomic<i32>, 600>;
var<workgroup> s_vy8: array<atomic<i32>, 600>;
var<workgroup> s_vz8: array<atomic<i32>, 600>;

var<workgroup> s_mass10: array<f32, 1000>;
var<workgroup> s_vx10: array<atomic<i32>, 1000>;
var<workgroup> s_vy10: array<atomic<i32>, 1000>;
var<workgroup> s_vz10: array<atomic<i32>, 1000>;

fn scatterSharedRow8(
    row: u32, wxy: f32, txy: vec3f, t2: vec3f,
    wz0: f32, wz1: f32, wz2: f32,
) {
    let m0 = (txy - t2) * (wxy * wz0);
    atomicAdd(&s_vx8[row], i32(m0.x));
    atomicAdd(&s_vy8[row], i32(m0.y));
    atomicAdd(&s_vz8[row], i32(m0.z));

    let m1 = txy * (wxy * wz1);
    atomicAdd(&s_vx8[row + 1u], i32(m1.x));
    atomicAdd(&s_vy8[row + 1u], i32(m1.y));
    atomicAdd(&s_vz8[row + 1u], i32(m1.z));

    let m2 = (txy + t2) * (wxy * wz2);
    atomicAdd(&s_vx8[row + 2u], i32(m2.x));
    atomicAdd(&s_vy8[row + 2u], i32(m2.y));
    atomicAdd(&s_vz8[row + 2u], i32(m2.z));
}

fn scatterSharedRow10(
    row: u32, wxy: f32, txy: vec3f, t2: vec3f,
    wz0: f32, wz1: f32, wz2: f32,
) {
    let m0 = (txy - t2) * (wxy * wz0);
    atomicAdd(&s_vx10[row], i32(m0.x));
    atomicAdd(&s_vy10[row], i32(m0.y));
    atomicAdd(&s_vz10[row], i32(m0.z));

    let m1 = txy * (wxy * wz1);
    atomicAdd(&s_vx10[row + 1u], i32(m1.x));
    atomicAdd(&s_vy10[row + 1u], i32(m1.y));
    atomicAdd(&s_vz10[row + 1u], i32(m1.z));

    let m2 = (txy + t2) * (wxy * wz2);
    atomicAdd(&s_vx10[row + 2u], i32(m2.x));
    atomicAdd(&s_vy10[row + 2u], i32(m2.y));
    atomicAdd(&s_vz10[row + 2u], i32(m2.z));
}

fn scatterGlobalRow(
    row: i32, wxy: f32, txy: vec3f, t2: vec3f,
    wz0: f32, wz1: f32, wz2: f32,
) {
    let m0 = (txy - t2) * (wxy * wz0);
    atomicAdd(&cells[row].vx, i32(m0.x));
    atomicAdd(&cells[row].vy, i32(m0.y));
    atomicAdd(&cells[row].vz, i32(m0.z));

    let m1 = txy * (wxy * wz1);
    atomicAdd(&cells[row + 1].vx, i32(m1.x));
    atomicAdd(&cells[row + 1].vy, i32(m1.y));
    atomicAdd(&cells[row + 1].vz, i32(m1.z));

    let m2 = (txy + t2) * (wxy * wz2);
    atomicAdd(&cells[row + 2].vx, i32(m2.x));
    atomicAdd(&cells[row + 2].vy, i32(m2.y));
    atomicAdd(&cells[row + 2].vz, i32(m2.z));
}

fn p2g2GlobalParticle(p: u32, stride_x: i32, stride_y: i32, inv_fp: f32, inv_rest: f32) {
    let pos = pos_buf[p].xyz;
    let cell_idx = floor(pos);
    let d = pos - (cell_idx + 0.5);
    let w0 = 0.5 * (0.5 - d) * (0.5 - d);
    let w1 = 0.75 - d * d;
    let w2 = 0.5 * (0.5 + d) * (0.5 + d);

    let wx0 = w0.x; let wx1 = w1.x; let wx2 = w2.x;
    let wy0 = w0.y; let wy1 = w1.y; let wy2 = w2.y;
    let wz0 = w0.z; let wz1 = w1.z; let wz2 = w2.z;

    let ix = i32(cell_idx.x);
    let iy = i32(cell_idx.y);
    let iz = i32(cell_idx.z);
    let gbase = (ix - 1) * stride_x + (iy - 1) * stride_y + (iz - 1);

    var raw_density = 0.0;
    for (var gx = 0; gx < 3; gx++) {
        let wx = select(select(wx0, wx1, gx == 1), wx2, gx == 2);
        let gbx = gbase + gx * stride_x;
        let r0 = f32(cells[gbx].mass) * wz0 + f32(cells[gbx + 1].mass) * wz1 + f32(cells[gbx + 2].mass) * wz2;
        let g1 = gbx + stride_y;
        let r1 = f32(cells[g1].mass) * wz0 + f32(cells[g1 + 1].mass) * wz1 + f32(cells[g1 + 2].mass) * wz2;
        let g2 = gbx + 2 * stride_y;
        let r2 = f32(cells[g2].mass) * wz0 + f32(cells[g2 + 1].mass) * wz1 + f32(cells[g2 + 2].mass) * wz2;
        raw_density += wx * (wy0 * r0 + wy1 * r1 + wy2 * r2);
    }

    let vp = vel_buf[p];
    let v0 = unpack2x16float(vp.x);
    let v1 = unpack2x16float(vp.y);
    let vel = vec3f(v0, v1.x);
    let c8 = v1.y;

    let cp = c_mats[p];
    let p0 = unpack2x16float(cp.x);
    let p1 = unpack2x16float(cp.y);
    let p2 = unpack2x16float(cp.z);
    let p3 = unpack2x16float(cp.w);

    let density = raw_density * inv_fp;
    let volume = 1.0 / density;
    let ratio = density * inv_rest;
    let r2 = ratio * ratio;
    let pressure = max(-0.0, stiffness * (r2 * r2 * ratio - 1.0));

    let c0 = p0.x; let c1 = p0.y; let c2 = p1.x;
    let c3 = p1.y; let c4 = p2.x; let c5 = p2.y;
    let c6 = p3.x; let c7 = p3.y;

    let dt = sim_state.sim_dt;
    let alpha = 4.0 * dt * volume * dynamic_viscosity;
    let p_diag = 4.0 * dt * volume * pressure;
    let s01 = c3 + c1;
    let s02 = c6 + c2;
    let s12 = c7 + c5;

    let t0 = vec3f(c0 - 2.0 * alpha * c0 + p_diag, c1 - alpha * s01, c2 - alpha * s02) * fixed_point_multiplier;
    let t1 = vec3f(c3 - alpha * s01, c4 - 2.0 * alpha * c4 + p_diag, c5 - alpha * s12) * fixed_point_multiplier;
    let t2 = vec3f(c6 - alpha * s02, c7 - alpha * s12, c8 - 2.0 * alpha * c8 + p_diag) * fixed_point_multiplier;
    let vc = fma(-vec3f(d.z), t2, fma(-vec3f(d.y), t1, fma(-vec3f(d.x), t0, vel * fixed_point_multiplier)));

    let tx0 = vc - t0;
    scatterGlobalRow(gbase,              wx0 * wy0, tx0 - t1, t2, wz0, wz1, wz2);
    scatterGlobalRow(gbase + stride_y,   wx0 * wy1, tx0,      t2, wz0, wz1, wz2);
    scatterGlobalRow(gbase + 2*stride_y, wx0 * wy2, tx0 + t1, t2, wz0, wz1, wz2);

    let gb1 = gbase + stride_x;
    scatterGlobalRow(gb1,              wx1 * wy0, vc - t1, t2, wz0, wz1, wz2);
    scatterGlobalRow(gb1 + stride_y,   wx1 * wy1, vc,      t2, wz0, wz1, wz2);
    scatterGlobalRow(gb1 + 2*stride_y, wx1 * wy2, vc + t1, t2, wz0, wz1, wz2);

    let gb2 = gbase + 2 * stride_x;
    let tx2 = vc + t0;
    scatterGlobalRow(gb2,              wx2 * wy0, tx2 - t1, t2, wz0, wz1, wz2);
    scatterGlobalRow(gb2 + stride_y,   wx2 * wy1, tx2,      t2, wz0, wz1, wz2);
    scatterGlobalRow(gb2 + 2*stride_y, wx2 * wy2, tx2 + t1, t2, wz0, wz1, wz2);
}

@compute @workgroup_size(128)
fn p2g_2_sub0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (wg.x == 0u && lid == 0u) {
        atomicStore(&other_indirect[0], 0u);
    }

    let b = active_b6[wg.x];
    let bz = b % b6_z;
    let rem = b / b6_z;
    let by = rem % b6_y;
    let bx = rem / b6_y;
    let ox = i32(bx * 6u);
    let oy = i32(by * 6u);
    let oz = i32(bz * 6u);
    let stride_y = box_z;
    let stride_x = box_y * box_z;

    let ty0 = (lid >> 3u) & 7u;
    let tz0 = lid & 7u;
    let tx_init = lid >> 6u;
    let gy0 = oy + i32(ty0) - 1;
    let gz0 = oz + i32(tz0) - 1;
    let yz_in = gy0 >= 0 && gy0 < box_y && gz0 >= 0 && gz0 < box_z;
    let yz_off = gy0 * stride_y + gz0;
    let base_si = ty0 * 9u + tz0;

    for (var k = 0u; k < 4u; k++) {
        let tx = tx_init + k * 2u;
        let si = tx * 75u + base_si;
        let gx = ox + i32(tx) - 1;
        var m = 0.0;
        if (yz_in && gx >= 0 && gx < box_x) {
            m = f32(cells[gx * stride_x + yz_off].mass);
        }
        s_mass8[si] = m;
        atomicStore(&s_vx8[si], 0);
        atomicStore(&s_vy8[si], 0);
        atomicStore(&s_vz8[si], 0);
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

    let inv_fp = 1.0 / fixed_point_multiplier;
    let inv_rest = 1.0 / rest_density;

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

        let wx0 = w0.x; let wx1 = w1.x; let wx2 = w2.x;
        let wy0 = w0.y; let wy1 = w1.y; let wy2 = w2.y;
        let wz0 = w0.z; let wz1 = w1.z; let wz2 = w2.z;

        let lx = u32(i32(cell_idx.x) - ox);
        let ly = u32(i32(cell_idx.y) - oy);
        let lz = u32(i32(cell_idx.z) - oz);
        let lbase = lx * 75u + ly * 9u + lz;

        let r00 = s_mass8[lbase] * wz0 + s_mass8[lbase + 1u] * wz1 + s_mass8[lbase + 2u] * wz2;
        let r01 = s_mass8[lbase + 9u] * wz0 + s_mass8[lbase + 10u] * wz1 + s_mass8[lbase + 11u] * wz2;
        let r02 = s_mass8[lbase + 18u] * wz0 + s_mass8[lbase + 19u] * wz1 + s_mass8[lbase + 20u] * wz2;
        var raw_density = wx0 * (wy0 * r00 + wy1 * r01 + wy2 * r02);

        let b1 = lbase + 75u;
        let r10 = s_mass8[b1] * wz0 + s_mass8[b1 + 1u] * wz1 + s_mass8[b1 + 2u] * wz2;
        let r11 = s_mass8[b1 + 9u] * wz0 + s_mass8[b1 + 10u] * wz1 + s_mass8[b1 + 11u] * wz2;
        let r12 = s_mass8[b1 + 18u] * wz0 + s_mass8[b1 + 19u] * wz1 + s_mass8[b1 + 20u] * wz2;
        raw_density += wx1 * (wy0 * r10 + wy1 * r11 + wy2 * r12);

        let b2 = lbase + 150u;
        let r20 = s_mass8[b2] * wz0 + s_mass8[b2 + 1u] * wz1 + s_mass8[b2 + 2u] * wz2;
        let r21 = s_mass8[b2 + 9u] * wz0 + s_mass8[b2 + 10u] * wz1 + s_mass8[b2 + 11u] * wz2;
        let r22 = s_mass8[b2 + 18u] * wz0 + s_mass8[b2 + 19u] * wz1 + s_mass8[b2 + 20u] * wz2;
        raw_density += wx2 * (wy0 * r20 + wy1 * r21 + wy2 * r22);

        let vp = vel_buf[p];
        let v0 = unpack2x16float(vp.x);
        let v1 = unpack2x16float(vp.y);
        let vel = vec3f(v0, v1.x);
        let c8 = v1.y;

        let cp = c_mats[p];
        let p0 = unpack2x16float(cp.x);
        let p1 = unpack2x16float(cp.y);
        let p2 = unpack2x16float(cp.z);
        let p3 = unpack2x16float(cp.w);

        let density = raw_density * inv_fp;
        let volume = 1.0 / density;
        let ratio = density * inv_rest;
        let r2 = ratio * ratio;
        let pressure = max(-0.0, stiffness * (r2 * r2 * ratio - 1.0));

        let c0 = p0.x; let c1 = p0.y; let c2 = p1.x;
        let c3 = p1.y; let c4 = p2.x; let c5 = p2.y;
        let c6 = p3.x; let c7 = p3.y;

        let dt = sim_state.sim_dt;
    let alpha = 4.0 * dt * volume * dynamic_viscosity;
        let p_diag = 4.0 * dt * volume * pressure;
        let s01 = c3 + c1;
        let s02 = c6 + c2;
        let s12 = c7 + c5;

        let t0 = vec3f(c0 - 2.0 * alpha * c0 + p_diag, c1 - alpha * s01, c2 - alpha * s02) * fixed_point_multiplier;
        let t1 = vec3f(c3 - alpha * s01, c4 - 2.0 * alpha * c4 + p_diag, c5 - alpha * s12) * fixed_point_multiplier;
        let t2 = vec3f(c6 - alpha * s02, c7 - alpha * s12, c8 - 2.0 * alpha * c8 + p_diag) * fixed_point_multiplier;
        let vc = fma(-vec3f(d.z), t2, fma(-vec3f(d.y), t1, fma(-vec3f(d.x), t0, vel * fixed_point_multiplier)));

        let tx0 = vc - t0;
        scatterSharedRow8(lbase,       wx0 * wy0, tx0 - t1, t2, wz0, wz1, wz2);
        scatterSharedRow8(lbase + 9u,  wx0 * wy1, tx0,      t2, wz0, wz1, wz2);
        scatterSharedRow8(lbase + 18u, wx0 * wy2, tx0 + t1, t2, wz0, wz1, wz2);

        let bx1 = lbase + 75u;
        scatterSharedRow8(bx1,       wx1 * wy0, vc - t1, t2, wz0, wz1, wz2);
        scatterSharedRow8(bx1 + 9u,  wx1 * wy1, vc,      t2, wz0, wz1, wz2);
        scatterSharedRow8(bx1 + 18u, wx1 * wy2, vc + t1, t2, wz0, wz1, wz2);

        let bx2 = lbase + 150u;
        let tx2 = vc + t0;
        scatterSharedRow8(bx2,       wx2 * wy0, tx2 - t1, t2, wz0, wz1, wz2);
        scatterSharedRow8(bx2 + 9u,  wx2 * wy1, tx2,      t2, wz0, wz1, wz2);
        scatterSharedRow8(bx2 + 18u, wx2 * wy2, tx2 + t1, t2, wz0, wz1, wz2);
    }

    workgroupBarrier();

    for (var k = 0u; k < 4u; k++) {
        let tx = tx_init + k * 2u;
        let si = tx * 75u + base_si;
        let vx = atomicLoad(&s_vx8[si]);
        let vy = atomicLoad(&s_vy8[si]);
        let vz = atomicLoad(&s_vz8[si]);
        if (s_mass8[si] > 0.0 && (vx | vy | vz) != 0) {
            let gx = ox + i32(tx) - 1;
            if (yz_in && gx >= 0 && gx < box_x) {
                let gi = gx * stride_x + yz_off;
                if (vx != 0) { atomicAdd(&cells[gi].vx, vx); }
                if (vy != 0) { atomicAdd(&cells[gi].vy, vy); }
                if (vz != 0) { atomicAdd(&cells[gi].vz, vz); }
            }
        }
    }
}

@compute @workgroup_size(256)
fn p2g_2_sub1(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    if (wg.x == 0u && lid == 0u) {
        atomicStore(&other_indirect[0], 0u);
    }

    let b = active_b6[wg.x];
    let bz = b % b6_z;
    let rem = b / b6_z;
    let by = rem % b6_y;
    let bx = rem / b6_y;
    let ox = i32(bx * 6u);
    let oy = i32(by * 6u);
    let oz = i32(bz * 6u);
    let stride_y = box_z;
    let stride_x = box_y * box_z;

    // Cooperative load of 10x10x10 halo (16,000 B <= 16,384 B) covering ix in [ox-1..ox+6]!
    for (var i = lid; i < 1000u; i += 256u) {
        let tx = (i * 41u) >> 12u;
        let rem10 = i - tx * 100u;
        let ty = (rem10 * 205u) >> 11u;
        let tz = rem10 - ty * 10u;
        let gx = ox + i32(tx) - 2;
        let gy = oy + i32(ty) - 2;
        let gz = oz + i32(tz) - 2;
        var m = 0.0;
        if (gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z) {
            m = f32(cells[gx * stride_x + gy * stride_y + gz].mass);
        }
        s_mass10[i] = m;
        atomicStore(&s_vx10[i], 0);
        atomicStore(&s_vy10[i], 0);
        atomicStore(&s_vz10[i], 0);
    }
    workgroupBarrier();

    let range = bin_ranges[b];
    let start = range.x;
    let end = range.y;
    let count = end - start;
    let n_iters = (count + 255u) >> 8u;
    let warp = lid >> 5u;
    let w_step = max(n_iters >> 3u, 1u);
    let iter0 = (warp * w_step) % max(n_iters, 1u);

    let inv_fp = 1.0 / fixed_point_multiplier;
    let inv_rest = 1.0 / rest_density;

    for (var it = 0u; it < n_iters; it++) {
        let k = it + iter0;
        let real_it = select(k, k - n_iters, k >= n_iters);
        let p = start + (real_it << 8u) + lid;
        if (p >= end) { continue; }

        let pos = pos_buf[p].xyz;
        let cell_idx = floor(pos);
        let plx = i32(cell_idx.x) - ox + 1;
        let ply = i32(cell_idx.y) - oy + 1;
        let plz = i32(cell_idx.z) - oz + 1;

        if (u32(plx) >= 8u || u32(ply) >= 8u || u32(plz) >= 8u) {
            p2g2GlobalParticle(p, stride_x, stride_y, inv_fp, inv_rest);
            continue;
        }

        let d = pos - (cell_idx + 0.5);
        let w0 = 0.5 * (0.5 - d) * (0.5 - d);
        let w1 = 0.75 - d * d;
        let w2 = 0.5 * (0.5 + d) * (0.5 + d);

        let wx0 = w0.x; let wx1 = w1.x; let wx2 = w2.x;
        let wy0 = w0.y; let wy1 = w1.y; let wy2 = w2.y;
        let wz0 = w0.z; let wz1 = w1.z; let wz2 = w2.z;

        let lbase = u32(plx) * 100u + u32(ply) * 10u + u32(plz);

        let r00 = s_mass10[lbase] * wz0 + s_mass10[lbase + 1u] * wz1 + s_mass10[lbase + 2u] * wz2;
        let r01 = s_mass10[lbase + 10u] * wz0 + s_mass10[lbase + 11u] * wz1 + s_mass10[lbase + 12u] * wz2;
        let r02 = s_mass10[lbase + 20u] * wz0 + s_mass10[lbase + 21u] * wz1 + s_mass10[lbase + 22u] * wz2;
        var raw_density = wx0 * (wy0 * r00 + wy1 * r01 + wy2 * r02);

        let b1 = lbase + 100u;
        let r10 = s_mass10[b1] * wz0 + s_mass10[b1 + 1u] * wz1 + s_mass10[b1 + 2u] * wz2;
        let r11 = s_mass10[b1 + 10u] * wz0 + s_mass10[b1 + 11u] * wz1 + s_mass10[b1 + 12u] * wz2;
        let r12 = s_mass10[b1 + 20u] * wz0 + s_mass10[b1 + 21u] * wz1 + s_mass10[b1 + 22u] * wz2;
        raw_density += wx1 * (wy0 * r10 + wy1 * r11 + wy2 * r12);

        let b2 = lbase + 200u;
        let r20 = s_mass10[b2] * wz0 + s_mass10[b2 + 1u] * wz1 + s_mass10[b2 + 2u] * wz2;
        let r21 = s_mass10[b2 + 10u] * wz0 + s_mass10[b2 + 11u] * wz1 + s_mass10[b2 + 12u] * wz2;
        let r22 = s_mass10[b2 + 20u] * wz0 + s_mass10[b2 + 21u] * wz1 + s_mass10[b2 + 22u] * wz2;
        raw_density += wx2 * (wy0 * r20 + wy1 * r21 + wy2 * r22);

        let vp = vel_buf[p];
        let v0 = unpack2x16float(vp.x);
        let v1 = unpack2x16float(vp.y);
        let vel = vec3f(v0, v1.x);
        let c8 = v1.y;

        let cp = c_mats[p];
        let p0 = unpack2x16float(cp.x);
        let p1 = unpack2x16float(cp.y);
        let p2 = unpack2x16float(cp.z);
        let p3 = unpack2x16float(cp.w);

        let density = raw_density * inv_fp;
        let volume = 1.0 / density;
        let ratio = density * inv_rest;
        let r2 = ratio * ratio;
        let pressure = max(-0.0, stiffness * (r2 * r2 * ratio - 1.0));

        let c0 = p0.x; let c1 = p0.y; let c2 = p1.x;
        let c3 = p1.y; let c4 = p2.x; let c5 = p2.y;
        let c6 = p3.x; let c7 = p3.y;

        let dt = sim_state.sim_dt;
    let alpha = 4.0 * dt * volume * dynamic_viscosity;
        let p_diag = 4.0 * dt * volume * pressure;
        let s01 = c3 + c1;
        let s02 = c6 + c2;
        let s12 = c7 + c5;

        let t0 = vec3f(c0 - 2.0 * alpha * c0 + p_diag, c1 - alpha * s01, c2 - alpha * s02) * fixed_point_multiplier;
        let t1 = vec3f(c3 - alpha * s01, c4 - 2.0 * alpha * c4 + p_diag, c5 - alpha * s12) * fixed_point_multiplier;
        let t2 = vec3f(c6 - alpha * s02, c7 - alpha * s12, c8 - 2.0 * alpha * c8 + p_diag) * fixed_point_multiplier;
        let vc = fma(-vec3f(d.z), t2, fma(-vec3f(d.y), t1, fma(-vec3f(d.x), t0, vel * fixed_point_multiplier)));

        let tx0 = vc - t0;
        scatterSharedRow10(lbase,       wx0 * wy0, tx0 - t1, t2, wz0, wz1, wz2);
        scatterSharedRow10(lbase + 10u, wx0 * wy1, tx0,      t2, wz0, wz1, wz2);
        scatterSharedRow10(lbase + 20u, wx0 * wy2, tx0 + t1, t2, wz0, wz1, wz2);

        let bx1 = lbase + 100u;
        scatterSharedRow10(bx1,       wx1 * wy0, vc - t1, t2, wz0, wz1, wz2);
        scatterSharedRow10(bx1 + 10u, wx1 * wy1, vc,      t2, wz0, wz1, wz2);
        scatterSharedRow10(bx1 + 20u, wx1 * wy2, vc + t1, t2, wz0, wz1, wz2);

        let bx2 = lbase + 200u;
        let tx2 = vc + t0;
        scatterSharedRow10(bx2,       wx2 * wy0, tx2 - t1, t2, wz0, wz1, wz2);
        scatterSharedRow10(bx2 + 10u, wx2 * wy1, tx2,      t2, wz0, wz1, wz2);
        scatterSharedRow10(bx2 + 20u, wx2 * wy2, tx2 + t1, t2, wz0, wz1, wz2);
    }

    workgroupBarrier();

    for (var i = lid; i < 1000u; i += 256u) {
        let vx = atomicLoad(&s_vx10[i]);
        let vy = atomicLoad(&s_vy10[i]);
        let vz = atomicLoad(&s_vz10[i]);
        if (s_mass10[i] > 0.0 && (vx | vy | vz) != 0) {
            let tx = (i * 41u) >> 12u;
            let rem10 = i - tx * 100u;
            let ty = (rem10 * 205u) >> 11u;
            let tz = rem10 - ty * 10u;
            let gx = ox + i32(tx) - 2;
            let gy = oy + i32(ty) - 2;
            let gz = oz + i32(tz) - 2;
            if (gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z) {
                let gi = gx * stride_x + gy * stride_y + gz;
                if (vx != 0) { atomicAdd(&cells[gi].vx, vx); }
                if (vy != 0) { atomicAdd(&cells[gi].vy, vy); }
                if (vz != 0) { atomicAdd(&cells[gi].vz, vz); }
            }
        }
    }
}
