struct PosVel {
    position: vec3f,
    v: vec3f,
}
struct CMat {
    c0: f32, c1: f32, c2: f32,
    c3: f32, c4: f32, c5: f32,
    c6: f32, c7: f32, c8: f32,
}
struct Cell {
    vx: atomic<i32>,
    vy: atomic<i32>,
    vz: atomic<i32>,
    mass: i32,
}

override fixed_point_multiplier: f32 = 1e7;
override stiffness: f32 = 3.0;
override rest_density: f32 = 4.0;
override dynamic_viscosity: f32 = 0.1;
override dt: f32 = 0.20;
override box_x: i32 = 100;
override box_y: i32 = 190;
override box_z: i32 = 220;
override b6_y: u32 = 32u;
override b6_z: u32 = 37u;

@group(0) @binding(0) var<storage, read> posvel: array<PosVel>;
@group(0) @binding(1) var<storage, read> c_mats: array<CMat>;
@group(0) @binding(2) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(3) var<storage, read> active_b6: array<u32>;
@group(0) @binding(4) var<storage, read> bin_ranges: array<vec2<u32>>;

var<workgroup> s_mass: array<i32, 512>;
var<workgroup> s_vx: array<atomic<i32>, 512>;
var<workgroup> s_vy: array<atomic<i32>, 512>;
var<workgroup> s_vz: array<atomic<i32>, 512>;

fn scatterSharedRow(
    row: u32, wxy: f32, txy: vec3f,
    t2_dz0: vec3f, t2_dz1: vec3f, t2_dz2: vec3f,
    wz0: f32, wz1: f32, wz2: f32,
) {
    let m0 = (txy + t2_dz0) * (wxy * wz0);
    atomicAdd(&s_vx[row], i32(m0.x));
    atomicAdd(&s_vy[row], i32(m0.y));
    atomicAdd(&s_vz[row], i32(m0.z));

    let m1 = (txy + t2_dz1) * (wxy * wz1);
    atomicAdd(&s_vx[row + 1u], i32(m1.x));
    atomicAdd(&s_vy[row + 1u], i32(m1.y));
    atomicAdd(&s_vz[row + 1u], i32(m1.z));

    let m2 = (txy + t2_dz2) * (wxy * wz2);
    atomicAdd(&s_vx[row + 2u], i32(m2.x));
    atomicAdd(&s_vy[row + 2u], i32(m2.y));
    atomicAdd(&s_vz[row + 2u], i32(m2.z));
}

fn scatterGlobalRow(
    row: i32, wxy: f32, txy: vec3f,
    t2_dz0: vec3f, t2_dz1: vec3f, t2_dz2: vec3f,
    wz0: f32, wz1: f32, wz2: f32,
) {
    let m0 = (txy + t2_dz0) * (wxy * wz0);
    atomicAdd(&cells[row].vx, i32(m0.x));
    atomicAdd(&cells[row].vy, i32(m0.y));
    atomicAdd(&cells[row].vz, i32(m0.z));

    let m1 = (txy + t2_dz1) * (wxy * wz1);
    atomicAdd(&cells[row + 1].vx, i32(m1.x));
    atomicAdd(&cells[row + 1].vy, i32(m1.y));
    atomicAdd(&cells[row + 1].vz, i32(m1.z));

    let m2 = (txy + t2_dz2) * (wxy * wz2);
    atomicAdd(&cells[row + 2].vx, i32(m2.x));
    atomicAdd(&cells[row + 2].vy, i32(m2.y));
    atomicAdd(&cells[row + 2].vz, i32(m2.z));
}

@compute @workgroup_size(128)
fn p2g_2(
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
    let stride_y = box_z;
    let stride_x = box_y * box_z;

    for (var i = lid; i < 512u; i += 128u) {
        let tx = i32(i >> 6u);
        let ty = i32((i >> 3u) & 7u);
        let tz = i32(i & 7u);
        let gx = ox + tx - 1;
        let gy = oy + ty - 1;
        let gz = oz + tz - 1;
        let in_b = gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z;
        s_mass[i] = select(0, cells[gx * stride_x + gy * stride_y + gz].mass, in_b);
        atomicStore(&s_vx[i], 0);
        atomicStore(&s_vy[i], 0);
        atomicStore(&s_vz[i], 0);
    }
    workgroupBarrier();

    let range = bin_ranges[b];
    let start = range.x;
    let end = range.y;
    let inv_fp = 1.0 / fixed_point_multiplier;

    for (var p = start + lid; p < end; p += 128u) {
        let pv = posvel[p];
        let pos = pv.position;
        let vel = pv.v;
        let cm = c_mats[p];
        let C = mat3x3f(
            vec3f(cm.c0, cm.c1, cm.c2),
            vec3f(cm.c3, cm.c4, cm.c5),
            vec3f(cm.c6, cm.c7, cm.c8),
        );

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
        let wz0 = w0.z; let wz1 = w1.z; let wz2 = w2.z;

        let in_tile = u32(lx) < 6u && u32(ly) < 6u && u32(lz) < 6u;
        var raw_density = 0.0;

        if (in_tile) {
            let lbase = (u32(lx) << 6u) | (u32(ly) << 3u) | u32(lz);
            let b1 = lbase + 64u;
            let b2 = lbase + 128u;
            let r00 = f32(s_mass[lbase]) * wz0 + f32(s_mass[lbase + 1u]) * wz1 + f32(s_mass[lbase + 2u]) * wz2;
            let r01 = f32(s_mass[lbase + 8u]) * wz0 + f32(s_mass[lbase + 9u]) * wz1 + f32(s_mass[lbase + 10u]) * wz2;
            let r02 = f32(s_mass[lbase + 16u]) * wz0 + f32(s_mass[lbase + 17u]) * wz1 + f32(s_mass[lbase + 18u]) * wz2;
            raw_density = wx0 * (wy0 * r00 + wy1 * r01 + wy2 * r02);

            let r10 = f32(s_mass[b1]) * wz0 + f32(s_mass[b1 + 1u]) * wz1 + f32(s_mass[b1 + 2u]) * wz2;
            let r11 = f32(s_mass[b1 + 8u]) * wz0 + f32(s_mass[b1 + 9u]) * wz1 + f32(s_mass[b1 + 10u]) * wz2;
            let r12 = f32(s_mass[b1 + 16u]) * wz0 + f32(s_mass[b1 + 17u]) * wz1 + f32(s_mass[b1 + 18u]) * wz2;
            raw_density += wx1 * (wy0 * r10 + wy1 * r11 + wy2 * r12);

            let r20 = f32(s_mass[b2]) * wz0 + f32(s_mass[b2 + 1u]) * wz1 + f32(s_mass[b2 + 2u]) * wz2;
            let r21 = f32(s_mass[b2 + 8u]) * wz0 + f32(s_mass[b2 + 9u]) * wz1 + f32(s_mass[b2 + 10u]) * wz2;
            let r22 = f32(s_mass[b2 + 16u]) * wz0 + f32(s_mass[b2 + 17u]) * wz1 + f32(s_mass[b2 + 18u]) * wz2;
            raw_density += wx2 * (wy0 * r20 + wy1 * r21 + wy2 * r22);
        } else {
            let base = (ix - 1) * stride_x + (iy - 1) * stride_y + (iz - 1);
            for (var gx = 0; gx < 3; gx++) {
                let wx = select(select(wx0, wx1, gx == 1), wx2, gx == 2);
                let gbx = base + gx * stride_x;
                let r0 = f32(cells[gbx].mass) * wz0 + f32(cells[gbx + 1].mass) * wz1 + f32(cells[gbx + 2].mass) * wz2;
                let r1 = f32(cells[gbx + stride_y].mass) * wz0 + f32(cells[gbx + stride_y + 1].mass) * wz1 + f32(cells[gbx + stride_y + 2].mass) * wz2;
                let r2 = f32(cells[gbx + 2 * stride_y].mass) * wz0 + f32(cells[gbx + 2 * stride_y + 1].mass) * wz1 + f32(cells[gbx + 2 * stride_y + 2].mass) * wz2;
                raw_density += wx * (wy0 * r0 + wy1 * r1 + wy2 * r2);
            }
        }

        let density = raw_density * inv_fp;
        let volume = 1.0 / density;
        let ratio = density / rest_density;
        let r2 = ratio * ratio;
        let pressure = max(0.0, stiffness * (r2 * r2 * ratio - 1.0));

        let strain = C + transpose(C);
        var stress = dynamic_viscosity * strain;
        stress[0][0] -= pressure;
        stress[1][1] -= pressure;
        stress[2][2] -= pressure;

        let term = C + (-volume * 4.0 * dt) * stress;
        let vel_fp = vel * fixed_point_multiplier;
        let t0 = term[0] * fixed_point_multiplier;
        let t1 = term[1] * fixed_point_multiplier;
        let t2 = term[2] * fixed_point_multiplier;

        let dx0 = -1.0 - d.x; let dx1 = -d.x; let dx2 = 1.0 - d.x;
        let t1_dy0 = t1 * (-1.0 - d.y); let t1_dy1 = t1 * (-d.y); let t1_dy2 = t1 * (1.0 - d.y);
        let t2_dz0 = t2 * (-1.0 - d.z); let t2_dz1 = t2 * (-d.z); let t2_dz2 = t2 * (1.0 - d.z);

        if (in_tile) {
            let lbase = (u32(lx) << 6u) | (u32(ly) << 3u) | u32(lz);
            let tx0 = vel_fp + t0 * dx0;
            scatterSharedRow(lbase, wx0 * wy0, tx0 + t1_dy0, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterSharedRow(lbase + 8u, wx0 * wy1, tx0 + t1_dy1, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterSharedRow(lbase + 16u, wx0 * wy2, tx0 + t1_dy2, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);

            let b1 = lbase + 64u;
            let tx1 = vel_fp + t0 * dx1;
            scatterSharedRow(b1, wx1 * wy0, tx1 + t1_dy0, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterSharedRow(b1 + 8u, wx1 * wy1, tx1 + t1_dy1, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterSharedRow(b1 + 16u, wx1 * wy2, tx1 + t1_dy2, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);

            let b2 = lbase + 128u;
            let tx2 = vel_fp + t0 * dx2;
            scatterSharedRow(b2, wx2 * wy0, tx2 + t1_dy0, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterSharedRow(b2 + 8u, wx2 * wy1, tx2 + t1_dy1, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterSharedRow(b2 + 16u, wx2 * wy2, tx2 + t1_dy2, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
        } else {
            let base = (ix - 1) * stride_x + (iy - 1) * stride_y + (iz - 1);
            let tx0 = vel_fp + t0 * dx0;
            scatterGlobalRow(base, wx0 * wy0, tx0 + t1_dy0, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterGlobalRow(base + stride_y, wx0 * wy1, tx0 + t1_dy1, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterGlobalRow(base + 2 * stride_y, wx0 * wy2, tx0 + t1_dy2, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);

            let b1 = base + stride_x;
            let tx1 = vel_fp + t0 * dx1;
            scatterGlobalRow(b1, wx1 * wy0, tx1 + t1_dy0, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterGlobalRow(b1 + stride_y, wx1 * wy1, tx1 + t1_dy1, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterGlobalRow(b1 + 2 * stride_y, wx1 * wy2, tx1 + t1_dy2, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);

            let b2 = base + 2 * stride_x;
            let tx2 = vel_fp + t0 * dx2;
            scatterGlobalRow(b2, wx2 * wy0, tx2 + t1_dy0, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterGlobalRow(b2 + stride_y, wx2 * wy1, tx2 + t1_dy1, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
            scatterGlobalRow(b2 + 2 * stride_y, wx2 * wy2, tx2 + t1_dy2, t2_dz0, t2_dz1, t2_dz2, wz0, wz1, wz2);
        }
    }

    workgroupBarrier();

    for (var i = lid; i < 512u; i += 128u) {
        let vx = atomicLoad(&s_vx[i]);
        let vy = atomicLoad(&s_vy[i]);
        let vz = atomicLoad(&s_vz[i]);
        if (vx != 0 || vy != 0 || vz != 0) {
            let tx = i32(i >> 6u);
            let ty = i32((i >> 3u) & 7u);
            let tz = i32(i & 7u);
            let gx = ox + tx - 1;
            let gy = oy + ty - 1;
            let gz = oz + tz - 1;
            if (gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z) {
                let gidx = gx * stride_x + gy * stride_y + gz;
                if (vx != 0) { atomicAdd(&cells[gidx].vx, vx); }
                if (vy != 0) { atomicAdd(&cells[gidx].vy, vy); }
                if (vz != 0) { atomicAdd(&cells[gidx].vz, vz); }
            }
        }
    }
}
