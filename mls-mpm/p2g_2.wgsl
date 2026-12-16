struct CellVelAtomic {
    vx: atomic<i32>,
    vy: atomic<i32>,
    vz: atomic<i32>,
}

struct BrickVelAtomic {
    cells: array<CellVelAtomic>,
}

struct BrickMass {
    map: array<i32, 35964>,
    bricks: array<u32, 24576>,
    hdr: array<u32, 4>,
    cells: array<i32>,
}

struct SimUniforms {
    real_box_size: vec3f,
    frame_seed: u32,
    sim_dt: f32,
    boundary_width: f32,
    particle_count: u32,
    scene_id: u32,
}

override fixed_point_multiplier: f32 = 1048576.0;
override fp_momentum: f32 = 1048576.0;
override stiffness: f32 = 3.0;
override rest_density: f32 = 4.0;
override dynamic_viscosity: f32 = 0.1;
override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_x: u32 = 29u;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override p2g2_pair_scatter: bool = true;
override p2g2_quad_scatter: bool = true;
const P2G2_SUB0_WG: u32 = /*P2G2_SUB0_WG*/128/*END_P2G2_SUB0_WG*/;
const P2G2_SUB1_WG: u32 = /*P2G2_SUB1_WG*/128/*END_P2G2_SUB1_WG*/;

/*POS_DECL*/
struct SortPidScratch {
    map: array<u32, 35964>,
    pid: array<u32>,
}
@group(0) @binding(0) var<storage, read> pos_buf: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read> original_pid: SortPidScratch;
/*END_POS_DECL*/
@group(0) @binding(1) var<storage, read> vel_cmat_buf: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> brick_vel: BrickVelAtomic;
@group(0) @binding(3) var<storage, read> brick_mass: BrickMass;
@group(0) @binding(4) var<storage, read> active_bins: array<vec4<u32>>;
@group(0) @binding(6) var<uniform> sim_state: SimUniforms;
@group(0) @binding(8) var<storage, read> group_perm: array<u32>;
@group(0) @binding(9) var<uniform> b6_indirect: vec4<u32>;

var<workgroup> s_mass8: array</*P2G2_MASS_T*/f32/*END_P2G2_MASS_T*/, 568>;
var<workgroup> s_vx8: array<atomic<i32>, 568>;
var<workgroup> s_vy8: array<atomic<i32>, 568>;
var<workgroup> s_vz8: array<atomic<i32>, 568>;
var<workgroup> s_bbase8: array<i32, 8>;

var<workgroup> s_mass10: array</*P2G2_MASS_T*/f32/*END_P2G2_MASS_T*/, 1009>;
var<workgroup> s_vx10: array<atomic<i32>, 1009>;
var<workgroup> s_vy10: array<atomic<i32>, 1009>;
var<workgroup> s_vz10: array<atomic<i32>, 1009>;
var<workgroup> s_bbase27: array<i32, 27>;

struct VelCData { v: vec4f, a: vec4f, b: vec4f, }
struct PosPid { pos: vec3f, pid: u32, }

/*POS_PACK_FNS*//*END_POS_PACK_FNS*/

/*POS_FNS*/
fn loadPos(p: u32) -> vec3f { return unpackPos(pos_buf[p]); }
fn loadPosPid(p: u32) -> PosPid { return PosPid(unpackPos(pos_buf[p]), original_pid.pid[p]); }
/*END_POS_FNS*/
/*P2G2_HELPERS*/
fn storeMass8(si: u32, gi: u32, inv_fp: f32) { s_mass8[si] = f32(brick_mass.cells[gi]) * inv_fp; }
fn zeroMass8(si: u32) { s_mass8[si] = 0.0; }
fn loadMass8(si: u32) -> f32 { return f32(s_mass8[si]); }
fn storeMass10(si: u32, gi: u32, inv_fp: f32) { s_mass10[si] = f32(brick_mass.cells[gi]) * inv_fp; }
fn zeroMass10(si: u32) { s_mass10[si] = 0.0; }
fn loadMass10(si: u32) -> f32 { return f32(s_mass10[si]); }
/*END_P2G2_HELPERS*/

fn unpackVelC(raw: vec4<u32>) -> VelCData {
    let vxy = unpack2x16float(raw.x);
    let vz = unpack2x16float(raw.y & 0xFFFFu).x;
    let scale = bitcast<f32>((raw.y & 0xFF000000u) >> 1u);
    let c8 = unpack4x8snorm(raw.y).z * scale;
    let a = unpack4x8snorm(raw.z) * scale;
    let b = unpack4x8snorm(raw.w) * scale;
    return VelCData(vec4f(vxy, vz, c8), a, b);
}

fn loadVelC(idx: u32) -> VelCData {
    return unpackVelC(vel_cmat_buf[idx]);
}

fn loadPerm(start: u32, idx: u32) -> u32 {
    let w = group_perm[start + (idx >> 1u)];
    return start + select(w & 0xFFFFu, w >> 16u, (idx & 1u) != 0u);
}

struct AxisW {
    x: vec3f,
    y: vec3f,
    z: vec3f,
}

fn axisWeights(d: vec3f) -> AxisW {
    let w0 = 0.5 * (0.5 - d) * (0.5 - d);
    let w1 = 0.75 - d * d;
    let w2 = 0.5 * (0.5 + d) * (0.5 + d);
    return AxisW(vec3f(w0.x, w1.x, w2.x), vec3f(w0.y, w1.y, w2.y), vec3f(w0.z, w1.z, w2.z));
}

struct Affine {
    vc: vec3f,
    t0: vec3f,
    t1: vec3f,
    t2: vec3f,
}

fn particleAffine(data: VelCData, d: vec3f, raw_density: f32, inv_rest: f32, four_dt: f32) -> Affine {
    let vel = data.v.xyz;
    let c8 = data.v.w;
    let p0 = data.a.xy;
    let p1 = data.a.zw;
    let p2 = data.b.xy;
    let p3 = data.b.zw;

    let density = max(raw_density, 1e-4);
    let volume = 1.0 / density;
    let ratio = min(density * inv_rest, 3.0);
    let r2 = ratio * ratio;
    let pressure = max(0.0, stiffness * (r2 * r2 * ratio - 1.0));

    let c0 = p0.x; let c1 = p0.y; let c2 = p1.x;
    let c3 = p1.y; let c4 = p2.x; let c5 = p2.y;
    let c6 = p3.x; let c7 = p3.y;

    let four_dt_vol = four_dt * volume;
    let alpha = min(four_dt_vol * dynamic_viscosity, 0.45);
    let p_diag = four_dt_vol * pressure;
    let a2 = 2.0 * alpha;
    let a01 = alpha * (c3 + c1);
    let a02 = alpha * (c6 + c2);
    let a12 = alpha * (c7 + c5);

    let t0 = vec3f(c0 - a2 * c0 + p_diag, c1 - a01, c2 - a02) * fp_momentum;
    let t1 = vec3f(c3 - a01, c4 - a2 * c4 + p_diag, c5 - a12) * fp_momentum;
    let t2 = vec3f(c6 - a02, c7 - a12, c8 - a2 * c8 + p_diag) * fp_momentum;
    let vc = fma(-vec3f(d.z), t2, fma(-vec3f(d.y), t1, fma(-vec3f(d.x), t0, vel * fp_momentum)));
    return Affine(vc, t0, t1, t2);
}

fn massRow8(r: u32, wz: vec3f) -> f32 {
    return loadMass8(r) * wz.x + loadMass8(r + 1u) * wz.y + loadMass8(r + 2u) * wz.z;
}

fn massSlab8(b: u32, w: AxisW) -> f32 {
    return w.y.x * massRow8(b, w.z) + w.y.y * massRow8(b + 9u, w.z) + w.y.z * massRow8(b + 18u, w.z);
}

fn density8(lbase: u32, w: AxisW) -> f32 {
    var raw_density = w.x.x * massSlab8(lbase, w);
    raw_density += w.x.y * massSlab8(lbase + 71u, w);
    raw_density += w.x.z * massSlab8(lbase + 142u, w);
    return raw_density;
}

fn massRowPair8(r: u32, wza: vec3f, wzb: vec3f) -> vec2f {
    let m0 = loadMass8(r);
    let m1 = loadMass8(r + 1u);
    let m2 = loadMass8(r + 2u);
    return vec2f(m0 * wza.x + m1 * wza.y + m2 * wza.z, m0 * wzb.x + m1 * wzb.y + m2 * wzb.z);
}

fn massSlabPair8(b: u32, wa: AxisW, wb: AxisW) -> vec2f {
    let r0 = massRowPair8(b, wa.z, wb.z);
    let r1 = massRowPair8(b + 9u, wa.z, wb.z);
    let r2 = massRowPair8(b + 18u, wa.z, wb.z);
    return vec2f(wa.y.x * r0.x + wa.y.y * r1.x + wa.y.z * r2.x,
                 wb.y.x * r0.y + wb.y.y * r1.y + wb.y.z * r2.y);
}

fn densityPair8(lbase: u32, wa: AxisW, wb: AxisW) -> vec2f {
    let s0 = massSlabPair8(lbase, wa, wb);
    let s1 = massSlabPair8(lbase + 71u, wa, wb);
    let s2 = massSlabPair8(lbase + 142u, wa, wb);
    var da = wa.x.x * s0.x;
    da += wa.x.y * s1.x;
    da += wa.x.z * s2.x;
    var db = wb.x.x * s0.y;
    db += wb.x.y * s1.y;
    db += wb.x.z * s2.y;
    return vec2f(da, db);
}

fn massRowQuad8(r: u32, wza: vec3f, wzb: vec3f, wzc: vec3f, wzd: vec3f) -> vec4f {
    let m0 = loadMass8(r);
    let m1 = loadMass8(r + 1u);
    let m2 = loadMass8(r + 2u);
    return vec4f(
        m0 * wza.x + m1 * wza.y + m2 * wza.z,
        m0 * wzb.x + m1 * wzb.y + m2 * wzb.z,
        m0 * wzc.x + m1 * wzc.y + m2 * wzc.z,
        m0 * wzd.x + m1 * wzd.y + m2 * wzd.z,
    );
}

fn massSlabQuad8(b: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) -> vec4f {
    let r0 = massRowQuad8(b, wa.z, wb.z, wc.z, wd.z);
    let r1 = massRowQuad8(b + 9u, wa.z, wb.z, wc.z, wd.z);
    let r2 = massRowQuad8(b + 18u, wa.z, wb.z, wc.z, wd.z);
    let wy0 = vec4f(wa.y.x, wb.y.x, wc.y.x, wd.y.x);
    let wy1 = vec4f(wa.y.y, wb.y.y, wc.y.y, wd.y.y);
    let wy2 = vec4f(wa.y.z, wb.y.z, wc.y.z, wd.y.z);
    return wy0 * r0 + wy1 * r1 + wy2 * r2;
}

fn densityQuad8(lbase: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) -> vec4f {
    let s0 = massSlabQuad8(lbase, wa, wb, wc, wd);
    let s1 = massSlabQuad8(lbase + 71u, wa, wb, wc, wd);
    let s2 = massSlabQuad8(lbase + 142u, wa, wb, wc, wd);
    let wx0 = vec4f(wa.x.x, wb.x.x, wc.x.x, wd.x.x);
    let wx1 = vec4f(wa.x.y, wb.x.y, wc.x.y, wd.x.y);
    let wx2 = vec4f(wa.x.z, wb.x.z, wc.x.z, wd.x.z);
    var d = wx0 * s0;
    d += wx1 * s1;
    d += wx2 * s2;
    return d;
}

fn massRow10(r: u32, wz: vec3f) -> f32 {
    return loadMass10(r) * wz.x + loadMass10(r + 1u) * wz.y + loadMass10(r + 2u) * wz.z;
}

fn massSlab10(b: u32, w: AxisW) -> f32 {
    return w.y.x * massRow10(b, w.z) + w.y.y * massRow10(b + 10u, w.z) + w.y.z * massRow10(b + 20u, w.z);
}

fn density10(lbase: u32, w: AxisW) -> f32 {
    var raw_density = w.x.x * massSlab10(lbase, w);
    raw_density += w.x.y * massSlab10(lbase + 101u, w);
    raw_density += w.x.z * massSlab10(lbase + 202u, w);
    return raw_density;
}

fn massRowPair10(r: u32, wza: vec3f, wzb: vec3f) -> vec2f {
    let m0 = loadMass10(r);
    let m1 = loadMass10(r + 1u);
    let m2 = loadMass10(r + 2u);
    return vec2f(m0 * wza.x + m1 * wza.y + m2 * wza.z, m0 * wzb.x + m1 * wzb.y + m2 * wzb.z);
}

fn massSlabPair10(b: u32, wa: AxisW, wb: AxisW) -> vec2f {
    let r0 = massRowPair10(b, wa.z, wb.z);
    let r1 = massRowPair10(b + 10u, wa.z, wb.z);
    let r2 = massRowPair10(b + 20u, wa.z, wb.z);
    return vec2f(wa.y.x * r0.x + wa.y.y * r1.x + wa.y.z * r2.x,
                 wb.y.x * r0.y + wb.y.y * r1.y + wb.y.z * r2.y);
}

fn densityPair10(lbase: u32, wa: AxisW, wb: AxisW) -> vec2f {
    let s0 = massSlabPair10(lbase, wa, wb);
    let s1 = massSlabPair10(lbase + 101u, wa, wb);
    let s2 = massSlabPair10(lbase + 202u, wa, wb);
    var da = wa.x.x * s0.x;
    da += wa.x.y * s1.x;
    da += wa.x.z * s2.x;
    var db = wb.x.x * s0.y;
    db += wb.x.y * s1.y;
    db += wb.x.z * s2.y;
    return vec2f(da, db);
}

fn massRowQuad10(r: u32, wza: vec3f, wzb: vec3f, wzc: vec3f, wzd: vec3f) -> vec4f {
    let m0 = loadMass10(r);
    let m1 = loadMass10(r + 1u);
    let m2 = loadMass10(r + 2u);
    return vec4f(
        m0 * wza.x + m1 * wza.y + m2 * wza.z,
        m0 * wzb.x + m1 * wzb.y + m2 * wzb.z,
        m0 * wzc.x + m1 * wzc.y + m2 * wzc.z,
        m0 * wzd.x + m1 * wzd.y + m2 * wzd.z,
    );
}

fn massSlabQuad10(b: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) -> vec4f {
    let r0 = massRowQuad10(b, wa.z, wb.z, wc.z, wd.z);
    let r1 = massRowQuad10(b + 10u, wa.z, wb.z, wc.z, wd.z);
    let r2 = massRowQuad10(b + 20u, wa.z, wb.z, wc.z, wd.z);
    let wy0 = vec4f(wa.y.x, wb.y.x, wc.y.x, wd.y.x);
    let wy1 = vec4f(wa.y.y, wb.y.y, wc.y.y, wd.y.y);
    let wy2 = vec4f(wa.y.z, wb.y.z, wc.y.z, wd.y.z);
    return wy0 * r0 + wy1 * r1 + wy2 * r2;
}

fn densityQuad10(lbase: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) -> vec4f {
    let s0 = massSlabQuad10(lbase, wa, wb, wc, wd);
    let s1 = massSlabQuad10(lbase + 101u, wa, wb, wc, wd);
    let s2 = massSlabQuad10(lbase + 202u, wa, wb, wc, wd);
    let wx0 = vec4f(wa.x.x, wb.x.x, wc.x.x, wd.x.x);
    let wx1 = vec4f(wa.x.y, wb.x.y, wc.x.y, wd.x.y);
    let wx2 = vec4f(wa.x.z, wb.x.z, wc.x.z, wd.x.z);
    var d = wx0 * s0;
    d += wx1 * s1;
    d += wx2 * s2;
    return d;
}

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

fn scatterPairRow8(
    row: u32,
    wxya: f32, txya: vec3f, t2a: vec3f, wza: vec3f,
    wxyb: f32, txyb: vec3f, t2b: vec3f, wzb: vec3f,
) {
    let m0 = (txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x);
    atomicAdd(&s_vx8[row], i32(m0.x));
    atomicAdd(&s_vy8[row], i32(m0.y));
    atomicAdd(&s_vz8[row], i32(m0.z));

    let m1 = txya * (wxya * wza.y) + txyb * (wxyb * wzb.y);
    atomicAdd(&s_vx8[row + 1u], i32(m1.x));
    atomicAdd(&s_vy8[row + 1u], i32(m1.y));
    atomicAdd(&s_vz8[row + 1u], i32(m1.z));

    let m2 = (txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z);
    atomicAdd(&s_vx8[row + 2u], i32(m2.x));
    atomicAdd(&s_vy8[row + 2u], i32(m2.y));
    atomicAdd(&s_vz8[row + 2u], i32(m2.z));
}

fn scatterPairRow10(
    row: u32,
    wxya: f32, txya: vec3f, t2a: vec3f, wza: vec3f,
    wxyb: f32, txyb: vec3f, t2b: vec3f, wzb: vec3f,
) {
    let m0 = (txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x);
    atomicAdd(&s_vx10[row], i32(m0.x));
    atomicAdd(&s_vy10[row], i32(m0.y));
    atomicAdd(&s_vz10[row], i32(m0.z));

    let m1 = txya * (wxya * wza.y) + txyb * (wxyb * wzb.y);
    atomicAdd(&s_vx10[row + 1u], i32(m1.x));
    atomicAdd(&s_vy10[row + 1u], i32(m1.y));
    atomicAdd(&s_vz10[row + 1u], i32(m1.z));

    let m2 = (txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z);
    atomicAdd(&s_vx10[row + 2u], i32(m2.x));
    atomicAdd(&s_vy10[row + 2u], i32(m2.y));
    atomicAdd(&s_vz10[row + 2u], i32(m2.z));
}

fn scatter8(lbase: u32, w: AxisW, a: Affine) {
    let wz = w.z;
    let tx0 = a.vc - a.t0;
    scatterSharedRow8(lbase,       w.x.x * w.y.x, tx0 - a.t1, a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow8(lbase + 9u,  w.x.x * w.y.y, tx0,        a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow8(lbase + 18u, w.x.x * w.y.z, tx0 + a.t1, a.t2, wz.x, wz.y, wz.z);

    let bx1 = lbase + 71u;
    scatterSharedRow8(bx1,       w.x.y * w.y.x, a.vc - a.t1, a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow8(bx1 + 9u,  w.x.y * w.y.y, a.vc,        a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow8(bx1 + 18u, w.x.y * w.y.z, a.vc + a.t1, a.t2, wz.x, wz.y, wz.z);

    let bx2 = lbase + 142u;
    let tx2 = a.vc + a.t0;
    scatterSharedRow8(bx2,       w.x.z * w.y.x, tx2 - a.t1, a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow8(bx2 + 9u,  w.x.z * w.y.y, tx2,        a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow8(bx2 + 18u, w.x.z * w.y.z, tx2 + a.t1, a.t2, wz.x, wz.y, wz.z);
}

fn scatterPair8(lbase: u32, wa: AxisW, a: Affine, wb: AxisW, b: Affine) {
    let ta0 = a.vc - a.t0;
    let tb0 = b.vc - b.t0;
    scatterPairRow8(lbase,       wa.x.x * wa.y.x, ta0 - a.t1, a.t2, wa.z, wb.x.x * wb.y.x, tb0 - b.t1, b.t2, wb.z);
    scatterPairRow8(lbase + 9u,  wa.x.x * wa.y.y, ta0,        a.t2, wa.z, wb.x.x * wb.y.y, tb0,        b.t2, wb.z);
    scatterPairRow8(lbase + 18u, wa.x.x * wa.y.z, ta0 + a.t1, a.t2, wa.z, wb.x.x * wb.y.z, tb0 + b.t1, b.t2, wb.z);

    let bx1 = lbase + 71u;
    scatterPairRow8(bx1,       wa.x.y * wa.y.x, a.vc - a.t1, a.t2, wa.z, wb.x.y * wb.y.x, b.vc - b.t1, b.t2, wb.z);
    scatterPairRow8(bx1 + 9u,  wa.x.y * wa.y.y, a.vc,        a.t2, wa.z, wb.x.y * wb.y.y, b.vc,        b.t2, wb.z);
    scatterPairRow8(bx1 + 18u, wa.x.y * wa.y.z, a.vc + a.t1, a.t2, wa.z, wb.x.y * wb.y.z, b.vc + b.t1, b.t2, wb.z);

    let bx2 = lbase + 142u;
    let ta2 = a.vc + a.t0;
    let tb2 = b.vc + b.t0;
    scatterPairRow8(bx2,       wa.x.z * wa.y.x, ta2 - a.t1, a.t2, wa.z, wb.x.z * wb.y.x, tb2 - b.t1, b.t2, wb.z);
    scatterPairRow8(bx2 + 9u,  wa.x.z * wa.y.y, ta2,        a.t2, wa.z, wb.x.z * wb.y.y, tb2,        b.t2, wb.z);
    scatterPairRow8(bx2 + 18u, wa.x.z * wa.y.z, ta2 + a.t1, a.t2, wa.z, wb.x.z * wb.y.z, tb2 + b.t1, b.t2, wb.z);
}

fn scatter10(lbase: u32, w: AxisW, a: Affine) {
    let wz = w.z;
    let tx0 = a.vc - a.t0;
    scatterSharedRow10(lbase,       w.x.x * w.y.x, tx0 - a.t1, a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow10(lbase + 10u, w.x.x * w.y.y, tx0,        a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow10(lbase + 20u, w.x.x * w.y.z, tx0 + a.t1, a.t2, wz.x, wz.y, wz.z);

    let bx1 = lbase + 101u;
    scatterSharedRow10(bx1,       w.x.y * w.y.x, a.vc - a.t1, a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow10(bx1 + 10u, w.x.y * w.y.y, a.vc,        a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow10(bx1 + 20u, w.x.y * w.y.z, a.vc + a.t1, a.t2, wz.x, wz.y, wz.z);

    let bx2 = lbase + 202u;
    let tx2 = a.vc + a.t0;
    scatterSharedRow10(bx2,       w.x.z * w.y.x, tx2 - a.t1, a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow10(bx2 + 10u, w.x.z * w.y.y, tx2,        a.t2, wz.x, wz.y, wz.z);
    scatterSharedRow10(bx2 + 20u, w.x.z * w.y.z, tx2 + a.t1, a.t2, wz.x, wz.y, wz.z);
}

fn scatterPair10(lbase: u32, wa: AxisW, a: Affine, wb: AxisW, b: Affine) {
    let ta0 = a.vc - a.t0;
    let tb0 = b.vc - b.t0;
    scatterPairRow10(lbase,       wa.x.x * wa.y.x, ta0 - a.t1, a.t2, wa.z, wb.x.x * wb.y.x, tb0 - b.t1, b.t2, wb.z);
    scatterPairRow10(lbase + 10u, wa.x.x * wa.y.y, ta0,        a.t2, wa.z, wb.x.x * wb.y.y, tb0,        b.t2, wb.z);
    scatterPairRow10(lbase + 20u, wa.x.x * wa.y.z, ta0 + a.t1, a.t2, wa.z, wb.x.x * wb.y.z, tb0 + b.t1, b.t2, wb.z);

    let bx1 = lbase + 101u;
    scatterPairRow10(bx1,       wa.x.y * wa.y.x, a.vc - a.t1, a.t2, wa.z, wb.x.y * wb.y.x, b.vc - b.t1, b.t2, wb.z);
    scatterPairRow10(bx1 + 10u, wa.x.y * wa.y.y, a.vc,        a.t2, wa.z, wb.x.y * wb.y.y, b.vc,        b.t2, wb.z);
    scatterPairRow10(bx1 + 20u, wa.x.y * wa.y.z, a.vc + a.t1, a.t2, wa.z, wb.x.y * wb.y.z, b.vc + b.t1, b.t2, wb.z);

    let bx2 = lbase + 202u;
    let ta2 = a.vc + a.t0;
    let tb2 = b.vc + b.t0;
    scatterPairRow10(bx2,       wa.x.z * wa.y.x, ta2 - a.t1, a.t2, wa.z, wb.x.z * wb.y.x, tb2 - b.t1, b.t2, wb.z);
    scatterPairRow10(bx2 + 10u, wa.x.z * wa.y.y, ta2,        a.t2, wa.z, wb.x.z * wb.y.y, tb2,        b.t2, wb.z);
    scatterPairRow10(bx2 + 20u, wa.x.z * wa.y.z, ta2 + a.t1, a.t2, wa.z, wb.x.z * wb.y.z, tb2 + b.t1, b.t2, wb.z);
}

fn scatterQuadRow8(
    row: u32,
    wxya: f32, txya: vec3f, t2a: vec3f, wza: vec3f,
    wxyb: f32, txyb: vec3f, t2b: vec3f, wzb: vec3f,
    wxyc: f32, txyc: vec3f, t2c: vec3f, wzc: vec3f,
    wxyd: f32, txyd: vec3f, t2d: vec3f, wzd: vec3f,
) {
    let m0 = (txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x)
           + (txyc - t2c) * (wxyc * wzc.x) + (txyd - t2d) * (wxyd * wzd.x);
    atomicAdd(&s_vx8[row], i32(m0.x));
    atomicAdd(&s_vy8[row], i32(m0.y));
    atomicAdd(&s_vz8[row], i32(m0.z));

    let m1 = txya * (wxya * wza.y) + txyb * (wxyb * wzb.y)
           + txyc * (wxyc * wzc.y) + txyd * (wxyd * wzd.y);
    atomicAdd(&s_vx8[row + 1u], i32(m1.x));
    atomicAdd(&s_vy8[row + 1u], i32(m1.y));
    atomicAdd(&s_vz8[row + 1u], i32(m1.z));

    let m2 = (txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z)
           + (txyc + t2c) * (wxyc * wzc.z) + (txyd + t2d) * (wxyd * wzd.z);
    atomicAdd(&s_vx8[row + 2u], i32(m2.x));
    atomicAdd(&s_vy8[row + 2u], i32(m2.y));
    atomicAdd(&s_vz8[row + 2u], i32(m2.z));
}

fn scatterQuad8(
    lbase: u32,
    wa: AxisW, a: Affine, wb: AxisW, b: Affine,
    wc: AxisW, c: Affine, wd: AxisW, d: Affine,
) {
    let ta0 = a.vc - a.t0;
    let tb0 = b.vc - b.t0;
    let tc0 = c.vc - c.t0;
    let td0 = d.vc - d.t0;
    scatterQuadRow8(lbase,       wa.x.x * wa.y.x, ta0 - a.t1, a.t2, wa.z, wb.x.x * wb.y.x, tb0 - b.t1, b.t2, wb.z, wc.x.x * wc.y.x, tc0 - c.t1, c.t2, wc.z, wd.x.x * wd.y.x, td0 - d.t1, d.t2, wd.z);
    scatterQuadRow8(lbase + 9u,  wa.x.x * wa.y.y, ta0,        a.t2, wa.z, wb.x.x * wb.y.y, tb0,        b.t2, wb.z, wc.x.x * wc.y.y, tc0,        c.t2, wc.z, wd.x.x * wd.y.y, td0,        d.t2, wd.z);
    scatterQuadRow8(lbase + 18u, wa.x.x * wa.y.z, ta0 + a.t1, a.t2, wa.z, wb.x.x * wb.y.z, tb0 + b.t1, b.t2, wb.z, wc.x.x * wc.y.z, tc0 + c.t1, c.t2, wc.z, wd.x.x * wd.y.z, td0 + d.t1, d.t2, wd.z);

    let bx1 = lbase + 71u;
    scatterQuadRow8(bx1,       wa.x.y * wa.y.x, a.vc - a.t1, a.t2, wa.z, wb.x.y * wb.y.x, b.vc - b.t1, b.t2, wb.z, wc.x.y * wc.y.x, c.vc - c.t1, c.t2, wc.z, wd.x.y * wd.y.x, d.vc - d.t1, d.t2, wd.z);
    scatterQuadRow8(bx1 + 9u,  wa.x.y * wa.y.y, a.vc,        a.t2, wa.z, wb.x.y * wb.y.y, b.vc,        b.t2, wb.z, wc.x.y * wc.y.y, c.vc,        c.t2, wc.z, wd.x.y * wd.y.y, d.vc,        d.t2, wd.z);
    scatterQuadRow8(bx1 + 18u, wa.x.y * wa.y.z, a.vc + a.t1, a.t2, wa.z, wb.x.y * wb.y.z, b.vc + b.t1, b.t2, wb.z, wc.x.y * wc.y.z, c.vc + c.t1, c.t2, wc.z, wd.x.y * wd.y.z, d.vc + d.t1, d.t2, wd.z);

    let bx2 = lbase + 142u;
    let ta2 = a.vc + a.t0;
    let tb2 = b.vc + b.t0;
    let tc2 = c.vc + c.t0;
    let td2 = d.vc + d.t0;
    scatterQuadRow8(bx2,       wa.x.z * wa.y.x, ta2 - a.t1, a.t2, wa.z, wb.x.z * wb.y.x, tb2 - b.t1, b.t2, wb.z, wc.x.z * wc.y.x, tc2 - c.t1, c.t2, wc.z, wd.x.z * wd.y.x, td2 - d.t1, d.t2, wd.z);
    scatterQuadRow8(bx2 + 9u,  wa.x.z * wa.y.y, ta2,        a.t2, wa.z, wb.x.z * wb.y.y, tb2,        b.t2, wb.z, wc.x.z * wc.y.y, tc2,        c.t2, wc.z, wd.x.z * wd.y.y, td2,        d.t2, wd.z);
    scatterQuadRow8(bx2 + 18u, wa.x.z * wa.y.z, ta2 + a.t1, a.t2, wa.z, wb.x.z * wb.y.z, tb2 + b.t1, b.t2, wb.z, wc.x.z * wc.y.z, tc2 + c.t1, c.t2, wc.z, wd.x.z * wd.y.z, td2 + d.t1, d.t2, wd.z);
}

fn scatterQuadRow10(
    row: u32,
    wxya: f32, txya: vec3f, t2a: vec3f, wza: vec3f,
    wxyb: f32, txyb: vec3f, t2b: vec3f, wzb: vec3f,
    wxyc: f32, txyc: vec3f, t2c: vec3f, wzc: vec3f,
    wxyd: f32, txyd: vec3f, t2d: vec3f, wzd: vec3f,
) {
    let m0 = (txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x)
           + (txyc - t2c) * (wxyc * wzc.x) + (txyd - t2d) * (wxyd * wzd.x);
    atomicAdd(&s_vx10[row], i32(m0.x));
    atomicAdd(&s_vy10[row], i32(m0.y));
    atomicAdd(&s_vz10[row], i32(m0.z));

    let m1 = txya * (wxya * wza.y) + txyb * (wxyb * wzb.y)
           + txyc * (wxyc * wzc.y) + txyd * (wxyd * wzd.y);
    atomicAdd(&s_vx10[row + 1u], i32(m1.x));
    atomicAdd(&s_vy10[row + 1u], i32(m1.y));
    atomicAdd(&s_vz10[row + 1u], i32(m1.z));

    let m2 = (txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z)
           + (txyc + t2c) * (wxyc * wzc.z) + (txyd + t2d) * (wxyd * wzd.z);
    atomicAdd(&s_vx10[row + 2u], i32(m2.x));
    atomicAdd(&s_vy10[row + 2u], i32(m2.y));
    atomicAdd(&s_vz10[row + 2u], i32(m2.z));
}

fn scatterQuad10(
    lbase: u32,
    wa: AxisW, a: Affine, wb: AxisW, b: Affine,
    wc: AxisW, c: Affine, wd: AxisW, d: Affine,
) {
    let ta0 = a.vc - a.t0;
    let tb0 = b.vc - b.t0;
    let tc0 = c.vc - c.t0;
    let td0 = d.vc - d.t0;
    scatterQuadRow10(lbase,       wa.x.x * wa.y.x, ta0 - a.t1, a.t2, wa.z, wb.x.x * wb.y.x, tb0 - b.t1, b.t2, wb.z, wc.x.x * wc.y.x, tc0 - c.t1, c.t2, wc.z, wd.x.x * wd.y.x, td0 - d.t1, d.t2, wd.z);
    scatterQuadRow10(lbase + 10u, wa.x.x * wa.y.y, ta0,        a.t2, wa.z, wb.x.x * wb.y.y, tb0,        b.t2, wb.z, wc.x.x * wc.y.y, tc0,        c.t2, wc.z, wd.x.x * wd.y.y, td0,        d.t2, wd.z);
    scatterQuadRow10(lbase + 20u, wa.x.x * wa.y.z, ta0 + a.t1, a.t2, wa.z, wb.x.x * wb.y.z, tb0 + b.t1, b.t2, wb.z, wc.x.x * wc.y.z, tc0 + c.t1, c.t2, wc.z, wd.x.x * wd.y.z, td0 + d.t1, d.t2, wd.z);

    let bx1 = lbase + 101u;
    scatterQuadRow10(bx1,       wa.x.y * wa.y.x, a.vc - a.t1, a.t2, wa.z, wb.x.y * wb.y.x, b.vc - b.t1, b.t2, wb.z, wc.x.y * wc.y.x, c.vc - c.t1, c.t2, wc.z, wd.x.y * wd.y.x, d.vc - d.t1, d.t2, wd.z);
    scatterQuadRow10(bx1 + 10u, wa.x.y * wa.y.y, a.vc,        a.t2, wa.z, wb.x.y * wb.y.y, b.vc,        b.t2, wb.z, wc.x.y * wc.y.y, c.vc,        c.t2, wc.z, wd.x.y * wd.y.y, d.vc,        d.t2, wd.z);
    scatterQuadRow10(bx1 + 20u, wa.x.y * wa.y.z, a.vc + a.t1, a.t2, wa.z, wb.x.y * wb.y.z, b.vc + b.t1, b.t2, wb.z, wc.x.y * wc.y.z, c.vc + c.t1, c.t2, wc.z, wd.x.y * wd.y.z, d.vc + d.t1, d.t2, wd.z);

    let bx2 = lbase + 202u;
    let ta2 = a.vc + a.t0;
    let tb2 = b.vc + b.t0;
    let tc2 = c.vc + c.t0;
    let td2 = d.vc + d.t0;
    scatterQuadRow10(bx2,       wa.x.z * wa.y.x, ta2 - a.t1, a.t2, wa.z, wb.x.z * wb.y.x, tb2 - b.t1, b.t2, wb.z, wc.x.z * wc.y.x, tc2 - c.t1, c.t2, wc.z, wd.x.z * wd.y.x, td2 - d.t1, d.t2, wd.z);
    scatterQuadRow10(bx2 + 10u, wa.x.z * wa.y.y, ta2,        a.t2, wa.z, wb.x.z * wb.y.y, tb2,        b.t2, wb.z, wc.x.z * wc.y.y, tc2,        c.t2, wc.z, wd.x.z * wd.y.y, td2,        d.t2, wd.z);
    scatterQuadRow10(bx2 + 20u, wa.x.z * wa.y.z, ta2 + a.t1, a.t2, wa.z, wb.x.z * wb.y.z, tb2 + b.t1, b.t2, wb.z, wc.x.z * wc.y.z, tc2 + c.t1, c.t2, wc.z, wd.x.z * wd.y.z, td2 + d.t1, d.t2, wd.z);
}

fn p2gGlobal(pos: vec3f, data: VelCData, inv_fp: f32, inv_rest: f32, four_dt: f32) {
    let cell_idx = floor(pos);
    let cx = i32(cell_idx.x);
    let cy = i32(cell_idx.y);
    let cz = i32(cell_idx.z);
    if (cx < 1 || cx >= box_x - 1 || cy < 1 || cy >= box_y - 1 || cz < 1 || cz >= box_z - 1) { return; }

    let d = pos - (cell_idx + 0.5);
    let w = axisWeights(d);

    var raw_density = 0.0;
    let bz0 = u32(cz - 1) >> 3u;
    for (var dx = 0; dx < 3; dx++) {
        let ux = u32(cx + dx - 1);
        let bx_off = (ux >> 3u) * blocks_y;
        let lx = (ux & 7u) << 6u;
        let wx = w.x[dx];
        for (var dy = 0; dy < 3; dy++) {
            let uy = u32(cy + dy - 1);
            let bxy = (bx_off + (uy >> 3u)) * blocks_z;
            let lxy = lx | ((uy & 7u) << 3u);
            let wxy = wx * w.y[dy];
            var bz = bz0;
            var s1 = brick_mass.map[bxy + bz];
            for (var dz = 0; dz < 3; dz++) {
                let uz = u32(cz + dz - 1);
                let nbz = uz >> 3u;
                if (nbz != bz) { bz = nbz; s1 = brick_mass.map[bxy + bz]; }
                if (s1 > 0) {
                    let ci = ((u32(s1) - 1u) << 9u) | lxy | (uz & 7u);
                    raw_density += wxy * w.z[dz] * f32(brick_mass.cells[ci]);
                }
            }
        }
    }
    raw_density *= inv_fp;

    let a = particleAffine(data, d, raw_density, inv_rest, four_dt);
    for (var dx = 0; dx < 3; dx++) {
        let ux = u32(cx + dx - 1);
        let bx_off = (ux >> 3u) * blocks_y;
        let lx = (ux & 7u) << 6u;
        let wx = w.x[dx];
        let tx = a.vc + f32(dx - 1) * a.t0;
        for (var dy = 0; dy < 3; dy++) {
            let uy = u32(cy + dy - 1);
            let bxy = (bx_off + (uy >> 3u)) * blocks_z;
            let lxy = lx | ((uy & 7u) << 3u);
            let wxy = wx * w.y[dy];
            let txy = tx + f32(dy - 1) * a.t1;
            var bz = bz0;
            var s1 = brick_mass.map[bxy + bz];
            for (var dz = 0; dz < 3; dz++) {
                let uz = u32(cz + dz - 1);
                let nbz = uz >> 3u;
                if (nbz != bz) { bz = nbz; s1 = brick_mass.map[bxy + bz]; }
                if (s1 > 0) {
                    let ci = ((u32(s1) - 1u) << 9u) | lxy | (uz & 7u);
                    if (brick_mass.cells[ci] > 0) {
                        let m = (txy + f32(dz - 1) * a.t2) * (wxy * w.z[dz]);
                        atomicAdd(&brick_vel.cells[ci].vx, i32(m.x));
                        atomicAdd(&brick_vel.cells[ci].vy, i32(m.y));
                        atomicAdd(&brick_vel.cells[ci].vz, i32(m.z));
                    }
                }
            }
        }
    }
}

@compute @workgroup_size(/*P2G2_SUB0_WG*/128/*END_P2G2_SUB0_WG*/)
fn p2g_2_sub0(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let e = wg.x + wg.y * 32768u;
    if (e >= b6_indirect.w) { return; }
    let lid = lid_v.x;

    let ab = active_bins[e];
    let start = ab.y;
    let end = ab.z;
    let origin = ab.w;
    let ox = i32(origin >> 20u);
    let oy = i32((origin >> 10u) & 1023u);
    let oz = i32(origin & 1023u);
    let interior = ox >= 1 && ox + 6 < box_x && oy >= 1 && oy + 6 < box_y && oz >= 1 && oz + 6 < box_z;
    let inv_fp = 1.0 / fixed_point_multiplier;
    let bx0 = u32(max(ox - 1, 0)) >> 3u;
    let by0 = u32(max(oy - 1, 0)) >> 3u;
    let bz0 = u32(max(oz - 1, 0)) >> 3u;
    if (lid < 8u) {
        let bx = bx0 + ((lid >> 2u) & 1u);
        let by = by0 + ((lid >> 1u) & 1u);
        let bz = bz0 + (lid & 1u);
        var base = -1;
        if (bx < blocks_x && by < blocks_y && bz < blocks_z) {
            let s1 = brick_mass.map[(bx * blocks_y + by) * blocks_z + bz];
            if (s1 > 0) { base = (s1 - 1) << 9; }
        }
        s_bbase8[lid] = base;
    }
    workgroupBarrier();

    {
        let ty0 = (lid >> 3u) & 7u;
        let tz0 = lid & 7u;
        let tx_init = lid >> 6u;
        let tx_step = P2G2_SUB0_WG >> 6u;
        let gy0 = oy + i32(ty0) - 1;
        let gz0 = oz + i32(tz0) - 1;
        let base_si = ty0 * 9u + tz0;
        let yz_in = gy0 >= 0 && gy0 < box_y && gz0 >= 0 && gz0 < box_z;
        let ugy = u32(max(gy0, 0));
        let ugz = u32(max(gz0, 0));
        let dbyz = (((ugy >> 3u) - by0) << 1u) | ((ugz >> 3u) - bz0);
        let lyz = ((ugy & 7u) << 3u) | (ugz & 7u);

        if (interior) {
            for (var tx = tx_init; tx < 8u; tx += tx_step) {
                let ugx = u32(ox + i32(tx) - 1);
                let bbase = s_bbase8[(((ugx >> 3u) - bx0) << 2u) | dbyz];
                let si = tx * 71u + base_si;
                if (bbase >= 0) {
                    storeMass8(si, u32(bbase) | ((ugx & 7u) << 6u) | lyz, inv_fp);
                } else {
                    zeroMass8(si);
                }
            }
        } else {
            for (var tx = tx_init; tx < 8u; tx += tx_step) {
                let si = tx * 71u + base_si;
                let gx = ox + i32(tx) - 1;
                if (yz_in && gx >= 0 && gx < box_x) {
                    let ugx = u32(gx);
                    let bbase = s_bbase8[(((ugx >> 3u) - bx0) << 2u) | dbyz];
                    if (bbase >= 0) {
                        storeMass8(si, u32(bbase) | ((ugx & 7u) << 6u) | lyz, inv_fp);
                    } else {
                        zeroMass8(si);
                    }
                } else {
                    zeroMass8(si);
                }
            }
        }
    }
    workgroupBarrier();

    let count = end - start;
    let nq = ab.x >> 20u;
    let np = (ab.x >> 10u) & 1023u;
    let ns = ab.x & 1023u;
    let np_all = 2u * nq + np;
    let n_in = 2u * np_all + ns;
    let n_oob = count - n_in;
    let o = vec3i(ox, oy, oz);
    let inv_rest = 1.0 / rest_density;
    let four_dt = 4.0 * sim_state.sim_dt;

    if (p2g2_quad_scatter && p2g2_pair_scatter) {
        for (var q = lid; q < nq; q += P2G2_SUB0_WG) {
            let w0 = group_perm[start + 2u * q];
            let w1 = group_perm[start + 2u * q + 1u];
            let pa = start + (w0 & 0xFFFFu);
            let pb = start + (w0 >> 16u);
            let pc = start + (w1 & 0xFFFFu);
            let pd = start + (w1 >> 16u);
            let pva = loadPosPid(pa);
            let pvb = loadPosPid(pb);
            let pvc = loadPosPid(pc);
            let pvd = loadPosPid(pd);
            let raw_a = vel_cmat_buf[pva.pid];
            let raw_b = vel_cmat_buf[pvb.pid];
            let raw_c = vel_cmat_buf[pvc.pid];
            let raw_d = vel_cmat_buf[pvd.pid];
            let cell = floor(pva.pos);
            let c05 = cell + 0.5;
            let l = vec3u(vec3i(cell) - o);
            let lbase = l.x * 71u + l.y * 9u + l.z;
            let da = pva.pos - c05;
            let db = pvb.pos - c05;
            let dc = pvc.pos - c05;
            let dd = pvd.pos - c05;
            let wa = axisWeights(da);
            let wb = axisWeights(db);
            let wc = axisWeights(dc);
            let wd = axisWeights(dd);
            let dens = densityQuad8(lbase, wa, wb, wc, wd);
            let fa = particleAffine(unpackVelC(raw_a), da, dens.x, inv_rest, four_dt);
            let fb = particleAffine(unpackVelC(raw_b), db, dens.y, inv_rest, four_dt);
            let fc = particleAffine(unpackVelC(raw_c), dc, dens.z, inv_rest, four_dt);
            let fd = particleAffine(unpackVelC(raw_d), dd, dens.w, inv_rest, four_dt);
            scatterQuad8(lbase, wa, fa, wb, fb, wc, fc, wd, fd);
        }
        let p_base_w = start + 2u * nq;
        for (var pi = lid; pi < np; pi += P2G2_SUB0_WG) {
            let pair = group_perm[p_base_w + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let pva = loadPosPid(pa);
            let pvb = loadPosPid(pb);
            let raw_a = vel_cmat_buf[pva.pid];
            let raw_b = vel_cmat_buf[pvb.pid];
            let cell = floor(pva.pos);
            let c05 = cell + 0.5;
            let l = vec3u(vec3i(cell) - o);
            let lbase = l.x * 71u + l.y * 9u + l.z;
            let da = pva.pos - c05;
            let db = pvb.pos - c05;
            let wa = axisWeights(da);
            let wb = axisWeights(db);
            let dens = densityPair8(lbase, wa, wb);
            let fa = particleAffine(unpackVelC(raw_a), da, dens.x, inv_rest, four_dt);
            let fb = particleAffine(unpackVelC(raw_b), db, dens.y, inv_rest, four_dt);
            scatterPair8(lbase, wa, fa, wb, fb);
        }
    } else {
        for (var pi = lid; pi < np_all; pi += P2G2_SUB0_WG) {
            let pair = group_perm[start + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let pva = loadPosPid(pa);
            let pvb = loadPosPid(pb);
            let raw_a = vel_cmat_buf[pva.pid];
            let raw_b = vel_cmat_buf[pvb.pid];
            let cell = floor(pva.pos);
            let c05 = cell + 0.5;
            let l = vec3u(vec3i(cell) - o);
            let lbase = l.x * 71u + l.y * 9u + l.z;
            let da = pva.pos - c05;
            let db = pvb.pos - c05;
            let wa = axisWeights(da);
            let wb = axisWeights(db);
            let dens = densityPair8(lbase, wa, wb);
            let fa = particleAffine(unpackVelC(raw_a), da, dens.x, inv_rest, four_dt);
            let fb = particleAffine(unpackVelC(raw_b), db, dens.y, inv_rest, four_dt);
            if (p2g2_pair_scatter) {
                scatterPair8(lbase, wa, fa, wb, fb);
            } else {
                scatter8(lbase, wa, fa);
                scatter8(lbase, wb, fb);
            }
        }
    }

    let s_base_l = 2u * np_all;
    for (var si = lid; si < ns; si += P2G2_SUB0_WG) {
        let pv = loadPosPid(loadPerm(start, s_base_l + si));
        let data = loadVelC(pv.pid);
        let cell = floor(pv.pos);
        let l = vec3u(vec3i(cell) - o);
        let lbase = l.x * 71u + l.y * 9u + l.z;
        let d = pv.pos - (cell + 0.5);
        let w = axisWeights(d);
        scatter8(lbase, w, particleAffine(data, d, density8(lbase, w), inv_rest, four_dt));
    }

    if (n_oob > 0u) {
        for (var oi = lid; oi < n_oob; oi += P2G2_SUB0_WG) {
            let pv = loadPosPid(loadPerm(start, n_in + oi));
            p2gGlobal(pv.pos, loadVelC(pv.pid), inv_fp, inv_rest, four_dt);
        }
    }

    workgroupBarrier();

    {
        let ty0 = (lid >> 3u) & 7u;
        let tz0 = lid & 7u;
        let tx_init = lid >> 6u;
        let tx_step = P2G2_SUB0_WG >> 6u;
        let gy0 = oy + i32(ty0) - 1;
        let gz0 = oz + i32(tz0) - 1;
        let base_si = ty0 * 9u + tz0;
        let yz_in = gy0 >= 0 && gy0 < box_y && gz0 >= 0 && gz0 < box_z;
        let ugy = u32(max(gy0, 0));
        let ugz = u32(max(gz0, 0));
        let dbyz = (((ugy >> 3u) - by0) << 1u) | ((ugz >> 3u) - bz0);
        let lyz = ((ugy & 7u) << 3u) | (ugz & 7u);
        for (var tx = tx_init; tx < 8u; tx += tx_step) {
            let si = tx * 71u + base_si;
            if (loadMass8(si) > 0.0) {
                let vx = atomicLoad(&s_vx8[si]);
                let vy = atomicLoad(&s_vy8[si]);
                let vz = atomicLoad(&s_vz8[si]);
                if ((vx | vy | vz) != 0) {
                    let gx = ox + i32(tx) - 1;
                    if (interior || (yz_in && gx >= 0 && gx < box_x)) {
                        let ugx = u32(gx);
                        let bbase = s_bbase8[(((ugx >> 3u) - bx0) << 2u) | dbyz];
                        if (bbase >= 0) {
                            let gi = u32(bbase) | ((ugx & 7u) << 6u) | lyz;
                            if (vx != 0) { atomicAdd(&brick_vel.cells[gi].vx, vx); }
                            if (vy != 0) { atomicAdd(&brick_vel.cells[gi].vy, vy); }
                            if (vz != 0) { atomicAdd(&brick_vel.cells[gi].vz, vz); }
                        }
                    }
                }
            }
        }
    }
}

@compute @workgroup_size(/*P2G2_SUB1_WG*/128/*END_P2G2_SUB1_WG*/)
fn p2g_2_sub1(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let e = wg.x + wg.y * 32768u;
    if (e >= b6_indirect.w) { return; }
    let lid = lid_v.x;

    let ab = active_bins[e];
    let start = ab.y;
    let end = ab.z;
    let orig = ab.w;
    let ox = i32(orig >> 20u);
    let oy = i32((orig >> 10u) & 1023u);
    let oz = i32(orig & 1023u);
    let interior = ox >= 2 && ox + 7 < box_x && oy >= 2 && oy + 7 < box_y && oz >= 2 && oz + 7 < box_z;
    let inv_fp = 1.0 / fixed_point_multiplier;
    let bx0 = u32(max(ox - 2, 0)) >> 3u;
    let by0 = u32(max(oy - 2, 0)) >> 3u;
    let bz0 = u32(max(oz - 2, 0)) >> 3u;
    if (lid < 27u) {
        let dx = lid / 9u;
        let rem = lid - dx * 9u;
        let dy = rem / 3u;
        let dz = rem - dy * 3u;
        let bx = bx0 + dx;
        let by = by0 + dy;
        let bz = bz0 + dz;
        var base = -1;
        if (bx < blocks_x && by < blocks_y && bz < blocks_z) {
            let s1 = brick_mass.map[(bx * blocks_y + by) * blocks_z + bz];
            if (s1 > 0) { base = (s1 - 1) << 9; }
        }
        s_bbase27[lid] = base;
    }
    workgroupBarrier();

    if (interior) {
        for (var i = lid; i < 1000u; i += P2G2_SUB1_WG) {
            let tx = (i * 41u) >> 12u;
            let rem10 = i - tx * 100u;
            let ty = (rem10 * 205u) >> 11u;
            let tz = rem10 - ty * 10u;
            let si = i + tx;
            let ugx = u32(ox + i32(tx) - 2);
            let ugy = u32(oy + i32(ty) - 2);
            let ugz = u32(oz + i32(tz) - 2);
            let bbase = s_bbase27[((ugx >> 3u) - bx0) * 9u + ((ugy >> 3u) - by0) * 3u + ((ugz >> 3u) - bz0)];
            if (bbase >= 0) {
                let gi = u32(bbase) | ((ugx & 7u) << 6u) | ((ugy & 7u) << 3u) | (ugz & 7u);
                storeMass10(si, gi, inv_fp);
            } else {
                zeroMass10(si);
            }
        }
    } else {
        for (var i = lid; i < 1000u; i += P2G2_SUB1_WG) {
            let tx = (i * 41u) >> 12u;
            let rem10 = i - tx * 100u;
            let ty = (rem10 * 205u) >> 11u;
            let tz = rem10 - ty * 10u;
            let si = i + tx;
            let gx = ox + i32(tx) - 2;
            let gy = oy + i32(ty) - 2;
            let gz = oz + i32(tz) - 2;
            if (gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z) {
                let ugx = u32(gx);
                let ugy = u32(gy);
                let ugz = u32(gz);
                let bbase = s_bbase27[((ugx >> 3u) - bx0) * 9u + ((ugy >> 3u) - by0) * 3u + ((ugz >> 3u) - bz0)];
                if (bbase >= 0) {
                    let gi = u32(bbase) | ((ugx & 7u) << 6u) | ((ugy & 7u) << 3u) | (ugz & 7u);
                    storeMass10(si, gi, inv_fp);
                } else {
                    zeroMass10(si);
                }
            } else {
                zeroMass10(si);
            }
        }
    }
    workgroupBarrier();

    let count = end - start;
    let nq = ab.x >> 20u;
    let np = (ab.x >> 10u) & 1023u;
    let ns = ab.x & 1023u;
    let np_all = 2u * nq + np;
    let n_in = 2u * np_all + ns;
    let n_oob = count - n_in;
    let o = vec3i(ox, oy, oz);
    let inv_rest = 1.0 / rest_density;
    let four_dt = 4.0 * sim_state.sim_dt;

    if (p2g2_quad_scatter && p2g2_pair_scatter) {
        for (var q = lid; q < nq; q += P2G2_SUB1_WG) {
            let w0 = group_perm[start + 2u * q];
            let w1 = group_perm[start + 2u * q + 1u];
            let pa = start + (w0 & 0xFFFFu);
            let pb = start + (w0 >> 16u);
            let pc = start + (w1 & 0xFFFFu);
            let pd = start + (w1 >> 16u);
            let raw_a = vel_cmat_buf[pa];
            let raw_b = vel_cmat_buf[pb];
            let raw_c = vel_cmat_buf[pc];
            let raw_d = vel_cmat_buf[pd];
            let pos_a = loadPos(pa);
            let pos_b = loadPos(pb);
            let pos_c = loadPos(pc);
            let pos_d = loadPos(pd);
            let cell = floor(pos_a);
            let c05 = cell + 0.5;
            let l = vec3u(vec3i(cell) - o + 1);
            let lbase = l.x * 101u + l.y * 10u + l.z;
            let da = pos_a - c05;
            let db = pos_b - c05;
            let dc = pos_c - c05;
            let dd = pos_d - c05;
            let wa = axisWeights(da);
            let wb = axisWeights(db);
            let wc = axisWeights(dc);
            let wd = axisWeights(dd);
            let dens = densityQuad10(lbase, wa, wb, wc, wd);
            let fa = particleAffine(unpackVelC(raw_a), da, dens.x, inv_rest, four_dt);
            let fb = particleAffine(unpackVelC(raw_b), db, dens.y, inv_rest, four_dt);
            let fc = particleAffine(unpackVelC(raw_c), dc, dens.z, inv_rest, four_dt);
            let fd = particleAffine(unpackVelC(raw_d), dd, dens.w, inv_rest, four_dt);
            scatterQuad10(lbase, wa, fa, wb, fb, wc, fc, wd, fd);
        }
        let p_base_w = start + 2u * nq;
        for (var pi = lid; pi < np; pi += P2G2_SUB1_WG) {
            let pair = group_perm[p_base_w + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let raw_a = vel_cmat_buf[pa];
            let raw_b = vel_cmat_buf[pb];
            let pos_a = loadPos(pa);
            let pos_b = loadPos(pb);
            let cell = floor(pos_a);
            let c05 = cell + 0.5;
            let l = vec3u(vec3i(cell) - o + 1);
            let lbase = l.x * 101u + l.y * 10u + l.z;
            let da = pos_a - c05;
            let db = pos_b - c05;
            let wa = axisWeights(da);
            let wb = axisWeights(db);
            let dens = densityPair10(lbase, wa, wb);
            let fa = particleAffine(unpackVelC(raw_a), da, dens.x, inv_rest, four_dt);
            let fb = particleAffine(unpackVelC(raw_b), db, dens.y, inv_rest, four_dt);
            scatterPair10(lbase, wa, fa, wb, fb);
        }
    } else {
        for (var pi = lid; pi < np_all; pi += P2G2_SUB1_WG) {
            let pair = group_perm[start + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let raw_a = vel_cmat_buf[pa];
            let raw_b = vel_cmat_buf[pb];
            let pos_a = loadPos(pa);
            let pos_b = loadPos(pb);
            let cell = floor(pos_a);
            let c05 = cell + 0.5;
            let l = vec3u(vec3i(cell) - o + 1);
            let lbase = l.x * 101u + l.y * 10u + l.z;
            let da = pos_a - c05;
            let db = pos_b - c05;
            let wa = axisWeights(da);
            let wb = axisWeights(db);
            let dens = densityPair10(lbase, wa, wb);
            let fa = particleAffine(unpackVelC(raw_a), da, dens.x, inv_rest, four_dt);
            let fb = particleAffine(unpackVelC(raw_b), db, dens.y, inv_rest, four_dt);
            if (p2g2_pair_scatter) {
                scatterPair10(lbase, wa, fa, wb, fb);
            } else {
                scatter10(lbase, wa, fa);
                scatter10(lbase, wb, fb);
            }
        }
    }

    let s_base_l = 2u * np_all;
    for (var si = lid; si < ns; si += P2G2_SUB1_WG) {
        let p = loadPerm(start, s_base_l + si);
        let data = loadVelC(p);
        let pos = loadPos(p);
        let cell = floor(pos);
        let l = vec3u(vec3i(cell) - o + 1);
        let lbase = l.x * 101u + l.y * 10u + l.z;
        let d = pos - (cell + 0.5);
        let w = axisWeights(d);
        scatter10(lbase, w, particleAffine(data, d, density10(lbase, w), inv_rest, four_dt));
    }

    if (n_oob > 0u) {
        for (var oi = lid; oi < n_oob; oi += P2G2_SUB1_WG) {
            let p = loadPerm(start, n_in + oi);
            p2gGlobal(loadPos(p), loadVelC(p), inv_fp, inv_rest, four_dt);
        }
    }

    workgroupBarrier();

    for (var i = lid; i < 1000u; i += P2G2_SUB1_WG) {
        let tx = (i * 41u) >> 12u;
        let si = i + tx;
        if (loadMass10(si) > 0.0) {
            let vx = atomicLoad(&s_vx10[si]);
            let vy = atomicLoad(&s_vy10[si]);
            let vz = atomicLoad(&s_vz10[si]);
            if ((vx | vy | vz) != 0) {
                let rem10 = i - tx * 100u;
                let ty = (rem10 * 205u) >> 11u;
                let tz = rem10 - ty * 10u;
                let gx = ox + i32(tx) - 2;
                let gy = oy + i32(ty) - 2;
                let gz = oz + i32(tz) - 2;
                if (interior || (gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z)) {
                    let ugx = u32(gx);
                    let ugy = u32(gy);
                    let ugz = u32(gz);
                    let bbase = s_bbase27[((ugx >> 3u) - bx0) * 9u + ((ugy >> 3u) - by0) * 3u + ((ugz >> 3u) - bz0)];
                    if (bbase >= 0) {
                        let gi = u32(bbase) | ((ugx & 7u) << 6u) | ((ugy & 7u) << 3u) | (ugz & 7u);
                        if (vx != 0) { atomicAdd(&brick_vel.cells[gi].vx, vx); }
                        if (vy != 0) { atomicAdd(&brick_vel.cells[gi].vy, vy); }
                        if (vz != 0) { atomicAdd(&brick_vel.cells[gi].vz, vz); }
                    }
                }
            }
        }
    }
}
