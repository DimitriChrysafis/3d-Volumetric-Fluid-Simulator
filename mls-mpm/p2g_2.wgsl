struct BrickVelBlockAtomic {
    vx: array<atomic<i32>, 512>,
    vy: array<atomic<i32>, 512>,
    vz: array<atomic<i32>, 512>,
}

struct BrickVelAtomic {
    bricks: array<BrickVelBlockAtomic>,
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
/*QUAD*/
override p2g2_pair_scatter: bool = true;
override p2g2_quad_scatter: bool = true;
/*END_QUAD*/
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
@group(0) @binding(5) var<storage, read> bin_bounds: array<vec2<u32>>;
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

alias P2T = /*P2G2_T*/f32/*END_P2G2_T*/;
alias P2V2 = vec2<P2T>;
alias P2V3 = vec3<P2T>;
alias P2V4 = vec4<P2T>;

struct VelCData { v: P2V4, a: P2V4, b: P2V4, }
struct PosPid { pos: vec3f, pid: u32, }
struct CellFrac { cell: vec3i, frac: P2V3, }

/*POS_PACK_FNS*//*END_POS_PACK_FNS*/

/*POS_FNS*/
fn loadPos(p: u32) -> vec3f { return unpackPos(pos_buf[p]); }
fn loadPosPid(p: u32) -> PosPid { return PosPid(unpackPos(pos_buf[p]), original_pid.pid[p]); }
fn loadCellFrac(p: u32) -> CellFrac {
    let q = unpackQ(pos_buf[p]);
    return CellFrac(vec3i(q >> vec3<u32>(10u)), P2V3(vec3f(q & vec3<u32>(1023u)) * (1.0 / 1024.0)));
}
fn loadFrac(p: u32, cf: CellFrac) -> P2V3 {
    let q = unpackQ(pos_buf[p]);
    return P2V3(vec3f(q & vec3<u32>(1023u)) * (1.0 / 1024.0));
}
fn loadSub0Pid(p: u32) -> u32 { return original_pid.pid[p]; }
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
    let vxy = P2V2(unpack2x16float(raw.x));
    let vz = P2T(unpack2x16float(raw.y).x);
    let scale = bitcast<f32>((raw.y & 0xFF000000u) >> 1u);
    let c8 = P2T(unpack4x8snorm(raw.y).z * scale);
    let a = P2V4(unpack4x8snorm(raw.z) * scale);
    let b = P2V4(unpack4x8snorm(raw.w) * scale);
    return VelCData(P2V4(vxy, vz, c8), a, b);
}

fn loadVelC(idx: u32) -> VelCData {
    return unpackVelC(vel_cmat_buf[idx]);
}

fn loadPerm(start: u32, idx: u32) -> u32 {
    let w = group_perm[start + (idx >> 1u)];
    return start + select(w & 0xFFFFu, w >> 16u, (idx & 1u) != 0u);
}

struct AxisW {
    x: P2V3,
    y: P2V3,
    z: P2V3,
}

fn axisWeights(frac: P2V3) -> AxisW {
    let omf = P2T(1.0) - frac;
    let w0 = P2T(0.5) * omf * omf;
    let w2 = P2T(0.5) * frac * frac;
    let w1 = P2T(1.0) - w0 - w2;
    return AxisW(P2V3(w0.x, w1.x, w2.x), P2V3(w0.y, w1.y, w2.y), P2V3(w0.z, w1.z, w2.z));
}

struct Affine {
    vc: P2V3,
    t0: P2V3,
    t1: P2V3,
    t2: P2V3,
}

fn particleAffine(data: VelCData, frac: P2V3, raw_density: P2T, inv_rest: P2T, four_dt_visc: P2T, four_dt_stiff: P2T) -> Affine {
    let vel = data.v.xyz;
    let c8 = data.v.w;
    let p0 = data.a.xy;
    let p1 = data.a.zw;
    let p2 = data.b.xy;
    let p3 = data.b.zw;

    let density = max(raw_density, P2T(1e-4));
    let volume = P2T(1.0) / density;
    let ratio = min(density * inv_rest, P2T(3.0));
    let r2 = ratio * ratio;
    let pressure_x = max(P2T(0.0), r2 * r2 * ratio - P2T(1.0));

    let c0 = p0.x; let c1 = p0.y; let c2 = p1.x;
    let c3 = p1.y; let c4 = p2.x; let c5 = p2.y;
    let c6 = p3.x; let c7 = p3.y;

    let alpha = min(volume * four_dt_visc, P2T(0.45));
    let p_diag = (volume * pressure_x) * four_dt_stiff;
    let a2 = P2T(2.0) * alpha;
    let a01 = alpha * (c3 + c1);
    let a02 = alpha * (c6 + c2);
    let a12 = alpha * (c7 + c5);

    let t0 = P2V3(c0 - a2 * c0 + p_diag, c1 - a01, c2 - a02);
    let t1 = P2V3(c3 - a01, c4 - a2 * c4 + p_diag, c5 - a12);
    let t2 = P2V3(c6 - a02, c7 - a12, c8 - a2 * c8 + p_diag);
    let d = frac - P2V3(P2T(0.5));
    let vc = fma(-P2V3(d.z), t2, fma(-P2V3(d.y), t1, fma(-P2V3(d.x), t0, vel)));
    return Affine(vc, t0, t1, t2);
}

fn massRow8(r: u32, wz: P2V3) -> P2T {
    return P2T(s_mass8[r]) * wz.x + P2T(s_mass8[r + 1u]) * wz.y + P2T(s_mass8[r + 2u]) * wz.z;
}

fn massSlab8(b: u32, w: AxisW) -> P2T {
    return w.y.x * massRow8(b, w.z) + w.y.y * massRow8(b + 9u, w.z) + w.y.z * massRow8(b + 18u, w.z);
}

fn density8(lbase: u32, w: AxisW) -> P2T {
    var raw_density = w.x.x * massSlab8(lbase, w);
    raw_density += w.x.y * massSlab8(lbase + 71u, w);
    raw_density += w.x.z * massSlab8(lbase + 142u, w);
    return raw_density;
}

/*QUAD*/
fn massRowPair8(r: u32, wza: P2V3, wzb: P2V3) -> P2V2 {
    let m0 = P2T(s_mass8[r]);
    let m1 = P2T(s_mass8[r + 1u]);
    let m2 = P2T(s_mass8[r + 2u]);
    return P2V2(m0 * wza.x + m1 * wza.y + m2 * wza.z, m0 * wzb.x + m1 * wzb.y + m2 * wzb.z);
}

fn massSlabPair8(b: u32, wa: AxisW, wb: AxisW) -> P2V2 {
    let r0 = massRowPair8(b, wa.z, wb.z);
    let r1 = massRowPair8(b + 9u, wa.z, wb.z);
    let r2 = massRowPair8(b + 18u, wa.z, wb.z);
    return P2V2(wa.y.x * r0.x + wa.y.y * r1.x + wa.y.z * r2.x,
                wb.y.x * r0.y + wb.y.y * r1.y + wb.y.z * r2.y);
}

fn densityPair8(lbase: u32, wa: AxisW, wb: AxisW) -> P2V2 {
    let s0 = massSlabPair8(lbase, wa, wb);
    let s1 = massSlabPair8(lbase + 71u, wa, wb);
    let s2 = massSlabPair8(lbase + 142u, wa, wb);
    var da = wa.x.x * s0.x;
    da += wa.x.y * s1.x;
    da += wa.x.z * s2.x;
    var db = wb.x.x * s0.y;
    db += wb.x.y * s1.y;
    db += wb.x.z * s2.y;
    return P2V2(da, db);
}

fn massRowQuad8(r: u32, wza: P2V3, wzb: P2V3, wzc: P2V3, wzd: P2V3) -> P2V4 {
    let m0 = P2T(s_mass8[r]);
    let m1 = P2T(s_mass8[r + 1u]);
    let m2 = P2T(s_mass8[r + 2u]);
    return P2V4(
        m0 * wza.x + m1 * wza.y + m2 * wza.z,
        m0 * wzb.x + m1 * wzb.y + m2 * wzb.z,
        m0 * wzc.x + m1 * wzc.y + m2 * wzc.z,
        m0 * wzd.x + m1 * wzd.y + m2 * wzd.z,
    );
}

fn massSlabQuad8(b: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) -> P2V4 {
    let r0 = massRowQuad8(b, wa.z, wb.z, wc.z, wd.z);
    let r1 = massRowQuad8(b + 9u, wa.z, wb.z, wc.z, wd.z);
    let r2 = massRowQuad8(b + 18u, wa.z, wb.z, wc.z, wd.z);
    let wy0 = P2V4(wa.y.x, wb.y.x, wc.y.x, wd.y.x);
    let wy1 = P2V4(wa.y.y, wb.y.y, wc.y.y, wd.y.y);
    let wy2 = P2V4(wa.y.z, wb.y.z, wc.y.z, wd.y.z);
    return wy0 * r0 + wy1 * r1 + wy2 * r2;
}

fn densityQuad8(lbase: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) -> P2V4 {
    let s0 = massSlabQuad8(lbase, wa, wb, wc, wd);
    let s1 = massSlabQuad8(lbase + 71u, wa, wb, wc, wd);
    let s2 = massSlabQuad8(lbase + 142u, wa, wb, wc, wd);
    let wx0 = P2V4(wa.x.x, wb.x.x, wc.x.x, wd.x.x);
    let wx1 = P2V4(wa.x.y, wb.x.y, wc.x.y, wd.x.y);
    let wx2 = P2V4(wa.x.z, wb.x.z, wc.x.z, wd.x.z);
    var d = wx0 * s0;
    d += wx1 * s1;
    d += wx2 * s2;
    return d;
}

/*END_QUAD*/
fn massRow10(r: u32, wz: P2V3) -> P2T {
    return P2T(s_mass10[r]) * wz.x + P2T(s_mass10[r + 1u]) * wz.y + P2T(s_mass10[r + 2u]) * wz.z;
}

fn massSlab10(b: u32, w: AxisW) -> P2T {
    return w.y.x * massRow10(b, w.z) + w.y.y * massRow10(b + 10u, w.z) + w.y.z * massRow10(b + 20u, w.z);
}

fn density10(lbase: u32, w: AxisW) -> P2T {
    var raw_density = w.x.x * massSlab10(lbase, w);
    raw_density += w.x.y * massSlab10(lbase + 101u, w);
    raw_density += w.x.z * massSlab10(lbase + 202u, w);
    return raw_density;
}

/*QUAD*/
fn massRowPair10(r: u32, wza: P2V3, wzb: P2V3) -> P2V2 {
    let m0 = P2T(s_mass10[r]);
    let m1 = P2T(s_mass10[r + 1u]);
    let m2 = P2T(s_mass10[r + 2u]);
    return P2V2(m0 * wza.x + m1 * wza.y + m2 * wza.z, m0 * wzb.x + m1 * wzb.y + m2 * wzb.z);
}

fn massSlabPair10(b: u32, wa: AxisW, wb: AxisW) -> P2V2 {
    let r0 = massRowPair10(b, wa.z, wb.z);
    let r1 = massRowPair10(b + 10u, wa.z, wb.z);
    let r2 = massRowPair10(b + 20u, wa.z, wb.z);
    return P2V2(wa.y.x * r0.x + wa.y.y * r1.x + wa.y.z * r2.x,
                wb.y.x * r0.y + wb.y.y * r1.y + wb.y.z * r2.y);
}

fn densityPair10(lbase: u32, wa: AxisW, wb: AxisW) -> P2V2 {
    let s0 = massSlabPair10(lbase, wa, wb);
    let s1 = massSlabPair10(lbase + 101u, wa, wb);
    let s2 = massSlabPair10(lbase + 202u, wa, wb);
    var da = wa.x.x * s0.x;
    da += wa.x.y * s1.x;
    da += wa.x.z * s2.x;
    var db = wb.x.x * s0.y;
    db += wb.x.y * s1.y;
    db += wb.x.z * s2.y;
    return P2V2(da, db);
}

fn massRowQuad10(r: u32, wza: P2V3, wzb: P2V3, wzc: P2V3, wzd: P2V3) -> P2V4 {
    let m0 = P2T(s_mass10[r]);
    let m1 = P2T(s_mass10[r + 1u]);
    let m2 = P2T(s_mass10[r + 2u]);
    return P2V4(
        m0 * wza.x + m1 * wza.y + m2 * wza.z,
        m0 * wzb.x + m1 * wzb.y + m2 * wzb.z,
        m0 * wzc.x + m1 * wzc.y + m2 * wzc.z,
        m0 * wzd.x + m1 * wzd.y + m2 * wzd.z,
    );
}

fn massSlabQuad10(b: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) -> P2V4 {
    let r0 = massRowQuad10(b, wa.z, wb.z, wc.z, wd.z);
    let r1 = massRowQuad10(b + 10u, wa.z, wb.z, wc.z, wd.z);
    let r2 = massRowQuad10(b + 20u, wa.z, wb.z, wc.z, wd.z);
    let wy0 = P2V4(wa.y.x, wb.y.x, wc.y.x, wd.y.x);
    let wy1 = P2V4(wa.y.y, wb.y.y, wc.y.y, wd.y.y);
    let wy2 = P2V4(wa.y.z, wb.y.z, wc.y.z, wd.y.z);
    return wy0 * r0 + wy1 * r1 + wy2 * r2;
}

fn densityQuad10(lbase: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) -> P2V4 {
    let s0 = massSlabQuad10(lbase, wa, wb, wc, wd);
    let s1 = massSlabQuad10(lbase + 101u, wa, wb, wc, wd);
    let s2 = massSlabQuad10(lbase + 202u, wa, wb, wc, wd);
    let wx0 = P2V4(wa.x.x, wb.x.x, wc.x.x, wd.x.x);
    let wx1 = P2V4(wa.x.y, wb.x.y, wc.x.y, wd.x.y);
    let wx2 = P2V4(wa.x.z, wb.x.z, wc.x.z, wd.x.z);
    var d = wx0 * s0;
    d += wx1 * s1;
    d += wx2 * s2;
    return d;
}

/*END_QUAD*/
fn scatterSharedRow8(
    row: u32, wxy: P2T, txy: P2V3, t2: P2V3,
    wz0: P2T, wz1: P2T, wz2: P2T,
) {
    let m0 = vec3f((txy - t2) * (wxy * wz0)) * fp_momentum;
    atomicAdd(&s_vx8[row], i32(m0.x));
    atomicAdd(&s_vy8[row], i32(m0.y));
    atomicAdd(&s_vz8[row], i32(m0.z));

    let m1 = vec3f(txy * (wxy * wz1)) * fp_momentum;
    atomicAdd(&s_vx8[row + 1u], i32(m1.x));
    atomicAdd(&s_vy8[row + 1u], i32(m1.y));
    atomicAdd(&s_vz8[row + 1u], i32(m1.z));

    let m2 = vec3f((txy + t2) * (wxy * wz2)) * fp_momentum;
    atomicAdd(&s_vx8[row + 2u], i32(m2.x));
    atomicAdd(&s_vy8[row + 2u], i32(m2.y));
    atomicAdd(&s_vz8[row + 2u], i32(m2.z));
}

fn scatterSharedRow10(
    row: u32, wxy: P2T, txy: P2V3, t2: P2V3,
    wz0: P2T, wz1: P2T, wz2: P2T,
) {
    let m0 = vec3f((txy - t2) * (wxy * wz0)) * fp_momentum;
    atomicAdd(&s_vx10[row], i32(m0.x));
    atomicAdd(&s_vy10[row], i32(m0.y));
    atomicAdd(&s_vz10[row], i32(m0.z));

    let m1 = vec3f(txy * (wxy * wz1)) * fp_momentum;
    atomicAdd(&s_vx10[row + 1u], i32(m1.x));
    atomicAdd(&s_vy10[row + 1u], i32(m1.y));
    atomicAdd(&s_vz10[row + 1u], i32(m1.z));

    let m2 = vec3f((txy + t2) * (wxy * wz2)) * fp_momentum;
    atomicAdd(&s_vx10[row + 2u], i32(m2.x));
    atomicAdd(&s_vy10[row + 2u], i32(m2.y));
    atomicAdd(&s_vz10[row + 2u], i32(m2.z));
}

/*QUAD*/
fn scatterPairRow8(
    row: u32,
    wxya: P2T, txya: P2V3, t2a: P2V3, wza: P2V3,
    wxyb: P2T, txyb: P2V3, t2b: P2V3, wzb: P2V3,
) {
    let m0 = vec3f((txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x)) * fp_momentum;
    atomicAdd(&s_vx8[row], i32(m0.x));
    atomicAdd(&s_vy8[row], i32(m0.y));
    atomicAdd(&s_vz8[row], i32(m0.z));

    let m1 = vec3f(txya * (wxya * wza.y) + txyb * (wxyb * wzb.y)) * fp_momentum;
    atomicAdd(&s_vx8[row + 1u], i32(m1.x));
    atomicAdd(&s_vy8[row + 1u], i32(m1.y));
    atomicAdd(&s_vz8[row + 1u], i32(m1.z));

    let m2 = vec3f((txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z)) * fp_momentum;
    atomicAdd(&s_vx8[row + 2u], i32(m2.x));
    atomicAdd(&s_vy8[row + 2u], i32(m2.y));
    atomicAdd(&s_vz8[row + 2u], i32(m2.z));
}

fn scatterPairRow10(
    row: u32,
    wxya: P2T, txya: P2V3, t2a: P2V3, wza: P2V3,
    wxyb: P2T, txyb: P2V3, t2b: P2V3, wzb: P2V3,
) {
    let m0 = vec3f((txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x)) * fp_momentum;
    atomicAdd(&s_vx10[row], i32(m0.x));
    atomicAdd(&s_vy10[row], i32(m0.y));
    atomicAdd(&s_vz10[row], i32(m0.z));

    let m1 = vec3f(txya * (wxya * wza.y) + txyb * (wxyb * wzb.y)) * fp_momentum;
    atomicAdd(&s_vx10[row + 1u], i32(m1.x));
    atomicAdd(&s_vy10[row + 1u], i32(m1.y));
    atomicAdd(&s_vz10[row + 1u], i32(m1.z));

    let m2 = vec3f((txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z)) * fp_momentum;
    atomicAdd(&s_vx10[row + 2u], i32(m2.x));
    atomicAdd(&s_vy10[row + 2u], i32(m2.y));
    atomicAdd(&s_vz10[row + 2u], i32(m2.z));
}

/*END_QUAD*/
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

/*QUAD*/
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

/*END_QUAD*/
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

/*QUAD*/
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
    wxya: P2T, txya: P2V3, t2a: P2V3, wza: P2V3,
    wxyb: P2T, txyb: P2V3, t2b: P2V3, wzb: P2V3,
    wxyc: P2T, txyc: P2V3, t2c: P2V3, wzc: P2V3,
    wxyd: P2T, txyd: P2V3, t2d: P2V3, wzd: P2V3,
) {
    let m0 = vec3f((txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x)
           + (txyc - t2c) * (wxyc * wzc.x) + (txyd - t2d) * (wxyd * wzd.x)) * fp_momentum;
    atomicAdd(&s_vx8[row], i32(m0.x));
    atomicAdd(&s_vy8[row], i32(m0.y));
    atomicAdd(&s_vz8[row], i32(m0.z));

    let m1 = vec3f(txya * (wxya * wza.y) + txyb * (wxyb * wzb.y)
           + txyc * (wxyc * wzc.y) + txyd * (wxyd * wzd.y)) * fp_momentum;
    atomicAdd(&s_vx8[row + 1u], i32(m1.x));
    atomicAdd(&s_vy8[row + 1u], i32(m1.y));
    atomicAdd(&s_vz8[row + 1u], i32(m1.z));

    let m2 = vec3f((txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z)
           + (txyc + t2c) * (wxyc * wzc.z) + (txyd + t2d) * (wxyd * wzd.z)) * fp_momentum;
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
    wxya: P2T, txya: P2V3, t2a: P2V3, wza: P2V3,
    wxyb: P2T, txyb: P2V3, t2b: P2V3, wzb: P2V3,
    wxyc: P2T, txyc: P2V3, t2c: P2V3, wzc: P2V3,
    wxyd: P2T, txyd: P2V3, t2d: P2V3, wzd: P2V3,
) {
    let m0 = vec3f((txya - t2a) * (wxya * wza.x) + (txyb - t2b) * (wxyb * wzb.x)
           + (txyc - t2c) * (wxyc * wzc.x) + (txyd - t2d) * (wxyd * wzd.x)) * fp_momentum;
    atomicAdd(&s_vx10[row], i32(m0.x));
    atomicAdd(&s_vy10[row], i32(m0.y));
    atomicAdd(&s_vz10[row], i32(m0.z));

    let m1 = vec3f(txya * (wxya * wza.y) + txyb * (wxyb * wzb.y)
           + txyc * (wxyc * wzc.y) + txyd * (wxyd * wzd.y)) * fp_momentum;
    atomicAdd(&s_vx10[row + 1u], i32(m1.x));
    atomicAdd(&s_vy10[row + 1u], i32(m1.y));
    atomicAdd(&s_vz10[row + 1u], i32(m1.z));

    let m2 = vec3f((txya + t2a) * (wxya * wza.z) + (txyb + t2b) * (wxyb * wzb.z)
           + (txyc + t2c) * (wxyc * wzc.z) + (txyd + t2d) * (wxyd * wzd.z)) * fp_momentum;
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

/*END_QUAD*/
/*RUN*/
fn flushRun8(i: u32, a: P2V3) {
    let s = vec3f(a) * fp_momentum;
    atomicAdd(&s_vx8[i], i32(s.x));
    atomicAdd(&s_vy8[i], i32(s.y));
    atomicAdd(&s_vz8[i], i32(s.z));
}

fn scatterRun8(start: u32, r_start: u32, r_len: u32, o: vec3i, inv_rest: P2T, four_dt_visc: P2T, four_dt_stiff: P2T) {
    let p0 = loadPerm(start, r_start);
    let cell = floor(loadPos(p0));
    let l = vec3u(vec3i(cell) - o);
    let lbase = l.x * 71u + l.y * 9u + l.z;
    let m000 = P2T(s_mass8[lbase + 0u]); let m001 = P2T(s_mass8[lbase + 1u]); let m002 = P2T(s_mass8[lbase + 2u]);
    let m010 = P2T(s_mass8[lbase + 9u]); let m011 = P2T(s_mass8[lbase + 10u]); let m012 = P2T(s_mass8[lbase + 11u]);
    let m020 = P2T(s_mass8[lbase + 18u]); let m021 = P2T(s_mass8[lbase + 19u]); let m022 = P2T(s_mass8[lbase + 20u]);
    let m100 = P2T(s_mass8[lbase + 71u]); let m101 = P2T(s_mass8[lbase + 72u]); let m102 = P2T(s_mass8[lbase + 73u]);
    let m110 = P2T(s_mass8[lbase + 80u]); let m111 = P2T(s_mass8[lbase + 81u]); let m112 = P2T(s_mass8[lbase + 82u]);
    let m120 = P2T(s_mass8[lbase + 89u]); let m121 = P2T(s_mass8[lbase + 90u]); let m122 = P2T(s_mass8[lbase + 91u]);
    let m200 = P2T(s_mass8[lbase + 142u]); let m201 = P2T(s_mass8[lbase + 143u]); let m202 = P2T(s_mass8[lbase + 144u]);
    let m210 = P2T(s_mass8[lbase + 151u]); let m211 = P2T(s_mass8[lbase + 152u]); let m212 = P2T(s_mass8[lbase + 153u]);
    let m220 = P2T(s_mass8[lbase + 160u]); let m221 = P2T(s_mass8[lbase + 161u]); let m222 = P2T(s_mass8[lbase + 162u]);
    var a000 = P2V3(0.0); var a001 = P2V3(0.0); var a002 = P2V3(0.0);
    var a010 = P2V3(0.0); var a011 = P2V3(0.0); var a012 = P2V3(0.0);
    var a020 = P2V3(0.0); var a021 = P2V3(0.0); var a022 = P2V3(0.0);
    var a100 = P2V3(0.0); var a101 = P2V3(0.0); var a102 = P2V3(0.0);
    var a110 = P2V3(0.0); var a111 = P2V3(0.0); var a112 = P2V3(0.0);
    var a120 = P2V3(0.0); var a121 = P2V3(0.0); var a122 = P2V3(0.0);
    var a200 = P2V3(0.0); var a201 = P2V3(0.0); var a202 = P2V3(0.0);
    var a210 = P2V3(0.0); var a211 = P2V3(0.0); var a212 = P2V3(0.0);
    var a220 = P2V3(0.0); var a221 = P2V3(0.0); var a222 = P2V3(0.0);

    for (var k = 0u; k < r_len; k++) {
        let p = loadPerm(start, r_start + k);
        let pv = loadPosPid(p);
        let raw = vel_cmat_buf[pv.pid];
        let frac = P2V3(pv.pos - cell);
        let w = axisWeights(frac);
        let r00 = m000 * w.z.x + m001 * w.z.y + m002 * w.z.z;
        let r01 = m010 * w.z.x + m011 * w.z.y + m012 * w.z.z;
        let r02 = m020 * w.z.x + m021 * w.z.y + m022 * w.z.z;
        let slab0 = w.y.x * r00 + w.y.y * r01 + w.y.z * r02;
        let r10 = m100 * w.z.x + m101 * w.z.y + m102 * w.z.z;
        let r11 = m110 * w.z.x + m111 * w.z.y + m112 * w.z.z;
        let r12 = m120 * w.z.x + m121 * w.z.y + m122 * w.z.z;
        let slab1 = w.y.x * r10 + w.y.y * r11 + w.y.z * r12;
        let r20 = m200 * w.z.x + m201 * w.z.y + m202 * w.z.z;
        let r21 = m210 * w.z.x + m211 * w.z.y + m212 * w.z.z;
        let r22 = m220 * w.z.x + m221 * w.z.y + m222 * w.z.z;
        let slab2 = w.y.x * r20 + w.y.y * r21 + w.y.z * r22;
        let density = w.x.x * slab0 + w.x.y * slab1 + w.x.z * slab2;
        let f = particleAffine(unpackVelC(raw), frac, density, inv_rest, four_dt_visc, four_dt_stiff);

        let tx0 = f.vc - f.t0;
        let t00 = tx0 - f.t1;
        let k00 = (w.x.x * w.y.x) * w.z;
        a000 += (t00 - f.t2) * k00.x;
        a001 += t00 * k00.y;
        a002 += (t00 + f.t2) * k00.z;
        let t01 = tx0;
        let k01 = (w.x.x * w.y.y) * w.z;
        a010 += (t01 - f.t2) * k01.x;
        a011 += t01 * k01.y;
        a012 += (t01 + f.t2) * k01.z;
        let t02 = tx0 + f.t1;
        let k02 = (w.x.x * w.y.z) * w.z;
        a020 += (t02 - f.t2) * k02.x;
        a021 += t02 * k02.y;
        a022 += (t02 + f.t2) * k02.z;

        let tx1 = f.vc;
        let t10 = tx1 - f.t1;
        let k10 = (w.x.y * w.y.x) * w.z;
        a100 += (t10 - f.t2) * k10.x;
        a101 += t10 * k10.y;
        a102 += (t10 + f.t2) * k10.z;
        let t11 = tx1;
        let k11 = (w.x.y * w.y.y) * w.z;
        a110 += (t11 - f.t2) * k11.x;
        a111 += t11 * k11.y;
        a112 += (t11 + f.t2) * k11.z;
        let t12 = tx1 + f.t1;
        let k12 = (w.x.y * w.y.z) * w.z;
        a120 += (t12 - f.t2) * k12.x;
        a121 += t12 * k12.y;
        a122 += (t12 + f.t2) * k12.z;

        let tx2 = f.vc + f.t0;
        let t20 = tx2 - f.t1;
        let k20 = (w.x.z * w.y.x) * w.z;
        a200 += (t20 - f.t2) * k20.x;
        a201 += t20 * k20.y;
        a202 += (t20 + f.t2) * k20.z;
        let t21 = tx2;
        let k21 = (w.x.z * w.y.y) * w.z;
        a210 += (t21 - f.t2) * k21.x;
        a211 += t21 * k21.y;
        a212 += (t21 + f.t2) * k21.z;
        let t22 = tx2 + f.t1;
        let k22 = (w.x.z * w.y.z) * w.z;
        a220 += (t22 - f.t2) * k22.x;
        a221 += t22 * k22.y;
        a222 += (t22 + f.t2) * k22.z;
    }

    flushRun8(lbase + 0u, a000); flushRun8(lbase + 1u, a001); flushRun8(lbase + 2u, a002);
    flushRun8(lbase + 9u, a010); flushRun8(lbase + 10u, a011); flushRun8(lbase + 11u, a012);
    flushRun8(lbase + 18u, a020); flushRun8(lbase + 19u, a021); flushRun8(lbase + 20u, a022);
    flushRun8(lbase + 71u, a100); flushRun8(lbase + 72u, a101); flushRun8(lbase + 73u, a102);
    flushRun8(lbase + 80u, a110); flushRun8(lbase + 81u, a111); flushRun8(lbase + 82u, a112);
    flushRun8(lbase + 89u, a120); flushRun8(lbase + 90u, a121); flushRun8(lbase + 91u, a122);
    flushRun8(lbase + 142u, a200); flushRun8(lbase + 143u, a201); flushRun8(lbase + 144u, a202);
    flushRun8(lbase + 151u, a210); flushRun8(lbase + 152u, a211); flushRun8(lbase + 153u, a212);
    flushRun8(lbase + 160u, a220); flushRun8(lbase + 161u, a221); flushRun8(lbase + 162u, a222);
}
/*END_RUN*/

/*RUN*/
fn flushRun10(i: u32, a: P2V3) {
    let s = vec3f(a) * fp_momentum;
    atomicAdd(&s_vx10[i], i32(s.x));
    atomicAdd(&s_vy10[i], i32(s.y));
    atomicAdd(&s_vz10[i], i32(s.z));
}

fn scatterRun10(start: u32, r_start: u32, r_len: u32, o: vec3i, inv_rest: P2T, four_dt_visc: P2T, four_dt_stiff: P2T) {
    let p0 = loadPerm(start, r_start);
    let cell = floor(loadPos(p0));
    let l = vec3u(vec3i(cell) - o + 1);
    let lbase = l.x * 101u + l.y * 10u + l.z;
    let m000 = P2T(s_mass10[lbase + 0u]); let m001 = P2T(s_mass10[lbase + 1u]); let m002 = P2T(s_mass10[lbase + 2u]);
    let m010 = P2T(s_mass10[lbase + 10u]); let m011 = P2T(s_mass10[lbase + 11u]); let m012 = P2T(s_mass10[lbase + 12u]);
    let m020 = P2T(s_mass10[lbase + 20u]); let m021 = P2T(s_mass10[lbase + 21u]); let m022 = P2T(s_mass10[lbase + 22u]);
    let m100 = P2T(s_mass10[lbase + 101u]); let m101 = P2T(s_mass10[lbase + 102u]); let m102 = P2T(s_mass10[lbase + 103u]);
    let m110 = P2T(s_mass10[lbase + 111u]); let m111 = P2T(s_mass10[lbase + 112u]); let m112 = P2T(s_mass10[lbase + 113u]);
    let m120 = P2T(s_mass10[lbase + 121u]); let m121 = P2T(s_mass10[lbase + 122u]); let m122 = P2T(s_mass10[lbase + 123u]);
    let m200 = P2T(s_mass10[lbase + 202u]); let m201 = P2T(s_mass10[lbase + 203u]); let m202 = P2T(s_mass10[lbase + 204u]);
    let m210 = P2T(s_mass10[lbase + 212u]); let m211 = P2T(s_mass10[lbase + 213u]); let m212 = P2T(s_mass10[lbase + 214u]);
    let m220 = P2T(s_mass10[lbase + 222u]); let m221 = P2T(s_mass10[lbase + 223u]); let m222 = P2T(s_mass10[lbase + 224u]);
    var a000 = P2V3(0.0); var a001 = P2V3(0.0); var a002 = P2V3(0.0);
    var a010 = P2V3(0.0); var a011 = P2V3(0.0); var a012 = P2V3(0.0);
    var a020 = P2V3(0.0); var a021 = P2V3(0.0); var a022 = P2V3(0.0);
    var a100 = P2V3(0.0); var a101 = P2V3(0.0); var a102 = P2V3(0.0);
    var a110 = P2V3(0.0); var a111 = P2V3(0.0); var a112 = P2V3(0.0);
    var a120 = P2V3(0.0); var a121 = P2V3(0.0); var a122 = P2V3(0.0);
    var a200 = P2V3(0.0); var a201 = P2V3(0.0); var a202 = P2V3(0.0);
    var a210 = P2V3(0.0); var a211 = P2V3(0.0); var a212 = P2V3(0.0);
    var a220 = P2V3(0.0); var a221 = P2V3(0.0); var a222 = P2V3(0.0);

    for (var k = 0u; k < r_len; k++) {
        let p = loadPerm(start, r_start + k);
        let raw = vel_cmat_buf[p];
        let frac = P2V3(loadPos(p) - cell);
        let w = axisWeights(frac);
        let r00 = m000 * w.z.x + m001 * w.z.y + m002 * w.z.z;
        let r01 = m010 * w.z.x + m011 * w.z.y + m012 * w.z.z;
        let r02 = m020 * w.z.x + m021 * w.z.y + m022 * w.z.z;
        let slab0 = w.y.x * r00 + w.y.y * r01 + w.y.z * r02;
        let r10 = m100 * w.z.x + m101 * w.z.y + m102 * w.z.z;
        let r11 = m110 * w.z.x + m111 * w.z.y + m112 * w.z.z;
        let r12 = m120 * w.z.x + m121 * w.z.y + m122 * w.z.z;
        let slab1 = w.y.x * r10 + w.y.y * r11 + w.y.z * r12;
        let r20 = m200 * w.z.x + m201 * w.z.y + m202 * w.z.z;
        let r21 = m210 * w.z.x + m211 * w.z.y + m212 * w.z.z;
        let r22 = m220 * w.z.x + m221 * w.z.y + m222 * w.z.z;
        let slab2 = w.y.x * r20 + w.y.y * r21 + w.y.z * r22;
        let density = w.x.x * slab0 + w.x.y * slab1 + w.x.z * slab2;
        let f = particleAffine(unpackVelC(raw), frac, density, inv_rest, four_dt_visc, four_dt_stiff);

        let tx0 = f.vc - f.t0;
        let t00 = tx0 - f.t1;
        let k00 = (w.x.x * w.y.x) * w.z;
        a000 += (t00 - f.t2) * k00.x;
        a001 += t00 * k00.y;
        a002 += (t00 + f.t2) * k00.z;
        let t01 = tx0;
        let k01 = (w.x.x * w.y.y) * w.z;
        a010 += (t01 - f.t2) * k01.x;
        a011 += t01 * k01.y;
        a012 += (t01 + f.t2) * k01.z;
        let t02 = tx0 + f.t1;
        let k02 = (w.x.x * w.y.z) * w.z;
        a020 += (t02 - f.t2) * k02.x;
        a021 += t02 * k02.y;
        a022 += (t02 + f.t2) * k02.z;

        let tx1 = f.vc;
        let t10 = tx1 - f.t1;
        let k10 = (w.x.y * w.y.x) * w.z;
        a100 += (t10 - f.t2) * k10.x;
        a101 += t10 * k10.y;
        a102 += (t10 + f.t2) * k10.z;
        let t11 = tx1;
        let k11 = (w.x.y * w.y.y) * w.z;
        a110 += (t11 - f.t2) * k11.x;
        a111 += t11 * k11.y;
        a112 += (t11 + f.t2) * k11.z;
        let t12 = tx1 + f.t1;
        let k12 = (w.x.y * w.y.z) * w.z;
        a120 += (t12 - f.t2) * k12.x;
        a121 += t12 * k12.y;
        a122 += (t12 + f.t2) * k12.z;

        let tx2 = f.vc + f.t0;
        let t20 = tx2 - f.t1;
        let k20 = (w.x.z * w.y.x) * w.z;
        a200 += (t20 - f.t2) * k20.x;
        a201 += t20 * k20.y;
        a202 += (t20 + f.t2) * k20.z;
        let t21 = tx2;
        let k21 = (w.x.z * w.y.y) * w.z;
        a210 += (t21 - f.t2) * k21.x;
        a211 += t21 * k21.y;
        a212 += (t21 + f.t2) * k21.z;
        let t22 = tx2 + f.t1;
        let k22 = (w.x.z * w.y.z) * w.z;
        a220 += (t22 - f.t2) * k22.x;
        a221 += t22 * k22.y;
        a222 += (t22 + f.t2) * k22.z;
    }

    flushRun10(lbase + 0u, a000); flushRun10(lbase + 1u, a001); flushRun10(lbase + 2u, a002);
    flushRun10(lbase + 10u, a010); flushRun10(lbase + 11u, a011); flushRun10(lbase + 12u, a012);
    flushRun10(lbase + 20u, a020); flushRun10(lbase + 21u, a021); flushRun10(lbase + 22u, a022);
    flushRun10(lbase + 101u, a100); flushRun10(lbase + 102u, a101); flushRun10(lbase + 103u, a102);
    flushRun10(lbase + 111u, a110); flushRun10(lbase + 112u, a111); flushRun10(lbase + 113u, a112);
    flushRun10(lbase + 121u, a120); flushRun10(lbase + 122u, a121); flushRun10(lbase + 123u, a122);
    flushRun10(lbase + 202u, a200); flushRun10(lbase + 203u, a201); flushRun10(lbase + 204u, a202);
    flushRun10(lbase + 212u, a210); flushRun10(lbase + 213u, a211); flushRun10(lbase + 214u, a212);
    flushRun10(lbase + 222u, a220); flushRun10(lbase + 223u, a221); flushRun10(lbase + 224u, a222);
}
/*END_RUN*/

fn p2gGlobal(pos: vec3f, data: VelCData, inv_fp: f32, inv_rest: P2T, four_dt_visc: P2T, four_dt_stiff: P2T) {
    let cell_idx = floor(pos);
    let cx = i32(cell_idx.x);
    let cy = i32(cell_idx.y);
    let cz = i32(cell_idx.z);
    if (cx < 1 || cx >= box_x - 1 || cy < 1 || cy >= box_y - 1 || cz < 1 || cz >= box_z - 1) { return; }

    let frac = P2V3(pos - cell_idx);
    let w = axisWeights(frac);

    var raw_density = 0.0;
    let bz0 = u32(cz - 1) >> 3u;
    for (var dx = 0; dx < 3; dx++) {
        let ux = u32(cx + dx - 1);
        let bx_off = (ux >> 3u) * blocks_y;
        let lx = (ux & 7u) << 6u;
        let wx = f32(w.x[dx]);
        for (var dy = 0; dy < 3; dy++) {
            let uy = u32(cy + dy - 1);
            let bxy = (bx_off + (uy >> 3u)) * blocks_z;
            let lxy = lx | ((uy & 7u) << 3u);
            let wxy = wx * f32(w.y[dy]);
            var bz = bz0;
            var s1 = brick_mass.map[bxy + bz];
            for (var dz = 0; dz < 3; dz++) {
                let uz = u32(cz + dz - 1);
                let nbz = uz >> 3u;
                if (nbz != bz) { bz = nbz; s1 = brick_mass.map[bxy + bz]; }
                if (s1 > 0) {
                    let ci = ((u32(s1) - 1u) << 9u) | lxy | (uz & 7u);
                    raw_density += wxy * f32(w.z[dz]) * f32(brick_mass.cells[ci]);
                }
            }
        }
    }

    let a = particleAffine(data, frac, P2T(raw_density * inv_fp), inv_rest, four_dt_visc, four_dt_stiff);
    let a_vc = vec3f(a.vc);
    let a_t0 = vec3f(a.t0);
    let a_t1 = vec3f(a.t1);
    let a_t2 = vec3f(a.t2);
    for (var dx = 0; dx < 3; dx++) {
        let ux = u32(cx + dx - 1);
        let bx_off = (ux >> 3u) * blocks_y;
        let lx = (ux & 7u) << 6u;
        let wx = f32(w.x[dx]);
        let tx = a_vc + f32(dx - 1) * a_t0;
        for (var dy = 0; dy < 3; dy++) {
            let uy = u32(cy + dy - 1);
            let bxy = (bx_off + (uy >> 3u)) * blocks_z;
            let lxy = lx | ((uy & 7u) << 3u);
            let wxy = wx * f32(w.y[dy]);
            let txy = tx + f32(dy - 1) * a_t1;
            var bz = bz0;
            var s1 = brick_mass.map[bxy + bz];
            for (var dz = 0; dz < 3; dz++) {
                let uz = u32(cz + dz - 1);
                let nbz = uz >> 3u;
                if (nbz != bz) { bz = nbz; s1 = brick_mass.map[bxy + bz]; }
                if (s1 > 0) {
                    let bslot = u32(s1) - 1u;
                    let loc = lxy | (uz & 7u);
                    if (brick_mass.cells[(bslot << 9u) | loc] > 0) {
                        let m = (txy + f32(dz - 1) * a_t2) * (wxy * f32(w.z[dz]) * fp_momentum);
                        atomicAdd(&brick_vel.bricks[bslot].vx[loc], i32(m.x));
                        atomicAdd(&brick_vel.bricks[bslot].vy[loc], i32(m.y));
                        atomicAdd(&brick_vel.bricks[bslot].vz[loc], i32(m.z));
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
    /*RUN*/
    let n_runs = ab.x >> 22u;
    let ns = (ab.x >> 12u) & 1023u;
    let s_base_l = ab.x & 4095u;
    let n_in = s_base_l + ns;
    /*END_RUN*/
    /*QUAD*/
    let nq = ab.x >> 20u;
    let np = (ab.x >> 10u) & 1023u;
    let ns = ab.x & 1023u;
    let np_all = 2u * nq + np;
    let n_in = 2u * np_all + ns;
    /*END_QUAD*/
    let o = vec3i(ox, oy, oz);
    let inv_rest = P2T(1.0 / rest_density);
    let sim_dt4 = 4.0 * sim_state.sim_dt;
    let four_dt_visc = P2T(sim_dt4 * dynamic_viscosity);
    let four_dt_stiff = P2T(sim_dt4 * stiffness);

    /*RUN*/
    let n_words = (count + 1u) >> 1u;
    for (var ri = lid; ri < n_runs; ri += P2G2_SUB0_WG) {
        let word = group_perm[start + n_words + (ri >> 1u)];
        let desc = (word >> ((ri & 1u) << 4u)) & 0xFFFFu;
        scatterRun8(start, desc & 0x7FFu, (desc >> 11u) + 2u, o, inv_rest, four_dt_visc, four_dt_stiff);
    }
    /*END_RUN*/
    /*QUAD*/
    if (p2g2_quad_scatter && p2g2_pair_scatter) {
        for (var q = lid; q < nq; q += P2G2_SUB0_WG) {
            let w0 = group_perm[start + 2u * q];
            let w1 = group_perm[start + 2u * q + 1u];
            let pa = start + (w0 & 0xFFFFu);
            let pb = start + (w0 >> 16u);
            let pc = start + (w1 & 0xFFFFu);
            let pd = start + (w1 >> 16u);
            let cfa = loadCellFrac(pa);
            let fa = cfa.frac;
            let fb = loadFrac(pb, cfa);
            let fc = loadFrac(pc, cfa);
            let fd = loadFrac(pd, cfa);
            let l = vec3u(cfa.cell - o);
            let lbase = l.x * 71u + l.y * 9u + l.z;
            let wa = axisWeights(fa);
            let wb = axisWeights(fb);
            let wc = axisWeights(fc);
            let wd = axisWeights(fd);
            let dens = densityQuad8(lbase, wa, wb, wc, wd);
            let raw_a = vel_cmat_buf[loadSub0Pid(pa)];
            let raw_b = vel_cmat_buf[loadSub0Pid(pb)];
            let raw_c = vel_cmat_buf[loadSub0Pid(pc)];
            let raw_d = vel_cmat_buf[loadSub0Pid(pd)];
            let aff_a = particleAffine(unpackVelC(raw_a), fa, dens.x, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_b = particleAffine(unpackVelC(raw_b), fb, dens.y, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_c = particleAffine(unpackVelC(raw_c), fc, dens.z, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_d = particleAffine(unpackVelC(raw_d), fd, dens.w, inv_rest, four_dt_visc, four_dt_stiff);
            scatterQuad8(lbase, wa, aff_a, wb, aff_b, wc, aff_c, wd, aff_d);
        }
        let p_base_w = start + 2u * nq;
        for (var pi = lid; pi < np; pi += P2G2_SUB0_WG) {
            let pair = group_perm[p_base_w + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let cfa = loadCellFrac(pa);
            let fa = cfa.frac;
            let fb = loadFrac(pb, cfa);
            let l = vec3u(cfa.cell - o);
            let lbase = l.x * 71u + l.y * 9u + l.z;
            let wa = axisWeights(fa);
            let wb = axisWeights(fb);
            let dens = densityPair8(lbase, wa, wb);
            let raw_a = vel_cmat_buf[loadSub0Pid(pa)];
            let raw_b = vel_cmat_buf[loadSub0Pid(pb)];
            let aff_a = particleAffine(unpackVelC(raw_a), fa, dens.x, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_b = particleAffine(unpackVelC(raw_b), fb, dens.y, inv_rest, four_dt_visc, four_dt_stiff);
            scatterPair8(lbase, wa, aff_a, wb, aff_b);
        }
    } else {
        for (var pi = lid; pi < np_all; pi += P2G2_SUB0_WG) {
            let pair = group_perm[start + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let cfa = loadCellFrac(pa);
            let fa = cfa.frac;
            let fb = loadFrac(pb, cfa);
            let l = vec3u(cfa.cell - o);
            let lbase = l.x * 71u + l.y * 9u + l.z;
            let wa = axisWeights(fa);
            let wb = axisWeights(fb);
            let dens = densityPair8(lbase, wa, wb);
            let raw_a = vel_cmat_buf[loadSub0Pid(pa)];
            let raw_b = vel_cmat_buf[loadSub0Pid(pb)];
            let aff_a = particleAffine(unpackVelC(raw_a), fa, dens.x, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_b = particleAffine(unpackVelC(raw_b), fb, dens.y, inv_rest, four_dt_visc, four_dt_stiff);
            if (p2g2_pair_scatter) {
                scatterPair8(lbase, wa, aff_a, wb, aff_b);
            } else {
                scatter8(lbase, wa, aff_a);
                scatter8(lbase, wb, aff_b);
            }
        }
    }

    let s_base_l = 2u * np_all;
    /*END_QUAD*/
    for (var si = lid; si < ns; si += P2G2_SUB0_WG) {
        let p = loadPerm(start, s_base_l + si);
        let cf = loadCellFrac(p);
        let l = vec3u(cf.cell - o);
        let lbase = l.x * 71u + l.y * 9u + l.z;
        let w = axisWeights(cf.frac);
        let dens = density8(lbase, w);
        let data = loadVelC(loadSub0Pid(p));
        scatter8(lbase, w, particleAffine(data, cf.frac, dens, inv_rest, four_dt_visc, four_dt_stiff));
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
                            let bslot = u32(bbase) >> 9u;
                            let loc = ((ugx & 7u) << 6u) | lyz;
                            if (vx != 0) { atomicAdd(&brick_vel.bricks[bslot].vx[loc], vx); }
                            if (vy != 0) { atomicAdd(&brick_vel.bricks[bslot].vy[loc], vy); }
                            if (vz != 0) { atomicAdd(&brick_vel.bricks[bslot].vz[loc], vz); }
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
        let dx = (lid * 57u) >> 9u;
        let rem = lid - dx * 9u;
        let dy = (rem * 11u) >> 5u;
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

    {
        let bb = bin_bounds[e];
        let lx0 = max(i32((bb.x >> 20u) & 1023u) - ox + 1, 0);
        let lx1 = min(i32((bb.y >> 20u) & 1023u) - ox + 1, 7);
        let ly0 = max(i32((bb.x >> 10u) & 1023u) - oy + 1, 0);
        let ly1 = min(i32((bb.y >> 10u) & 1023u) - oy + 1, 7);
        let lz0 = max(i32(bb.x & 1023u) - oz + 1, 0);
        let lz1 = min(i32(bb.y & 1023u) - oz + 1, 7);
        if (lx0 <= lx1 && ly0 <= ly1 && lz0 <= lz1) {
            let tx0 = u32(lx0);
            let ty0 = u32(ly0);
            let tz0 = u32(lz0);
            let wx = u32(lx1 - lx0 + 3);
            let wy = u32(ly1 - ly0 + 3);
            let wz = u32(lz1 - lz0 + 3);
            let wyz = wy * wz;
            let slices = select(1u, 2u, wyz <= (P2G2_SUB1_WG >> 1u));
            if (lid < slices * wyz) {
                let half = select(0u, 1u, lid >= wyz);
                let col = lid - half * wyz;
                let dy = col / wz;
                let dz = col - dy * wz;
                let dx_mid = wx >> 1u;
                let dx_lo = select(0u, dx_mid, half == 1u);
                let dx_hi = select(wx, dx_mid, slices == 2u && half == 0u);
                let gx0 = ox + i32(tx0) - 2;
                let gy = oy + i32(ty0 + dy) - 2;
                let gz = oz + i32(tz0 + dz) - 2;
                var si = (tx0 + dx_lo) * 101u + (ty0 + dy) * 10u + (tz0 + dz);
                let yz_in = interior || (gy >= 0 && gy < box_y && gz >= 0 && gz < box_z);
                let ugy = u32(max(gy, 0));
                let ugz = u32(max(gz, 0));
                let dbyz = ((ugy >> 3u) - by0) * 3u + ((ugz >> 3u) - bz0);
                let lyz = ((ugy & 7u) << 3u) | (ugz & 7u);
                if (interior) {
                    for (var dx = dx_lo; dx < dx_hi; dx++) {
                        let ugx = u32(gx0 + i32(dx));
                        let bbase = s_bbase27[((ugx >> 3u) - bx0) * 9u + dbyz];
                        if (bbase >= 0) {
                            storeMass10(si, u32(bbase) | ((ugx & 7u) << 6u) | lyz, inv_fp);
                        } else {
                            zeroMass10(si);
                        }
                        si += 101u;
                    }
                } else {
                    for (var dx = dx_lo; dx < dx_hi; dx++) {
                        let gx = gx0 + i32(dx);
                        if (yz_in && gx >= 0 && gx < box_x) {
                            let ugx = u32(gx);
                            let bbase = s_bbase27[((ugx >> 3u) - bx0) * 9u + dbyz];
                            if (bbase >= 0) {
                                storeMass10(si, u32(bbase) | ((ugx & 7u) << 6u) | lyz, inv_fp);
                            } else {
                                zeroMass10(si);
                            }
                        } else {
                            zeroMass10(si);
                        }
                        si += 101u;
                    }
                }
            }
        }
    }
    workgroupBarrier();

    let count = end - start;
    /*RUN*/
    let n_runs = ab.x >> 22u;
    let ns = (ab.x >> 12u) & 1023u;
    let s_base_l = ab.x & 4095u;
    let n_in = s_base_l + ns;
    /*END_RUN*/
    /*QUAD*/
    let nq = ab.x >> 20u;
    let np = (ab.x >> 10u) & 1023u;
    let ns = ab.x & 1023u;
    let np_all = 2u * nq + np;
    let n_in = 2u * np_all + ns;
    /*END_QUAD*/
    let n_oob = count - n_in;
    let o = vec3i(ox, oy, oz);
    let inv_rest = P2T(1.0 / rest_density);
    let sim_dt4 = 4.0 * sim_state.sim_dt;
    let four_dt_visc = P2T(sim_dt4 * dynamic_viscosity);
    let four_dt_stiff = P2T(sim_dt4 * stiffness);

    /*RUN*/
    let n_words = (count + 1u) >> 1u;
    for (var ri = lid; ri < n_runs; ri += P2G2_SUB1_WG) {
        let word = group_perm[start + n_words + (ri >> 1u)];
        let desc = (word >> ((ri & 1u) << 4u)) & 0xFFFFu;
        scatterRun10(start, desc & 0x7FFu, (desc >> 11u) + 2u, o, inv_rest, four_dt_visc, four_dt_stiff);
    }
    /*END_RUN*/
    /*QUAD*/
    if (p2g2_quad_scatter && p2g2_pair_scatter) {
        for (var q = lid; q < nq; q += P2G2_SUB1_WG) {
            let w0 = group_perm[start + 2u * q];
            let w1 = group_perm[start + 2u * q + 1u];
            let pa = start + (w0 & 0xFFFFu);
            let pb = start + (w0 >> 16u);
            let pc = start + (w1 & 0xFFFFu);
            let pd = start + (w1 >> 16u);
            let cfa = loadCellFrac(pa);
            let fa = cfa.frac;
            let fb = loadFrac(pb, cfa);
            let fc = loadFrac(pc, cfa);
            let fd = loadFrac(pd, cfa);
            let l = vec3u(cfa.cell - o + 1);
            let lbase = l.x * 101u + l.y * 10u + l.z;
            let wa = axisWeights(fa);
            let wb = axisWeights(fb);
            let wc = axisWeights(fc);
            let wd = axisWeights(fd);
            let dens = densityQuad10(lbase, wa, wb, wc, wd);
            let raw_a = vel_cmat_buf[pa];
            let raw_b = vel_cmat_buf[pb];
            let raw_c = vel_cmat_buf[pc];
            let raw_d = vel_cmat_buf[pd];
            let aff_a = particleAffine(unpackVelC(raw_a), fa, dens.x, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_b = particleAffine(unpackVelC(raw_b), fb, dens.y, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_c = particleAffine(unpackVelC(raw_c), fc, dens.z, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_d = particleAffine(unpackVelC(raw_d), fd, dens.w, inv_rest, four_dt_visc, four_dt_stiff);
            scatterQuad10(lbase, wa, aff_a, wb, aff_b, wc, aff_c, wd, aff_d);
        }
        let p_base_w = start + 2u * nq;
        for (var pi = lid; pi < np; pi += P2G2_SUB1_WG) {
            let pair = group_perm[p_base_w + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let cfa = loadCellFrac(pa);
            let fa = cfa.frac;
            let fb = loadFrac(pb, cfa);
            let l = vec3u(cfa.cell - o + 1);
            let lbase = l.x * 101u + l.y * 10u + l.z;
            let wa = axisWeights(fa);
            let wb = axisWeights(fb);
            let dens = densityPair10(lbase, wa, wb);
            let raw_a = vel_cmat_buf[pa];
            let raw_b = vel_cmat_buf[pb];
            let aff_a = particleAffine(unpackVelC(raw_a), fa, dens.x, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_b = particleAffine(unpackVelC(raw_b), fb, dens.y, inv_rest, four_dt_visc, four_dt_stiff);
            scatterPair10(lbase, wa, aff_a, wb, aff_b);
        }
    } else {
        for (var pi = lid; pi < np_all; pi += P2G2_SUB1_WG) {
            let pair = group_perm[start + pi];
            let pa = start + (pair & 0xFFFFu);
            let pb = start + (pair >> 16u);
            let cfa = loadCellFrac(pa);
            let fa = cfa.frac;
            let fb = loadFrac(pb, cfa);
            let l = vec3u(cfa.cell - o + 1);
            let lbase = l.x * 101u + l.y * 10u + l.z;
            let wa = axisWeights(fa);
            let wb = axisWeights(fb);
            let dens = densityPair10(lbase, wa, wb);
            let raw_a = vel_cmat_buf[pa];
            let raw_b = vel_cmat_buf[pb];
            let aff_a = particleAffine(unpackVelC(raw_a), fa, dens.x, inv_rest, four_dt_visc, four_dt_stiff);
            let aff_b = particleAffine(unpackVelC(raw_b), fb, dens.y, inv_rest, four_dt_visc, four_dt_stiff);
            if (p2g2_pair_scatter) {
                scatterPair10(lbase, wa, aff_a, wb, aff_b);
            } else {
                scatter10(lbase, wa, aff_a);
                scatter10(lbase, wb, aff_b);
            }
        }
    }

    let s_base_l = 2u * np_all;
    /*END_QUAD*/
    for (var si = lid; si < ns; si += P2G2_SUB1_WG) {
        let p = loadPerm(start, s_base_l + si);
        let cf = loadCellFrac(p);
        let l = vec3u(cf.cell - o + 1);
        let lbase = l.x * 101u + l.y * 10u + l.z;
        let w = axisWeights(cf.frac);
        let dens = density10(lbase, w);
        let data = loadVelC(p);
        scatter10(lbase, w, particleAffine(data, cf.frac, dens, inv_rest, four_dt_visc, four_dt_stiff));
    }

    if (n_oob > 0u) {
        for (var oi = lid; oi < n_oob; oi += P2G2_SUB1_WG) {
            let p = loadPerm(start, n_in + oi);
            p2gGlobal(loadPos(p), loadVelC(p), inv_fp, inv_rest, four_dt_visc, four_dt_stiff);
        }
    }

    workgroupBarrier();

    {
        let bb = bin_bounds[e];
        let lx0 = max(i32((bb.x >> 20u) & 1023u) - ox + 1, 0);
        let lx1 = min(i32((bb.y >> 20u) & 1023u) - ox + 1, 7);
        let ly0 = max(i32((bb.x >> 10u) & 1023u) - oy + 1, 0);
        let ly1 = min(i32((bb.y >> 10u) & 1023u) - oy + 1, 7);
        let lz0 = max(i32(bb.x & 1023u) - oz + 1, 0);
        let lz1 = min(i32(bb.y & 1023u) - oz + 1, 7);
        if (lx0 <= lx1 && ly0 <= ly1 && lz0 <= lz1) {
            let tx0 = u32(lx0);
            let ty0 = u32(ly0);
            let tz0 = u32(lz0);
            let wx = u32(lx1 - lx0 + 3);
            let wy = u32(ly1 - ly0 + 3);
            let wz = u32(lz1 - lz0 + 3);
            let wyz = wy * wz;
            let slices = select(1u, 2u, wyz <= (P2G2_SUB1_WG >> 1u));
            if (lid < slices * wyz) {
                let half = select(0u, 1u, lid >= wyz);
                let col = lid - half * wyz;
                let dy = col / wz;
                let dz = col - dy * wz;
                let dx_mid = wx >> 1u;
                let dx_lo = select(0u, dx_mid, half == 1u);
                let dx_hi = select(wx, dx_mid, slices == 2u && half == 0u);
                let gx0 = ox + i32(tx0) - 2;
                let gy = oy + i32(ty0 + dy) - 2;
                let gz = oz + i32(tz0 + dz) - 2;
                let yz_in = interior || (gy >= 0 && gy < box_y && gz >= 0 && gz < box_z);
                let ugy = u32(max(gy, 0));
                let ugz = u32(max(gz, 0));
                let dbyz = ((ugy >> 3u) - by0) * 3u + ((ugz >> 3u) - bz0);
                let lyz = ((ugy & 7u) << 3u) | (ugz & 7u);
                var si = (tx0 + dx_lo) * 101u + (ty0 + dy) * 10u + (tz0 + dz);
                for (var dx = dx_lo; dx < dx_hi; dx++) {
                    if (loadMass10(si) > 0.0) {
                        let vx = atomicLoad(&s_vx10[si]);
                        let vy = atomicLoad(&s_vy10[si]);
                        let vz = atomicLoad(&s_vz10[si]);
                        if ((vx | vy | vz) != 0) {
                            let gx = gx0 + i32(dx);
                            if (interior || (yz_in && gx >= 0 && gx < box_x)) {
                                let ugx = u32(gx);
                                let bbase = s_bbase27[((ugx >> 3u) - bx0) * 9u + dbyz];
                                if (bbase >= 0) {
                                    let bslot = u32(bbase) >> 9u;
                                    let loc = ((ugx & 7u) << 6u) | lyz;
                                    if (vx != 0) { atomicAdd(&brick_vel.bricks[bslot].vx[loc], vx); }
                                    if (vy != 0) { atomicAdd(&brick_vel.bricks[bslot].vy[loc], vy); }
                                    if (vz != 0) { atomicAdd(&brick_vel.bricks[bslot].vz[loc], vz); }
                                }
                            }
                        }
                    }
                    si += 101u;
                }
            }
        }
    }
}
