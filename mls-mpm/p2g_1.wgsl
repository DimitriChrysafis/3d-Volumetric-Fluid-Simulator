struct BrickMassP2G1 {
    map: array<i32, 35964>,
    bricks: array<u32, 24576>,
    hdr: array<u32, 4>,
    cells: array<atomic<i32>>,
}

override fixed_point_multiplier: f32 = 1048576.0;
override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_x: u32 = 29u;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;

/*POS_DECL*/@group(0) @binding(0) var<storage, read> pos_buf: array<vec2<u32>>;/*END_POS_DECL*/
@group(0) @binding(1) var<storage, read_write> brick_mass: BrickMassP2G1;
@group(0) @binding(4) var<storage, read_write> active_bins: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> group_perm: array<u32>;
@group(0) @binding(6) var<uniform> b6_indirect: vec4<u32>;

const P2G1_WG: u32 = /*P2G1_WG*/256u/*END_P2G1_WG*/;
const P2G1_SPARSE: u32 = /*P2G1_SPARSE*/0u/*END_P2G1_SPARSE*/;

alias P1T = /*P2G1_T*/f32/*END_P2G1_T*/;
alias P1V3 = vec3<P1T>;

/*P2G1_SUB0*/
var<workgroup> s_mass8: array<atomic<i32>, 568>;
var<workgroup> s_base8: array<u32, 216>;
var<workgroup> s_bbase8: array<i32, 8>;
/*END_P2G1_SUB0*/
/*P2G1_SUB1*/
var<workgroup> s_mass10: array<atomic<i32>, 1010>;
var<workgroup> s_base10: array<u32, 512>;
var<workgroup> s_bbase27: array<i32, 27>;
/*END_P2G1_SUB1*/
/*P2G1_PERM*/
var<workgroup> s_perm: array<u32, /*P2G1_MAX_CHUNK*/2048/*END_P2G1_MAX_CHUNK*/>;
fn permStore(slot: u32, p: u32, start: u32) { s_perm[slot] = p; }
fn permLoad(idx: u32, start: u32) -> u32 { return s_perm[idx]; }
fn permLoad2(idx: u32, start: u32) -> vec2u { return vec2u(s_perm[idx], s_perm[idx + 1u]); }
fn permFlush(start: u32, count: u32, n_words: u32, lid: u32) {
    for (var i = lid; i < n_words; i += P2G1_WG) {
        let a = s_perm[2u * i] - start;
        let has_b = (2u * i + 1u) < count;
        let b = select(0u, s_perm[2u * i + 1u] - start, has_b);
        group_perm[start + i] = a | (b << 16u);
    }
}
/*END_P2G1_PERM*/
var<workgroup> s_qps: u32;
var<workgroup> s_out: atomic<u32>;
/*P2G1_SG_DECL*//*END_P2G1_SG_DECL*/

struct AxisW {
    x: P1V3,
    y: P1V3,
    z: P1V3,
}

fn axisWeights(d: P1V3) -> AxisW {
    let dm = P1T(0.5) - d;
    let dp = P1T(0.5) + d;
    let w0 = P1T(0.5) * dm * dm;
    let w1 = P1T(0.75) - d * d;
    let w2 = P1T(0.5) * dp * dp;
    return AxisW(P1V3(w0.x, w1.x, w2.x), P1V3(w0.y, w1.y, w2.y), P1V3(w0.z, w1.z, w2.z));
}

/*POS_PACK_FNS*//*END_POS_PACK_FNS*/

struct PosCD {
    cell: vec3i,
    d: P1V3,
}

/*POS_FNS*/
fn loadCell(p: u32) -> vec3i { return vec3i(unpackQ(pos_buf[p]) >> vec3<u32>(10u)); }
fn loadCD(p: u32) -> PosCD {
    let q = unpackQ(pos_buf[p]);
    return PosCD(vec3i(q >> vec3<u32>(10u)), P1V3(vec3f(q & vec3<u32>(1023u)) * (1.0 / 1024.0) - 0.5));
}
fn loadD(p: u32) -> P1V3 {
    return P1V3(vec3f(unpackQ(pos_buf[p]) & vec3<u32>(1023u)) * (1.0 / 1024.0) - 0.5);
}
fn loadRunD(p: u32, c05: vec3f) -> vec3f {
    return vec3f(unpackQ(pos_buf[p]) & vec3u(1023u)) * (1.0 / 1024.0) - 0.5;
}
/*END_POS_FNS*/

/*P2G1_SUB0*/
fn cellKey8(cell: vec3i, o: vec3i) -> u32 {
    let l = vec3u(cell - o);
    return select(255u, (l.x * 6u + l.y) * 6u + l.z, all(l < vec3u(6u)));
}
/*END_P2G1_SUB0*/

/*P2G1_SUB1*/
fn cellKey10(cell: vec3i, o: vec3i) -> u32 {
    let l = vec3u(cell - o + 1);
    return select(512u, (l.x << 6u) | (l.y << 3u) | l.z, all(l < vec3u(8u)));
}
/*END_P2G1_SUB1*/

/*RUN*/
const RUN_SHIFT = /*RUN_SHIFT*/4u/*END_RUN_SHIFT*/;
const RUN_MAX = 1u << RUN_SHIFT;
const RUN_MASK = RUN_MAX - 1u;
const RUN_WORDS = 329u;
var<workgroup> s_runs: array<atomic<u32>, RUN_WORDS>;

fn runCounts(c: u32) -> u32 {
    let rp = select(0u, c, c >= 2u);
    let nr = (rp + RUN_MASK) >> RUN_SHIFT;
    return (nr << 22u) | (u32(c == 1u) << 12u) | rp;
}

/*RUN_SCAN*/
fn scanRuns(lid: u32, value: u32) -> vec2u {
    s_perm[lid] = value;
    workgroupBarrier();
    if (lid < 16u) {
        let base = lid << 4u;
        var acc = 0u;
        for (var j = 0u; j < 16u; j++) {
            let v = s_perm[base + j];
            s_perm[base + j] = acc;
            acc += v;
        }
        s_perm[256u + lid] = acc;
    }
    workgroupBarrier();
    if (lid == 0u) {
        var acc = 0u;
        for (var j = 256u; j < 272u; j++) {
            let v = s_perm[j];
            s_perm[j] = acc;
            acc += v;
        }
        s_qps = acc;
    }
    workgroupBarrier();
    return vec2u(s_perm[lid] + s_perm[256u + (lid >> 4u)], s_qps);
}
/*END_RUN_SCAN*/

fn emitRuns(c: u32, prefix: u32, n_run_p: u32) -> u32 {
    if (c < 2u) { return n_run_p + ((prefix >> 12u) & 1023u); }
    let base = prefix & 4095u;
    var idx = prefix >> 22u;
    var offset = 0u;
    loop {
        let left = c - offset;
        let len = select(min(left, RUN_MAX), RUN_MAX - 1u, left == RUN_MAX + 1u);
        let desc = ((base + offset) & 0x7FFu) | ((len - 2u) << 11u);
        atomicOr(&s_runs[idx >> 1u], desc << ((idx & 1u) << 4u));
        offset += len;
        if (offset == c) { break; }
        idx++;
    }
    return base;
}

fn storeRuns(dst: u32, lid: u32, n_runs: u32) {
    for (var i = lid; i < ((n_runs + 1u) >> 1u); i += 256u) {
        group_perm[dst + i] = atomicLoad(&s_runs[i]);
    }
}
/*END_RUN*/

/*QUAD*/
fn quadSlot(old: u32, b: u32, nq: u32, np: u32) -> u32 {
    let r = old & 0xFFFFu;
    let rem = old >> 16u;
    let has_s = rem & 1u;
    let q_slot = 4u * (b >> 20u) + (r - rem);
    let p_slot = 4u * nq + 2u * ((b >> 10u) & 1023u) + (r - has_s);
    let s_slot = 4u * nq + 2u * np + (b & 1023u);
    return select(select(q_slot, p_slot, r < rem), s_slot, r < has_s);
}

/*END_QUAD*/

/*P2G1_F2I*/fn f2i(x: f32) -> i32 { return i32(x); }/*END_P2G1_F2I*/
/*P2G1_SCALE*/
fn scaleZ(z: P1V3) -> P1V3 { return z * fixed_point_multiplier; }
fn f2iS(x: P1T) -> i32 { return f2i(x); }
fn toF32Scaled(k: P1V3) -> vec3f { return k; }
/*END_P2G1_SCALE*/

/*P2G1_SUB0*/
fn massRow8(row: u32, k: P1V3) {
    atomicAdd(&s_mass8[row], f2iS(k.x));
    atomicAdd(&s_mass8[row + 1u], f2iS(k.y));
    atomicAdd(&s_mass8[row + 2u], f2iS(k.z));
}
/*END_P2G1_SUB0*/

/*P2G1_SUB1*/
fn massRow10(row: u32, k: P1V3) {
    atomicAdd(&s_mass10[row], f2iS(k.x));
    atomicAdd(&s_mass10[row + 1u], f2iS(k.y));
    atomicAdd(&s_mass10[row + 2u], f2iS(k.z));
}
/*END_P2G1_SUB1*/

fn massRowGlobal(gx: i32, gy: i32, gz0: i32, k: vec3f) {
    if (gx < 0 || gx >= box_x || gy < 0 || gy >= box_y) { return; }
    let bxy = ((u32(gx) >> 3u) * blocks_y + (u32(gy) >> 3u)) * blocks_z;
    let lxy = ((u32(gx) & 7u) << 6u) | ((u32(gy) & 7u) << 3u);
    for (var dz = 0; dz < 3; dz++) {
        let gz = gz0 + dz;
        if (gz >= 0 && gz < box_z) {
            let s1 = brick_mass.map[bxy + (u32(gz) >> 3u)];
            if (s1 > 0) {
                let ci = ((u32(s1) - 1u) << 9u) | lxy | (u32(gz) & 7u);
                atomicAdd(&brick_mass.cells[ci], f2i(k[dz]));
            }
        }
    }
}

/*P2G1_SUB0*/
fn massSingle8(lbase: u32, w: AxisW) {
    let wz = scaleZ(w.z);
    let x0 = w.y * w.x.x;
    massRow8(lbase, wz * x0.x);
    massRow8(lbase + 9u, wz * x0.y);
    massRow8(lbase + 18u, wz * x0.z);
    let x1 = w.y * w.x.y;
    massRow8(lbase + 71u, wz * x1.x);
    massRow8(lbase + 80u, wz * x1.y);
    massRow8(lbase + 89u, wz * x1.z);
    let x2 = w.y * w.x.z;
    massRow8(lbase + 142u, wz * x2.x);
    massRow8(lbase + 151u, wz * x2.y);
    massRow8(lbase + 160u, wz * x2.z);
}

/*QUAD*/
fn massPair8(lbase: u32, wa: AxisW, wb: AxisW) {
    let za = scaleZ(wa.z);
    let zb = scaleZ(wb.z);
    let a0 = wa.y * wa.x.x; let b0 = wb.y * wb.x.x;
    massRow8(lbase, za * a0.x + zb * b0.x);
    massRow8(lbase + 9u, za * a0.y + zb * b0.y);
    massRow8(lbase + 18u, za * a0.z + zb * b0.z);
    let a1 = wa.y * wa.x.y; let b1 = wb.y * wb.x.y;
    massRow8(lbase + 71u, za * a1.x + zb * b1.x);
    massRow8(lbase + 80u, za * a1.y + zb * b1.y);
    massRow8(lbase + 89u, za * a1.z + zb * b1.z);
    let a2 = wa.y * wa.x.z; let b2 = wb.y * wb.x.z;
    massRow8(lbase + 142u, za * a2.x + zb * b2.x);
    massRow8(lbase + 151u, za * a2.y + zb * b2.y);
    massRow8(lbase + 160u, za * a2.z + zb * b2.z);
}

fn massQuad8(lbase: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) {
    let za = scaleZ(wa.z);
    let zb = scaleZ(wb.z);
    let zc = scaleZ(wc.z);
    let zd = scaleZ(wd.z);
    let a0 = wa.y * wa.x.x; let b0 = wb.y * wb.x.x; let c0 = wc.y * wc.x.x; let d0 = wd.y * wd.x.x;
    massRow8(lbase, za * a0.x + zb * b0.x + zc * c0.x + zd * d0.x);
    massRow8(lbase + 9u, za * a0.y + zb * b0.y + zc * c0.y + zd * d0.y);
    massRow8(lbase + 18u, za * a0.z + zb * b0.z + zc * c0.z + zd * d0.z);
    let a1 = wa.y * wa.x.y; let b1 = wb.y * wb.x.y; let c1 = wc.y * wc.x.y; let d1 = wd.y * wd.x.y;
    massRow8(lbase + 71u, za * a1.x + zb * b1.x + zc * c1.x + zd * d1.x);
    massRow8(lbase + 80u, za * a1.y + zb * b1.y + zc * c1.y + zd * d1.y);
    massRow8(lbase + 89u, za * a1.z + zb * b1.z + zc * c1.z + zd * d1.z);
    let a2 = wa.y * wa.x.z; let b2 = wb.y * wb.x.z; let c2 = wc.y * wc.x.z; let d2 = wd.y * wd.x.z;
    massRow8(lbase + 142u, za * a2.x + zb * b2.x + zc * c2.x + zd * d2.x);
    massRow8(lbase + 151u, za * a2.y + zb * b2.y + zc * c2.y + zd * d2.y);
    massRow8(lbase + 160u, za * a2.z + zb * b2.z + zc * c2.z + zd * d2.z);
}

/*END_QUAD*/
/*END_P2G1_SUB0*/

/*P2G1_SUB1*/
fn massSingle10(lbase: u32, w: AxisW) {
    let wz = scaleZ(w.z);
    let x0 = w.y * w.x.x;
    massRow10(lbase, wz * x0.x);
    massRow10(lbase + 10u, wz * x0.y);
    massRow10(lbase + 20u, wz * x0.z);
    let x1 = w.y * w.x.y;
    massRow10(lbase + 101u, wz * x1.x);
    massRow10(lbase + 111u, wz * x1.y);
    massRow10(lbase + 121u, wz * x1.z);
    let x2 = w.y * w.x.z;
    massRow10(lbase + 202u, wz * x2.x);
    massRow10(lbase + 212u, wz * x2.y);
    massRow10(lbase + 222u, wz * x2.z);
}

/*QUAD*/
fn massPair10(lbase: u32, wa: AxisW, wb: AxisW) {
    let za = scaleZ(wa.z);
    let zb = scaleZ(wb.z);
    let a0 = wa.y * wa.x.x; let b0 = wb.y * wb.x.x;
    massRow10(lbase, za * a0.x + zb * b0.x);
    massRow10(lbase + 10u, za * a0.y + zb * b0.y);
    massRow10(lbase + 20u, za * a0.z + zb * b0.z);
    let a1 = wa.y * wa.x.y; let b1 = wb.y * wb.x.y;
    massRow10(lbase + 101u, za * a1.x + zb * b1.x);
    massRow10(lbase + 111u, za * a1.y + zb * b1.y);
    massRow10(lbase + 121u, za * a1.z + zb * b1.z);
    let a2 = wa.y * wa.x.z; let b2 = wb.y * wb.x.z;
    massRow10(lbase + 202u, za * a2.x + zb * b2.x);
    massRow10(lbase + 212u, za * a2.y + zb * b2.y);
    massRow10(lbase + 222u, za * a2.z + zb * b2.z);
}

fn massQuad10(lbase: u32, wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) {
    let za = scaleZ(wa.z);
    let zb = scaleZ(wb.z);
    let zc = scaleZ(wc.z);
    let zd = scaleZ(wd.z);
    let a0 = wa.y * wa.x.x; let b0 = wb.y * wb.x.x; let c0 = wc.y * wc.x.x; let d0 = wd.y * wd.x.x;
    massRow10(lbase, za * a0.x + zb * b0.x + zc * c0.x + zd * d0.x);
    massRow10(lbase + 10u, za * a0.y + zb * b0.y + zc * c0.y + zd * d0.y);
    massRow10(lbase + 20u, za * a0.z + zb * b0.z + zc * c0.z + zd * d0.z);
    let a1 = wa.y * wa.x.y; let b1 = wb.y * wb.x.y; let c1 = wc.y * wc.x.y; let d1 = wd.y * wd.x.y;
    massRow10(lbase + 101u, za * a1.x + zb * b1.x + zc * c1.x + zd * d1.x);
    massRow10(lbase + 111u, za * a1.y + zb * b1.y + zc * c1.y + zd * d1.y);
    massRow10(lbase + 121u, za * a1.z + zb * b1.z + zc * c1.z + zd * d1.z);
    let a2 = wa.y * wa.x.z; let b2 = wb.y * wb.x.z; let c2 = wc.y * wc.x.z; let d2 = wd.y * wd.x.z;
    massRow10(lbase + 202u, za * a2.x + zb * b2.x + zc * c2.x + zd * d2.x);
    massRow10(lbase + 212u, za * a2.y + zb * b2.y + zc * c2.y + zd * d2.y);
    massRow10(lbase + 222u, za * a2.z + zb * b2.z + zc * c2.z + zd * d2.z);
}

/*END_QUAD*/
/*END_P2G1_SUB1*/

/*RUN*/
struct RunMass {
    row00: vec3f,
    row01: vec3f,
    row02: vec3f,
    row10: vec3f,
    row11: vec3f,
    row12: vec3f,
    row20: vec3f,
    row21: vec3f,
    row22: vec3f,
}

fn massRun(r_start: u32, r_len: u32, cell: vec3i) -> RunMass {
    let c05 = vec3f(cell) + 0.5;
    var m000 = 0.0f; var m001 = 0.0f; var m002 = 0.0f;
    var m010 = 0.0f; var m011 = 0.0f; var m012 = 0.0f;
    var m020 = 0.0f; var m021 = 0.0f; var m022 = 0.0f;
    var m100 = 0.0f; var m101 = 0.0f; var m102 = 0.0f;
    var m110 = 0.0f; var m111 = 0.0f; var m112 = 0.0f;
    var m120 = 0.0f; var m121 = 0.0f; var m122 = 0.0f;
    var m200 = 0.0f; var m201 = 0.0f; var m202 = 0.0f;
    var m210 = 0.0f; var m211 = 0.0f; var m212 = 0.0f;
    var m220 = 0.0f; var m221 = 0.0f; var m222 = 0.0f;
    for (var k = 0u; k < r_len; k++) {
        let w = axisWeights(P1V3(loadRunD(s_perm[r_start + k], c05)));
        let wx = vec3f(w.x);
        let wy = vec3f(w.y);
        let wz = vec3f(scaleZ(w.z));
        let k00 = wz * (wx.x * wy.x);
        m000 += k00.x; m001 += k00.y; m002 += k00.z;
        let k01 = wz * (wx.x * wy.y);
        m010 += k01.x; m011 += k01.y; m012 += k01.z;
        let k02 = wz * (wx.x * wy.z);
        m020 += k02.x; m021 += k02.y; m022 += k02.z;
        let k10 = wz * (wx.y * wy.x);
        m100 += k10.x; m101 += k10.y; m102 += k10.z;
        let k11 = wz * (wx.y * wy.y);
        m110 += k11.x; m111 += k11.y; m112 += k11.z;
        let k12 = wz * (wx.y * wy.z);
        m120 += k12.x; m121 += k12.y; m122 += k12.z;
        let k20 = wz * (wx.z * wy.x);
        m200 += k20.x; m201 += k20.y; m202 += k20.z;
        let k21 = wz * (wx.z * wy.y);
        m210 += k21.x; m211 += k21.y; m212 += k21.z;
        let k22 = wz * (wx.z * wy.z);
        m220 += k22.x; m221 += k22.y; m222 += k22.z;
    }
    return RunMass(
        vec3f(m000, m001, m002),
        vec3f(m010, m011, m012),
        vec3f(m020, m021, m022),
        vec3f(m100, m101, m102),
        vec3f(m110, m111, m112),
        vec3f(m120, m121, m122),
        vec3f(m200, m201, m202),
        vec3f(m210, m211, m212),
        vec3f(m220, m221, m222),
    );
}
/*END_RUN*/

fn massGlobal(c: vec3i, w: AxisW) {
    let wz = scaleZ(w.z);
    let gz0 = c.z - 1;
    for (var dx = 0; dx < 3; dx++) {
        let wxy = w.y * select(select(w.x.x, w.x.y, dx == 1), w.x.z, dx == 2);
        let gx = c.x + dx - 1;
        massRowGlobal(gx, c.y - 1, gz0, toF32Scaled(wz * wxy.x));
        massRowGlobal(gx, c.y,     gz0, toF32Scaled(wz * wxy.y));
        massRowGlobal(gx, c.y + 1, gz0, toF32Scaled(wz * wxy.z));
    }
}

/*P2G1_SUB0*/
@compute @workgroup_size(/*P2G1_WG*/256/*END_P2G1_WG*/)
fn p2g_1_sub0(
    @builtin(workgroup_id) wg: vec3<u32>,
    /*P2G1_LID_PARAMS*/@builtin(local_invocation_id) lid_v: vec3<u32>,/*END_P2G1_LID_PARAMS*/
) {
    let e = wg.x + wg.y * 32768u;
    if (e >= b6_indirect.w) { return; }
    /*P2G1_LID_INIT*/let lid = lid_v.x;/*END_P2G1_LID_INIT*/
    let ab = active_bins[e];
    let start = ab.y;
    let end = ab.z;
    let orig = ab.w;
    let ox = i32(orig >> 20u);
    let oy = i32((orig >> 10u) & 1023u);
    let oz = i32(orig & 1023u);
    let o = vec3i(ox, oy, oz);
    let count = end - start;

    /*P2G1_SUB0_SPARSE*/
    if (lid == 0u) { s_qps = u32(count <= P2G1_SPARSE); }
    if (workgroupUniformLoad(&s_qps) != 0u) {
        if (lid == 0u) {
            /*QUAD*/active_bins[e].x = count;/*END_QUAD*/
            /*RUN*/active_bins[e].x = count << 12u;/*END_RUN*/
        }
        let n_words = (count + 1u) >> 1u;
        if (lid < n_words) {
            group_perm[start + lid] = (2u * lid) | ((2u * lid + 1u) << 16u);
        }
        if (lid < count) {
            let cs = loadCD(start + lid);
            massGlobal(cs.cell, axisWeights(cs.d));
        }
        return;
    }
    /*END_P2G1_SUB0_SPARSE*/

    /*P2G1_SUB0_KEYS_DECL*/
    var keys0 = 0u;
    var keys1 = 0u;
    /*END_P2G1_SUB0_KEYS_DECL*/
    var it = 0u;
    for (var p = start + lid; p < end; p += P2G1_WG) {
        let key = cellKey8(loadCell(p), o);
        if (key < 216u) {
            atomicAdd(&s_mass8[key], 1);
        }
        /*P2G1_SUB0_KEYS_PACK*/
        if (it < 4u) {
            keys0 |= key << (it << 3u);
        } else {
            keys1 |= key << ((it - 4u) << 3u);
        }
        /*END_P2G1_SUB0_KEYS_PACK*/
        it += 1u;
    }
    workgroupBarrier();

    /*RUN*/
    var c = 0u;
    if (lid < 216u) { c = u32(atomicLoad(&s_mass8[lid])); }
    let value = runCounts(c);
    let scan = scanRuns(/*RUN_ARGS*/lid/*END_RUN_ARGS*/, value);
    let n_runs = scan.y >> 22u;
    let ns = (scan.y >> 12u) & 1023u;
    let s_base_l = scan.y & 4095u;
    let n_in = s_base_l + ns;
    if (lid == 0u) { active_bins[e].x = scan.y; }
    if (lid < 216u) {
        s_base8[lid] = emitRuns(c, scan.x, s_base_l);
        atomicStore(&s_mass8[lid], 0);
    }
    workgroupBarrier();
    /*END_RUN*/
    /*QUAD*/
    /*P2G1_SUB0_SCAN*/
    let k4 = 4u * lid;
    var c = vec4<u32>(0u);
    if (lid < 64u) {
        if (lid < 54u) {
            c = vec4<u32>(u32(atomicLoad(&s_mass8[k4])), u32(atomicLoad(&s_mass8[k4 + 1u])),
                          u32(atomicLoad(&s_mass8[k4 + 2u])), u32(atomicLoad(&s_mass8[k4 + 3u])));
        }
        let q = c >> vec4<u32>(2u);
        let p = (c >> vec4<u32>(1u)) & vec4<u32>(1u);
        let s = c & vec4<u32>(1u);
        let qps = ((q.x + q.y + q.z + q.w) << 20u) | ((p.x + p.y + p.z + p.w) << 10u) | (s.x + s.y + s.z + s.w);
        atomicStore(&s_mass8[256u + lid], i32(qps));
    }
    workgroupBarrier();

    if (lid < 8u) {
        let b = 256u + 8u * lid;
        var acc = 0u;
        for (var j = 0u; j < 8u; j++) {
            let v = u32(atomicLoad(&s_mass8[b + j]));
            atomicStore(&s_mass8[b + j], i32(acc));
            acc += v;
        }
        atomicStore(&s_mass8[320u + lid], i32(acc));
    }
    workgroupBarrier();

    if (lid == 0u) {
        var acc = 0u;
        for (var j = 0u; j < 8u; j++) {
            let v = u32(atomicLoad(&s_mass8[320u + j]));
            atomicStore(&s_mass8[320u + j], i32(acc));
            acc += v;
        }
        s_qps = acc;
        active_bins[e].x = acc;
        atomicStore(&s_out, 0u);
    }
    workgroupBarrier();

    if (lid < 54u) {
        let base_qps = u32(atomicLoad(&s_mass8[320u + (lid >> 3u)])) + u32(atomicLoad(&s_mass8[256u + lid]));
        var qb = base_qps >> 20u;
        var pb = (base_qps >> 10u) & 1023u;
        var sb = base_qps & 1023u;
        for (var j = 0u; j < 4u; j++) {
            let cj = c[j];
            s_base8[k4 + j] = (qb << 20u) | (pb << 10u) | sb;
            atomicStore(&s_mass8[k4 + j], i32((cj & 3u) << 16u));
            qb += cj >> 2u;
            pb += (cj >> 1u) & 1u;
            sb += cj & 1u;
        }
    }
    workgroupBarrier();

    let wg_qps = s_qps;
    /*END_P2G1_SUB0_SCAN*/
    let nq = wg_qps >> 20u;
    let np = (wg_qps >> 10u) & 1023u;
    let ns = wg_qps & 1023u;
    let n_in = 4u * nq + 2u * np + ns;
    /*END_QUAD*/
    it = 0u;
    for (var p = start + lid; p < end; p += P2G1_WG) {
        var key: u32;
        /*P2G1_SUB0_KEYS_UNPACK*/
        if (it < 4u) {
            key = (keys0 >> (it << 3u)) & 255u;
        } else {
            key = (keys1 >> ((it - 4u) << 3u)) & 255u;
        }
        /*END_P2G1_SUB0_KEYS_UNPACK*/
        it += 1u;
        var slot: u32;
        if (key < 216u) {
            /*RUN*/slot = s_base8[key] + u32(atomicAdd(&s_mass8[key], 1));/*END_RUN*/
            /*QUAD*/slot = quadSlot(u32(atomicAdd(&s_mass8[key], 1)), s_base8[key], nq, np);/*END_QUAD*/
        } else {
            slot = n_in + atomicAdd(&s_out, 1u);
        }
        permStore(slot, p, start);
    }
    workgroupBarrier();

    for (var i = lid; i < /*P2G1_SUB0_CLEAR*/328u/*END_P2G1_SUB0_CLEAR*/; i += P2G1_WG) {
        atomicStore(&s_mass8[i], 0);
    }
    let n_words = (count + 1u) >> 1u;
    permFlush(start, count, n_words, lid);
    /*RUN*/storeRuns(start + n_words, lid, n_runs);/*END_RUN*/
    workgroupBarrier();

    /*RUN*/
    for (var ri = lid; ri < n_runs; ri += P2G1_WG) {
        let word = atomicLoad(&s_runs[ri >> 1u]);
        let desc = (word >> ((ri & 1u) << 4u)) & 0xFFFFu;
        let r_start = desc & 0x7FFu;
        let cell = loadCell(s_perm[r_start]);
        let l = vec3u(cell - o);
        let lbase = l.x * 71u + l.y * 9u + l.z;
        let m = massRun(r_start, (desc >> 11u) + 2u, cell);
        massRow8(lbase + 0u, P1V3(m.row00));
        massRow8(lbase + 9u, P1V3(m.row01));
        massRow8(lbase + 18u, P1V3(m.row02));
        massRow8(lbase + 71u, P1V3(m.row10));
        massRow8(lbase + 80u, P1V3(m.row11));
        massRow8(lbase + 89u, P1V3(m.row12));
        massRow8(lbase + 142u, P1V3(m.row20));
        massRow8(lbase + 151u, P1V3(m.row21));
        massRow8(lbase + 160u, P1V3(m.row22));
    }
    /*END_RUN*/
    /*QUAD*/
    for (var qi = lid; qi < nq; qi += P2G1_WG) {
        let gq = 4u * qi;
        let p01 = permLoad2(gq, start);
        let p23 = permLoad2(gq + 2u, start);
        let ca = loadCD(p01.x);
        let l = vec3u(ca.cell - o);
        massQuad8(l.x * 71u + l.y * 9u + l.z, axisWeights(ca.d), axisWeights(loadD(p01.y)), axisWeights(loadD(p23.x)), axisWeights(loadD(p23.y)));
    }
    let p_base_l = 4u * nq;
    for (var pi = lid; pi < np; pi += P2G1_WG) {
        let p01 = permLoad2(p_base_l + 2u * pi, start);
        let ca = loadCD(p01.x);
        let l = vec3u(ca.cell - o);
        massPair8(l.x * 71u + l.y * 9u + l.z, axisWeights(ca.d), axisWeights(loadD(p01.y)));
    }
    let s_base_l = p_base_l + 2u * np;
    /*END_QUAD*/
    for (var si = lid; si < ns; si += P2G1_WG) {
        let cs = loadCD(permLoad(s_base_l + si, start));
        let l = vec3u(cs.cell - o);
        massSingle8(l.x * 71u + l.y * 9u + l.z, axisWeights(cs.d));
    }
    let n_oob = count - n_in;
    if (n_oob > 0u) {
        for (var oi = lid; oi < n_oob; oi += P2G1_WG) {
            let cs = loadCD(permLoad(n_in + oi, start));
            massGlobal(cs.cell, axisWeights(cs.d));
        }
    }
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

    let interior = ox >= 1 && ox + 6 < box_x && oy >= 1 && oy + 6 < box_y && oz >= 1 && oz + 6 < box_z;

    for (var i = lid; i < 512u; i += P2G1_WG) {
        let tx = i >> 6u;
        let ty = (i >> 3u) & 7u;
        let tz = i & 7u;
        let si = tx * 71u + ty * 9u + tz;
        let m = atomicLoad(&s_mass8[si]);
        if (m != 0) {
            let gx = ox + i32(tx) - 1;
            let gy = oy + i32(ty) - 1;
            let gz = oz + i32(tz) - 1;
            if (interior || (gx >= 0 && gx < box_x && gy >= 0 && gy < box_y && gz >= 0 && gz < box_z)) {
                let ob = (((u32(gx) >> 3u) - bx0) << 2u) | (((u32(gy) >> 3u) - by0) << 1u) | ((u32(gz) >> 3u) - bz0);
                let bbase = s_bbase8[ob];
                if (bbase >= 0) {
                    let loc = ((u32(gx) & 7u) << 6u) | ((u32(gy) & 7u) << 3u) | (u32(gz) & 7u);
                    atomicAdd(&brick_mass.cells[u32(bbase) | loc], m);
                }
            }
        }
    }
}
/*END_P2G1_SUB0*/

/*P2G1_SUB1*/
@compute @workgroup_size(/*P2G1_WG*/256/*END_P2G1_WG*/)
fn p2g_1_sub1(
    @builtin(workgroup_id) wg: vec3<u32>,
    /*P2G1_LID_PARAMS*/@builtin(local_invocation_id) lid_v: vec3<u32>,/*END_P2G1_LID_PARAMS*/
) {
    let e = wg.x + wg.y * 32768u;
    if (e >= b6_indirect.w) { return; }
    /*P2G1_LID_INIT*/let lid = lid_v.x;/*END_P2G1_LID_INIT*/
    let ab = active_bins[e];
    let start = ab.y;
    let end = ab.z;
    let orig = ab.w;
    let ox = i32(orig >> 20u);
    let oy = i32((orig >> 10u) & 1023u);
    let oz = i32(orig & 1023u);
    let o = vec3i(ox, oy, oz);
    let count = end - start;

    /*P2G1_SUB1_SPARSE*/
    if (lid == 0u) { s_qps = u32(count <= P2G1_SPARSE); }
    if (workgroupUniformLoad(&s_qps) != 0u) {
        if (lid == 0u) { active_bins[e].x = 0u; }
        let n_words = (count + 1u) >> 1u;
        if (lid < n_words) {
            group_perm[start + lid] = (2u * lid) | ((2u * lid + 1u) << 16u);
        }
        if (lid < count) {
            let cs = loadCD(start + lid);
            massGlobal(cs.cell, axisWeights(cs.d));
        }
        return;
    }
    /*END_P2G1_SUB1_SPARSE*/

    /*P2G1_SUB1_KEYS_DECL*/
    var keys0 = 0u;
    var keys1 = 0u;
    var keys2 = 0u;
    /*END_P2G1_SUB1_KEYS_DECL*/
    var it = 0u;
    for (var p = start + lid; p < end; p += P2G1_WG) {
        let key = cellKey10(loadCell(p), o);
        if (key < 512u) {
            atomicAdd(&s_mass10[key], 1);
        }
        /*P2G1_SUB1_KEYS_PACK*/
        if (it < 3u) {
            keys0 |= key << (it * 10u);
        } else if (it < 6u) {
            keys1 |= key << ((it - 3u) * 10u);
        } else {
            keys2 |= key << ((it - 6u) * 10u);
        }
        /*END_P2G1_SUB1_KEYS_PACK*/
        it += 1u;
    }
    workgroupBarrier();

    /*RUN*/
    let k2 = lid << 1u;
    let c0 = u32(atomicLoad(&s_mass10[k2]));
    let c1 = u32(atomicLoad(&s_mass10[k2 + 1u]));
    let v0 = runCounts(c0);
    let value = v0 + runCounts(c1);
    let scan = scanRuns(/*RUN_ARGS*/lid/*END_RUN_ARGS*/, value);
    let n_runs = scan.y >> 22u;
    let ns = (scan.y >> 12u) & 1023u;
    let s_base_l = scan.y & 4095u;
    let n_in = s_base_l + ns;
    if (lid == 0u) { active_bins[e].x = scan.y; }
    s_base10[k2] = emitRuns(c0, scan.x, s_base_l);
    s_base10[k2 + 1u] = emitRuns(c1, scan.x + v0, s_base_l);
    atomicStore(&s_mass10[k2], 0);
    atomicStore(&s_mass10[k2 + 1u], 0);
    workgroupBarrier();
    /*END_RUN*/
    /*QUAD*/
    /*P2G1_SUB1_SCAN*/
    let k4 = 4u * lid;
    var c = vec4<u32>(0u);
    if (lid < 128u) {
        c = vec4<u32>(u32(atomicLoad(&s_mass10[k4])), u32(atomicLoad(&s_mass10[k4 + 1u])),
                      u32(atomicLoad(&s_mass10[k4 + 2u])), u32(atomicLoad(&s_mass10[k4 + 3u])));
        let q = c >> vec4<u32>(2u);
        let p = (c >> vec4<u32>(1u)) & vec4<u32>(1u);
        let s = c & vec4<u32>(1u);
        let qps = ((q.x + q.y + q.z + q.w) << 20u) | ((p.x + p.y + p.z + p.w) << 10u) | (s.x + s.y + s.z + s.w);
        atomicStore(&s_mass10[512u + lid], i32(qps));
    }
    workgroupBarrier();

    if (lid < 16u) {
        let b = 512u + 8u * lid;
        var acc = 0u;
        for (var j = 0u; j < 8u; j++) {
            let v = u32(atomicLoad(&s_mass10[b + j]));
            atomicStore(&s_mass10[b + j], i32(acc));
            acc += v;
        }
        atomicStore(&s_mass10[640u + lid], i32(acc));
    }
    workgroupBarrier();

    if (lid == 0u) {
        var acc = 0u;
        for (var j = 0u; j < 16u; j++) {
            let v = u32(atomicLoad(&s_mass10[640u + j]));
            atomicStore(&s_mass10[640u + j], i32(acc));
            acc += v;
        }
        s_qps = acc;
        active_bins[e].x = acc;
        atomicStore(&s_out, 0u);
    }
    workgroupBarrier();

    if (lid < 128u) {
        let base_qps = u32(atomicLoad(&s_mass10[640u + (lid >> 3u)])) + u32(atomicLoad(&s_mass10[512u + lid]));
        var qb = base_qps >> 20u;
        var pb = (base_qps >> 10u) & 1023u;
        var sb = base_qps & 1023u;
        for (var j = 0u; j < 4u; j++) {
            let cj = c[j];
            s_base10[k4 + j] = (qb << 20u) | (pb << 10u) | sb;
            atomicStore(&s_mass10[k4 + j], i32((cj & 3u) << 16u));
            qb += cj >> 2u;
            pb += (cj >> 1u) & 1u;
            sb += cj & 1u;
        }
    }
    workgroupBarrier();

    let wg_qps = s_qps;
    /*END_P2G1_SUB1_SCAN*/
    let nq = wg_qps >> 20u;
    let np = (wg_qps >> 10u) & 1023u;
    let ns = wg_qps & 1023u;
    let n_in = 4u * nq + 2u * np + ns;
    /*END_QUAD*/
    it = 0u;
    for (var p = start + lid; p < end; p += P2G1_WG) {
        var key: u32;
        /*P2G1_SUB1_KEYS_UNPACK*/
        if (it < 3u) {
            key = (keys0 >> (it * 10u)) & 1023u;
        } else if (it < 6u) {
            key = (keys1 >> ((it - 3u) * 10u)) & 1023u;
        } else {
            key = (keys2 >> ((it - 6u) * 10u)) & 1023u;
        }
        /*END_P2G1_SUB1_KEYS_UNPACK*/
        it += 1u;
        var slot: u32;
        if (key < 512u) {
            /*RUN*/slot = s_base10[key] + u32(atomicAdd(&s_mass10[key], 1));/*END_RUN*/
            /*QUAD*/slot = quadSlot(u32(atomicAdd(&s_mass10[key], 1)), s_base10[key], nq, np);/*END_QUAD*/
        } else {
            slot = n_in + atomicAdd(&s_out, 1u);
        }
        permStore(slot, p, start);
    }
    workgroupBarrier();

    for (var i = lid; i < /*P2G1_SUB1_CLEAR*/656u/*END_P2G1_SUB1_CLEAR*/; i += P2G1_WG) {
        atomicStore(&s_mass10[i], 0);
    }
    let n_words = (count + 1u) >> 1u;
    permFlush(start, count, n_words, lid);
    /*RUN*/storeRuns(start + n_words, lid, n_runs);/*END_RUN*/
    workgroupBarrier();

    /*RUN*/
    for (var ri = lid; ri < n_runs; ri += P2G1_WG) {
        let word = atomicLoad(&s_runs[ri >> 1u]);
        let desc = (word >> ((ri & 1u) << 4u)) & 0xFFFFu;
        let r_start = desc & 0x7FFu;
        let cell = loadCell(s_perm[r_start]);
        let l = vec3u(cell - o + 1);
        let lbase = l.x * 101u + l.y * 10u + l.z;
        let m = massRun(r_start, (desc >> 11u) + 2u, cell);
        massRow10(lbase + 0u, P1V3(m.row00));
        massRow10(lbase + 10u, P1V3(m.row01));
        massRow10(lbase + 20u, P1V3(m.row02));
        massRow10(lbase + 101u, P1V3(m.row10));
        massRow10(lbase + 111u, P1V3(m.row11));
        massRow10(lbase + 121u, P1V3(m.row12));
        massRow10(lbase + 202u, P1V3(m.row20));
        massRow10(lbase + 212u, P1V3(m.row21));
        massRow10(lbase + 222u, P1V3(m.row22));
    }
    /*END_RUN*/
    /*QUAD*/
    for (var qi = lid; qi < nq; qi += P2G1_WG) {
        let gq = 4u * qi;
        let p01 = permLoad2(gq, start);
        let p23 = permLoad2(gq + 2u, start);
        let ca = loadCD(p01.x);
        let l = vec3u(ca.cell - o + 1);
        massQuad10(l.x * 101u + l.y * 10u + l.z, axisWeights(ca.d), axisWeights(loadD(p01.y)), axisWeights(loadD(p23.x)), axisWeights(loadD(p23.y)));
    }
    let p_base_l = 4u * nq;
    for (var pi = lid; pi < np; pi += P2G1_WG) {
        let p01 = permLoad2(p_base_l + 2u * pi, start);
        let ca = loadCD(p01.x);
        let l = vec3u(ca.cell - o + 1);
        massPair10(l.x * 101u + l.y * 10u + l.z, axisWeights(ca.d), axisWeights(loadD(p01.y)));
    }
    let s_base_l = p_base_l + 2u * np;
    /*END_QUAD*/
    for (var si = lid; si < ns; si += P2G1_WG) {
        let cs = loadCD(permLoad(s_base_l + si, start));
        let l = vec3u(cs.cell - o + 1);
        massSingle10(l.x * 101u + l.y * 10u + l.z, axisWeights(cs.d));
    }
    let n_oob = count - n_in;
    if (n_oob > 0u) {
        for (var oi = lid; oi < n_oob; oi += P2G1_WG) {
            let cs = loadCD(permLoad(n_in + oi, start));
            massGlobal(cs.cell, axisWeights(cs.d));
        }
    }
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

    let interior = ox >= 2 && ox + 7 < box_x && oy >= 2 && oy + 7 < box_y && oz >= 2 && oz + 7 < box_z;

    for (var i = lid; i < 1000u; i += P2G1_WG) {
        let tx = (i * 41u) >> 12u;
        let si = i + tx;
        let m = atomicLoad(&s_mass10[si]);
        if (m != 0) {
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
                    atomicAdd(&brick_mass.cells[u32(bbase) | ((ugx & 7u) << 6u) | ((ugy & 7u) << 3u) | (ugz & 7u)], m);
                }
            }
        }
    }
}
/*END_P2G1_SUB1*/
