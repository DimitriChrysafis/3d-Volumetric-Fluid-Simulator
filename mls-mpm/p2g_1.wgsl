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

@group(0) @binding(0) var<storage, read> pos_buf: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> brick_mass: BrickMassP2G1;
@group(0) @binding(4) var<storage, read_write> active_bins: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> group_perm: array<u32>;
@group(0) @binding(6) var<uniform> b6_indirect: vec4<u32>;

const P2G1_WG: u32 = 256u;
const P2G1_SPARSE: u32 = 16u;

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
var<workgroup> s_perm: array<atomic<u32>, /*P2G1_PERM_WORDS*/512/*END_P2G1_PERM_WORDS*/>;
fn permStore(slot: u32, p: u32, start: u32) {
    atomicOr(&s_perm[slot >> 1u], (p - start) << ((slot & 1u) << 4u));
}
fn permLoad(idx: u32, start: u32) -> u32 {
    let w = atomicLoad(&s_perm[idx >> 1u]);
    return start + select(w & 0xFFFFu, w >> 16u, (idx & 1u) != 0u);
}
fn permLoad2(idx: u32, start: u32) -> vec2u {
    let w = atomicLoad(&s_perm[idx >> 1u]);
    return vec2u(start + (w & 0xFFFFu), start + (w >> 16u));
}
fn permFlush(start: u32, n_words: u32, lid: u32) {
    for (var i = lid; i < n_words; i += P2G1_WG) {
        group_perm[start + i] = atomicLoad(&s_perm[i]);
    }
}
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
    let w1 = fma(-d, d, P1V3(P1T(0.75)));
    let w2 = P1T(0.5) * dp * dp;
    return AxisW(P1V3(w0.x, w1.x, w2.x), P1V3(w0.y, w1.y, w2.y), P1V3(w0.z, w1.z, w2.z));
}

struct PosCD {
    cell: vec3i,
    d: P1V3,
}

fn loadCell(p: u32) -> vec3i { return vec3i(unpackQ(pos_buf[p]) >> vec3<u32>(10u)); }
fn loadCD(p: u32) -> PosCD {
    let q = unpackQ(pos_buf[p]);
    return PosCD(vec3i(q >> vec3<u32>(10u)), fma(P1V3(q & vec3<u32>(1023u)), P1V3(P1T(1.0 / 1024.0)), P1V3(P1T(-0.5))));
}
fn loadD(p: u32) -> P1V3 {
    let r = pos_buf[p];
    let f = vec3u(r.x, r.x >> 18u, r.y >> 4u) & vec3u(1023u);
    return fma(P1V3(f), P1V3(P1T(1.0 / 1024.0)), P1V3(P1T(-0.5)));
}

/*P2G1_SUB0*/
fn cellKey8(cell: vec3i, o: vec3i) -> u32 {
    let l = min(vec3u(cell - o), vec3u(5u));
    return (l.x * 6u + l.y) * 6u + l.z;
}
/*END_P2G1_SUB0*/

/*P2G1_SUB1*/
fn cellKey10(cell: vec3i, o1: vec3i) -> u32 {
    let l = vec3u(cell - o1);
    return select(512u, (l.x << 6u) | (l.y << 3u) | l.z, all(l < vec3u(8u)));
}
/*END_P2G1_SUB1*/

fn quadSlot(old: u32, b: u32, nq: u32, np: u32) -> u32 {
    let r = old & 0xFFFFu;
    let rem = old >> 16u;
    let has_s = rem & 1u;
    let q_slot = 4u * (b >> 20u) + (r - rem);
    let p_slot = 4u * nq + 2u * ((b >> 10u) & 1023u) + (r - has_s);
    let s_slot = 4u * nq + 2u * np + (b & 1023u);
    return select(select(q_slot, p_slot, r < rem), s_slot, r < has_s);
}

fn f2i(x: f32) -> i32 { return bitcast<i32>(x + 8388608.0) - 0x4B000000; }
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
    var bz = 0xFFFFFFFFu;
    var s1 = 0;
    for (var dz = 0; dz < 3; dz++) {
        let gz = gz0 + dz;
        if (gz >= 0 && gz < box_z) {
            let nbz = u32(gz) >> 3u;
            if (nbz != bz) {
                bz = nbz;
                s1 = brick_mass.map[bxy + bz];
            }
            if (s1 > 0) {
                let ci = ((u32(s1) - 1u) << 9u) | lxy | (u32(gz) & 7u);
                atomicAdd(&brick_mass.cells[ci], f2i(k[dz]));
            }
        }
    }
}

struct MassTile {
    r00: P1V3, r01: P1V3, r02: P1V3,
    r10: P1V3, r11: P1V3, r12: P1V3,
    r20: P1V3, r21: P1V3, r22: P1V3,
}

fn massQuadTile(wa: AxisW, wb: AxisW, wc: AxisW, wd: AxisW) -> MassTile {
    let za = scaleZ(wa.z);
    let zb = scaleZ(wb.z);
    let zc = scaleZ(wc.z);
    let zd = scaleZ(wd.z);
    let a0 = wa.y * wa.x.x; let b0 = wb.y * wb.x.x; let c0 = wc.y * wc.x.x; let d0 = wd.y * wd.x.x;
    let r00 = za * a0.x + zb * b0.x + zc * c0.x + zd * d0.x;
    let r01 = za * a0.y + zb * b0.y + zc * c0.y + zd * d0.y;
    let r02 = za * a0.z + zb * b0.z + zc * c0.z + zd * d0.z;
    let a1 = wa.y * wa.x.y; let b1 = wb.y * wb.x.y; let c1 = wc.y * wc.x.y; let d1 = wd.y * wd.x.y;
    let r10 = za * a1.x + zb * b1.x + zc * c1.x + zd * d1.x;
    let r11 = za * a1.y + zb * b1.y + zc * c1.y + zd * d1.y;
    let r12 = za * a1.z + zb * b1.z + zc * c1.z + zd * d1.z;
    let a2 = wa.y * wa.x.z; let b2 = wb.y * wb.x.z; let c2 = wc.y * wc.x.z; let d2 = wd.y * wd.x.z;
    let r20 = za * a2.x + zb * b2.x + zc * c2.x + zd * d2.x;
    let r21 = za * a2.y + zb * b2.y + zc * c2.y + zd * d2.y;
    let r22 = za * a2.z + zb * b2.z + zc * c2.z + zd * d2.z;
    return MassTile(r00, r01, r02, r10, r11, r12, r20, r21, r22);
}

fn massPairTile(wa: AxisW, wb: AxisW) -> MassTile {
    let za = scaleZ(wa.z);
    let zb = scaleZ(wb.z);
    let a0 = wa.y * wa.x.x; let b0 = wb.y * wb.x.x;
    let r00 = za * a0.x + zb * b0.x;
    let r01 = za * a0.y + zb * b0.y;
    let r02 = za * a0.z + zb * b0.z;
    let a1 = wa.y * wa.x.y; let b1 = wb.y * wb.x.y;
    let r10 = za * a1.x + zb * b1.x;
    let r11 = za * a1.y + zb * b1.y;
    let r12 = za * a1.z + zb * b1.z;
    let a2 = wa.y * wa.x.z; let b2 = wb.y * wb.x.z;
    let r20 = za * a2.x + zb * b2.x;
    let r21 = za * a2.y + zb * b2.y;
    let r22 = za * a2.z + zb * b2.z;
    return MassTile(r00, r01, r02, r10, r11, r12, r20, r21, r22);
}

fn massSingleTile(wa: AxisW) -> MassTile {
    let za = scaleZ(wa.z);
    let a0 = wa.y * wa.x.x;
    let r00 = za * a0.x;
    let r01 = za * a0.y;
    let r02 = za * a0.z;
    let a1 = wa.y * wa.x.y;
    let r10 = za * a1.x;
    let r11 = za * a1.y;
    let r12 = za * a1.z;
    let a2 = wa.y * wa.x.z;
    let r20 = za * a2.x;
    let r21 = za * a2.y;
    let r22 = za * a2.z;
    return MassTile(r00, r01, r02, r10, r11, r12, r20, r21, r22);
}

/*P2G1_SUB0*/
fn massScatter8(lbase: u32, m: MassTile) {
    massRow8(lbase, m.r00);
    massRow8(lbase + 9u, m.r01);
    massRow8(lbase + 18u, m.r02);
    massRow8(lbase + 71u, m.r10);
    massRow8(lbase + 80u, m.r11);
    massRow8(lbase + 89u, m.r12);
    massRow8(lbase + 142u, m.r20);
    massRow8(lbase + 151u, m.r21);
    massRow8(lbase + 160u, m.r22);
}
/*END_P2G1_SUB0*/

/*P2G1_SUB1*/
fn massScatter10(lbase: u32, m: MassTile) {
    massRow10(lbase, m.r00);
    massRow10(lbase + 10u, m.r01);
    massRow10(lbase + 20u, m.r02);
    massRow10(lbase + 101u, m.r10);
    massRow10(lbase + 111u, m.r11);
    massRow10(lbase + 121u, m.r12);
    massRow10(lbase + 202u, m.r20);
    massRow10(lbase + 212u, m.r21);
    massRow10(lbase + 222u, m.r22);
}
/*END_P2G1_SUB1*/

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
@compute @workgroup_size(256)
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

    if (lid == 0u) { s_qps = u32(count <= P2G1_SPARSE); }
    if (workgroupUniformLoad(&s_qps) != 0u) {
        if (lid == 0u) {
            active_bins[e].x = count;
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

    /*P2G1_SUB0_KEYS_DECL*/var keys = 0u;/*END_P2G1_SUB0_KEYS_DECL*/
    var it = 0u;
    for (var p = start + lid; p < end; p += P2G1_WG) {
        let key = cellKey8(loadCell(p), o);
        atomicAdd(&s_mass8[key], 1);
        /*P2G1_SUB0_KEYS_PACK*/keys |= key << (it << 3u);/*END_P2G1_SUB0_KEYS_PACK*/
        it += 1u;
    }
    workgroupBarrier();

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
    it = 0u;
    for (var p = start + lid; p < end; p += P2G1_WG) {
        /*P2G1_SUB0_KEYS_UNPACK*/let key = (keys >> (it << 3u)) & 255u;/*END_P2G1_SUB0_KEYS_UNPACK*/
        it += 1u;
        let k = min(key, 215u);
        let slot = quadSlot(u32(atomicAdd(&s_mass8[k], 1)), s_base8[k], nq, np);
        permStore(slot, p, start);
    }
    workgroupBarrier();

    for (var i = lid; i < /*P2G1_SUB0_CLEAR*/328u/*END_P2G1_SUB0_CLEAR*/; i += P2G1_WG) {
        atomicStore(&s_mass8[i], 0);
    }
    workgroupBarrier();

    let bx0 = u32(max(ox - 1, 0)) >> 3u;
    let by0 = u32(max(oy - 1, 0)) >> 3u;
    let bz0 = u32(max(oz - 1, 0)) >> 3u;
    if (lid >= P2G1_WG - 8u) {
        let bi = lid - (P2G1_WG - 8u);
        let bx = bx0 + (bi >> 2u);
        let by = by0 + ((bi >> 1u) & 1u);
        let bz = bz0 + (bi & 1u);
        var base = -1;
        if (bx < blocks_x && by < blocks_y && bz < blocks_z) {
            let s1 = brick_mass.map[(bx * blocks_y + by) * blocks_z + bz];
            if (s1 > 0) { base = (s1 - 1) << 9; }
        }
        s_bbase8[bi] = base;
    }

    let nqp = nq + np;
    let n_groups = nqp + ns;
    let p_base_l = 4u * nq;
    let s_base_l = p_base_l + 2u * np;
    for (var wi = lid; wi < n_groups; wi += P2G1_WG) {
        var cell: vec3i;
        var m: MassTile;
        if (wi < nq) {
            let gq = 4u * wi;
            let p01 = permLoad2(gq, start);
            let p23 = permLoad2(gq + 2u, start);
            let ca = loadCD(p01.x);
            let db = loadD(p01.y);
            let dc = loadD(p23.x);
            let dd = loadD(p23.y);
            cell = ca.cell;
            m = massQuadTile(axisWeights(ca.d), axisWeights(db), axisWeights(dc), axisWeights(dd));
        } else if (wi < nqp) {
            let pi = np - 1u - (wi - nq);
            let p01 = permLoad2(p_base_l + 2u * pi, start);
            let ca = loadCD(p01.x);
            let db = loadD(p01.y);
            cell = ca.cell;
            m = massPairTile(axisWeights(ca.d), axisWeights(db));
        } else {
            let si = wi - nqp;
            let cs = loadCD(permLoad(s_base_l + si, start));
            cell = cs.cell;
            m = massSingleTile(axisWeights(cs.d));
        }
        let l = min(vec3u(cell - o), vec3u(5u));
        massScatter8(l.x * 71u + l.y * 9u + l.z, m);
    }
    workgroupBarrier();

    let interior = ox >= 1 && ox + 6 < box_x && oy >= 1 && oy + 6 < box_y && oz >= 1 && oz + 6 < box_z;
    let ty0 = (lid >> 3u) & 7u;
    let tz0 = lid & 7u;
    let gy0 = oy + i32(ty0) - 1;
    let gz0 = oz + i32(tz0) - 1;
    let base_si = ty0 * 9u + tz0;
    let yz_in = gy0 >= 0 && gy0 < box_y && gz0 >= 0 && gz0 < box_z;
    let ugy = u32(max(gy0, 0));
    let ugz = u32(max(gz0, 0));
    let dbyz = (((ugy >> 3u) - by0) << 1u) | ((ugz >> 3u) - bz0);
    let lyz = ((ugy & 7u) << 3u) | (ugz & 7u);
    for (var tx = lid >> 6u; tx < 8u; tx += 4u) {
        let m = atomicLoad(&s_mass8[tx * 71u + base_si]);
        if (m != 0) {
            let gx = ox + i32(tx) - 1;
            if (interior || (yz_in && gx >= 0 && gx < box_x)) {
                let ugx = u32(gx);
                let bbase = s_bbase8[((((ugx >> 3u) - bx0) << 2u) | dbyz) & 7u];
                if (bbase >= 0) {
                    atomicAdd(&brick_mass.cells[u32(bbase) | ((ugx & 7u) << 6u) | lyz], m);
                }
            }
        }
    }

    let n_words = (count + 1u) >> 1u;
    permFlush(start, n_words, lid);
}
/*END_P2G1_SUB0*/

/*P2G1_SUB1*/
@compute @workgroup_size(256)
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

    let o1 = o - vec3i(1);
    var k01 = 0u;
    var k23 = 0u;
    var it = 0u;
    for (var p = start + lid; p < end; p += P2G1_WG) {
        let key = cellKey10(loadCell(p), o1);
        if (key < 512u) {
            atomicAdd(&s_mass10[key & 511u], 1);
        }
        let sh = (it & 1u) << 4u;
        if (it < 2u) {
            k01 |= key << sh;
        } else if (it < 4u) {
            k23 |= key << sh;
        }
        it += 1u;
    }
    workgroupBarrier();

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
    it = 0u;
    for (var p = start + lid; p < end; p += P2G1_WG) {
        var key: u32;
        if (it < 4u) {
            let kw = select(k01, k23, it >= 2u);
            key = (kw >> ((it & 1u) << 4u)) & 0xFFFFu;
        } else {
            key = cellKey10(loadCell(p), o1);
        }
        it += 1u;
        var slot: u32;
        if (key < 512u) {
            let k = key & 511u;
            slot = quadSlot(u32(atomicAdd(&s_mass10[k], 1)), s_base10[k], nq, np);
        } else {
            slot = n_in + atomicAdd(&s_out, 1u);
        }
        permStore(slot, p, start);
    }
    workgroupBarrier();

    for (var i = lid; i < /*P2G1_SUB1_CLEAR*/656u/*END_P2G1_SUB1_CLEAR*/; i += P2G1_WG) {
        atomicStore(&s_mass10[i], 0);
    }
    workgroupBarrier();

    let ox2 = ox - 2;
    let oy2 = oy - 2;
    let oz2 = oz - 2;
    let bx0 = u32(max(ox2, 0)) >> 3u;
    let by0 = u32(max(oy2, 0)) >> 3u;
    let bz0 = u32(max(oz2, 0)) >> 3u;
    if (lid >= P2G1_WG - 27u) {
        let bi = lid - (P2G1_WG - 27u);
        let dx = (bi * 57u) >> 9u;
        let rem = bi - dx * 9u;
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
        s_bbase27[bi] = base;
    }

    let nqp = nq + np;
    let n_groups = nqp + ns;
    let p_base_l = 4u * nq;
    let s_base_l = p_base_l + 2u * np;
    for (var wi = lid; wi < n_groups; wi += P2G1_WG) {
        var cell: vec3i;
        var m: MassTile;
        if (wi < nq) {
            let gq = 4u * wi;
            let p01 = permLoad2(gq, start);
            let p23 = permLoad2(gq + 2u, start);
            let ca = loadCD(p01.x);
            let db = loadD(p01.y);
            let dc = loadD(p23.x);
            let dd = loadD(p23.y);
            cell = ca.cell;
            m = massQuadTile(axisWeights(ca.d), axisWeights(db), axisWeights(dc), axisWeights(dd));
        } else if (wi < nqp) {
            let pi = np - 1u - (wi - nq);
            let p01 = permLoad2(p_base_l + 2u * pi, start);
            let ca = loadCD(p01.x);
            let db = loadD(p01.y);
            cell = ca.cell;
            m = massPairTile(axisWeights(ca.d), axisWeights(db));
        } else {
            let si = wi - nqp;
            let cs = loadCD(permLoad(s_base_l + si, start));
            cell = cs.cell;
            m = massSingleTile(axisWeights(cs.d));
        }
        let l = vec3u(cell - o1) & vec3u(7u);
        massScatter10(l.x * 101u + l.y * 10u + l.z, m);
    }
    let n_oob = count - n_in;
    if (n_oob > 0u) {
        for (var oi = lid; oi < n_oob; oi += P2G1_WG) {
            let cs = loadCD(permLoad(n_in + oi, start));
            massGlobal(cs.cell, axisWeights(cs.d));
        }
    }
    workgroupBarrier();

    let interior = ox2 >= 0 && ox + 7 < box_x && oy2 >= 0 && oy + 7 < box_y && oz2 >= 0 && oz + 7 < box_z;

    for (var i = lid; i < 1000u; i += P2G1_WG) {
        let tx = (i * 41u) >> 12u;
        let si = i + tx;
        let m = atomicLoad(&s_mass10[si]);
        if (m != 0) {
            let rem10 = i - tx * 100u;
            let ty = (rem10 * 205u) >> 11u;
            let tz = rem10 - ty * 10u;
            let gx = ox2 + i32(tx);
            let gy = oy2 + i32(ty);
            let gz = oz2 + i32(tz);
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

    let n_words = (count + 1u) >> 1u;
    permFlush(start, n_words, lid);
}
/*END_P2G1_SUB1*/
