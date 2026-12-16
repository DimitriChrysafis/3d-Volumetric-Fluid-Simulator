/*G2P_BRICK_VEL_STRUCT*/
struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec2<u32>>,
}
/*END_G2P_BRICK_VEL_STRUCT*/

struct SimUniforms {
    real_box_size: vec3f,
    frame_seed: u32,
    sim_dt: f32,
    boundary_width: f32,
    particle_count: u32,
    scene_id: u32,
}

struct Duck {
    pos: vec3f,
    yaw: f32,
    vel: vec3f,
    ang_vel: f32,
    pitch: f32,
    roll: f32,
    scale: f32,
    style: u32,
}

struct DuckSimParams {
    duck_count: u32,
    frame_seed: u32,
    dt: f32,
    mother_bounce: f32,
}

override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override b6_y: u32 = 41u;
override b6_z: u32 = 53u;
override write_speed_sub1: bool = true;

/*POS_DECL*/@group(0) @binding(0) var<storage, read_write> pos_buf: array<vec2<u32>>;/*END_POS_DECL*/
@group(0) @binding(1) var<storage, read_write> vel_cmat_buf: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(3) var<uniform> sim_state: SimUniforms;
@group(0) @binding(4) var<uniform> blocks: BlockUniforms;
@group(0) @binding(5) var<storage, read_write> active_bins: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> ducks: array<Duck>;
@group(0) @binding(7) var<uniform> dparams: DuckSimParams;
@group(0) @binding(9) var<storage, read_write> bin_bounds: array<vec2<u32>>;
@group(0) @binding(11) var<uniform> b6_indirect: vec4<u32>;

/*POS_PACK_FNS*//*END_POS_PACK_FNS*/

/*POS_FNS*/
alias PosRaw = vec2<u32>;
fn rawPos(raw: PosRaw) -> vec3f { return unpackPos(raw); }
fn substepSeed(substep_bit: u32) -> u32 { return posHash(sim_state.frame_seed * 2u + substep_bit); }
fn storeParticlePos(p: u32, raw: PosRaw, position: vec3f, velocity: vec3f, speed_w: bool, q_seed: u32) -> vec3u {
    let q_new = quantizePos(position, p, q_seed);
    var speed9 = unpackSpeed9(raw);
    if (speed_w) {
        speed9 = encodeSpeed9(length(velocity));
    }
    pos_buf[p] = packQ(q_new, speed9);
    return q_new >> vec3<u32>(10u);
}
/*END_POS_FNS*/

/*G2P_TILES*/
var<workgroup> s_vx8: array</*G2P_T*/f32/*END_G2P_T*/, 520>;
var<workgroup> s_vy8: array</*G2P_T*/f32/*END_G2P_T*/, 520>;
var<workgroup> s_vz8: array</*G2P_T*/f32/*END_G2P_T*/, 520>;

var<workgroup> s_vx10: array</*G2P_T*/f32/*END_G2P_T*/, 1010>;
var<workgroup> s_vy10: array</*G2P_T*/f32/*END_G2P_T*/, 1010>;
var<workgroup> s_vz10: array</*G2P_T*/f32/*END_G2P_T*/, 1010>;
/*END_G2P_TILES*/

var<workgroup> wg_duck_cnt: atomic<u32>;
var<workgroup> wg_min_x: atomic<u32>;
var<workgroup> wg_min_y: atomic<u32>;
var<workgroup> wg_min_z: atomic<u32>;
var<workgroup> wg_max_x: atomic<u32>;
var<workgroup> wg_max_y: atomic<u32>;
var<workgroup> wg_max_z: atomic<u32>;
var<workgroup> wg_d_idx: array<u32, 16>;
var<workgroup> wg_sdf_flags: u32;

const DUCK_INV_ELLIPSOID = vec3f(1.1627907, 1.7241379, 0.9259259);

alias TileT = /*G2P_T*/f32/*END_G2P_T*/;
alias TileVec = vec3</*G2P_T*/f32/*END_G2P_T*/>;

/*G2P_HELPERS*/
fn loadBrickVel(gi: u32) -> vec3f {
    let p = brick_vel_f16.cells[gi];
    return vec3f(unpack2x16float(p.x), unpack2x16float(p.y).x);
}
fn storeTile8(si: u32, gi: u32) {
    let v = TileVec(loadBrickVel(gi));
    s_vx8[si] = v.x;
    s_vy8[si] = v.y;
    s_vz8[si] = v.z;
}
fn zeroTile8(si: u32) {
    s_vx8[si] = 0.0;
    s_vy8[si] = 0.0;
    s_vz8[si] = 0.0;
}
fn loadTile8(si: u32) -> TileVec { return TileVec(s_vx8[si], s_vy8[si], s_vz8[si]); }
fn storeTile10(si: u32, gi: u32) {
    let v = TileVec(loadBrickVel(gi));
    s_vx10[si] = v.x;
    s_vy10[si] = v.y;
    s_vz10[si] = v.z;
}
fn zeroTile10(si: u32) {
    s_vx10[si] = 0.0;
    s_vy10[si] = 0.0;
    s_vz10[si] = 0.0;
}
fn loadTile10(si: u32) -> TileVec { return TileVec(s_vx10[si], s_vy10[si], s_vz10[si]); }
/*END_G2P_HELPERS*/

fn packCMat(col0: vec3f, col1: vec3f, col2: vec3f) -> vec3<u32> {
    let m = max(abs(col0), max(abs(col1), abs(col2)));
    let max_c = max(m.x, max(m.y, m.z));
    let valid = max_c >= 1e-12;
    let raw_exp = (bitcast<u32>(max_c) + 0x007FFFFFu) >> 23u;
    let exp = select(0u, min(raw_exp, 253u), valid);
    let inv_scale = select(0.0, bitcast<f32>((254u - exp) << 23u), valid);
    let s0 = col0 * inv_scale;
    let s1 = col1 * inv_scale;
    let s2 = col2 * inv_scale;
    let c8_exp = (exp << 24u) | pack4x8snorm(vec4f(0.0, 0.0, s2.z, 0.0));
    let w2 = pack4x8snorm(vec4f(s0, s1.x));
    let w3 = pack4x8snorm(vec4f(s1.yz, s2.xy));
    return vec3<u32>(c8_exp, w2, w3);
}

fn packVelWithC(vel: vec3f, cp: vec3<u32>) -> vec4<u32> {
    return vec4<u32>(
        pack2x16float(vel.xy),
        pack2x16float(vec2f(vel.z, 0.0)) | cp.x,
        cp.y,
        cp.z,
    );
}

struct TileW {
    x: TileVec,
    y: TileVec,
    z: TileVec,
}

fn tileWeights(d: vec3f) -> TileW {
    let w0 = TileVec(0.5 * (0.5 - d) * (0.5 - d));
    let w1 = TileVec(0.75 - d * d);
    let w2 = TileVec(0.5 * (0.5 + d) * (0.5 + d));
    return TileW(TileVec(w0.x, w1.x, w2.x), TileVec(w0.y, w1.y, w2.y), TileVec(w0.z, w1.z, w2.z));
}

struct Gather {
    v: TileVec,
    b0: TileVec,
    b1: TileVec,
    b2: TileVec,
}

struct Row {
    s: TileVec,
    z: TileVec,
}

fn row8(r: u32, k: TileVec) -> Row {
    let v0 = loadTile8(r) * k.x;
    let v1 = loadTile8(r + 1u) * k.y;
    let v2 = loadTile8(r + 2u) * k.z;
    return Row(v0 + v1 + v2, v2 - v0);
}

fn row10(r: u32, k: TileVec) -> Row {
    let v0 = loadTile10(r) * k.x;
    let v1 = loadTile10(r + 1u) * k.y;
    let v2 = loadTile10(r + 2u) * k.z;
    return Row(v0 + v1 + v2, v2 - v0);
}

fn gather8(t: u32, w: TileW) -> Gather {
    let r00 = row8(t,       w.z * (w.x.x * w.y.x));
    let r01 = row8(t + 8u,  w.z * (w.x.x * w.y.y));
    let r02 = row8(t + 16u, w.z * (w.x.x * w.y.z));
    var b2 = r00.z; b2 += r01.z; b2 += r02.z;
    var b1 = r02.s - r00.s;
    let vx0 = r00.s + r01.s + r02.s;

    let r10 = row8(t + 65u, w.z * (w.x.y * w.y.x));
    let r11 = row8(t + 73u, w.z * (w.x.y * w.y.y));
    let r12 = row8(t + 81u, w.z * (w.x.y * w.y.z));
    b2 += r10.z; b2 += r11.z; b2 += r12.z;
    b1 += r12.s - r10.s;
    var v = vx0 + (r10.s + r11.s + r12.s);

    let r20 = row8(t + 130u, w.z * (w.x.z * w.y.x));
    let r21 = row8(t + 138u, w.z * (w.x.z * w.y.y));
    let r22 = row8(t + 146u, w.z * (w.x.z * w.y.z));
    b2 += r20.z; b2 += r21.z; b2 += r22.z;
    b1 += r22.s - r20.s;
    let vx2 = r20.s + r21.s + r22.s;
    v += vx2;
    return Gather(v, vx2 - vx0, b1, b2);
}

fn gather10(t: u32, w: TileW) -> Gather {
    let r00 = row10(t,       w.z * (w.x.x * w.y.x));
    let r01 = row10(t + 10u, w.z * (w.x.x * w.y.y));
    let r02 = row10(t + 20u, w.z * (w.x.x * w.y.z));
    var b2 = r00.z; b2 += r01.z; b2 += r02.z;
    var b1 = r02.s - r00.s;
    let vx0 = r00.s + r01.s + r02.s;

    let r10 = row10(t + 101u, w.z * (w.x.y * w.y.x));
    let r11 = row10(t + 111u, w.z * (w.x.y * w.y.y));
    let r12 = row10(t + 121u, w.z * (w.x.y * w.y.z));
    b2 += r10.z; b2 += r11.z; b2 += r12.z;
    b1 += r12.s - r10.s;
    var v = vx0 + (r10.s + r11.s + r12.s);

    let r20 = row10(t + 202u, w.z * (w.x.z * w.y.x));
    let r21 = row10(t + 212u, w.z * (w.x.z * w.y.y));
    let r22 = row10(t + 222u, w.z * (w.x.z * w.y.z));
    b2 += r20.z; b2 += r21.z; b2 += r22.z;
    b1 += r22.s - r20.s;
    let vx2 = r20.s + r21.s + r22.s;
    v += vx2;
    return Gather(v, vx2 - vx0, b1, b2);
}

struct G2POut {
    v: vec3f,
    cp: vec3<u32>,
}

fn tileOut(g: Gather, d: vec3f) -> G2POut {
    let td = TileVec(d);
    let c0 = vec3f((g.b0 - td.x * g.v) * 4.0);
    let c1 = vec3f((g.b1 - td.y * g.v) * 4.0);
    let c2 = vec3f((g.b2 - td.z * g.v) * 4.0);
    return G2POut(vec3f(g.v), packCMat(c0, c1, c2));
}

fn gatherGlobal(pos: vec3f) -> G2POut {
    let cell_idx = floor(pos);
    let cx = i32(cell_idx.x);
    let cy = i32(cell_idx.y);
    let cz = i32(cell_idx.z);
    if (cx < 1 || cx >= box_x - 1 || cy < 1 || cy >= box_y - 1 || cz < 1 || cz >= box_z - 1) {
        return G2POut(vec3f(0.0), vec3<u32>(0u));
    }

    let d = pos - (cell_idx + 0.5);
    let w0 = 0.5 * (0.5 - d) * (0.5 - d);
    let w1 = 0.75 - d * d;
    let w2 = 0.5 * (0.5 + d) * (0.5 + d);

    var raw_v = vec3f(0.0);
    var b0_diff = vec3f(0.0);
    var b1_diff = vec3f(0.0);
    var b2_diff = vec3f(0.0);
    let wx0 = w0.x; let wx1 = w1.x; let wx2 = w2.x;
    let wy0 = w0.y; let wy1 = w1.y; let wy2 = w2.y;
    let wz0 = w0.z; let wz1 = w1.z; let wz2 = w2.z;
    let z0 = u32(cz - 1);
    let bz0 = z0 >> 3u;

    for (var gx = 0; gx < 3; gx++) {
        let wx = select(select(wx0, wx1, gx == 1), wx2, gx == 2);
        let ux = u32(cx + gx - 1);
        let bx_off = (ux >> 3u) * blocks_y;
        let lx = (ux & 7u) << 6u;
        var vx = vec3f(0.0);
        for (var gy = 0; gy < 3; gy++) {
            let wy = select(select(wy0, wy1, gy == 1), wy2, gy == 2);
            let uy = u32(cy + gy - 1);
            let bxy = (bx_off + (uy >> 3u)) * blocks_z;
            let lxy = lx | ((uy & 7u) << 3u);
            let wxy = wx * wy;
            var bz = bz0;
            var s1 = brick_vel_f16.map[bxy + bz];
            var v0 = vec3f(0.0);
            if (s1 > 0u) {
                v0 = loadBrickVel(((s1 - 1u) << 9u) | lxy | (z0 & 7u)) * (wxy * wz0);
            }
            let z1 = z0 + 1u;
            let nbz1 = z1 >> 3u;
            if (nbz1 != bz) { bz = nbz1; s1 = brick_vel_f16.map[bxy + bz]; }
            var v1 = vec3f(0.0);
            if (s1 > 0u) {
                v1 = loadBrickVel(((s1 - 1u) << 9u) | lxy | (z1 & 7u)) * (wxy * wz1);
            }
            let z2 = z0 + 2u;
            let nbz2 = z2 >> 3u;
            if (nbz2 != bz) { bz = nbz2; s1 = brick_vel_f16.map[bxy + bz]; }
            var v2 = vec3f(0.0);
            if (s1 > 0u) {
                v2 = loadBrickVel(((s1 - 1u) << 9u) | lxy | (z2 & 7u)) * (wxy * wz2);
            }
            let vxy = v0 + v1 + v2;
            vx += vxy;
            b2_diff += v2 - v0;
            if (gy == 0) { b1_diff -= vxy; }
            else if (gy == 2) { b1_diff += vxy; }
        }
        raw_v += vx;
        if (gx == 0) { b0_diff -= vx; }
        else if (gx == 2) { b0_diff += vx; }
    }
    let c0 = (b0_diff - d.x * raw_v) * 4.0;
    let c1 = (b1_diff - d.y * raw_v) * 4.0;
    let c2 = (b2_diff - d.z * raw_v) * 4.0;
    return G2POut(raw_v, packCMat(c0, c1, c2));
}

struct G2PEnv {
    real_box_size: vec3f,
    sim_dt: f32,
    deck_t: vec3f,
    sdf_damp: f32,
    deck_n: vec3f,
    duck_damp: f32,
    wall_k: f32,
    nd: u32,
}

fn computeSub1AabbFlags(bb: vec2<u32>, ox: i32, oy: i32, oz: i32, max_move: f32) -> u32 {
    let bb_lo = vec3i(i32((bb.x >> 20u) & 1023u), i32((bb.x >> 10u) & 1023u), i32(bb.x & 1023u));
    let bb_hi = vec3i(i32((bb.y >> 20u) & 1023u), i32((bb.y >> 10u) & 1023u), i32(bb.y & 1023u));
    let bb_valid = all(bb_lo <= bb_hi);
    let aabb_lo = select(vec3f(f32(ox - 1), f32(oy - 1), f32(oz - 1)), vec3f(bb_lo), bb_valid);
    let aabb_hi = select(vec3f(f32(ox + 7), f32(oy + 7), f32(oz + 7)), vec3f(bb_hi + vec3i(1)), bb_valid);
    return computeWgSdfFlagsAabb(aabb_lo, aabb_hi, max_move, 0.65);
}

fn g2pFinish(p: u32, raw: PosRaw, orig_pos: vec3f, r: G2POut, flags: u32, env: G2PEnv, speed_w: bool, is_sub0: bool, q_seed: u32) -> vec3u {
    var velocity = r.v;
    if (dot(velocity, velocity) == 0.0) {
        let fc = vec3i(floor(orig_pos));
        if (fc.x >= 0 && fc.x < box_x && fc.y >= 0 && fc.y < box_y && fc.z >= 0 && fc.z < box_z) {
            let bi = ((u32(fc.x) >> 3u) * blocks_y + (u32(fc.y) >> 3u)) * blocks_z + (u32(fc.z) >> 3u);
            if (brick_vel_f16.map[bi] == 0u) {
                if (is_sub0) {
                    velocity = vec3f(0.0, -0.34 * env.sim_dt, 0.0);
                } else {
                    let raw_old = vel_cmat_buf[p];
                    let ov = vec3f(unpack2x16float(raw_old.x), unpack2x16float(raw_old.y & 0xFFFFu).x);
                    velocity = ov + vec3f(0.0, -0.34 * env.sim_dt, 0.0);
                }
            }
        }
    }
    let spd2 = dot(velocity, velocity);
    if (spd2 > 17.64) { velocity *= 4.2 * inverseSqrt(spd2); }

    var position = orig_pos + velocity * env.sim_dt;

    if (env.nd > 0u) {
        for (var di = 0u; di < env.nd; di++) {
            let dk = ducks[wg_d_idx[di]];
            let s = dk.scale;
            let br = s * 1.20 + 0.65;
            let rel = position - dk.pos;
            if (dot(rel, rel) > br * br) { continue; }
            let cy_d = cos(dk.yaw); let sy_d = sin(dk.yaw);
            let q = vec3f(rel.x * cy_d - rel.z * sy_d, rel.y + 0.02 * s, rel.x * sy_d + rel.z * cy_d + 0.05 * s);
            let inv_r = DUCK_INV_ELLIPSOID * (1.0 / s);
            let p1 = q * inv_r;
            let k0 = length(p1);
            let g = p1 * inv_r;
            let k1 = length(g);
            let sd = k0 * (k0 - 1.0) / max(k1, 1e-4);
            if (sd < 0.45) {
                let n_loc = select(vec3f(0.0, 1.0, 0.0), g * (1.0 / k1), k1 > 1e-5);
                let n = vec3f(n_loc.x * cy_d + n_loc.z * sy_d, n_loc.y, -n_loc.x * sy_d + n_loc.z * cy_d);
                position += n * min(0.45 - sd, 0.90);
                let v_hull = clamp(dk.vel + vec3f(dk.ang_vel * rel.z, 0.0, -dk.ang_vel * rel.x), vec3f(-3.6), vec3f(3.6));
                let v_rel = velocity - v_hull;
                let vn = dot(v_rel, n);
                if (vn < 0.0) { velocity = (v_rel - 1.15 * vn * n) * env.duck_damp + v_hull; }
            }
        }
        let spd2_post = dot(velocity, velocity);
        if (spd2_post > 17.64) { velocity *= 4.2 * inverseSqrt(spd2_post); }
    }

    if (flags != 0u) {
        var ql = toFlumeLocal(position);
        if ((flags & 0x5FFu) != 0u) {
            let hit = evalSceneSdfHit(position, ql, flags, 0.65);
            if (hit.x < 0.65) {
                let n = hit.yzw;
                position += n * (0.65 - hit.x);
                let v_obs = sceneObstacleVelocity(position);
                let v_rel = velocity - v_obs;
                let vn = dot(v_rel, n);
                if (vn < 0.0) { velocity = (v_rel - vn * n) * env.sdf_damp + v_obs; }
                ql = toFlumeLocal(position);
            }
        }
        if (position.x < 18.8) { position.x = 18.8; velocity.x = abs(velocity.x) * 0.35; }
        else if (position.x > 209.2) { position.x = 209.2; velocity.x = -abs(velocity.x) * 0.35; }
        let spill_back = wfSpillBackZ() + 0.65;
        if (position.z < spill_back) {
            position.z = spill_back;
            if (velocity.z < 0.0) { velocity.z = -velocity.z * 0.35; }
        }
        if (ql.z < 135.5 && ql.z > -135.5 && ql.y < 0.55) {
            position += env.deck_n * (0.55 - ql.y);
            let vn = dot(velocity, env.deck_n);
            if (vn < 0.0) { velocity -= env.deck_n * (1.15 * vn); }
        }
    }

    position = clamp(position, vec3f(2.0), env.real_box_size - 2.5);
    let x_n = position + velocity * (env.sim_dt * 3.0);
    velocity += env.wall_k * (clamp(x_n, vec3f(3.0), env.real_box_size - 4.0) - x_n);

    vel_cmat_buf[p] = packVelWithC(velocity, r.cp);
    return storeParticlePos(p, raw, position, velocity, speed_w, q_seed);
}

@compute @workgroup_size(128)
fn g2p_sub0(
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

    let wg_center = vec3f(f32(ox) + 3.0, f32(oy) + 3.0, f32(oz) + 3.0);
    if (lid == 0u) {
        atomicStore(&wg_min_x, 1023u);
        atomicStore(&wg_min_y, 1023u);
        atomicStore(&wg_min_z, 1023u);
    }

    let ty0 = (lid >> 3u) & 7u;
    let tz0 = lid & 7u;
    let tx_init = lid >> 6u;
    let gy0 = oy + i32(ty0) - 1;
    let gz0 = oz + i32(tz0) - 1;
    let base_si = ty0 * 8u + tz0;
    let interior = ox >= 1 && ox + 6 < box_x && oy >= 1 && oy + 6 < box_y && oz >= 1 && oz + 6 < box_z;
    let yz_in = gy0 >= 0 && gy0 < box_y && gz0 >= 0 && gz0 < box_z;
    let ugy = u32(max(gy0, 0));
    let ugz = u32(max(gz0, 0));
    let blocks_yz = blocks_y * blocks_z;
    let byz = (ugy >> 3u) * blocks_z + (ugz >> 3u);
    let lyz = ((ugy & 7u) << 3u) | (ugz & 7u);
    var cur_bx = 0xFFFFFFFFu;
    var cur_s1 = 0u;

    if (interior) {
        let base_s = tx_init * 65u + base_si;
        for (var k = 0u; k < 4u; k++) {
            let si = base_s + k * 130u;
            let ugx = u32(ox + i32(tx_init + k * 2u) - 1);
            let nbx = ugx >> 3u;
            if (nbx != cur_bx) { cur_bx = nbx; cur_s1 = brick_vel_f16.map[nbx * blocks_yz + byz]; }
            if (cur_s1 > 0u) {
                storeTile8(si, ((cur_s1 - 1u) << 9u) | ((ugx & 7u) << 6u) | lyz);
            } else {
                zeroTile8(si);
            }
        }
    } else {
        for (var k = 0u; k < 4u; k++) {
            let tx = tx_init + k * 2u;
            let si = tx * 65u + base_si;
            let gx = ox + i32(tx) - 1;
            if (yz_in && gx >= 0 && gx < box_x) {
                let ugx = u32(gx);
                let nbx = ugx >> 3u;
                if (nbx != cur_bx) { cur_bx = nbx; cur_s1 = brick_vel_f16.map[nbx * blocks_yz + byz]; }
                if (cur_s1 > 0u) {
                    storeTile8(si, ((cur_s1 - 1u) << 9u) | ((ugx & 7u) << 6u) | lyz);
                } else {
                    zeroTile8(si);
                }
            } else {
                zeroTile8(si);
            }
        }
    }

    let dcount = dparams.duck_count;
    if (dcount > 1u) {
        for (var j = 1u + lid; j < dcount; j += 128u) {
            let dk = ducks[j];
            if (dk.scale > 0.0) {
                let diff = dk.pos - wg_center;
                let rad = 9.6 + dk.scale * 1.28;
                if (dot(diff, diff) < rad * rad) {
                    let slot = atomicAdd(&wg_duck_cnt, 1u);
                    if (slot < 16u) {
                        wg_d_idx[slot] = j;
                    }
                }
            }
        }
    }
    let sim_dt = sim_state.sim_dt;
    let aabb_lo = vec3f(f32(ox), f32(oy), f32(oz));
    if (lid == 0u) {
        wg_sdf_flags = computeWgSdfFlagsAabb(aabb_lo, aabb_lo + vec3f(6.0), 4.2 * sim_dt, 0.65);
    }
    workgroupBarrier();

    let nd = select(0u, min(atomicLoad(&wg_duck_cnt), 16u), dcount > 1u);
    var wg_flags = wg_sdf_flags;
    if (nd > 0u) {
        wg_flags = computeWgSdfFlagsAabb(aabb_lo, aabb_lo + vec3f(6.0), 4.2 * sim_dt + 0.90 * f32(nd), 0.65);
    }
    let real_box_size = sim_state.real_box_size;
    let deck_t = vec3f(0.0, -blocks.flume_sin, blocks.flume_cos);
    let deck_n = vec3f(0.0, blocks.flume_cos, blocks.flume_sin);

    let ts = blocks.time_scale;
    let sdf_damp = 1.0 - 0.02 * ts;
    let duck_damp = 1.0 - 0.03 * ts;
    let wall_k = 0.3 * ts;
    let env = G2PEnv(real_box_size, sim_dt, deck_t, sdf_damp, deck_n, duck_damp, wall_k, nd);

    let o = vec3i(ox, oy, oz);
    var lmin = vec3u(1023u);
    var lmax = vec3u(0u);

    let write_speed = sim_state.scene_id != 0u;
    let q_seed = substepSeed(0u);
    if (start + lid < end) {
        var raw = pos_buf[start + lid];
        for (var p = start + lid; p < end; p += 128u) {
            var raw_next = PosRaw();
            if (p + 128u < end) { raw_next = pos_buf[p + 128u]; }
            let pos = rawPos(raw);
            let cell = floor(pos);
            let l = vec3u(vec3i(cell) - o);
            let d = pos - (cell + 0.5);
            let r = tileOut(gather8(l.x * 65u + l.y * 8u + l.z, tileWeights(d)), d);
            let c = g2pFinish(p, raw, pos, r, wg_flags, env, write_speed, true, q_seed);
            lmin = min(lmin, c); lmax = max(lmax, c);
            raw = raw_next;
        }
    }

    let lmin_x = lmin.x; let lmin_y = lmin.y; let lmin_z = lmin.z;
    let lmax_x = lmax.x; let lmax_y = lmax.y; let lmax_z = lmax.z;
    /*G2P_BBOX_REDUCE*/
    if (lmin_x < 1023u) {
        atomicMin(&wg_min_x, lmin_x); atomicMax(&wg_max_x, lmax_x);
        atomicMin(&wg_min_y, lmin_y); atomicMax(&wg_max_y, lmax_y);
        atomicMin(&wg_min_z, lmin_z); atomicMax(&wg_max_z, lmax_z);
    }
    /*END_G2P_BBOX_REDUCE*/
    workgroupBarrier();

    if (lid == 0u) {
        let mnx = atomicLoad(&wg_min_x);
        if (mnx < 1023u) {
            let mny = atomicLoad(&wg_min_y);
            let mnz = atomicLoad(&wg_min_z);
            let mxx = atomicLoad(&wg_max_x);
            let mxy = atomicLoad(&wg_max_y);
            let mxz = atomicLoad(&wg_max_z);
            let nx = clamp(i32((mnx + mxx + 1u) >> 1u) - 3, 0, box_x - 6);
            let ny = clamp(i32((mny + mxy + 1u) >> 1u) - 3, 0, box_y - 6);
            let nz = clamp(i32((mnz + mxz + 1u) >> 1u) - 3, 0, box_z - 6);
            active_bins[e].w = (u32(nx) << 20u) | (u32(ny) << 10u) | u32(nz);
            bin_bounds[e] = vec2<u32>((mnx << 20u) | (mny << 10u) | mnz, (mxx << 20u) | (mxy << 10u) | mxz);
        } else {
            bin_bounds[e] = vec2<u32>(0x3FFFFFFFu, 0u);
        }
    }
}
@compute @workgroup_size(128)
fn g2p_sub1(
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

    let wg_center = vec3f(f32(ox) + 3.0, f32(oy) + 3.0, f32(oz) + 3.0);
    if (lid == 0u) {
        atomicStore(&wg_min_x, 1023u);
        atomicStore(&wg_min_y, 1023u);
        atomicStore(&wg_min_z, 1023u);
    }

    let bb = bin_bounds[e];
    {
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
            let slices = select(1u, 2u, wyz <= 64u);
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
                let si_col = tx0 * 101u + (ty0 + dy) * 10u + (tz0 + dz);
                let blocks_yz = blocks_y * blocks_z;
                let yz_in = gy >= 0 && gy < box_y && gz >= 0 && gz < box_z;
                let ugy = u32(max(gy, 0));
                let ugz = u32(max(gz, 0));
                let byz = (ugy >> 3u) * blocks_z + (ugz >> 3u);
                let lyz = ((ugy & 7u) << 3u) | (ugz & 7u);
                var cur_bx = 0xFFFFFFFFu;
                var cur_s1 = 0u;
                if (yz_in && gx0 >= 0 && gx0 + i32(wx) <= box_x) {
                    for (var dx = dx_lo; dx < dx_hi; dx++) {
                        let ugx = u32(gx0 + i32(dx));
                        let nbx = ugx >> 3u;
                        if (nbx != cur_bx) { cur_bx = nbx; cur_s1 = brick_vel_f16.map[nbx * blocks_yz + byz]; }
                        let si = si_col + dx * 101u;
                        if (cur_s1 > 0u) {
                            storeTile10(si, ((cur_s1 - 1u) << 9u) | ((ugx & 7u) << 6u) | lyz);
                        } else {
                            zeroTile10(si);
                        }
                    }
                } else {
                    for (var dx = dx_lo; dx < dx_hi; dx++) {
                        let si = si_col + dx * 101u;
                        let gx = gx0 + i32(dx);
                        if (yz_in && gx >= 0 && gx < box_x) {
                            let ugx = u32(gx);
                            let nbx = ugx >> 3u;
                            if (nbx != cur_bx) { cur_bx = nbx; cur_s1 = brick_vel_f16.map[nbx * blocks_yz + byz]; }
                            if (cur_s1 > 0u) {
                                storeTile10(si, ((cur_s1 - 1u) << 9u) | ((ugx & 7u) << 6u) | lyz);
                            } else {
                                zeroTile10(si);
                            }
                        } else {
                            zeroTile10(si);
                        }
                    }
                }
            }
        }
    }

    let dcount = dparams.duck_count;
    if (dcount > 1u) {
        for (var j = 1u + lid; j < dcount; j += 128u) {
            let dk = ducks[j];
            if (dk.scale > 0.0) {
                let diff = dk.pos - wg_center;
                let rad = 10.6 + dk.scale * 1.28;
                if (dot(diff, diff) < rad * rad) {
                    let slot = atomicAdd(&wg_duck_cnt, 1u);
                    if (slot < 16u) {
                        wg_d_idx[slot] = j;
                    }
                }
            }
        }
    }
    let sim_dt = sim_state.sim_dt;
    if (lid == 0u) {
        wg_sdf_flags = computeSub1AabbFlags(bb, ox, oy, oz, 4.2 * sim_dt);
    }
    workgroupBarrier();

    let nd = select(0u, min(atomicLoad(&wg_duck_cnt), 16u), dcount > 1u);
    var wg_flags = wg_sdf_flags;
    if (nd > 0u) {
        wg_flags = computeSub1AabbFlags(bb, ox, oy, oz, 4.2 * sim_dt + 0.90 * f32(nd));
    }
    let real_box_size = sim_state.real_box_size;
    let deck_t = vec3f(0.0, -blocks.flume_sin, blocks.flume_cos);
    let deck_n = vec3f(0.0, blocks.flume_cos, blocks.flume_sin);

    let ts = blocks.time_scale;
    let sdf_damp = 1.0 - 0.02 * ts;
    let duck_damp = 1.0 - 0.03 * ts;
    let wall_k = 0.3 * ts;
    let env = G2PEnv(real_box_size, sim_dt, deck_t, sdf_damp, deck_n, duck_damp, wall_k, nd);

    let o = vec3i(ox, oy, oz);
    var lmin = vec3u(1023u);
    var lmax = vec3u(0u);

    let q_seed = substepSeed(select(0u, 1u, write_speed_sub1));
    if (start + lid < end) {
        var raw = pos_buf[start + lid];
        for (var p = start + lid; p < end; p += 128u) {
            var raw_next = PosRaw();
            if (p + 128u < end) { raw_next = pos_buf[p + 128u]; }
            let pos = rawPos(raw);
            let cell = floor(pos);
            let l = vec3u(vec3i(cell) - o + 1);
            var r: G2POut;
            if (all(l < vec3u(8u))) {
                let d = pos - (cell + 0.5);
                r = tileOut(gather10(l.x * 101u + l.y * 10u + l.z, tileWeights(d)), d);
            } else {
                r = gatherGlobal(pos);
            }
            let c = g2pFinish(p, raw, pos, r, wg_flags, env, write_speed_sub1, false, q_seed);
            lmin = min(lmin, c); lmax = max(lmax, c);
            raw = raw_next;
        }
    }

    let lmin_x = lmin.x; let lmin_y = lmin.y; let lmin_z = lmin.z;
    let lmax_x = lmax.x; let lmax_y = lmax.y; let lmax_z = lmax.z;
    /*G2P_BBOX_REDUCE*/
    if (lmin_x < 1023u) {
        atomicMin(&wg_min_x, lmin_x); atomicMax(&wg_max_x, lmax_x);
        atomicMin(&wg_min_y, lmin_y); atomicMax(&wg_max_y, lmax_y);
        atomicMin(&wg_min_z, lmin_z); atomicMax(&wg_max_z, lmax_z);
    }
    /*END_G2P_BBOX_REDUCE*/
    workgroupBarrier();

    if (lid == 0u) {
        let mnx = atomicLoad(&wg_min_x);
        if (mnx < 1023u) {
            let mny = atomicLoad(&wg_min_y);
            let mnz = atomicLoad(&wg_min_z);
            let mxx = atomicLoad(&wg_max_x);
            let mxy = atomicLoad(&wg_max_y);
            let mxz = atomicLoad(&wg_max_z);
            let nx = clamp(i32((mnx + mxx + 1u) >> 1u) - 3, 0, box_x - 6);
            let ny = clamp(i32((mny + mxy + 1u) >> 1u) - 3, 0, box_y - 6);
            let nz = clamp(i32((mnz + mxz + 1u) >> 1u) - 3, 0, box_z - 6);
            active_bins[e].w = (u32(nx) << 20u) | (u32(ny) << 10u) | u32(nz);
            bin_bounds[e] = vec2<u32>((mnx << 20u) | (mny << 10u) | mnz, (mxx << 20u) | (mxy << 10u) | mxz);
        } else {
            bin_bounds[e] = vec2<u32>(0x3FFFFFFFu, 0u);
        }
    }
}

/*G2P_HIST*/
struct RecycleBins {
    wg_x: atomic<u32>,
    wg_y: u32,
    wg_z: u32,
    _pad: u32,
    bins: array<u32>,
}

@group(0) @binding(8) var<storage, read_write> b6_counts: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> recycle_bins: RecycleBins;

var<workgroup> wg_hist_iters: u32;

fn histPeel(my_bin: u32, in_range: bool, is_first: bool) {
    let b0 = subgroupMin(select(0xFFFFFFFFu, my_bin, in_range));
    let m0 = in_range && (my_bin == b0);
    let cnt0 = subgroupAdd(select(0u, 1u, m0));
    if (is_first && b0 != 0xFFFFFFFFu) {
        atomicAdd(&b6_counts[b0], cnt0);
    }

    let rem1 = in_range && !m0;
    let b1 = subgroupMin(select(0xFFFFFFFFu, my_bin, rem1));
    let m1 = rem1 && (my_bin == b1);
    let cnt1 = subgroupAdd(select(0u, 1u, m1));
    if (is_first && b1 != 0xFFFFFFFFu) {
        atomicAdd(&b6_counts[b1], cnt1);
    }

    let rem2 = rem1 && !m1;
    let b2 = subgroupMin(select(0xFFFFFFFFu, my_bin, rem2));
    let m2 = rem2 && (my_bin == b2);
    let cnt2 = subgroupAdd(select(0u, 1u, m2));
    if (is_first && b2 != 0xFFFFFFFFu) {
        atomicAdd(&b6_counts[b2], cnt2);
    }

    if (rem2 && !m2) {
        atomicAdd(&b6_counts[my_bin], 1u);
    }
}

@compute @workgroup_size(128)
fn g2p_sub1_hist(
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

    let wg_center = vec3f(f32(ox) + 3.0, f32(oy) + 3.0, f32(oz) + 3.0);
    if (lid == 0u) {
        atomicStore(&wg_min_x, 1023u);
        atomicStore(&wg_min_y, 1023u);
        atomicStore(&wg_min_z, 1023u);
    }

    let bb = bin_bounds[e];
    {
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
            let slices = select(1u, 2u, wyz <= 64u);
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
                let si_col = tx0 * 101u + (ty0 + dy) * 10u + (tz0 + dz);
                let blocks_yz = blocks_y * blocks_z;
                let yz_in = gy >= 0 && gy < box_y && gz >= 0 && gz < box_z;
                let ugy = u32(max(gy, 0));
                let ugz = u32(max(gz, 0));
                let byz = (ugy >> 3u) * blocks_z + (ugz >> 3u);
                let lyz = ((ugy & 7u) << 3u) | (ugz & 7u);
                var cur_bx = 0xFFFFFFFFu;
                var cur_s1 = 0u;
                if (yz_in && gx0 >= 0 && gx0 + i32(wx) <= box_x) {
                    for (var dx = dx_lo; dx < dx_hi; dx++) {
                        let ugx = u32(gx0 + i32(dx));
                        let nbx = ugx >> 3u;
                        if (nbx != cur_bx) { cur_bx = nbx; cur_s1 = brick_vel_f16.map[nbx * blocks_yz + byz]; }
                        let si = si_col + dx * 101u;
                        if (cur_s1 > 0u) {
                            storeTile10(si, ((cur_s1 - 1u) << 9u) | ((ugx & 7u) << 6u) | lyz);
                        } else {
                            zeroTile10(si);
                        }
                    }
                } else {
                    for (var dx = dx_lo; dx < dx_hi; dx++) {
                        let si = si_col + dx * 101u;
                        let gx = gx0 + i32(dx);
                        if (yz_in && gx >= 0 && gx < box_x) {
                            let ugx = u32(gx);
                            let nbx = ugx >> 3u;
                            if (nbx != cur_bx) { cur_bx = nbx; cur_s1 = brick_vel_f16.map[nbx * blocks_yz + byz]; }
                            if (cur_s1 > 0u) {
                                storeTile10(si, ((cur_s1 - 1u) << 9u) | ((ugx & 7u) << 6u) | lyz);
                            } else {
                                zeroTile10(si);
                            }
                        } else {
                            zeroTile10(si);
                        }
                    }
                }
            }
        }
    }

    let dcount = dparams.duck_count;
    if (dcount > 1u) {
        for (var j = 1u + lid; j < dcount; j += 128u) {
            let dk = ducks[j];
            if (dk.scale > 0.0) {
                let diff = dk.pos - wg_center;
                let rad = 10.6 + dk.scale * 1.28;
                if (dot(diff, diff) < rad * rad) {
                    let slot = atomicAdd(&wg_duck_cnt, 1u);
                    if (slot < 16u) {
                        wg_d_idx[slot] = j;
                    }
                }
            }
        }
    }
    let sim_dt = sim_state.sim_dt;
    workgroupBarrier();
    if (lid == 0u) {
        let nd0 = select(0u, min(atomicLoad(&wg_duck_cnt), 16u), dcount > 1u);
        let flg = computeSub1AabbFlags(bb, ox, oy, oz, 4.2 * sim_dt + 0.90 * f32(nd0));
        wg_hist_iters = (((end - start + 127u) >> 7u) << 20u) | (nd0 << 12u) | flg;
    }
    let hist_meta = workgroupUniformLoad(&wg_hist_iters);
    let n_iters = hist_meta >> 20u;
    let nd = (hist_meta >> 12u) & 0xFFu;
    let wg_flags = hist_meta & 0xFFFu;
    let real_box_size = sim_state.real_box_size;
    let deck_t = vec3f(0.0, -blocks.flume_sin, blocks.flume_cos);
    let deck_n = vec3f(0.0, blocks.flume_cos, blocks.flume_sin);

    let ts = blocks.time_scale;
    let sdf_damp = 1.0 - 0.02 * ts;
    let duck_damp = 1.0 - 0.03 * ts;
    let wall_k = 0.3 * ts;
    let env = G2PEnv(real_box_size, sim_dt, deck_t, sdf_damp, deck_n, duck_damp, wall_k, nd);

    let o = vec3i(ox, oy, oz);
    var lmin = vec3u(1023u);
    var lmax = vec3u(0u);

    let is_first = subgroupElect();
    let q_seed = substepSeed(1u);
    var raw = PosRaw();
    if (start + lid < end) {
        raw = pos_buf[start + lid];
    }
    for (var it = 0u; it < n_iters; it++) {
        let p = start + (it << 7u) + lid;
        let in_range = p < end;
        var my_bin = 0xFFFFFFFFu;
        if (in_range) {
            var raw_next = PosRaw();
            if (p + 128u < end) { raw_next = pos_buf[p + 128u]; }
            let pos = rawPos(raw);
            let cell = floor(pos);
            let l = vec3u(vec3i(cell) - o + 1);
            var r: G2POut;
            if (all(l < vec3u(8u))) {
                let d = pos - (cell + 0.5);
                r = tileOut(gather10(l.x * 101u + l.y * 10u + l.z, tileWeights(d)), d);
            } else {
                r = gatherGlobal(pos);
            }
            let c = g2pFinish(p, raw, pos, r, wg_flags, env, true, false, q_seed);
            lmin = min(lmin, c); lmax = max(lmax, c);
            raw = raw_next;
            let bx = (c.x * 10923u) >> 16u;
            let by = (c.y * 10923u) >> 16u;
            let bz = (c.z * 10923u) >> 16u;
            my_bin = (bx * b6_y + by) * b6_z + bz;
        }
        histPeel(my_bin, in_range, is_first);
    }

    let lmin_x = lmin.x; let lmin_y = lmin.y; let lmin_z = lmin.z;
    let lmax_x = lmax.x; let lmax_y = lmax.y; let lmax_z = lmax.z;
    /*G2P_BBOX_REDUCE*/
    if (lmin_x < 1023u) {
        atomicMin(&wg_min_x, lmin_x); atomicMax(&wg_max_x, lmax_x);
        atomicMin(&wg_min_y, lmin_y); atomicMax(&wg_max_y, lmax_y);
        atomicMin(&wg_min_z, lmin_z); atomicMax(&wg_max_z, lmax_z);
    }
    /*END_G2P_BBOX_REDUCE*/
    workgroupBarrier();

    if (lid == 0u) {
        let mnx = atomicLoad(&wg_min_x);
        if (mnx < 1023u) {
            let mny = atomicLoad(&wg_min_y);
            let mnz = atomicLoad(&wg_min_z);
            let mxx = atomicLoad(&wg_max_x);
            let mxy = atomicLoad(&wg_max_y);
            let mxz = atomicLoad(&wg_max_z);
            let nx = clamp(i32((mnx + mxx + 1u) >> 1u) - 3, 0, box_x - 6);
            let ny = clamp(i32((mny + mxy + 1u) >> 1u) - 3, 0, box_y - 6);
            let nz = clamp(i32((mnz + mxz + 1u) >> 1u) - 3, 0, box_z - 6);
            active_bins[e].w = (u32(nx) << 20u) | (u32(ny) << 10u) | u32(nz);
            bin_bounds[e] = vec2<u32>((mnx << 20u) | (mny << 10u) | mnz, (mxx << 20u) | (mxy << 10u) | mxz);

            let rlo = vec3f(f32(mnx), f32(mny), f32(mnz));
            let rhi = vec3f(f32(mxx + 1u), f32(mxy + 1u), f32(mxz + 1u));
            let rc = 0.5 * (rlo + rhi);
            let rh = 0.5 * (rhi - rlo);
            let rqc = toFlumeLocal(rc);
            let rac = abs(blocks.flume_cos);
            let ras = abs(blocks.flume_sin);
            let rqmin_y = rqc.y - (rh.y * rac + rh.z * ras);
            let rqmax_z = rqc.z + (rh.y * ras + rh.z * rac);
            if (rqmax_z > 132.0 || rlo.y < 4.0 || rlo.x < 16.0 || rhi.x > 212.0 || (rqmin_y < -1.5 && rqmax_z > -136.0)) {
                let max_rb = min(arrayLength(&recycle_bins.bins), 65535u);
                if (atomicLoad(&recycle_bins.wg_x) < max_rb) {
                    let rslot = atomicAdd(&recycle_bins.wg_x, 1u);
                    if (rslot < max_rb) {
                        recycle_bins.bins[rslot] = e;
                    } else {
                        atomicMin(&recycle_bins.wg_x, max_rb);
                    }
                }
            }
        } else {
            bin_bounds[e] = vec2<u32>(0x3FFFFFFFu, 0u);
        }
    }
}
/*END_G2P_HIST*/
