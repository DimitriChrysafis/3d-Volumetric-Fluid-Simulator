// Minimalist grand wall-free slanted river deck (rigid-body 0 deg to 50 deg live slope) + 8 tall modular wooden planks.
// Includes CPU-precomputed blk_qz (zero sin/cos per plank), workgroup 1-Lipschitz SDF + plank-mask pruning,
// zero-sqrt axis lower-bound pruning, exact flat-deck normal fast-path, and selected_idx velocity fast-path.
// Material IDs:
// 0 = none, 2 = dark matte slate deck, 4 = warm light-stone edge trim,
// 10 = light oak wood, 11 = warm cedar wood, 12 = smoked walnut wood

const MAT_NONE: f32 = 0.0;
const MAT_SLATE: f32 = 2.0;
const MAT_TRIM: f32 = 4.0;
const MAT_OAK: f32 = 10.0;
const MAT_CEDAR: f32 = 11.0;
const MAT_WALNUT: f32 = 12.0;

const FLUME_CX: f32 = 114.0;
const FLUME_HW: f32 = 96.0;
const FLUME_MID_Y: f32 = 120.0;
const FLUME_MID_Z: f32 = 164.0;
const FLUME_HALF_L: f32 = 138.0;

struct WoodBlock {
    pos: vec3f,
    half_x: f32,
    vel: vec3f,
    half_z: f32,
    height: f32,
    snapped: u32,
    tone: u32,
    blk_qz: f32,
}

struct BlockUniforms {
    count: u32,
    hovered_idx: i32,
    selected_idx: i32,
    time_scale: f32,
    flume_cos: f32,
    flume_sin: f32,
    top_y: f32,
    top_z: f32,
    items: array<WoodBlock, 8>,
}

fn sdBox(p: vec3f, b: vec3f) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3f(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

fn opMin(a: vec2f, b: vec2f) -> vec2f {
    return select(b, a, a.x < b.x);
}

// Transform world sim point into rigid-body rotated deck-local frame:
// q.x = across river (0 at center), q.y = perpendicular height above deck, q.z = distance along deck (-138 top .. +138 end)
fn toFlumeLocal(p: vec3f) -> vec3f {
    let d = p - vec3f(FLUME_CX, FLUME_MID_Y, FLUME_MID_Z);
    let qy = d.y * blocks.flume_cos + d.z * blocks.flume_sin;
    let qz = -d.y * blocks.flume_sin + d.z * blocks.flume_cos;
    return vec3f(d.x, qy, qz);
}

fn evalDeckSdf(p: vec3f) -> vec2f {
    let q = toFlumeLocal(p);
    let deck = sdBox(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0)) - 0.4;
    let rails = sdBox(vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z), vec3f(1.2, 1.15, 138.4)) - 0.25;
    let top_plinth = sdBox(p - vec3f(FLUME_CX, blocks.top_y - 2.8, blocks.top_z - 8.5), vec3f(FLUME_HW + 2.4, 3.2, 9.0)) - 0.4;

    var res = vec2f(min(deck, top_plinth), MAT_SLATE);
    res = opMin(res, vec2f(rails, MAT_TRIM));
    return res;
}

fn evalDeckDist(p: vec3f, q: vec3f) -> f32 {
    var best_d = sdBox(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0)) - 0.4;
    if (abs(abs(q.x) - (FLUME_HW + 1.4)) - 1.45 < best_d) {
        best_d = min(best_d, sdBox(vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z), vec3f(1.2, 1.15, 138.4)) - 0.25);
    }
    if (abs(p.z - (blocks.top_z - 8.5)) - 9.4 < best_d) {
        best_d = min(best_d, sdBox(p - vec3f(FLUME_CX, blocks.top_y - 2.8, blocks.top_z - 8.5), vec3f(FLUME_HW + 2.4, 3.2, 9.0)) - 0.4);
    }
    return best_d;
}

fn evalSingleWoodBlockLocal(px: f32, q: vec3f, blk: WoodBlock) -> f32 {
    let half_h = blk.height * 0.5;
    let dx = abs(px - blk.pos.x) - blk.half_x;
    let qy = abs(q.y - half_h) - half_h;
    let qz = abs(q.z - blk.blk_qz) - blk.half_z;
    let qb = vec3f(dx, qy, qz) + 0.32;
    return length(max(qb, vec3f(0.0))) + min(max(qb.x, max(qb.y, qb.z)), 0.0) - 0.32;
}

// Exact 1-Lipschitz workgroup pruning flags at center c with bounding radius:
// bits 0..7 = nearby planks, bit 8 (0x100) = deck near, bit 9 (0x200) = box/deck guards near
fn computeWgSdfFlags(c: vec3f, radius: f32) -> u32 {
    let qc = toFlumeLocal(c);
    var flags = 0u;
    let count = min(blocks.count, 8u);
    for (var i = 0u; i < count; i++) {
        let blk = blocks.items[i];
        let dx_lb = abs(c.x - blk.pos.x) - blk.half_x;
        if (dx_lb >= radius) { continue; }
        let qz_lb = abs(qc.z - blk.blk_qz) - blk.half_z;
        if (qz_lb >= radius) { continue; }
        let half_h = blk.height * 0.5;
        let qy_lb = abs(qc.y - half_h) - half_h;
        if (qy_lb >= radius) { continue; }
        let qb = vec3f(dx_lb, qy_lb, qz_lb) + 0.32;
        let d_blk = length(max(qb, vec3f(0.0))) + min(max(qb.x, max(qb.y, qb.z)), 0.0) - 0.32;
        if (d_blk < radius) {
            flags |= (1u << i);
        }
    }
    if (evalDeckDist(c, qc) < radius) {
        flags |= 0x100u;
    }
    if (c.x < 18.8 + radius || c.x > 209.2 - radius || qc.z < -134.5 + radius || qc.y < 0.55 + radius) {
        flags |= 0x200u;
    }
    return flags;
}

fn evalRiverScene(p: vec3f) -> vec3f {
    let q = toFlumeLocal(p);
    let deck = sdBox(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0)) - 0.4;
    let rails = sdBox(vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z), vec3f(1.2, 1.15, 138.4)) - 0.25;
    let top_plinth = sdBox(p - vec3f(FLUME_CX, blocks.top_y - 2.8, blocks.top_z - 8.5), vec3f(FLUME_HW + 2.4, 3.2, 9.0)) - 0.4;
    var res = opMin(vec2f(min(deck, top_plinth), MAT_SLATE), vec2f(rails, MAT_TRIM));
    var best_d = res.x;
    var best_mat = res.y;
    var best_bid = 0.0;

    let count = min(blocks.count, 8u);
    for (var i = 0u; i < count; i++) {
        let blk = blocks.items[i];
        let dx_lb = abs(p.x - blk.pos.x) - blk.half_x;
        if (dx_lb >= best_d) { continue; }
        let qz_lb = abs(q.z - blk.blk_qz) - blk.half_z;
        if (qz_lb >= best_d) { continue; }
        let half_h = blk.height * 0.5;
        let qy_lb = abs(q.y - half_h) - half_h;
        if (qy_lb >= best_d) { continue; }
        let qb = vec3f(dx_lb, qy_lb, qz_lb) + 0.32;
        let d_blk = length(max(qb, vec3f(0.0))) + min(max(qb.x, max(qb.y, qb.z)), 0.0) - 0.32;
        if (d_blk < best_d) {
            best_d = d_blk;
            best_mat = select(select(MAT_OAK, MAT_CEDAR, blk.tone == 1u), MAT_WALNUT, blk.tone == 2u);
            best_bid = f32(i + 1u);
        }
    }
    return vec3f(best_d, best_mat, best_bid);
}

fn sceneSdfDist(p: vec3f) -> f32 {
    let q = toFlumeLocal(p);
    var best_d = evalDeckDist(p, q);

    let count = min(blocks.count, 8u);
    for (var i = 0u; i < count; i++) {
        let blk = blocks.items[i];
        let dx_lb = abs(p.x - blk.pos.x) - blk.half_x;
        if (dx_lb >= best_d) { continue; }
        let qz_lb = abs(q.z - blk.blk_qz) - blk.half_z;
        if (qz_lb >= best_d) { continue; }
        let half_h = blk.height * 0.5;
        let qy_lb = abs(q.y - half_h) - half_h;
        if (qy_lb >= best_d) { continue; }
        let qb = vec3f(dx_lb, qy_lb, qz_lb) + 0.32;
        let d_blk = length(max(qb, vec3f(0.0))) + min(max(qb.x, max(qb.y, qb.z)), 0.0) - 0.32;
        best_d = min(best_d, d_blk);
    }
    return best_d;
}

fn sceneSdfDistBoundMasked(p: vec3f, q: vec3f, max_d: f32, flags: u32) -> f32 {
    var m = flags & 0xFFu;
    if (m == 0u && q.y > 4.0) {
        return max_d;
    }
    var best_d = max_d;
    if ((flags & 0x100u) != 0u) {
        best_d = min(best_d, evalDeckDist(p, q));
    }

    while (m != 0u) {
        let i = countTrailingZeros(m);
        m &= m - 1u;
        let blk = blocks.items[i];
        let dx_lb = abs(p.x - blk.pos.x) - blk.half_x;
        if (dx_lb >= best_d) { continue; }
        let qz_lb = abs(q.z - blk.blk_qz) - blk.half_z;
        if (qz_lb >= best_d) { continue; }
        let half_h = blk.height * 0.5;
        let qy_lb = abs(q.y - half_h) - half_h;
        if (qy_lb >= best_d) { continue; }
        let qb = vec3f(dx_lb, qy_lb, qz_lb) + 0.32;
        let d_blk = length(max(qb, vec3f(0.0))) + min(max(qb.x, max(qb.y, qb.z)), 0.0) - 0.32;
        best_d = min(best_d, d_blk);
    }
    return best_d;
}

fn sceneSdfNormalAtMasked(p: vec3f, q: vec3f, d0: f32, flags: u32) -> vec3f {
    let margin = d0 + 0.54;
    var near_mask = 0u;
    var cand = flags & 0xFFu;
    while (cand != 0u) {
        let i = countTrailingZeros(cand);
        cand &= cand - 1u;
        let blk = blocks.items[i];
        if (abs(p.x - blk.pos.x) - blk.half_x < margin &&
            abs(q.z - blk.blk_qz) - blk.half_z < margin &&
            abs(q.y - blk.height * 0.5) - blk.height * 0.5 < margin) {
            near_mask |= (1u << i);
        }
    }

    // Exact flat slanted deck normal (0 SDF taps)
    if (near_mask == 0u && abs(q.x) < (FLUME_HW - 0.8) - margin && q.z > -133.0 + margin && q.z < 135.0 && q.y > -1.0) {
        return vec3f(0.0, blocks.flume_cos, blocks.flume_sin);
    }

    let deck_near = ((flags & 0x100u) != 0u) && (evalDeckDist(p, q) < margin);
    let e = 0.145;
    let k0 = vec3f( 1.0, -1.0, -1.0);
    let k1 = vec3f(-1.0, -1.0,  1.0);
    let k2 = vec3f(-1.0,  1.0, -1.0);
    let k3 = vec3f( 1.0,  1.0,  1.0);

    var d_t0 = 1e5; var d_t1 = 1e5; var d_t2 = 1e5; var d_t3 = 1e5;
    let p0 = p + k0 * e; let p1 = p + k1 * e; let p2 = p + k2 * e; let p3 = p + k3 * e;
    let q0 = toFlumeLocal(p0); let q1 = toFlumeLocal(p1);
    let q2 = toFlumeLocal(p2); let q3 = toFlumeLocal(p3);
    if (deck_near) {
        d_t0 = evalDeckDist(p0, q0);
        d_t1 = evalDeckDist(p1, q1);
        d_t2 = evalDeckDist(p2, q2);
        d_t3 = evalDeckDist(p3, q3);
    }

    var m = near_mask;
    while (m != 0u) {
        let i = countTrailingZeros(m);
        m &= m - 1u;
        let blk = blocks.items[i];
        d_t0 = min(d_t0, evalSingleWoodBlockLocal(p0.x, q0, blk));
        d_t1 = min(d_t1, evalSingleWoodBlockLocal(p1.x, q1, blk));
        d_t2 = min(d_t2, evalSingleWoodBlockLocal(p2.x, q2, blk));
        d_t3 = min(d_t3, evalSingleWoodBlockLocal(p3.x, q3, blk));
    }

    let g = k0 * d_t0 + k1 * d_t1 + k2 * d_t2 + k3 * d_t3;
    let len = length(g);
    return select(vec3f(0.0, blocks.flume_cos, blocks.flume_sin), g / len, len > 1e-5);
}

fn sceneSdfNormalAt(p: vec3f, d0: f32) -> vec3f {
    let count = min(blocks.count, 8u);
    let all_planks = select((1u << count) - 1u, 0u, count == 0u);
    return sceneSdfNormalAtMasked(p, toFlumeLocal(p), d0, 0x100u | all_planks);
}

fn sceneSdfNormal(p: vec3f) -> vec3f {
    return sceneSdfNormalAt(p, sceneSdfDist(p));
}

fn sceneObstacleVelocity(p: vec3f) -> vec3f {
    let si = blocks.selected_idx;
    if (si < 0 || u32(si) >= min(blocks.count, 8u)) {
        return vec3f(0.0);
    }
    let blk = blocks.items[u32(si)];
    if (dot(blk.vel, blk.vel) > 1e-4) {
        let br = blk.half_x + blk.height + 3.0;
        let c_off = p - (blk.pos + vec3f(0.0, blk.height * 0.5, 0.0));
        if (dot(c_off, c_off) < br * br) {
            return blk.vel;
        }
    }
    return vec3f(0.0);
}
