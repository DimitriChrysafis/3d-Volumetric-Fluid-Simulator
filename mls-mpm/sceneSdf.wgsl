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
const FLUME_MID_Y: f32 = 112.0;
const FLUME_MID_Z: f32 = 169.0;
const FLUME_HALF_L: f32 = 138.0;
const CREASE_DELTA: f32 = 0.5;
const WF_MAX_H: f32 = 76.0;
const WF_MAX_LIP_Y: f32 = 228.0;
const WF_BACK_H: f32 = 7.6;

struct WfBox {
    c: vec3f,
    b: vec3f,
    r: f32,
    mat: f32,
}

fn wfLipY() -> f32 {
    return min(blocks.top_y + WF_MAX_H, WF_MAX_LIP_Y);
}

fn wfHeight() -> f32 {
    return max(0.0, wfLipY() - blocks.top_y);
}

fn wfSpillBackZ() -> f32 {
    return blocks.top_z - 16.0;
}

// 9 waterfall primitives (IDs 10..18):
// 10 = main slate cliff monolith, 11 = raised rear headwall (Mother Duck perch), 12 = upper spillway side curbs (mirrored X),
// 13..18 = 6 staggered protruding rock/timber ledges sticking out from the waterfall face!
fn wfBoxByIdx(k: u32) -> WfBox {
    let lip_y = wfLipY();
    let wf_h = max(0.0, lip_y - blocks.top_y);
    let tz = blocks.top_z;
    let zf = tz + 1.5;
    if (k == 0u) {
        let y_lo = blocks.top_y - 6.4;
        let cy = 0.5 * (y_lo + lip_y);
        let hy = max(1.0, 0.5 * (lip_y - y_lo) - 0.5);
        return WfBox(vec3f(FLUME_CX, cy, tz - 12.0), vec3f(FLUME_HW + 2.4, hy, 13.0), 0.5, MAT_SLATE);
    }
    if (k == 1u) {
        return WfBox(vec3f(FLUME_CX, lip_y + 3.6, tz - 21.0), vec3f(FLUME_HW + 2.4, 3.6, 4.5), 0.4, MAT_SLATE);
    }
    if (k == 2u) {
        // Upper spillway trim curbs (evaluated using abs(p.x - FLUME_CX) - (FLUME_HW + 1.4))
        return WfBox(vec3f(FLUME_HW + 1.4, lip_y + 3.5, tz - 11.8), vec3f(1.2, 3.5, 13.4), 0.25, MAT_TRIM);
    }
    if (k == 3u) {
        return WfBox(vec3f(54.0, lip_y - 0.24 * wf_h, zf + 12.0), vec3f(24.0, 4.2, 12.5), 0.55, MAT_SLATE);
    }
    if (k == 4u) {
        return WfBox(vec3f(164.0, lip_y - 0.29 * wf_h, zf + 13.0), vec3f(23.0, 4.0, 13.5), 0.42, MAT_CEDAR);
    }
    if (k == 5u) {
        return WfBox(vec3f(114.0, lip_y - 0.50 * wf_h, zf + 16.0), vec3f(27.0, 4.8, 16.5), 0.65, MAT_SLATE);
    }
    if (k == 6u) {
        return WfBox(vec3f(36.0, lip_y - 0.57 * wf_h, zf + 14.5), vec3f(14.0, 3.8, 15.0), 0.40, MAT_WALNUT);
    }
    if (k == 7u) {
        return WfBox(vec3f(76.0, lip_y - 0.74 * wf_h, zf + 17.5), vec3f(19.0, 4.2, 18.0), 0.45, MAT_OAK);
    }
    return WfBox(vec3f(160.0, lip_y - 0.76 * wf_h, zf + 17.0), vec3f(25.0, 4.6, 17.5), 0.60, MAT_SLATE);
}

fn evalWfBoxDist(p: vec3f, k: u32) -> f32 {
    let wb = wfBoxByIdx(k);
    if (k == 2u) {
        return sdBox(vec3f(abs(p.x - FLUME_CX) - wb.c.x, p.y - wb.c.y, p.z - wb.c.z), wb.b) - wb.r;
    }
    return sdBox(p - wb.c, wb.b) - wb.r;
}

fn evalWaterfallDist(p: vec3f) -> f32 {
    let lip_y = wfLipY();
    let wf_h = max(0.0, lip_y - blocks.top_y);
    let tz = blocks.top_z;
    var best_d = evalWfBoxDist(p, 0u);
    best_d = min(best_d, evalWfBoxDist(p, 1u));
    best_d = min(best_d, evalWfBoxDist(p, 2u));
    if (wf_h >= 26.0 && p.z > tz - 4.0 && p.z < tz + 43.0 && p.y < lip_y + 2.0 && p.y > blocks.top_y - 4.0) {
        for (var k = 3u; k < 9u; k++) {
            best_d = min(best_d, evalWfBoxDist(p, k));
        }
    }
    return best_d;
}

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
    let wf_d = evalWaterfallDist(p);

    var res = vec2f(min(deck, wf_d), MAT_SLATE);
    res = opMin(res, vec2f(rails, MAT_TRIM));
    return res;
}

fn evalDeckDist(p: vec3f, q: vec3f) -> f32 {
    var best_d = sdBox(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0)) - 0.4;
    let rails_lb = max(abs(abs(q.x) - (FLUME_HW + 1.4)) - 1.45, abs(q.y - 0.45) - 1.4);
    if (rails_lb < best_d) {
        best_d = min(best_d, sdBox(vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z), vec3f(1.2, 1.15, 138.4)) - 0.25);
    }
    let lip_y = wfLipY();
    let wf_lb = max(
        abs(p.x - FLUME_CX) - (FLUME_HW + 3.0),
        max(
            max(blocks.top_y - 6.8 - p.y, p.y - (lip_y + 8.2)),
            max(blocks.top_z - 26.2 - p.z, p.z - (blocks.top_z + 39.0))
        )
    );
    if (wf_lb < best_d) {
        best_d = min(best_d, evalWaterfallDist(p));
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
    let deck_lb = max(abs(qc.x) - 97.4, max(abs(qc.y + 3.2) - 3.6, abs(qc.z) - 138.4));
    let rails_lb = max(abs(abs(qc.x) - (FLUME_HW + 1.4)) - 1.45, max(abs(qc.y - 0.45) - 1.4, abs(qc.z) - 138.65));
    if (min(deck_lb, rails_lb) < radius) {
        flags |= 0x100u;
    }
    let lip_y = wfLipY();
    let wf_lb = max(
        abs(c.x - FLUME_CX) - (FLUME_HW + 3.0),
        max(
            max(blocks.top_y - 6.8 - c.y, c.y - (lip_y + 8.2)),
            max(blocks.top_z - 26.2 - c.z, c.z - (blocks.top_z + 39.0))
        )
    );
    if (wf_lb < radius) {
        flags |= 0x400u;
    }
    if (c.x < 18.8 + radius || c.x > 209.2 - radius || c.z < wfSpillBackZ() + 1.5 + radius || qc.y < 0.55 + radius) {
        flags |= 0x200u;
    }
    return flags;
}

fn aabbGapSq(amin: vec3f, amax: vec3f, bmin: vec3f, bmax: vec3f) -> f32 {
    let gap = max(max(bmin - amax, amin - bmax), vec3f(0.0));
    return dot(gap, gap);
}

// Exact rotated flume AABB workgroup pruning flags for world-space box [lo, hi]
fn computeWgSdfFlagsAabb(lo: vec3f, hi: vec3f, max_move: f32, max_d: f32) -> u32 {
    let c = 0.5 * (lo + hi);
    let h = 0.5 * (hi - lo);
    let qc = toFlumeLocal(c);
    let ac = abs(blocks.flume_cos);
    let as_ = abs(blocks.flume_sin);
    let fh = vec3f(h.x, h.y * ac + h.z * as_, h.y * as_ + h.z * ac);
    let qmin = qc - fh;
    let qmax = qc + fh;

    let E = max_move + max_d + 0.05;
    let E_plank = E + CREASE_DELTA;
    let E_plank2 = E_plank * E_plank;

    var flags = 0u;
    let count = min(blocks.count, 8u);
    for (var i = 0u; i < count; i++) {
        let blk = blocks.items[i];
        let gx = max(max((blk.pos.x - blk.half_x) - hi.x, lo.x - (blk.pos.x + blk.half_x)), 0.0);
        if (gx >= E_plank) { continue; }
        let gz = max(max((blk.blk_qz - blk.half_z) - qmax.z, qmin.z - (blk.blk_qz + blk.half_z)), 0.0);
        if (gz >= E_plank) { continue; }
        let gy = max(max(-qmax.y, qmin.y - blk.height), 0.0);
        if (gy >= E_plank) { continue; }
        if (gx * gx + gy * gy + gz * gz < E_plank2) {
            flags |= (1u << i);
        }
    }

    let E_deck = select(E, E + CREASE_DELTA, flags != 0u);
    let deck_r = E_deck + 0.4;
    let rail_r = E_deck + 0.25;
    var deck_hit = aabbGapSq(qmin, qmax, vec3f(-(FLUME_HW + 1.0), -6.4, -138.0), vec3f(FLUME_HW + 1.0, 0.0, 138.0)) < deck_r * deck_r;
    if (!deck_hit) {
        let lgx = max(max(-(FLUME_HW + 2.6) - qmax.x, qmin.x + (FLUME_HW + 0.2)), 0.0);
        let rgx = max(max((FLUME_HW + 0.2) - qmax.x, qmin.x - (FLUME_HW + 2.6)), 0.0);
        let rail_gap = vec3f(
            min(lgx, rgx),
            max(max(-0.70 - qmax.y, qmin.y - 1.60), 0.0),
            max(max(-138.4 - qmax.z, qmin.z - 138.4), 0.0),
        );
        deck_hit = dot(rail_gap, rail_gap) < rail_r * rail_r;
    }
    if (deck_hit) {
        flags |= 0x100u;
    }

    let lip_y = wfLipY();
    let wf_min = vec3f(FLUME_CX - (FLUME_HW + 3.0), blocks.top_y - 6.8, blocks.top_z - 26.2);
    let wf_max = vec3f(FLUME_CX + (FLUME_HW + 3.0), lip_y + 8.2, blocks.top_z + 39.0);
    let wf_r = E + CREASE_DELTA + 0.65;
    if (aabbGapSq(lo, hi, wf_min, wf_max) < wf_r * wf_r) {
        flags |= 0x400u;
    }

    let T_guard = max_move + 0.05;
    if (lo.x < 18.8 + T_guard || hi.x > 209.2 - T_guard || lo.z < wfSpillBackZ() + 1.5 + T_guard || (qmin.z < 135.5 + T_guard && qmax.z > -135.5 - T_guard && qmin.y < 0.55 + T_guard)) {
        flags |= 0x200u;
    }
    return flags;
}

fn evalRiverScene(p: vec3f) -> vec3f {
    let q = toFlumeLocal(p);
    var res = vec2f(sdBox(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0)) - 0.4, MAT_SLATE);
    let lip_y = wfLipY();
    let wf_lb = max(
        abs(p.x - FLUME_CX) - (FLUME_HW + 3.0),
        max(
            max(blocks.top_y - 6.8 - p.y, p.y - (lip_y + 8.2)),
            max(blocks.top_z - 26.2 - p.z, p.z - (blocks.top_z + 39.0))
        )
    );
    if (wf_lb <= res.x) {
        let wf_h = max(0.0, lip_y - blocks.top_y);
        let max_k = select(3u, 9u, wf_h >= 26.0);
        for (var k = 0u; k < max_k; k++) {
            let wb = wfBoxByIdx(k);
            let rel = select(p - wb.c, vec3f(abs(p.x - FLUME_CX) - wb.c.x, p.y - wb.c.y, p.z - wb.c.z), k == 2u);
            res = opMin(res, vec2f(sdBox(rel, wb.b) - wb.r, wb.mat));
        }
    }
    let rails_lb = max(abs(abs(q.x) - (FLUME_HW + 1.4)) - 1.45, abs(q.y - 0.45) - 1.4);
    if (!(rails_lb > res.x)) {
        let rails = sdBox(vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z), vec3f(1.2, 1.15, 138.4)) - 0.25;
        res = opMin(res, vec2f(rails, MAT_TRIM));
    }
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
    let has_wf = (flags & 0x400u) != 0u;
    if (m == 0u && !has_wf && ((q.y > 1.85 + max_d && q.z > -128.0) || q.y > 4.0)) {
        return max_d;
    }
    var best_d = max_d;
    if ((flags & 0x100u) != 0u) {
        let deck_d = sdBox(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0)) - 0.4;
        best_d = min(best_d, deck_d);
        let rails_lb = max(abs(abs(q.x) - (FLUME_HW + 1.4)) - 1.45, abs(q.y - 0.45) - 1.4);
        if (rails_lb < best_d) {
            best_d = min(best_d, sdBox(vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z), vec3f(1.2, 1.15, 138.4)) - 0.25);
        }
    }
    if (has_wf) {
        best_d = min(best_d, evalWaterfallDist(p));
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

    // Analytic single-plank face normal (0 SDF taps on 85-90% of plank face area)
    if (!deck_near && near_mask != 0u && (near_mask & (near_mask - 1u)) == 0u) {
        let blk = blocks.items[countTrailingZeros(near_mask)];
        let half_h = blk.height * 0.5;
        let rel = vec3f(p.x - blk.pos.x, q.y - half_h, q.z - blk.blk_qz);
        let a = abs(rel) - vec3f(blk.half_x - 0.32, half_h - 0.32, blk.half_z - 0.32);
        var k = 0u;
        var amax = a.x;
        var a_other = max(a.y, a.z);
        var rel_k = rel.x;
        if (a.y > amax) {
            k = 1u; amax = a.y; a_other = max(a.x, a.z); rel_k = rel.y;
        }
        if (a.z > amax) {
            k = 2u; amax = a.z; a_other = max(a.x, a.y); rel_k = rel.z;
        }
        if (abs(rel_k) > 0.26 && a_other < -0.26 && (amax > 0.26 || amax - a_other > 0.51)) {
            let s = select(-1.0, 1.0, rel_k >= 0.0);
            var nl = vec3f(0.0);
            nl = select(nl, vec3f(s, 0.0, 0.0), k == 0u);
            nl = select(nl, vec3f(0.0, s, 0.0), k == 1u);
            nl = select(nl, vec3f(0.0, 0.0, s), k == 2u);
            return vec3f(
                nl.x,
                nl.y * blocks.flume_cos - nl.z * blocks.flume_sin,
                nl.y * blocks.flume_sin + nl.z * blocks.flume_cos,
            );
        }
    }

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
    let d2 = dot(g, g);
    return select(vec3f(0.0, blocks.flume_cos, blocks.flume_sin), g * inverseSqrt(d2), d2 > 1e-10);
}

fn sceneSdfNormalAt(p: vec3f, d0: f32) -> vec3f {
    let count = min(blocks.count, 8u);
    let all_planks = select((1u << count) - 1u, 0u, count == 0u);
    return sceneSdfNormalAtMasked(p, toFlumeLocal(p), d0, 0x100u | all_planks);
}

fn sceneSdfNormal(p: vec3f) -> vec3f {
    return sceneSdfNormalAt(p, sceneSdfDist(p));
}

fn flumeToWorldNormal(nl: vec3f) -> vec3f {
    return vec3f(
        nl.x,
        nl.y * blocks.flume_cos - nl.z * blocks.flume_sin,
        nl.y * blocks.flume_sin + nl.z * blocks.flume_cos,
    );
}

fn sdBoxNormal(rel: vec3f, b: vec3f) -> vec3f {
    let qb = abs(rel) - b;
    let c = max(qb, vec3f(0.0));
    let len2 = dot(c, c);
    if (len2 > 1e-12) {
        let sgn = select(vec3f(-1.0), vec3f(1.0), rel >= vec3f(0.0));
        return sgn * c * inverseSqrt(len2);
    }
    if (qb.x >= qb.y && qb.x >= qb.z) {
        return vec3f(select(-1.0, 1.0, rel.x >= 0.0), 0.0, 0.0);
    }
    if (qb.y >= qb.z) {
        return vec3f(0.0, select(-1.0, 1.0, rel.y >= 0.0), 0.0);
    }
    return vec3f(0.0, 0.0, select(-1.0, 1.0, rel.z >= 0.0));
}

fn evalPrimitiveNormal(id: u32, p: vec3f, q: vec3f) -> vec3f {
    if (id == 8u) {
        let m_in = min(q.y, 0.0);
        if (q.y > -3.2 && abs(q.x) < (FLUME_HW + 1.0) + m_in && abs(q.z) < 138.0 + m_in) {
            return vec3f(0.0, blocks.flume_cos, blocks.flume_sin);
        }
        let nl = sdBoxNormal(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0));
        return flumeToWorldNormal(nl);
    }
    if (id == 9u) {
        var nl = sdBoxNormal(vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z), vec3f(1.2, 1.15, 138.4));
        nl.x *= select(-1.0, 1.0, q.x >= 0.0);
        return flumeToWorldNormal(nl);
    }
    if (id >= 10u && id <= 18u) {
        let k = id - 10u;
        let wb = wfBoxByIdx(k);
        if (k == 2u) {
            var nl = sdBoxNormal(vec3f(abs(p.x - FLUME_CX) - wb.c.x, p.y - wb.c.y, p.z - wb.c.z), wb.b);
            nl.x *= select(-1.0, 1.0, p.x >= FLUME_CX);
            return nl;
        }
        return sdBoxNormal(p - wb.c, wb.b);
    }
    let blk = blocks.items[id];
    let half_h = blk.height * 0.5;
    let nl = sdBoxNormal(
        vec3f(p.x - blk.pos.x, q.y - half_h, q.z - blk.blk_qz),
        vec3f(blk.half_x - 0.32, half_h - 0.32, blk.half_z - 0.32),
    );
    return flumeToWorldNormal(nl);
}

fn evalSceneSdfHit(p: vec3f, q: vec3f, flags: u32, max_d: f32) -> vec4f {
    var m = flags & 0xFFu;
    let has_wf = (flags & 0x400u) != 0u;
    if (m == 0u && !has_wf && ((q.y > 1.85 + max_d && q.z > -128.0) || q.y > 4.0)) {
        return vec4f(max_d, 0.0, 1.0, 0.0);
    }

    var d1 = max_d;
    var id1 = 255u;
    var d2 = 1e5;
    var id2 = 255u;

    if ((flags & 0x100u) != 0u) {
        let deck_lb = max(abs(q.x) - (FLUME_HW + 1.4), max(abs(q.y + 3.2) - 3.6, abs(q.z) - 138.4));
        if (deck_lb < d1 + CREASE_DELTA) {
            let d = sdBox(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0)) - 0.4;
            if (d < d1) {
                d1 = d;
                id1 = 8u;
            } else if (d < d2) {
                d2 = d;
                id2 = 8u;
            }
        }
        let rails_lb = max(abs(abs(q.x) - (FLUME_HW + 1.4)) - 1.45, max(abs(q.y - 0.45) - 1.4, abs(q.z) - 138.65));
        if (rails_lb < d1 + CREASE_DELTA) {
            let d = sdBox(vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z), vec3f(1.2, 1.15, 138.4)) - 0.25;
            if (d < d1) {
                if (id1 != 255u) {
                    d2 = d1;
                    id2 = id1;
                }
                d1 = d;
                id1 = 9u;
            } else if (d < d2) {
                d2 = d;
                id2 = 9u;
            }
        }
    }

    if (has_wf) {
        let lip_y = wfLipY();
        let wf_h = max(0.0, lip_y - blocks.top_y);
        let max_k = select(3u, 9u, wf_h >= 26.0);
        for (var k = 0u; k < max_k; k++) {
            let wb = wfBoxByIdx(k);
            let rel = select(p - wb.c, vec3f(abs(p.x - FLUME_CX) - wb.c.x, p.y - wb.c.y, p.z - wb.c.z), k == 2u);
            let lb = max(abs(rel.x) - (wb.b.x + wb.r), max(abs(rel.y) - (wb.b.y + wb.r), abs(rel.z) - (wb.b.z + wb.r)));
            if (lb >= d1 + CREASE_DELTA) { continue; }
            let d = sdBox(rel, wb.b) - wb.r;
            if (d < d1) {
                if (id1 != 255u) {
                    d2 = d1;
                    id2 = id1;
                }
                d1 = d;
                id1 = 10u + k;
            } else if (d < d2) {
                d2 = d;
                id2 = 10u + k;
            }
        }
    }

    while (m != 0u) {
        let i = countTrailingZeros(m);
        m &= m - 1u;
        let thresh = d1 + CREASE_DELTA;
        let blk = blocks.items[i];
        let dx_lb = abs(p.x - blk.pos.x) - blk.half_x;
        if (dx_lb >= thresh) { continue; }
        let qz_lb = abs(q.z - blk.blk_qz) - blk.half_z;
        if (qz_lb >= thresh) { continue; }
        let half_h = blk.height * 0.5;
        let qy_lb = abs(q.y - half_h) - half_h;
        if (qy_lb >= thresh) { continue; }
        let qb = vec3f(dx_lb, qy_lb, qz_lb) + 0.32;
        let d = length(max(qb, vec3f(0.0))) + min(max(qb.x, max(qb.y, qb.z)), 0.0) - 0.32;
        if (d < d1) {
            if (id1 != 255u) {
                d2 = d1;
                id2 = id1;
            }
            d1 = d;
            id1 = i;
        } else if (d < d2) {
            d2 = d;
            id2 = i;
        }
    }

    if (id1 == 255u) {
        return vec4f(max_d, 0.0, 1.0, 0.0);
    }

    var n = evalPrimitiveNormal(id1, p, q);
    if (id2 != 255u && (d2 - d1) < CREASE_DELTA) {
        let n2 = evalPrimitiveNormal(id2, p, q);
        let t = clamp((d2 - d1) * (1.0 / CREASE_DELTA), 0.0, 1.0);
        let w = t * t * (3.0 - 2.0 * t);
        let blend_w = 0.5 * (1.0 - w);
        let nb = mix(n, n2, blend_w);
        let nb2 = dot(nb, nb);
        n = select(n, nb * inverseSqrt(nb2), nb2 > 1e-8);
    }
    return vec4f(d1, n);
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
