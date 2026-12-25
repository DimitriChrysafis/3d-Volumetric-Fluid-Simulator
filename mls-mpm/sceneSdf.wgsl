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

fn wfSpillBackZ() -> f32 {
    return blocks.top_z - 16.0;
}

// 3 waterfall primitives (IDs 10..12):
// 10 = main slate cliff monolith, 11 = raised rear headwall (Mother Duck perch), 12 = upper spillway side curbs (mirrored X)
fn wfBoxByIdx(k: u32) -> WfBox {
    let lip_y = wfLipY();
    let tz = blocks.top_z;
    if (k == 0u) {
        let y_lo = blocks.top_y - 6.4;
        let cy = 0.5 * (y_lo + lip_y);
        let hy = max(1.0, 0.5 * (lip_y - y_lo) - 0.5);
        return WfBox(vec3f(FLUME_CX, cy, tz - 12.0), vec3f(FLUME_HW + 2.4, hy, 13.0), 0.5, MAT_SLATE);
    }
    if (k == 1u) {
        return WfBox(vec3f(FLUME_CX, lip_y + 3.6, tz - 21.0), vec3f(FLUME_HW + 2.4, 3.6, 4.5), 0.4, MAT_SLATE);
    }
    // Upper spillway trim curbs (evaluated using abs(p.x - FLUME_CX) - (FLUME_HW + 1.4))
    return WfBox(vec3f(FLUME_HW + 1.4, lip_y + 3.5, tz - 11.8), vec3f(1.2, 3.5, 13.4), 0.25, MAT_TRIM);
}

fn evalWaterfallDist(p: vec3f) -> f32 {
    let lip_y = wfLipY();
    let tz = blocks.top_z;
    let y_lo = blocks.top_y - 6.4;
    let cy0 = 0.5 * (y_lo + lip_y);
    let hy0 = max(1.0, 0.5 * (lip_y - y_lo) - 0.5);
    let px = p.x - FLUME_CX;
    let d0 = sdBox(vec3f(px, p.y - cy0, p.z - (tz - 12.0)), vec3f(FLUME_HW + 2.4, hy0, 13.0)) - 0.5;
    let d1 = sdBox(vec3f(px, p.y - (lip_y + 3.6), p.z - (tz - 21.0)), vec3f(FLUME_HW + 2.4, 3.6, 4.5)) - 0.4;
    let d2 = sdBox(vec3f(abs(px) - (FLUME_HW + 1.4), p.y - (lip_y + 3.5), p.z - (tz - 11.8)), vec3f(1.2, 3.5, 13.4)) - 0.25;
    return min(d0, min(d1, d2));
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

// Transform world sim point into rigid-body rotated deck-local frame:
// q.x = across river (0 at center), q.y = perpendicular height above deck, q.z = distance along deck (-138 top .. +138 end)
fn toFlumeLocal(p: vec3f) -> vec3f {
    let d = p - vec3f(FLUME_CX, FLUME_MID_Y, FLUME_MID_Z);
    let qy = d.y * blocks.flume_cos + d.z * blocks.flume_sin;
    let qz = -d.y * blocks.flume_sin + d.z * blocks.flume_cos;
    return vec3f(d.x, qy, qz);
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
            max(blocks.top_z - 26.2 - p.z, p.z - (blocks.top_z + 3.0))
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
    let E_c = E + CREASE_DELTA;
    let E2 = E * E;
    let E_c2 = E_c * E_c;

    var hit_mask = 0u;
    var crease_mask = 0u;
    let count = min(blocks.count, 8u);
    for (var i = 0u; i < count; i++) {
        let bqz = blocks.items[i].blk_qz;
        let hz = blocks.items[i].half_z;
        let gz = max(max((bqz - hz) - qmax.z, qmin.z - (bqz + hz)), 0.0);
        if (gz >= E_c) { continue; }
        let bx = blocks.items[i].pos.x;
        let hx = blocks.items[i].half_x;
        let gx = max(max((bx - hx) - hi.x, lo.x - (bx + hx)), 0.0);
        if (gx >= E_c) { continue; }
        let h_blk = blocks.items[i].height;
        let gy = max(max(-qmax.y, qmin.y - h_blk), 0.0);
        if (gy >= E_c) { continue; }
        let gx2 = gx * gx;
        let flume_yz2 = gy * gy + gz * gz;
        if (gx2 + flume_yz2 >= E_c2) { continue; }
        let hh = h_blk * 0.5;
        let cy_w = blocks.items[i].pos.y + hh * blocks.flume_cos;
        let cz_w = blocks.items[i].pos.z + hh * blocks.flume_sin;
        let hy_w = hh * ac + hz * as_;
        let hz_w = hh * as_ + hz * ac;
        let gwy = max(max((cy_w - hy_w) - hi.y, lo.y - (cy_w + hy_w)), 0.0);
        let gwz = max(max((cz_w - hz_w) - hi.z, lo.z - (cz_w + hz_w)), 0.0);
        let d2 = gx2 + max(flume_yz2, gwy * gwy + gwz * gwz);
        if (d2 < E_c2) {
            let bit = 1u << i;
            crease_mask |= bit;
            if (d2 < E2) {
                hit_mask |= bit;
            }
        }
    }

    let deck_e = E + 0.4;
    let deck_c = E_c + 0.4;
    let deck_d2 = aabbGapSq(qmin, qmax, vec3f(-(FLUME_HW + 1.0), -6.4, -138.0), vec3f(FLUME_HW + 1.0, 0.0, 138.0));
    let deck_crease = deck_d2 < deck_c * deck_c;
    let deck_hit = deck_d2 < deck_e * deck_e;

    let rail_e = E + 0.25;
    let rail_c = E_c + 0.25;
    let lgx_r = max(max(-(FLUME_HW + 2.6) - qmax.x, qmin.x + (FLUME_HW + 0.2)), 0.0);
    let rgx_r = max(max((FLUME_HW + 0.2) - qmax.x, qmin.x - (FLUME_HW + 2.6)), 0.0);
    let rail_gx = min(lgx_r, rgx_r);
    var rail_crease = false;
    var rail_hit = false;
    if (rail_gx < rail_c) {
        let rail_gy = max(max(-0.70 - qmax.y, qmin.y - 1.60), 0.0);
        let rail_gz = max(max(-138.4 - qmax.z, qmin.z - 138.4), 0.0);
        let rail_d2 = rail_gx * rail_gx + rail_gy * rail_gy + rail_gz * rail_gz;
        rail_crease = rail_d2 < rail_c * rail_c;
        rail_hit = rail_d2 < rail_e * rail_e;
    }
    if (deck_crease || rail_crease) {
        crease_mask |= 0x100u;
    }
    if (deck_hit || rail_hit) {
        hit_mask |= 0x100u;
    }

    let tz = blocks.top_z;
    var wf12_crease = false;
    let wf_gz_all = max(max((tz - 25.9) - hi.z, lo.z - (tz + 1.85)), 0.0);
    if (wf_gz_all < E_c) {
        let lip_y = wfLipY();
        let wf0_d2 = aabbGapSq(lo, hi, vec3f(15.1, blocks.top_y - 6.4, tz - 25.5), vec3f(212.9, lip_y, tz + 1.5));
        let wf1_d2 = aabbGapSq(lo, hi, vec3f(15.2, lip_y - 0.4, tz - 25.9), vec3f(212.8, lip_y + 7.6, tz - 16.1));
        let lgx2 = max(max((FLUME_CX - 98.85) - hi.x, lo.x - (FLUME_CX - 95.95)), 0.0);
        let rgx2 = max(max((FLUME_CX + 95.95) - hi.x, lo.x - (FLUME_CX + 98.85)), 0.0);
        let wf2_gap = vec3f(
            min(lgx2, rgx2),
            max(max((lip_y - 0.25) - hi.y, lo.y - (lip_y + 7.25)), 0.0),
            max(max((tz - 25.45) - hi.z, lo.z - (tz + 1.85)), 0.0),
        );
        let wf2_d2 = dot(wf2_gap, wf2_gap);
        let wf12_d2 = min(wf1_d2, wf2_d2);
        wf12_crease = wf12_d2 < E_c2;
        let wf_d2 = min(wf0_d2, wf12_d2);
        if (wf_d2 < E_c2) {
            crease_mask |= 0x400u;
            if (wf_d2 < E2) {
                hit_mask |= 0x400u;
            }
        }
    }

    var flags = select(0u, crease_mask, hit_mask != 0u);
    if ((flags & 0x100u) != 0u) {
        if (!rail_crease) {
            flags |= 0x1000u;
        }
    } else if ((flags & 0x400u) != 0u && !wf12_crease) {
        flags |= 0x1000u;
    }

    let T_guard = max_move + 0.05;
    if (lo.x < 18.8 + T_guard || hi.x > 209.2 - T_guard || lo.z < wfSpillBackZ() + 1.5 + T_guard || (qmin.z < 135.5 + T_guard && qmax.z > -135.5 - T_guard && qmin.y < 0.55 + T_guard)) {
        flags |= 0x200u;
    }
    return flags;
}

fn flumeToWorldNormal(nl: vec3f) -> vec3f {
    return vec3f(
        nl.x,
        nl.y * blocks.flume_cos - nl.z * blocks.flume_sin,
        nl.y * blocks.flume_sin + nl.z * blocks.flume_cos,
    );
}

fn evalQbDist(qb: vec3f, r: f32, thresh: f32) -> f32 {
    let m = max(qb.x, max(qb.y, qb.z));
    let lim = thresh + r;
    if (m >= lim) {
        return thresh;
    }
    let has_bevel = (qb.x > 0.0 && (qb.y > 0.0 || qb.z > 0.0)) || (qb.y > 0.0 && qb.z > 0.0);
    if (has_bevel) {
        let c = max(qb, vec3f(0.0));
        let len2 = dot(c, c);
        if (len2 >= lim * lim) {
            return thresh;
        }
        return sqrt(len2) - r;
    }
    return m - r;
}

fn evalRoundedBoxHit(rel: vec3f, b: vec3f, r: f32, max_d: f32) -> vec4f {
    let qb = abs(rel) - b;
    let m = max(qb.x, max(qb.y, qb.z));
    let lim = max_d + r;
    if (m >= lim) {
        return vec4f(max_d, 0.0, 1.0, 0.0);
    }
    let has_bevel = (qb.x > 0.0 && (qb.y > 0.0 || qb.z > 0.0)) || (qb.y > 0.0 && qb.z > 0.0);
    if (has_bevel) {
        let c = max(qb, vec3f(0.0));
        let len2 = dot(c, c);
        if (len2 >= lim * lim) {
            return vec4f(max_d, 0.0, 1.0, 0.0);
        }
        if (len2 > 1e-12) {
            let inv_l = inverseSqrt(len2);
            let sgn = select(vec3f(-1.0), vec3f(1.0), rel >= vec3f(0.0));
            return vec4f(len2 * inv_l - r, sgn * c * inv_l);
        }
    }
    if (qb.x >= qb.y && qb.x >= qb.z) {
        return vec4f(m - r, select(-1.0, 1.0, rel.x >= 0.0), 0.0, 0.0);
    }
    if (qb.y >= qb.z) {
        return vec4f(m - r, 0.0, select(-1.0, 1.0, rel.y >= 0.0), 0.0);
    }
    return vec4f(m - r, 0.0, 0.0, select(-1.0, 1.0, rel.z >= 0.0));
}

fn sdBoxNormal(rel: vec3f, b: vec3f) -> vec3f {
    let qb = abs(rel) - b;
    let has_bevel = (qb.x > 0.0 && (qb.y > 0.0 || qb.z > 0.0)) || (qb.y > 0.0 && qb.z > 0.0);
    if (has_bevel) {
        let c = max(qb, vec3f(0.0));
        let len2 = dot(c, c);
        if (len2 > 1e-12) {
            let sgn = select(vec3f(-1.0), vec3f(1.0), rel >= vec3f(0.0));
            return sgn * c * inverseSqrt(len2);
        }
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
    }
    var rel: vec3f;
    var b: vec3f;
    var flip_x = 1.0;
    var in_flume = true;
    if (id == 8u) {
        rel = q - vec3f(0.0, -3.2, 0.0);
        b = vec3f(FLUME_HW + 1.0, 3.2, 138.0);
    } else if (id == 9u) {
        rel = vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z);
        b = vec3f(1.2, 1.15, 138.4);
        flip_x = select(-1.0, 1.0, q.x >= 0.0);
    } else if (id >= 10u) {
        let lip_y = wfLipY();
        let tz = blocks.top_z;
        in_flume = false;
        if (id == 10u) {
            let y_lo = blocks.top_y - 6.4;
            let cy = 0.5 * (y_lo + lip_y);
            let hy = max(1.0, 0.5 * (lip_y - y_lo) - 0.5);
            rel = vec3f(p.x - FLUME_CX, p.y - cy, p.z - (tz - 12.0));
            b = vec3f(FLUME_HW + 2.4, hy, 13.0);
        } else if (id == 11u) {
            rel = vec3f(p.x - FLUME_CX, p.y - (lip_y + 3.6), p.z - (tz - 21.0));
            b = vec3f(FLUME_HW + 2.4, 3.6, 4.5);
        } else {
            rel = vec3f(abs(p.x - FLUME_CX) - (FLUME_HW + 1.4), p.y - (lip_y + 3.5), p.z - (tz - 11.8));
            b = vec3f(1.2, 3.5, 13.4);
            flip_x = select(-1.0, 1.0, p.x >= FLUME_CX);
        }
    } else {
        let half_h = blocks.items[id].height * 0.5;
        rel = vec3f(p.x - blocks.items[id].pos.x, q.y - half_h, q.z - blocks.items[id].blk_qz);
        b = vec3f(blocks.items[id].half_x - 0.32, half_h - 0.32, blocks.items[id].half_z - 0.32);
    }
    var nl = sdBoxNormal(rel, b);
    nl.x *= flip_x;
    if (in_flume) {
        return flumeToWorldNormal(nl);
    }
    return nl;
}

fn evalSceneSdfHit(p: vec3f, q: vec3f, flags: u32, max_d: f32) -> vec4f {
    let sdf_bits = flags & 0x15FFu;
    if (sdf_bits == 0x1100u) {
        if (q.y >= 0.4 + max_d) {
            return vec4f(max_d, 0.0, 1.0, 0.0);
        }
        let m_in = min(q.y, 0.0);
        if (q.y > -3.2 && abs(q.x) < (FLUME_HW + 1.0) + m_in && abs(q.z) < 138.0 + m_in) {
            return vec4f(q.y - 0.4, 0.0, blocks.flume_cos, blocks.flume_sin);
        }
        let h = evalRoundedBoxHit(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0), 0.4, max_d);
        if (h.x >= max_d) {
            return h;
        }
        return vec4f(h.x, flumeToWorldNormal(h.yzw));
    }

    var m = flags & 0xFFu;
    if ((flags & 0x500u) == 0u && m != 0u && (m & (m - 1u)) == 0u) {
        let i = countTrailingZeros(m);
        let qz_rel = q.z - blocks.items[i].blk_qz;
        let hz = blocks.items[i].half_z;
        if (abs(qz_rel) - hz >= max_d) {
            return vec4f(max_d, 0.0, 1.0, 0.0);
        }
        let dx_rel = p.x - blocks.items[i].pos.x;
        let hx = blocks.items[i].half_x;
        if (abs(dx_rel) - hx >= max_d) {
            return vec4f(max_d, 0.0, 1.0, 0.0);
        }
        let half_h = blocks.items[i].height * 0.5;
        let qy_rel = q.y - half_h;
        if (abs(qy_rel) - half_h >= max_d) {
            return vec4f(max_d, 0.0, 1.0, 0.0);
        }
        let h = evalRoundedBoxHit(
            vec3f(dx_rel, qy_rel, qz_rel),
            vec3f(hx - 0.32, half_h - 0.32, hz - 0.32),
            0.32,
            max_d,
        );
        if (h.x >= max_d) {
            return h;
        }
        return vec4f(h.x, flumeToWorldNormal(h.yzw));
    }

    if (sdf_bits == 0x1400u) {
        let lip_y = wfLipY();
        let y_lo = blocks.top_y - 6.4;
        let cy0 = 0.5 * (y_lo + lip_y);
        let hy0 = max(1.0, 0.5 * (lip_y - y_lo) - 0.5);
        return evalRoundedBoxHit(
            vec3f(p.x - FLUME_CX, p.y - cy0, p.z - (blocks.top_z - 12.0)),
            vec3f(FLUME_HW + 2.4, hy0, 13.0),
            0.5,
            max_d,
        );
    }

    let has_wf = (flags & 0x400u) != 0u;
    if (m == 0u && !has_wf && q.y >= 0.4 + max_d && (q.y >= 1.85 + max_d || abs(q.x) <= 95.95 - max_d)) {
        return vec4f(max_d, 0.0, 1.0, 0.0);
    }

    var d1 = max_d;
    var id1 = 255u;
    var d2 = max_d + CREASE_DELTA;
    var id2 = 255u;

    if ((flags & 0x100u) != 0u) {
        if (q.y < d2 + 0.4) {
            let qd = abs(vec3f(q.x, q.y + 3.2, q.z)) - vec3f(FLUME_HW + 1.0, 3.2, 138.0);
            let d = evalQbDist(qd, 0.4, d2);
            if (d < d2) {
                if (d < d1) {
                    d1 = d;
                    id1 = 8u;
                } else {
                    d2 = d;
                    id2 = 8u;
                }
            }
        }
        if ((flags & 0x1000u) == 0u) {
            let thresh = select(min(d1 + CREASE_DELTA, d2), d1, id1 == 255u && !has_wf && m == 0u);
            let qrx = abs(abs(q.x) - (FLUME_HW + 1.4)) - 1.2;
            if (qrx < thresh + 0.25) {
                let d = evalQbDist(vec3f(qrx, abs(q.y - 0.45) - 1.15, abs(q.z) - 138.4), 0.25, thresh);
                if (d < thresh) {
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
        }
    }

    if (has_wf) {
        let lip_y = wfLipY();
        let tz = blocks.top_z;
        let px_abs = abs(p.x - FLUME_CX);

        let thresh0 = min(d1 + CREASE_DELTA, d2);
        let q0z = abs(p.z - (tz - 12.0)) - 13.0;
        if (q0z < thresh0 + 0.5) {
            let y_lo = blocks.top_y - 6.4;
            let cy0 = 0.5 * (y_lo + lip_y);
            let hy0 = max(1.0, 0.5 * (lip_y - y_lo) - 0.5);
            let d = evalQbDist(vec3f(px_abs - (FLUME_HW + 2.4), abs(p.y - cy0) - hy0, q0z), 0.5, thresh0);
            if (d < thresh0) {
                if (d < d1) {
                    if (id1 != 255u) {
                        d2 = d1;
                        id2 = id1;
                    }
                    d1 = d;
                    id1 = 10u;
                } else if (d < d2) {
                    d2 = d;
                    id2 = 10u;
                }
            }
        }

        let thresh1 = min(d1 + CREASE_DELTA, d2);
        if ((flags & 0x1100u) != 0x1000u && (lip_y - 0.4) - p.y < thresh1) {
            let q1z = abs(p.z - (tz - 21.0)) - 4.5;
            if (q1z < thresh1 + 0.4) {
                let d = evalQbDist(vec3f(px_abs - (FLUME_HW + 2.4), abs(p.y - (lip_y + 3.6)) - 3.6, q1z), 0.4, thresh1);
                if (d < thresh1) {
                    if (d < d1) {
                        if (id1 != 255u) {
                            d2 = d1;
                            id2 = id1;
                        }
                        d1 = d;
                        id1 = 11u;
                    } else if (d < d2) {
                        d2 = d;
                        id2 = 11u;
                    }
                }
            }

            let thresh2 = select(min(d1 + CREASE_DELTA, d2), d1, id1 == 255u && m == 0u);
            let q2x = abs(px_abs - (FLUME_HW + 1.4)) - 1.2;
            if (q2x < thresh2 + 0.25) {
                let d = evalQbDist(vec3f(q2x, abs(p.y - (lip_y + 3.5)) - 3.5, abs(p.z - (tz - 11.8)) - 13.4), 0.25, thresh2);
                if (d < thresh2) {
                    if (d < d1) {
                        if (id1 != 255u) {
                            d2 = d1;
                            id2 = id1;
                        }
                        d1 = d;
                        id1 = 12u;
                    } else if (d < d2) {
                        d2 = d;
                        id2 = 12u;
                    }
                }
            }
        }
    }

    while (m != 0u) {
        let i = countTrailingZeros(m);
        m &= m - 1u;
        let thresh = select(min(d1 + CREASE_DELTA, d2), d1, id1 == 255u && m == 0u);
        let qz_lb = abs(q.z - blocks.items[i].blk_qz) - blocks.items[i].half_z;
        if (qz_lb >= thresh) { continue; }
        let dx_lb = abs(p.x - blocks.items[i].pos.x) - blocks.items[i].half_x;
        if (dx_lb >= thresh) { continue; }
        let half_h = blocks.items[i].height * 0.5;
        let qy_lb = abs(q.y - half_h) - half_h;
        if (qy_lb >= thresh) { continue; }
        let d = evalQbDist(vec3f(dx_lb, qy_lb, qz_lb) + 0.32, 0.32, thresh);
        if (d < thresh) {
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
    }

    if (id1 == 255u) {
        return vec4f(max_d, 0.0, 1.0, 0.0);
    }

    var n = evalPrimitiveNormal(id1, p, q);
    if (id2 != 255u && (d2 - d1) < CREASE_DELTA) {
        let n2 = evalPrimitiveNormal(id2, p, q);
        let t = (d2 - d1) * 2.0;
        let blend_w = 0.5 - t * t * (1.5 - t);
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
        let c_off = p - (blk.pos + vec3f(0.0, blk.height * 0.5 * blocks.flume_cos, blk.height * 0.5 * blocks.flume_sin));
        if (dot(c_off, c_off) < br * br) {
            return blk.vel;
        }
    }
    return vec3f(0.0);
}
