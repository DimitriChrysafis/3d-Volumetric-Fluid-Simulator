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

fn evalWfBoxDist(p: vec3f, k: u32) -> f32 {
    let wb = wfBoxByIdx(k);
    if (k == 2u) {
        return sdBox(vec3f(abs(p.x - FLUME_CX) - wb.c.x, p.y - wb.c.y, p.z - wb.c.z), wb.b) - wb.r;
    }
    return sdBox(p - wb.c, wb.b) - wb.r;
}

fn evalWaterfallDist(p: vec3f) -> f32 {
    var best_d = evalWfBoxDist(p, 0u);
    best_d = min(best_d, evalWfBoxDist(p, 1u));
    best_d = min(best_d, evalWfBoxDist(p, 2u));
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
    if (ALPINE) {
        let d = gorge(0.5 * (lo + hi), blocks.top_y).x;
        return select(0u, 0x100u, d < 0.8 * length(hi - lo) + max_move + max_d);
    }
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
    let wf_max = vec3f(FLUME_CX + (FLUME_HW + 3.0), lip_y + 8.2, blocks.top_z + 3.0);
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
    if (id >= 10u && id <= 12u) {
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
    if (ALPINE) { return gorgeHit(p, max_d); }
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
        for (var k = 0u; k < 3u; k++) {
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
        let c_off = p - (blk.pos + vec3f(0.0, blk.height * 0.5 * blocks.flume_cos, blk.height * 0.5 * blocks.flume_sin));
        if (dot(c_off, c_off) < br * br) {
            return blk.vel;
        }
    }
    return vec3f(0.0);
}

fn gorgeBed(z: f32) -> f32 {
    return 76.0 - 0.32 * clamp(z - 116.0, 0.0, 116.0)
        - 9.0 * smoothstep(133.0, 144.0, z) - 12.0 * smoothstep(182.0, 196.0, z);
}

fn basalt(p: vec3f, c: vec3f, b: vec3f, shear: f32) -> f32 {
    var q = p - c;
    q.x += shear * q.y;
    q.y += 0.32 * q.z - 0.18 * q.x;
    let a = abs(q);
    let cut = max((a.x + a.z - (b.x + b.z) * 0.76) * 0.707, (a.x + q.y - b.x - b.y + 5.0) * 0.707);
    let crest = max(0.73*a.x + q.y - b.y - 3.1, q.y - b.y + 0.62*a.z - 2.4);
    let ledge = dot(q, vec3f(-0.81,0.19,0.47)) - 0.86*b.x;
    return max(max(ledge,crest), max(cut, sdBox(q, b - 3.4) - 3.4));
}

fn fracture(p: vec3f) -> f32 {
    let q = vec3f(p.x + 0.23*p.z, p.y + 0.37*p.x - 0.25*p.z, p.z + 0.17*p.y);
    let a = sin(q*vec3f(0.33,0.41,0.29) + sin(q.yzx*0.22));
    let b = sin(q.zxy*vec3f(0.61,0.92,0.39) - a);
    return abs(dot(a,vec3f(1.13,1.54,0.87))) + 0.54*abs(b.x+b.y-b.z) - 1.85;
}

fn panelHeight(gate: f32, panel: f32) -> f32 {
    let a = clamp((174.0 - gate) / 103.0, 0.0, 1.0);
    return gate + (abs(panel) * 17.0 - 17.0 + panel * 3.0) * (4.0 * a * (1.0 - a));
}

fn gorge(p: vec3f, gate: f32) -> vec2f {
    let x = abs(p.x - 114.0);
    let bed = gorgeBed(p.z);
    let drop = smoothstep(115.0, 183.0, p.z);
    let bank = 80.0 - x - drop * (13.0 + 7.0 * sin(p.z * 0.054 + p.x * 0.016) + 3.0 * sin(p.z * 0.143));
    let flare = min(24.0, max(0.0, p.y - bed - 92.0 + 17.0*drop) * 0.28);
    let side = min(101.0 - x, bank + flare
             + drop * (3.5*sin(0.19*p.z+p.y*0.066) + 2.7*sin(p.z*0.17-p.y*0.134)));
    let cap = 183.0 + drop * (8.0 + 12.0*sin(p.z*0.043 + p.x*0.038));
    let walls = max(side * 0.74, (p.y - cap) * 0.58);
    let cirque = 10.5 * smoothstep(30.0, 80.0, x);
    let ridge = 7.0 + 3.1*sin(p.x*0.14+p.y*0.05) + 2.7*cos(p.x*0.34-p.y*0.1);
    let cliff = 8.0 + cirque + ridge*smoothstep(167.0,194.0,p.y);
    let back = max((p.z - cliff)*0.61, p.y - 208.0 - 6.5*sin(p.x*0.084) - 3.5*cos(0.27*p.x));
    let bend = 286.0 + 9.0*sin(p.x*0.056) + 3.1*cos(p.y*0.12+p.x*0.08);
    let tail = max((bend + min(13.0,0.11*p.y) - p.z)*0.72, p.y - 176.0 - 8.0*sin(p.x*0.14));
    var rock = min(min(walls, min(back, tail)), (p.y - bed) * 0.54);
    if (p.z > 105.0) {
        rock = min(rock, basalt(p, vec3f(85, 63, 163), vec3f(14, 43, 12), -0.17));
        rock = min(rock, basalt(p, vec3f(71, 51, 174), vec3f(11, 34, 10), 0.09));
        rock = min(rock, basalt(p, vec3f(144, 45, 207), vec3f(17, 39, 14), 0.18));
        rock = min(rock, basalt(p, vec3f(127, 39, 213), vec3f(10, 21, 10), -0.08));
        rock = min(rock, basalt(p, vec3f(98, 22, 248), vec3f(18, 19, 13), 0.22));
        rock = min(rock, basalt(p, vec3f(166, 36, 263), vec3f(16, 33, 16), -0.24));
    }
    if (p.z > 126.0 && abs(rock) < 6.0) {
        rock += fracture(p)*mix(0.61,0.16,smoothstep(40.0,62.0,x))*smoothstep(126.0,144.0,p.z)*(1.0-smoothstep(3.5,6.0,abs(rock)));
    }
    let footing = max(0.0, 164.0-p.y)*0.0565;
    let pier = sdBox(vec3f(x - 69.0, p.y - 115.0, p.z - 117.0 - footing), vec3f(10.0, 67.0, 7.3 + footing)) - 0.6;
    var top = p.y - panelHeight(gate, 0.0);
    for (var i = -2; i <= 2; i++) {
        if (i == 0) { continue; }
        let panel = f32(i);
        let edge = (abs(panel) - 0.5) * 29.0 - sign(panel) * (p.x - 114.0);
        top = min(top, max(p.y - panelHeight(gate, panel), edge));
    }
    let lip = clamp(111.0 - p.z, 0.0, 3.0);
    let tooth = 0.87*sin(p.x*0.42) + 0.47*cos(p.x*0.93) + 0.22*sin(p.x*1.59);
    let dam = max(max(abs(p.z - 112.0) - 4.0, x - 85.0), top + lip*(0.78 + 0.43*tooth));
    var hit = vec2f(rock, 1.0);
    if (pier < hit.x) { hit = vec2f(pier, 2.0); }
    if (dam < hit.x) { hit = vec2f(dam, 3.0); }
    return hit;
}

fn gorgeNormal(p: vec3f, gate: f32, eps: f32) -> vec3f {
    let e = vec2f(eps, -eps);
    let g = e.xyy * gorge(p + e.xyy, gate).x + e.yyx * gorge(p + e.yyx, gate).x
          + e.yxy * gorge(p + e.yxy, gate).x + e.xxx * gorge(p + e.xxx, gate).x;
    return g * inverseSqrt(max(dot(g, g), 1e-12));
}

fn gorgeHit(p: vec3f, limit: f32) -> vec4f {
    let d = gorge(p, blocks.top_y).x;
    if (d >= limit) { return vec4f(limit, 0, 1, 0); }
    return vec4f(d, gorgeNormal(p, blocks.top_y, 0.08));
}
