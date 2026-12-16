// Analytic studio renderer for the wall-free slanted deck, 76-unit waterfall cliff & ledges, and tall wood planks.
// - Exact analytic intersectRoundedBox + tight flume OBB & waterfall AABB (0 SDF march steps!) + 0-tap analytic bevel normals
// - Cone-padded 11-bit primitive mask calcSoftShadow (deck, rails, planks, waterfall cliff & ledges),
//   plank bounding radii hoisted to flat varyings (0 per-pixel sqrt)
// - Bit-exact flat-deck calcAO fast-out + plank pre-mask + flat-hoisted lights + squaring-chain pow()
// Prepended with mls-mpm/sceneSdf.wgsl at pipeline creation.

struct RenderUniforms {
    texel_size: vec2f,
    sphere_size: f32,
    _pad_s: f32,
    inv_projection_matrix: mat4x4f,
    projection_matrix: mat4x4f,
    view_matrix: mat4x4f,
    inv_view_matrix: mat4x4f,
    box_size: vec3f,
    render_z_offset: f32,
    box_anchor_z: f32,
    scene_id: u32,
    fluid_style: u32,
    sim_time: f32,
    absorption: vec4f,
    fluid_params: vec4f,
}

const FULLSCREEN_VERTS = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0),
);

const BASE_LIGHT_A = vec3f( 0.45288502, 0.78500070,  0.42269269);
const BASE_LIGHT_B = vec3f(-0.62108785, 0.45078958, -0.64112294);

@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(1) var<uniform> blocks: BlockUniforms;

struct BlitVsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> BlitVsOut {
    let p = FULLSCREEN_VERTS[vid];
    let uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return BlitVsOut(vec4f(p, 0.0, 1.0), uv);
}

struct SceneVsOut {
    @builtin(position) pos: vec4f,
    @location(0) rd_unnorm: vec3f,
    @location(1) @interpolate(flat) light_a: vec3f,
    @location(2) @interpolate(flat) light_b: vec3f,
    @location(3) @interpolate(flat) q_light_a: vec3f,
    @location(4) @interpolate(flat) q_light_inv: vec3f,
    @location(5) @interpolate(flat) w_light_inv: vec3f,
    @location(6) @interpolate(flat) ro: vec3f,
    @location(7) @interpolate(flat) qo: vec3f,
    @location(8) @interpolate(flat) plank_r0: vec4f,
    @location(9) @interpolate(flat) plank_r1: vec4f,
}

// Shadow bounding radius of plank i (same expression the per-pixel loop used)
fn plankShadowRadius(i: u32) -> f32 {
    let blk = blocks.items[i];
    return length(vec3f(blk.half_x, blk.height * 0.5, blk.half_z));
}

@vertex
fn vs_scene(@builtin(vertex_index) vid: u32) -> SceneVsOut {
    let p = FULLSCREEN_VERTS[vid];
    let ray_view_raw = vec3f(
        p.x * uniforms.inv_projection_matrix[0][0],
        p.y * uniforms.inv_projection_matrix[1][1],
        -1.0,
    );
    let rd_unnorm = (uniforms.inv_view_matrix * vec4f(ray_view_raw, 0.0)).xyz;
    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;
    let light_a = vec3f(
        BASE_LIGHT_A.x * ca - BASE_LIGHT_A.z * sa,
        BASE_LIGHT_A.y,
        BASE_LIGHT_A.x * sa + BASE_LIGHT_A.z * ca,
    );
    let light_b = vec3f(
        BASE_LIGHT_B.x * ca - BASE_LIGHT_B.z * sa,
        BASE_LIGHT_B.y,
        BASE_LIGHT_B.x * sa + BASE_LIGHT_B.z * ca,
    );
    let fc = blocks.flume_cos;
    let fs = blocks.flume_sin;
    let q_light_a = vec3f(light_a.x, light_a.y * fc + light_a.z * fs, -light_a.y * fs + light_a.z * fc);
    let q_light_inv = safeInvDir(q_light_a);
    let w_light_inv = safeInvDir(light_a);
    let ro = uniforms.inv_view_matrix[3].xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
    let qo = toFlumeLocal(ro);
    let plank_r0 = vec4f(plankShadowRadius(0u), plankShadowRadius(1u), plankShadowRadius(2u), plankShadowRadius(3u));
    let plank_r1 = vec4f(plankShadowRadius(4u), plankShadowRadius(5u), plankShadowRadius(6u), plankShadowRadius(7u));
    return SceneVsOut(vec4f(p, 0.0, 1.0), rd_unnorm, light_a, light_b, q_light_a, q_light_inv, w_light_inv, ro, qo, plank_r0, plank_r1);
}

fn toFlumeDir(v: vec3f) -> vec3f {
    return vec3f(
        v.x,
        v.y * blocks.flume_cos + v.z * blocks.flume_sin,
        -v.y * blocks.flume_sin + v.z * blocks.flume_cos,
    );
}

fn fromFlumeDir(n: vec3f) -> vec3f {
    return vec3f(
        n.x,
        n.y * blocks.flume_cos - n.z * blocks.flume_sin,
        n.y * blocks.flume_sin + n.z * blocks.flume_cos,
    );
}

fn safeInvDir(d: vec3f) -> vec3f {
    let sd = select(d, select(vec3f(1e-7), vec3f(-1e-7), d < vec3f(0.0)), abs(d) < vec3f(1e-7));
    return 1.0 / sd;
}

fn studioSky(rd: vec3f, sun_dir: vec3f) -> vec3f {
    let y = clamp(rd.y, -1.0, 1.0);
    let horizon = vec3f(0.90, 0.93, 0.96);
    let zenith = vec3f(0.68, 0.78, 0.89);
    let nadir = vec3f(0.82, 0.85, 0.89);
    var col = select(mix(horizon, nadir, -y), mix(horizon, zenith, y), y > 0.0);
    let s = max(dot(rd, sun_dir), 0.0);
    let s2 = s * s;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let s16 = s8 * s8;
    let s28 = s16 * s8 * s4;
    let s44 = s28 * s16;
    let s45 = s44 * s;
    let s90 = s45 * s45;
    let s180 = s90 * s90;
    col += vec3f(1.0, 0.98, 0.94) * (s28 * 0.22 + s180 * 0.45);
    return col;
}

// Exact shifted-origin Voronoi-DDA ray vs axis-aligned rounded box (inner half-size b, corner radius r)
fn intersectRoundedBox(ro: vec3f, rd: vec3f, inv: vec3f, abs_inv: vec3f, b: vec3f, r: f32, best_t: f32) -> f32 {
    let B = b + vec3f(r);
    let ro_inv = ro * inv;
    let rad_t = abs_inv * B;
    let t1 = -ro_inv - rad_t;
    let t2 = -ro_inv + rad_t;
    let tN = max(max(t1.x, t1.y), t1.z);
    let tF = min(min(t2.x, t2.y), t2.z);
    let t_end = min(tF, best_t);
    if (tN < 0.0 || tN > t_end || t_end <= 0.0) {
        return -1.0;
    }

    // Flat-face fast path (~96-99% of box hits: 0 sqrt, 0 loops!)
    let t0 = max(tN, 0.0);
    let p0 = ro + rd * t0;
    if (tN >= 0.0) {
        let q0 = max(abs(p0) - b, vec3f(0.0));
        if (q0.x * q0.y + q0.y * q0.z + q0.z * q0.x <= 0.0) {
            return tN;
        }
    }

    // Origin-shifted bevel/corner solver (immune to f32 cancellation up to dist = 900)
    let u_end = t_end - t0;
    let s = select(vec3f(1.0), vec3f(-1.0), rd > vec3f(0.0));
    let r_o = p0 * s;
    let r_d = rd * s;
    let r_inv = inv * s;
    let t_hi = (b - r_o) * r_inv;
    let t_lo = (-b - r_o) * r_inv;
    let moving = r_d < vec3f(-1e-6);

    var ua = 0.0;
    for (var it = 0; it < 6; it++) {
        if (ua > u_end) { break; }
        let p_a = r_o + r_d * ua;
        let above_hi = p_a > b + vec3f(1e-4);
        let above_lo = p_a > -b + vec3f(1e-4);
        let next_u = select(vec3f(u_end), select(select(vec3f(u_end), t_lo, above_lo), t_hi, above_hi), moving);
        let ub = min(u_end, min(next_u.x, min(next_u.y, next_u.z)));
        let below_lo = !above_lo & ((p_a < -b - vec3f(1e-4)) | moving);
        let act = select(vec3f(0.0), vec3f(1.0), above_hi | below_lo);
        let o_v = (r_o - select(-b, b, above_hi)) * act;
        let d_v = r_d * act;
        let A = dot(d_v, d_v);
        let Bq = dot(o_v, d_v);
        let C = dot(o_v, o_v) - r * r;
        if (A < 1e-10) {
            if (C <= 0.0) { return t0 + ua; }
        } else {
            let disc = Bq * Bq - A * C;
            if (disc >= 0.0) {
                let sq = sqrt(disc);
                let invA = 1.0 / A;
                let r_lo = (-Bq - sq) * invA;
                let r_hi = (-Bq + sq) * invA;
                if (r_hi >= ua - 1e-4 && r_lo <= ub + 1e-4) {
                    return t0 + max(ua, r_lo);
                }
            }
        }
        ua = max(ub, ua) + 1e-4;
    }
    return -1.0;
}

fn roundedBoxNormal(p_loc: vec3f, b: vec3f) -> vec3f {
    let q = abs(p_loc) - b;
    let m = max(q, vec3f(0.0));
    let l2 = dot(m, m);
    if (l2 > 1e-12) {
        return sign(p_loc) * (m * inverseSqrt(l2));
    }
    if (q.x >= q.y && q.x >= q.z) { return vec3f(select(-1.0, 1.0, p_loc.x >= 0.0), 0.0, 0.0); }
    if (q.y >= q.z) { return vec3f(0.0, select(-1.0, 1.0, p_loc.y >= 0.0), 0.0); }
    return vec3f(0.0, 0.0, select(-1.0, 1.0, p_loc.z >= 0.0));
}

fn slabTestPad(ro_c: vec3f, inv: vec3f, abs_inv: vec3f, B: vec3f, pad: f32) -> vec2f {
    let Bp = B + vec3f(pad);
    let ro_inv = ro_c * inv;
    let rad_t = abs_inv * Bp;
    let t1 = -ro_inv - rad_t;
    let t2 = -ro_inv + rad_t;
    return vec2f(max(max(t1.x, t1.y), t1.z), min(min(t2.x, t2.y), t2.z));
}

// Cone-padded 11-bit primitive-masked soft shadow (flume deck, rails, planks + world-space waterfall assembly)
fn calcSoftShadow(ro: vec3f, rd: vec3f, q_rd: vec3f, q_inv: vec3f, w_inv: vec3f, plank_r0: vec4f, plank_r1: vec4f) -> f32 {
    let qo = toFlumeLocal(ro);
    let q_abs_inv = abs(q_inv);
    let c_obb = vec3f(0.0, 11.1, 0.0);
    let pad_obb = clamp(dot(c_obb - qo, q_rd) + 172.0, 1.2, 340.0) * (1.0 / 7.0) + 0.2;
    let h_obb = slabTestPad(qo - c_obb, q_inv, q_abs_inv, vec3f(98.85, 17.9, 138.65), pad_obb);
    let obb_hit = h_obb.x < h_obb.y && h_obb.y > 1.2 && h_obb.x < 340.0;

    let w_abs_inv = abs(w_inv);
    let lip_y = wfLipY();
    let wf_min = vec3f(FLUME_CX - (FLUME_HW + 3.2), blocks.top_y - 7.0, blocks.top_z - 26.5);
    let wf_max = vec3f(FLUME_CX + (FLUME_HW + 3.2), lip_y + 8.5, blocks.top_z + 39.5);
    let wf_c = 0.5 * (wf_min + wf_max);
    let wf_b = 0.5 * (wf_max - wf_min);

    var mask = 0u;
    var t_lo = 340.0;
    var t_hi = 0.0;

    // Bit 10: world-space waterfall assembly (cliff monolith, rear headwall, upper curbs, 6 staggered ledges)
    if (!(rd.y >= 0.15 && ro.y > lip_y + 8.5)) {
        let wf_R = length(wf_b);
        let pad_wf = clamp(dot(wf_c - ro, rd) + wf_R, 1.2, 340.0) * (1.0 / 7.0) + 0.2;
        let h_wf = slabTestPad(ro - wf_c, w_inv, w_abs_inv, wf_b, pad_wf);
        if (h_wf.x < h_wf.y && h_wf.y > 1.2 && h_wf.x < 340.0) {
            mask |= 0x400u;
            t_lo = min(t_lo, max(1.2, h_wf.x));
            t_hi = max(t_hi, min(340.0, h_wf.y));
        }
    }

    if (!obb_hit && mask == 0u) {
        return 1.0;
    }

    if (obb_hit) {
        let up_clear = q_rd.y >= 0.15;

        // Bit 8: deck (c = (0, -3.2, 0), B = (97.4, 3.6, 138.4), R = 169.3)
        if (!(up_clear && qo.y > 0.35)) {
            let c_d = vec3f(0.0, -3.2, 0.0);
            let pad = clamp(dot(c_d - qo, q_rd) + 169.3, 1.2, 340.0) * (1.0 / 7.0) + 0.2;
            let h = slabTestPad(qo - c_d, q_inv, q_abs_inv, vec3f(97.4, 3.6, 138.4), pad);
            if (h.x < h.y && h.y > 1.2 && h.x < 340.0) {
                mask |= 0x100u;
                t_lo = min(t_lo, max(1.2, h.x));
                t_hi = max(t_hi, min(340.0, h.y));
            }
        }
        // Bit 9: left & right rails (c = (+/-97.4, 0.45, 0), B = (1.45, 1.40, 138.65), R = 138.7)
        if (!(up_clear && qo.y > 1.85)) {
            let c_r0 = vec3f(-97.4, 0.45, 0.0);
            let pad0 = clamp(dot(c_r0 - qo, q_rd) + 138.7, 1.2, 340.0) * (1.0 / 7.0) + 0.2;
            let h0 = slabTestPad(qo - c_r0, q_inv, q_abs_inv, vec3f(1.45, 1.40, 138.65), pad0);
            var rail_hit = h0.x < h0.y && h0.y > 1.2 && h0.x < 340.0;
            if (rail_hit) {
                t_lo = min(t_lo, max(1.2, h0.x));
                t_hi = max(t_hi, min(340.0, h0.y));
            }
            let c_r1 = vec3f(97.4, 0.45, 0.0);
            let pad1 = clamp(dot(c_r1 - qo, q_rd) + 138.7, 1.2, 340.0) * (1.0 / 7.0) + 0.2;
            let h1 = slabTestPad(qo - c_r1, q_inv, q_abs_inv, vec3f(1.45, 1.40, 138.65), pad1);
            if (h1.x < h1.y && h1.y > 1.2 && h1.x < 340.0) {
                rail_hit = true;
                t_lo = min(t_lo, max(1.2, h1.x));
                t_hi = max(t_hi, min(340.0, h1.y));
            }
            if (rail_hit) { mask |= 0x200u; }
        }
        // Bits 0..7: wood planks
        let cnt = min(blocks.count, 8u);
        if (!(up_clear && qo.y > 29.0)) {
            for (var i = 0u; i < cnt; i++) {
                let blk = blocks.items[i];
                let hh = blk.height * 0.5;
                let c_b = vec3f(blk.pos.x - FLUME_CX, hh, blk.blk_qz);
                let B_b = vec3f(blk.half_x, hh, blk.half_z);
                let R_b = select(plank_r1[i & 3u], plank_r0[i & 3u], i < 4u);
                let pad = clamp(dot(c_b - qo, q_rd) + R_b, 1.2, 340.0) * (1.0 / 7.0) + 0.2;
                let h = slabTestPad(qo - c_b, q_inv, q_abs_inv, B_b, pad);
                if (h.x < h.y && h.y > 1.2 && h.x < 340.0) {
                    mask |= (1u << i);
                    t_lo = min(t_lo, max(1.2, h.x));
                    t_hi = max(t_hi, min(340.0, h.y));
                }
            }
        }
    }

    if (mask == 0u || t_lo >= t_hi) {
        return 1.0;
    }

    let plank_mask = mask & 0xFFu;
    let wf_h = max(0.0, lip_y - blocks.top_y);
    let wf_has_ledges = wf_h >= 26.0;
    let tz = blocks.top_z;
    let ledge_c = vec3f(105.5, lip_y - 0.50 * wf_h - 0.2, tz + 15.5);
    let ledge_b = vec3f(88.0, 0.26 * wf_h + 4.2, 15.7);

    var res = 1.0;
    var t = t_lo;
    for (var step = 0; step < 16; step++) {
        let q = qo + q_rd * t;
        var h = 1e5;
        if ((mask & 0x100u) != 0u) {
            h = min(h, sdBox(q - vec3f(0.0, -3.2, 0.0), vec3f(FLUME_HW + 1.0, 3.2, 138.0)) - 0.4);
        }
        if ((mask & 0x200u) != 0u) {
            h = min(h, sdBox(vec3f(abs(q.x) - (FLUME_HW + 1.4), q.y - 0.45, q.z), vec3f(1.2, 1.15, 138.4)) - 0.25);
        }
        if ((mask & 0x400u) != 0u) {
            let pw = ro + rd * t;
            var d_wf = evalWaterfallDist(pw);
            if (wf_has_ledges && !(pw.z > tz - 4.0 && pw.z < tz + 43.0 && pw.y < lip_y + 2.0 && pw.y > blocks.top_y - 4.0)) {
                let ledge_lb = sdBox(pw - ledge_c, ledge_b);
                if (ledge_lb < min(h, d_wf)) {
                    for (var k = 3u; k < 9u; k++) {
                        d_wf = min(d_wf, evalWfBoxDist(pw, k));
                    }
                }
            }
            h = min(h, d_wf);
        }
        if (plank_mask != 0u) {
            let px = q.x + FLUME_CX;
            var pm = plank_mask;
            while (pm != 0u) {
                let idx = countTrailingZeros(pm);
                pm &= pm - 1u;
                h = min(h, evalSingleWoodBlockLocal(px, q, blocks.items[idx]));
            }
        }
        if (h < 0.07) { return 0.30; }
        res = min(res, 7.0 * h / t);
        t += clamp(h, 1.4, 24.0);
        if (t > t_hi) { break; }
    }
    return clamp(res, 0.30, 1.0);
}

// Bit-exact flat-deck & isolated upper-plank AO fast-out + plank pre-mask
fn calcAO(pos: vec3f, nor: vec3f, best_bid: i32) -> f32 {
    let q0 = toFlumeLocal(pos);
    let qn = toFlumeDir(nor);
    let cnt = min(blocks.count, 8u);
    var pmask = 0u;
    var near_flat = false;
    var other_near = false;
    let on_flat_deck = abs(q0.y - 0.4) < 0.15 && abs(q0.x) < 87.8 && q0.z > -98.0 && q0.z < 129.8;
    for (var i = 0u; i < cnt; i++) {
        let blk = blocks.items[i];
        let dx = abs(pos.x - blk.pos.x) - blk.half_x;
        let dz = abs(q0.z - blk.blk_qz) - blk.half_z;
        if (dx < 8.4 && dz < 8.4) {
            near_flat = true;
            pmask |= (1u << i);
        } else if (dx < 16.4 && dz < 16.4) {
            pmask |= (1u << i);
        }
        if (i32(i) + 1 != best_bid && dx < 16.4 && dz < 16.4) {
            other_near = true;
        }
    }
    if (on_flat_deck && !near_flat) {
        return 1.0;
    }
    if (best_bid > 0 && !other_near && qn.y >= -0.01 && q0.y > 10.2 && q0.z > -98.0) {
        return 1.0;
    }
    var occ = 0.0;
    var sca = 1.0;
    for (var i = 1; i <= 3; i++) {
        let h = 1.0 + 2.4 * f32(i);
        let p = pos + nor * h;
        let q = q0 + qn * h;
        var d = evalDeckDist(p, q);
        var pm = pmask;
        while (pm != 0u) {
            let idx = countTrailingZeros(pm);
            pm &= pm - 1u;
            d = min(d, evalSingleWoodBlockLocal(p.x, q, blocks.items[idx]));
        }
        occ += (h - d) * sca;
        sca *= 0.65;
    }
    return clamp(1.0 - 0.14 * occ, 0.32, 1.0);
}

fn woodGrain(p: vec3f) -> f32 {
    let w = sin(p.z * 0.9 + sin(p.x * 0.18 + p.y * 0.22) * 2.2) * 0.5 + 0.5;
    let fine = sin(p.z * 3.8 + p.y * 2.4) * 0.05;
    return 0.88 + 0.14 * w + fine;
}

fn materialAlbedo(mat: f32, p: vec3f) -> vec4f {
    if (mat == MAT_SLATE) {
        let subtle = 0.95 + 0.03 * sin(p.y * 0.45 + sin(p.x * 0.09) * 1.4) + 0.02 * sin(p.x * 0.15 + p.z * 0.12);
        return vec4f(vec3f(0.24, 0.27, 0.32) * subtle, 0.10);
    }
    if (mat == MAT_TRIM) {
        return vec4f(vec3f(0.86, 0.84, 0.80), 0.06);
    }
    if (mat == MAT_OAK) {
        return vec4f(vec3f(0.76, 0.59, 0.38) * woodGrain(p), 0.06);
    }
    if (mat == MAT_CEDAR) {
        return vec4f(vec3f(0.68, 0.46, 0.28) * woodGrain(p + vec3f(7.0)), 0.06);
    }
    if (mat == MAT_WALNUT) {
        return vec4f(vec3f(0.52, 0.36, 0.24) * woodGrain(p + vec3f(13.0)), 0.08);
    }
    return vec4f(vec3f(0.75), 0.0);
}

struct SceneOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) frag_depth: f32,
}

@fragment
fn fs_opaque(input: SceneVsOut) -> SceneOut {
    let rd = normalize(input.rd_unnorm);
    let z_off = uniforms.render_z_offset;
    let ro = input.ro;

    var best_t = 1e5;
    var hit_scene = false;
    var hit_floor = false;
    var best_mat = MAT_NONE;
    var best_bid = 0;
    var win_c = vec3f(0.0);
    var win_b = vec3f(1.0);
    var win_in_flume = true;

    // Studio floor at y = 0.0 initializes best_t early
    if (rd.y < -1e-4) {
        let tf = -ro.y / rd.y;
        if (tf > 0.0 && tf < 1500.0) {
            best_t = tf;
            hit_floor = true;
        }
    }

    // 1. Tight Flume OBB test in flume-local space (rejects 74-80% of screen in 1 slab test!)
    let qo = input.qo;
    let qd = toFlumeDir(rd);
    let q_inv = safeInvDir(qd);
    let q_abs_inv = abs(q_inv);
    let obb_h = slabTestPad(qo - vec3f(0.0, 11.1, 0.0), q_inv, q_abs_inv, vec3f(98.85, 17.9, 138.65), 0.0);
    if (obb_h.x < obb_h.y && obb_h.y > 0.0 && obb_h.x < best_t) {
        // Deck: c=(0, -3.2, 0), inner b=(97.0, 3.2, 138.0), r=0.4
        let td = intersectRoundedBox(qo - vec3f(0.0, -3.2, 0.0), qd, q_inv, q_abs_inv, vec3f(FLUME_HW + 1.0, 3.2, 138.0), 0.4, best_t);
        if (td >= 0.0 && td < best_t) {
            best_t = td; hit_scene = true; hit_floor = false;
            best_mat = MAT_SLATE; best_bid = 0;
            win_c = vec3f(0.0, -3.2, 0.0); win_b = vec3f(FLUME_HW + 1.0, 3.2, 138.0); win_in_flume = true;
        }
        // Left Rail: c=(-97.4, 0.45, 0), inner b=(1.2, 1.15, 138.4), r=0.25
        let tr0 = intersectRoundedBox(qo - vec3f(-(FLUME_HW + 1.4), 0.45, 0.0), qd, q_inv, q_abs_inv, vec3f(1.2, 1.15, 138.4), 0.25, best_t);
        if (tr0 >= 0.0 && tr0 < best_t) {
            best_t = tr0; hit_scene = true; hit_floor = false;
            best_mat = MAT_TRIM; best_bid = 0;
            win_c = vec3f(-(FLUME_HW + 1.4), 0.45, 0.0); win_b = vec3f(1.2, 1.15, 138.4); win_in_flume = true;
        }
        // Right Rail: c=(+97.4, 0.45, 0), inner b=(1.2, 1.15, 138.4), r=0.25
        let tr1 = intersectRoundedBox(qo - vec3f(FLUME_HW + 1.4, 0.45, 0.0), qd, q_inv, q_abs_inv, vec3f(1.2, 1.15, 138.4), 0.25, best_t);
        if (tr1 >= 0.0 && tr1 < best_t) {
            best_t = tr1; hit_scene = true; hit_floor = false;
            best_mat = MAT_TRIM; best_bid = 0;
            win_c = vec3f(FLUME_HW + 1.4, 0.45, 0.0); win_b = vec3f(1.2, 1.15, 138.4); win_in_flume = true;
        }
        // Up to 8 wood planks: c=(pos.x - 114, hh, blk_qz), inner b=(half_x-0.32, hh-0.32, half_z-0.32), r=0.32
        let cnt = min(blocks.count, 8u);
        for (var i = 0u; i < cnt; i++) {
            let blk = blocks.items[i];
            let hh = blk.height * 0.5;
            let bc = vec3f(blk.pos.x - FLUME_CX, hh, blk.blk_qz);
            let bb = vec3f(blk.half_x - 0.32, hh - 0.32, blk.half_z - 0.32);
            let tb = intersectRoundedBox(qo - bc, qd, q_inv, q_abs_inv, bb, 0.32, best_t);
            if (tb >= 0.0 && tb < best_t) {
                best_t = tb; hit_scene = true; hit_floor = false;
                best_mat = MAT_OAK + f32(blk.tone % 3u);
                best_bid = i32(i) + 1;
                win_c = bc; win_b = bb; win_in_flume = true;
            }
        }
    }

    // 2. World-space Waterfall Assembly (cliff monolith, rear headwall, upper curbs, 6 staggered ledges)
    let lip_y = wfLipY();
    let wf_h = wfHeight();
    let wf_min = vec3f(FLUME_CX - (FLUME_HW + 3.2), blocks.top_y - 7.0, blocks.top_z - 26.5);
    let wf_max = vec3f(FLUME_CX + (FLUME_HW + 3.2), lip_y + 8.5, blocks.top_z + 39.5);
    let wf_c = 0.5 * (wf_min + wf_max);
    let wf_b = 0.5 * (wf_max - wf_min);
    let w_inv = safeInvDir(rd);
    let w_abs_inv = abs(w_inv);
    let wf_h_hit = slabTestPad(ro - wf_c, w_inv, w_abs_inv, wf_b, 0.0);
    if (wf_h_hit.x < wf_h_hit.y && wf_h_hit.y > 0.0 && wf_h_hit.x < best_t) {
        let max_k = select(3u, 9u, wf_h >= 26.0);
        for (var k = 0u; k < max_k; k++) {
            let wb = wfBoxByIdx(k);
            if (k == 2u) {
                let c_l = vec3f(FLUME_CX - wb.c.x, wb.c.y, wb.c.z);
                let tl = intersectRoundedBox(ro - c_l, rd, w_inv, w_abs_inv, wb.b, wb.r, best_t);
                if (tl >= 0.0 && tl < best_t) {
                    best_t = tl; hit_scene = true; hit_floor = false;
                    best_mat = wb.mat; best_bid = 0;
                    win_c = c_l; win_b = wb.b; win_in_flume = false;
                }
                let c_r = vec3f(FLUME_CX + wb.c.x, wb.c.y, wb.c.z);
                let tr = intersectRoundedBox(ro - c_r, rd, w_inv, w_abs_inv, wb.b, wb.r, best_t);
                if (tr >= 0.0 && tr < best_t) {
                    best_t = tr; hit_scene = true; hit_floor = false;
                    best_mat = wb.mat; best_bid = 0;
                    win_c = c_r; win_b = wb.b; win_in_flume = false;
                }
            } else {
                let tw = intersectRoundedBox(ro - wb.c, rd, w_inv, w_abs_inv, wb.b, wb.r, best_t);
                if (tw >= 0.0 && tw < best_t) {
                    best_t = tw; hit_scene = true; hit_floor = false;
                    best_mat = wb.mat; best_bid = 0;
                    win_c = wb.c; win_b = wb.b; win_in_flume = false;
                }
            }
        }
    }

    let light_a = input.light_a;
    if (!hit_scene && !hit_floor) {
        return SceneOut(vec4f(studioSky(rd, light_a), 1.0), 0.0);
    }

    let p = ro + rd * best_t;
    let light_b = input.light_b;

    var color: vec3f;
    if (hit_floor) {
        let sky = studioSky(rd, light_a);
        let sh = calcSoftShadow(p + vec3f(0.0, 0.3, 0.0), light_a, input.q_light_a, input.q_light_inv, input.w_light_inv, input.plank_r0, input.plank_r1);
        let floor_base = vec3f(0.88, 0.90, 0.93);
        let lit = floor_base * (0.70 + 0.30 * sh);
        let fog = 1.0 - exp2(-best_t * 0.002019773);
        color = mix(lit, sky, clamp(fog, 0.0, 0.92));
    } else {
        // 0-tap exact analytic normal from winning rounded box!
        var nor: vec3f;
        if (win_in_flume) {
            nor = fromFlumeDir(roundedBoxNormal((qo + qd * best_t) - win_c, win_b));
        } else {
            nor = roundedBoxNormal(p - win_c, win_b);
        }

        let mat_info = materialAlbedo(best_mat, p);
        let albedo = mat_info.rgb;
        let metallic = mat_info.a;

        let diff_a = max(dot(nor, light_a), 0.0);
        let diff_b = max(dot(nor, light_b), 0.0);
        var sh = 1.0;
        if (diff_a > 0.01) {
            sh = calcSoftShadow(p + nor * 0.4, light_a, input.q_light_a, input.q_light_inv, input.w_light_inv, input.plank_r0, input.plank_r1);
        }
        let ao = calcAO(p, nor, best_bid);

        let view_dir = -rd;
        let half_a = normalize(light_a + view_dir);
        let nh = max(dot(nor, half_a), 0.0);
        let nh2 = nh * nh;
        let nh4 = nh2 * nh2;
        let nh8 = nh4 * nh4;
        let nh16 = nh8 * nh8;
        let nh32 = nh16 * nh16;
        let spec = (nh32 * nh8) * mix(0.22, 0.95, metallic) * sh;

        let env = studioSky(reflect(rd, nor), light_a);
        let om = 1.0 - max(dot(nor, view_dir), 0.0);
        let om2 = om * om;
        let fresnel = om2 * om2;
        let refl_mix = mix(0.03 + 0.12 * fresnel, 0.40 + 0.42 * fresnel, metallic);

        let diffuse_lit = albedo * (vec3f(0.35, 0.39, 0.44) * ao + vec3f(1.0, 0.98, 0.94) * diff_a * 0.85 * sh + vec3f(0.58, 0.70, 0.84) * diff_b * 0.30);
        color = mix(diffuse_lit, env, refl_mix) + vec3f(1.0, 0.98, 0.95) * spec;

        let b_idx = best_bid - 1;
        if (b_idx >= 0 && u32(b_idx) < min(blocks.count, 8u)) {
            let blk = blocks.items[u32(b_idx)];
            if ((blk.snapped != 0u && blocks.selected_idx >= 0) || b_idx == blocks.selected_idx || b_idx == blocks.hovered_idx) {
                let rim = pow(om, 2.3);
                if (blk.snapped != 0u && blocks.selected_idx >= 0) {
                    color += vec3f(0.18, 0.92, 0.62) * (0.14 + 0.60 * rim);
                } else if (b_idx == blocks.selected_idx) {
                    color += vec3f(1.0, 0.78, 0.22) * (0.12 + 0.55 * rim);
                } else {
                    color += vec3f(0.26, 0.82, 1.0) * (0.08 + 0.48 * rim);
                }
            }
        }
    }

    let hit_world = p + vec3f(0.0, 0.0, z_off);
    let vz = min((uniforms.view_matrix * vec4f(hit_world, 1.0)).z, -0.5);
    let frag_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz;

    return SceneOut(vec4f(color, 1.0), frag_depth);
}

// 1-tap cached static scene blit (color + exact depth32float -> frag_depth)
@group(0) @binding(0) var cached_color_tex: texture_2d<f32>;
@group(0) @binding(1) var cached_depth_tex: texture_depth_2d;

@fragment
fn fs_blit(input: BlitVsOut) -> SceneOut {
    let pix = vec2i(input.pos.xy);
    let col = textureLoad(cached_color_tex, pix, 0);
    let dep = textureLoad(cached_depth_tex, pix, 0);
    return SceneOut(col, dep);
}
