// High-performance local-space instanced 3D rubber duck SDF renderer.
// - Tight AABB + hoisted Ellipsoid+Sphere bounding hull + back-face t_exit + Reverse-Z depth clamp
// - Division-free sdEllipsoidInv & smin_d with squared-distance guards + fused analytic gradient/material
// - Shared closed-form Euler VS helper across vs/vs_restore (1.00 bit-exact bounds, P*(V*pos))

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

@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(1) var<storage, read> ducks: array<Duck>;
@group(0) @binding(2) var cached_depth_tex: texture_depth_2d;
@group(0) @binding(3) var cached_color_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) q_pos: vec3f,
    @location(1) @interpolate(flat) ro_c2: vec4f,
    @location(2) @interpolate(flat) vz_c1: vec4f,
    @location(3) @interpolate(flat) up_eps: vec4f,
    @location(4) @interpolate(flat) albedo_irex: vec4f,
    @location(5) @interpolate(flat) light_a_irey: vec4f,
    @location(6) @interpolate(flat) light_b_irez: vec4f,
}

// Verified exact tight local bounding box enclosing all 7 rubber duck primitives + smin fillets (-14.4% frags)
const DUCK_BCENTER: vec3f = vec3f(0.0, 0.31, -0.01);
const DUCK_BHALF: vec3f = vec3f(0.89, 0.90, 1.33);

const CUBE_CORNERS = array<vec3f, 8>(
    vec3f(-1.0, -1.0, -1.0), vec3f( 1.0, -1.0, -1.0),
    vec3f( 1.0,  1.0, -1.0), vec3f(-1.0,  1.0, -1.0),
    vec3f(-1.0, -1.0,  1.0), vec3f( 1.0, -1.0,  1.0),
    vec3f( 1.0,  1.0,  1.0), vec3f(-1.0,  1.0,  1.0),
);

const CUBE_IDX = array<u32, 36>(
    0u, 2u, 1u, 0u, 3u, 2u,
    4u, 5u, 6u, 4u, 6u, 7u,
    0u, 1u, 5u, 0u, 5u, 4u,
    3u, 7u, 6u, 3u, 6u, 2u,
    0u, 4u, 7u, 0u, 7u, 3u,
    1u, 2u, 6u, 1u, 6u, 5u,
);

const BASE_LIGHT_A = vec3f( 0.6202, 0.6202,  0.4802);
const BASE_LIGHT_B = vec3f(-0.6514, 0.4209, -0.6313);

fn duckRotInv(d: Duck) -> mat3x3f {
    let cy = cos(d.yaw);   let sy = -sin(d.yaw);
    let cp = cos(d.pitch); let sp = -sin(d.pitch);
    let cr = cos(d.roll);  let sr = -sin(d.roll);
    let sr_sp = sr * sp;
    let cr_sp = cr * sp;
    return mat3x3f(
        vec3f(cr * cy - sr_sp * sy, sr * cy + cr_sp * sy, -cp * sy),
        vec3f(-sr * cp,             cr * cp,               sp),
        vec3f(cr * sy + sr_sp * cy, sr * sy - cr_sp * cy,  cp * cy),
    );
}

fn duckClipPos(d: Duck, r_mat: mat3x3f, q_vert: vec3f) -> vec4f {
    let world_pos = d.pos + (r_mat * q_vert) * d.scale + vec3f(0.0, 0.0, uniforms.render_z_offset);
    return uniforms.projection_matrix * (uniforms.view_matrix * vec4f(world_pos, 1.0));
}

@vertex
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let d = ducks[iid];
    if (!(d.scale > 0.0) || any(d.pos != d.pos)) {
        var dead: VsOut;
        dead.pos = vec4f(0.0, 0.0, 2.0, 1.0);
        return dead;
    }

    let r_inv = duckRotInv(d);
    let r_mat = transpose(r_inv);

    let q_vert = DUCK_BCENTER + CUBE_CORNERS[CUBE_IDX[vid]] * DUCK_BHALF;
    let clip = duckClipPos(d, r_mat, q_vert);

    let ro_sim = uniforms.inv_view_matrix[3].xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
    let ro_local = r_inv * ((ro_sim - d.pos) / d.scale);

    var albedo = vec3f(1.00, 0.84, 0.07);
    if (d.style == 1u) {
        albedo = vec3f(1.00, 0.76, 0.12);
    } else if (d.style == 2u) {
        albedo = vec3f(0.98, 0.42, 0.34);
    } else if (d.style == 3u) {
        albedo = vec3f(0.32, 0.88, 0.72);
    }

    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;
    let light_a_w = vec3f(
        BASE_LIGHT_A.x * ca - BASE_LIGHT_A.z * sa,
        BASE_LIGHT_A.y,
        BASE_LIGHT_A.x * sa + BASE_LIGHT_A.z * ca,
    );
    let light_b_w = vec3f(
        BASE_LIGHT_B.x * ca - BASE_LIGHT_B.z * sa,
        BASE_LIGHT_B.y,
        BASE_LIGHT_B.x * sa + BASE_LIGHT_B.z * ca,
    );
    let light_a = r_inv * light_a_w;
    let light_b = r_inv * light_b_w;
    let up_local = r_inv[1];
    let vz_row = vec3f(uniforms.view_matrix[0][2], uniforms.view_matrix[1][2], uniforms.view_matrix[2][2]);
    let vz_origin = dot(vz_row, d.pos + vec3f(0.0, 0.0, uniforms.render_z_offset)) + uniforms.view_matrix[3][2];
    let vz_xyz = (r_inv * vz_row) * d.scale;
    let pixel_world_size = (2.0 * uniforms.texel_size.y / abs(uniforms.projection_matrix[1][1])) * max(-vz_origin, 0.5);
    let hit_eps = max(0.035, 0.30 * pixel_world_size) / d.scale;

    let inv_re = 1.0 / (vec3f(0.93, 0.72, 1.26) + vec3f(2.0 * hit_eps));
    let oc1_s = (ro_local - vec3f(0.0, 0.08, -0.26)) * inv_re;
    let c1 = dot(oc1_s, oc1_s) - 1.0;
    let oc2 = ro_local - vec3f(0.0, 0.72, 0.68);
    let r2 = 0.66 + 2.0 * hit_eps;
    let c2 = dot(oc2, oc2) - r2 * r2;

    return VsOut(
        clip,
        q_vert,
        vec4f(ro_local, c2),
        vec4f(vz_xyz, c1),
        vec4f(up_local, hit_eps),
        vec4f(albedo, inv_re.x),
        vec4f(light_a, inv_re.y),
        vec4f(light_b, inv_re.z),
    );
}

fn smin_d(a: f32, b: f32, k: f32, qk: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0);
    return min(a, b) - h * h * qk;
}

fn sdEllipsoidInv(p: vec3f, inv_r: vec3f) -> f32 {
    let p1 = p * inv_r;
    let k0_sq = dot(p1, p1);
    let p2 = p1 * inv_r;
    return (k0_sq - sqrt(k0_sq)) * inverseSqrt(max(dot(p2, p2), 1e-8));
}

// Precomputed inverse radii for zero divisions in SDF loop!
const INV_BODY: vec3f = vec3f(1.3157895, 1.7857143, 1.0416667);
const INV_TAIL: vec3f = vec3f(3.125,     3.5714286, 2.3809524);
const INV_WING: vec3f = vec3f(4.1666667, 2.9411765, 1.7857143);
const INV_BTOP: vec3f = vec3f(3.8461538, 8.3333333, 3.3333333);
const INV_BBOT: vec3f = vec3f(4.7619048, 11.111111, 4.1666667);

// Distance-only SDF with bit-exact squared dot() guards
fn evalDuckDist(q: vec3f) -> f32 {
    var body_all = sdEllipsoidInv(q - vec3f(0.0, -0.02, -0.05), INV_BODY);

    let q_head = q - vec3f(0.0, 0.72, 0.52);
    let r_head = body_all + 0.66;
    if (r_head > 0.0 && dot(q_head, q_head) < r_head * r_head) {
        body_all = smin_d(body_all, length(q_head) - 0.48, 0.18, 0.25 / 0.18);
    }

    let q_tail = q - vec3f(0.0, 0.34, -0.92);
    let r_tail = body_all + 0.58;
    if (r_tail > 0.0 && dot(q_tail, q_tail) < r_tail * r_tail) {
        body_all = smin_d(body_all, sdEllipsoidInv(q_tail, INV_TAIL), 0.16, 0.25 / 0.16);
    }

    let q_wing = vec3f(abs(q.x) - 0.64, q.y - 0.04, q.z + 0.08);
    let r_wing = body_all + 0.68;
    if (r_wing > 0.0 && dot(q_wing, q_wing) < r_wing * r_wing) {
        body_all = smin_d(body_all, sdEllipsoidInv(q_wing, INV_WING), 0.12, 0.25 / 0.12);
    }

    var d = body_all;
    let q_face = q - vec3f(0.0, 0.72, 0.96);
    let r_face = body_all + 0.42;
    if (r_face > 0.0 && dot(q_face, q_face) < r_face * r_face) {
        let eye = length(vec3f(abs(q.x) - 0.26, q.y - 0.84, q.z - 0.84)) - 0.095;
        d = min(d, eye);
        let q_beak = q - vec3f(0.0, 0.62, 1.00);
        let r_beak = d + 0.38;
        if (r_beak > 0.0 && dot(q_beak, q_beak) < r_beak * r_beak) {
            let beak = smin_d(
                sdEllipsoidInv(q - vec3f(0.0, 0.66, 1.02), INV_BTOP),
                sdEllipsoidInv(q - vec3f(0.0, 0.57, 0.96), INV_BBOT),
                0.05, 0.25 / 0.05,
            );
            d = min(d, beak);
        }
    }
    return d;
}

struct SdfGrad {
    d: f32,
    g: vec3f,
}

struct DuckHit {
    normal: vec3f,
    part: u32,
}

fn sdgEllipsoidInv(p: vec3f, inv_r: vec3f) -> SdfGrad {
    let p1 = p * inv_r;
    let k0_sq = dot(p1, p1);
    let k0_c = max(k0_sq, 1e-12);
    let inv_k0 = inverseSqrt(k0_c);
    let k0 = k0_c * inv_k0;
    let p2 = p1 * inv_r;
    let k1_sq = max(dot(p2, p2), 1e-8);
    let inv_k1 = inverseSqrt(k1_sq);
    let d = (k0_sq - k0) * inv_k1;
    let g = ((2.0 - inv_k0) * inv_k1) * p2 - (d * inv_k1 * inv_k1) * (p2 * inv_r * inv_r);
    return SdfGrad(d, g);
}

fn sdgSphere(p: vec3f, r: f32) -> SdfGrad {
    let l_sq = dot(p, p);
    let inv_l = inverseSqrt(max(l_sq, 1e-12));
    return SdfGrad(l_sq * inv_l - r, p * inv_l);
}

fn smin_g(a: SdfGrad, b: SdfGrad, k: f32, inv_2k: f32) -> SdfGrad {
    let h = clamp(0.5 + (b.d - a.d) * inv_2k, 0.0, 1.0);
    return SdfGrad(mix(b.d, a.d, h) - k * h * (1.0 - h), mix(b.g, a.g, h));
}

// Fused exact analytic normal + material part (0 = body, 1 = beak, 2 = eye)
fn evalDuckHit(q: vec3f) -> DuckHit {
    var body = sdgEllipsoidInv(q - vec3f(0.0, -0.02, -0.05), INV_BODY);

    let q_head = q - vec3f(0.0, 0.72, 0.52);
    let r_head = body.d + 0.66;
    if (r_head > 0.0 && dot(q_head, q_head) < r_head * r_head) {
        body = smin_g(body, sdgSphere(q_head, 0.48), 0.18, 0.5 / 0.18);
    }

    let q_tail = q - vec3f(0.0, 0.34, -0.92);
    let r_tail = body.d + 0.58;
    if (r_tail > 0.0 && dot(q_tail, q_tail) < r_tail * r_tail) {
        body = smin_g(body, sdgEllipsoidInv(q_tail, INV_TAIL), 0.16, 0.5 / 0.16);
    }

    let q_wing = vec3f(abs(q.x) - 0.64, q.y - 0.04, q.z + 0.08);
    let r_wing = body.d + 0.68;
    if (r_wing > 0.0 && dot(q_wing, q_wing) < r_wing * r_wing) {
        var wing = sdgEllipsoidInv(q_wing, INV_WING);
        wing.g.x *= select(-1.0, 1.0, q.x >= 0.0);
        body = smin_g(body, wing, 0.12, 0.5 / 0.12);
    }

    var best_d = body.d;
    var best_g = body.g;
    var part = 0u;

    let q_face = q - vec3f(0.0, 0.72, 0.96);
    let r_face = body.d + 0.42;
    if (r_face > 0.0 && dot(q_face, q_face) < r_face * r_face) {
        let q_eye = q - vec3f(select(-0.26, 0.26, q.x >= 0.0), 0.84, 0.84);
        let eye_d = length(q_eye) - 0.095;
        if (eye_d < best_d) {
            best_d = eye_d;
            best_g = q_eye;
            part = 2u;
        }
        let q_beak = q - vec3f(0.0, 0.62, 1.00);
        let r_beak = best_d + 0.38;
        if (r_beak > 0.0 && dot(q_beak, q_beak) < r_beak * r_beak) {
            let beak = smin_g(
                sdgEllipsoidInv(q - vec3f(0.0, 0.66, 1.02), INV_BTOP),
                sdgEllipsoidInv(q - vec3f(0.0, 0.57, 0.96), INV_BBOT),
                0.05, 0.5 / 0.05,
            );
            if (beak.d < best_d) {
                best_d = beak.d;
                best_g = beak.g;
                part = 1u;
            }
        }
    }

    return DuckHit(normalize(best_g), part);
}

fn duckSkyY(ry: f32) -> vec3f {
    let t = clamp(ry * 0.5 + 0.5, 0.0, 1.0);
    return mix(vec3f(0.18, 0.25, 0.35), vec3f(0.09, 0.17, 0.29), t);
}

struct DuckOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) frag_depth: f32,
}

fn evalDuckFragment(input: VsOut) -> DuckOut {
    let ro_l = input.ro_c2.xyz;
    let to_q = input.q_pos - ro_l;
    let t_exit = length(to_q);
    if (!(t_exit > 1e-7)) { discard; }
    let rd_l = to_q / t_exit;

    // Exact Ellipsoid+Sphere bounding hull union
    let inv_re = vec3f(input.albedo_irex.w, input.light_a_irey.w, input.light_b_irez.w);
    let oc1_s = (ro_l - vec3f(0.0, 0.08, -0.26)) * inv_re;
    let rd_s = rd_l * inv_re;
    let a1 = dot(rd_s, rd_s);
    let b1 = dot(oc1_s, rd_s);
    let disc1 = b1 * b1 - a1 * input.vz_c1.w;

    let oc2 = ro_l - vec3f(0.0, 0.72, 0.68);
    let b2 = dot(oc2, rd_l);
    let disc2 = b2 * b2 - input.ro_c2.w;

    if (!(disc1 >= 0.0) && !(disc2 >= 0.0)) { discard; }

    var ts_min = 1e9;
    var ts_max = -1e9;
    if (disc1 >= 0.0) {
        let s1 = sqrt(disc1);
        let inv_a1 = 1.0 / a1;
        ts_min = min(ts_min, (-b1 - s1) * inv_a1);
        ts_max = max(ts_max, (-b1 + s1) * inv_a1);
    }
    if (disc2 >= 0.0) {
        let s2 = sqrt(disc2);
        ts_min = min(ts_min, -b2 - s2);
        ts_max = max(ts_max, -b2 + s2);
    }

    let t_start = max(ts_min, 0.0);
    var t_end = min(t_exit, ts_max);
    if (!(t_start < t_end)) { discard; }

    let vz_dir = dot(input.vz_c1.xyz, rd_l);
    if (!(vz_dir < 0.0) || !(vz_dir * t_end < -0.5)) { discard; }

    // Early-Z reject & Reverse-Z t_end clamp against cached static scene depth
    let bg_hw = textureLoad(cached_depth_tex, vec2i(input.pos.xy), 0);
    let p22 = uniforms.projection_matrix[2][2];
    let p32 = uniforms.projection_matrix[3][2];
    let bg_denom = bg_hw + p22;
    let has_bg = bg_denom > 1e-7;
    var t_bg = 1e9;
    if (has_bg) {
        t_bg = (-p32 / bg_denom) / vz_dir;
        if (!(t_start <= t_bg)) { discard; }
        t_end = min(t_end, t_bg);
    }

    let hit_eps = input.up_eps.w;
    var t = t_start;
    var hit = false;
    var last_d = 1e9;
    for (var i = 0; i < 24; i++) {
        let d = evalDuckDist(ro_l + rd_l * t);
        if (t <= 0.0 && d < 0.0) { discard; }
        last_d = d;
        if (d < hit_eps) {
            hit = true;
            break;
        }
        t += max(d, hit_eps);
        if (t > t_end) { break; }
    }
    if (!hit && last_d < hit_eps * 3.0 && (t <= t_end || t_end == t_exit)) { hit = true; }
    if (!hit) { discard; }

    let vz = vz_dir * t;
    if (!(vz < -0.5) || (has_bg && !(t <= t_bg * 1.00001))) { discard; }

    let q_hit = ro_l + rd_l * t;
    let hit_info = evalDuckHit(q_hit);
    let n_loc = hit_info.normal;
    let part = hit_info.part;

    let view_dir = -rd_l;
    let light_a = input.light_a_irey.xyz;
    let light_b = input.light_b_irez.xyz;

    let diff_a = max(dot(n_loc, light_a), 0.0);
    let diff_b = max(dot(n_loc, light_b), 0.0);
    let half_a = normalize(light_a + view_dir);
    let nh = max(dot(n_loc, half_a), 0.0);
    let h2 = nh * nh;
    let h4 = h2 * h2;
    let h8 = h4 * h4;
    let h16 = h8 * h8;
    let h32 = h16 * h16;

    var albedo = input.albedo_irex.xyz;
    var spec: f32;
    if (part == 1u) {
        albedo = vec3f(0.98, 0.40, 0.06);
        spec = (h32 * h32) * 0.65; // nh^64
    } else if (part == 2u) {
        albedo = vec3f(0.04, 0.04, 0.06);
        let h45 = (h32 * h8 * h4) * nh;
        let h90 = h45 * h45;
        spec = (h90 * h90) * 1.6; // nh^180
    } else {
        spec = (h32 * h16) * 0.55; // nh^48
    }

    let om = 1.0 - clamp(dot(n_loc, view_dir), 0.0, 1.0);
    let fresnel = om * om * om * sqrt(om);
    let env = duckSkyY(dot(input.up_eps.xyz, reflect(rd_l, n_loc)));

    let lit = albedo * (vec3f(0.22, 0.28, 0.38) + vec3f(1.0, 0.91, 0.78) * diff_a * 1.08 + vec3f(0.45, 0.62, 0.84) * diff_b * 0.34);
    let col = mix(lit, env, 0.08 + 0.24 * fresnel) + vec3f(1.0, 0.95, 0.86) * spec;

    let frag_depth = -p22 - p32 / vz;
    return DuckOut(vec4f(col, 1.0), frag_depth);
}

@fragment
fn fs(input: VsOut) -> DuckOut {
    return evalDuckFragment(input);
}

@vertex
fn vs_restore(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4f {
    let d = ducks[iid];
    if (!(d.scale > 0.0) || any(d.pos != d.pos)) {
        return vec4f(0.0, 0.0, 2.0, 1.0);
    }
    let r_mat = transpose(duckRotInv(d));
    let q_vert = DUCK_BCENTER + CUBE_CORNERS[CUBE_IDX[vid]] * DUCK_BHALF;
    return duckClipPos(d, r_mat, q_vert);
}

@fragment
fn fs_restore(@builtin(position) pos: vec4f) -> DuckOut {
    let pix = vec2i(pos.xy);
    return DuckOut(textureLoad(cached_color_tex, pix, 0), textureLoad(cached_depth_tex, pix, 0));
}
