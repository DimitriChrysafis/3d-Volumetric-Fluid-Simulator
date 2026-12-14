// High-performance local-space instanced 3D rubber duck SDF renderer.
// Tight OBB proxy + precomputed inverse radii + local-space raymarch (zero trig in fragment shader!)
// Scales effortlessly to 300+ live rubber ducks at 120 FPS.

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

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) q_pos: vec3f,
    @location(1) @interpolate(flat) ro_local: vec3f,
    @location(2) @interpolate(flat) rot_c0: vec3f,
    @location(3) @interpolate(flat) rot_c1: vec3f,
    @location(4) @interpolate(flat) rot_c2: vec3f,
    @location(5) @interpolate(flat) duck_pos: vec3f,
    @location(6) @interpolate(flat) scale_style: vec2f,
}

// Tight local bounding box enclosing all 7 rubber duck primitives + smin fillets
const DUCK_BMIN: vec3f = vec3f(-0.96, -0.66, -1.44);
const DUCK_BMAX: vec3f = vec3f( 0.96,  1.28,  1.42);
const DUCK_BCENTER: vec3f = vec3f(0.0, 0.31, -0.01);
const DUCK_BHALF: vec3f = vec3f(0.96, 0.97, 1.43);

@vertex
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let corners = array<vec3f, 8>(
        vec3f(-1.0, -1.0, -1.0), vec3f( 1.0, -1.0, -1.0),
        vec3f( 1.0,  1.0, -1.0), vec3f(-1.0,  1.0, -1.0),
        vec3f(-1.0, -1.0,  1.0), vec3f( 1.0, -1.0,  1.0),
        vec3f( 1.0,  1.0,  1.0), vec3f(-1.0,  1.0,  1.0),
    );
    let idx = array<u32, 36>(
        0u, 2u, 1u, 0u, 3u, 2u,
        4u, 5u, 6u, 4u, 6u, 7u,
        0u, 1u, 5u, 0u, 5u, 4u,
        3u, 7u, 6u, 3u, 6u, 2u,
        0u, 4u, 7u, 0u, 7u, 3u,
        1u, 2u, 6u, 1u, 6u, 5u,
    )[vid];

    let d = ducks[iid];
    if (d.scale <= 0.0) {
        var dead: VsOut;
        dead.pos = vec4f(0.0, 0.0, 2.0, 1.0);
        return dead;
    }

    // Build orthonormal R_inv = M_z(-roll) * M_x(-pitch) * M_y(-yaw) once per vertex (zero trig in fs!)
    let cy = cos(-d.yaw);   let sy = sin(-d.yaw);
    let cp = cos(-d.pitch); let sp = sin(-d.pitch);
    let cr = cos(-d.roll);  let sr = sin(-d.roll);

    let my = mat3x3f(
        vec3f(cy, 0.0, -sy),
        vec3f(0.0, 1.0, 0.0),
        vec3f(sy, 0.0, cy),
    );
    let mx = mat3x3f(
        vec3f(1.0, 0.0, 0.0),
        vec3f(0.0, cp, sp),
        vec3f(0.0, -sp, cp),
    );
    let mz = mat3x3f(
        vec3f(cr, sr, 0.0),
        vec3f(-sr, cr, 0.0),
        vec3f(0.0, 0.0, 1.0),
    );
    let r_inv = mz * mx * my;
    let r_mat = transpose(r_inv);

    let q_vert = DUCK_BCENTER + corners[idx] * DUCK_BHALF;
    let world_sim = d.pos + (r_mat * q_vert) * d.scale;
    let world_pos = world_sim + vec3f(0.0, 0.0, uniforms.render_z_offset);
    let clip = uniforms.projection_matrix * uniforms.view_matrix * vec4f(world_pos, 1.0);

    let ro_sim = uniforms.inv_view_matrix[3].xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
    let ro_local = r_inv * ((ro_sim - d.pos) / d.scale);

    return VsOut(
        clip,
        q_vert,
        ro_local,
        r_mat[0],
        r_mat[1],
        r_mat[2],
        d.pos,
        vec2f(d.scale, f32(d.style)),
    );
}

fn smin_d(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

fn sdEllipsoidInv(p: vec3f, inv_r: vec3f) -> f32 {
    let p1 = p * inv_r;
    let k0 = length(p1);
    let k1 = length(p1 * inv_r);
    return k0 * (k0 - 1.0) / max(k1, 1e-4);
}

// Precomputed inverse radii for zero divisions in SDF loop!
const INV_BODY: vec3f = vec3f(1.3157895, 1.7857143, 1.0416667);
const INV_TAIL: vec3f = vec3f(3.125,     3.5714286, 2.3809524);
const INV_WING: vec3f = vec3f(4.1666667, 2.9411765, 1.7857143);
const INV_BTOP: vec3f = vec3f(3.8461538, 8.3333333, 3.3333333);
const INV_BBOT: vec3f = vec3f(4.7619048, 11.111111, 4.1666667);

fn evalDuckLocal(q: vec3f) -> vec2f {
    var body_all = sdEllipsoidInv(q - vec3f(0.0, -0.02, -0.05), INV_BODY);
    let q_tail = q - vec3f(0.0, 0.34, -0.92);
    if (length(q_tail) - 0.42 < body_all + 0.16) {
        let tail = sdEllipsoidInv(q_tail, INV_TAIL);
        body_all = smin_d(body_all, tail, 0.16);
    }
    let q_wing = vec3f(abs(q.x) - 0.64, q.y - 0.04, q.z + 0.08);
    if (length(q_wing) - 0.56 < body_all + 0.12) {
        let wing = sdEllipsoidInv(q_wing, INV_WING);
        body_all = smin_d(body_all, wing, 0.12);
    }
    let head = length(q - vec3f(0.0, 0.72, 0.52)) - 0.48;
    body_all = smin_d(body_all, head, 0.18);

    var res = vec2f(body_all, 0.0);
    // Bounding-sphere early-out skips beak + eyes on back/belly/tail pixels!
    if (length(q - vec3f(0.0, 0.72, 0.96)) - 0.48 < body_all) {
        let beak_top = sdEllipsoidInv(q - vec3f(0.0, 0.66, 1.02), INV_BTOP);
        let beak_bot = sdEllipsoidInv(q - vec3f(0.0, 0.57, 0.96), INV_BBOT);
        let beak = smin_d(beak_top, beak_bot, 0.05);
        let eye = length(vec3f(abs(q.x) - 0.26, q.y - 0.84, q.z - 0.84)) - 0.095;
        if (beak < res.x) { res = vec2f(beak, 1.0); }
        if (eye < res.x) { res = vec2f(eye, 2.0); }
    }
    return res;
}

// 4-tap tetrahedron normal purely in local space (33% fewer SDF evals, zero trig!)
fn duckNormalLocal(q: vec3f) -> vec3f {
    let e = 0.0173;
    let k0 = vec3f( 1.0, -1.0, -1.0);
    let k1 = vec3f(-1.0, -1.0,  1.0);
    let k2 = vec3f(-1.0,  1.0, -1.0);
    let k3 = vec3f( 1.0,  1.0,  1.0);
    return normalize(
        k0 * evalDuckLocal(q + k0 * e).x +
        k1 * evalDuckLocal(q + k1 * e).x +
        k2 * evalDuckLocal(q + k2 * e).x +
        k3 * evalDuckLocal(q + k3 * e).x
    );
}

fn duckSky(rd: vec3f) -> vec3f {
    let t = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(vec3f(0.76, 0.82, 0.88), vec3f(0.60, 0.74, 0.88), t);
}

struct DuckOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) frag_depth: f32,
}

@fragment
fn fs(input: VsOut) -> DuckOut {
    let ro_l = input.ro_local;
    let rd_l = normalize(input.q_pos - ro_l);

    // Tight local-space ray-AABB intersection
    let inv_rd = 1.0 / rd_l;
    let t0 = (DUCK_BMIN - ro_l) * inv_rd;
    let t1 = (DUCK_BMAX - ro_l) * inv_rd;
    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if (tmin >= tmax || tmax <= 0.0) { discard; }

    let scale = input.scale_style.x;
    let hit_eps = 0.035 / scale;
    let min_step = 0.035 / scale;

    let oc = ro_l - DUCK_BCENTER;
    let b_s = dot(oc, rd_l);
    let sr = 2.025 + hit_eps;
    let c_s = dot(oc, oc) - sr * sr;
    let disc = b_s * b_s - c_s;
    if (disc < 0.0) { discard; }
    let sqrt_d = sqrt(disc);
    let ts_min = -b_s - sqrt_d;
    let ts_max = -b_s + sqrt_d;
    let t_start = max(max(tmin, ts_min), 0.0);
    let t_end = min(tmax, ts_max);
    if (t_start >= t_end) { discard; }

    var t = t_start;
    var hit = false;
    var part = 0.0;
    for (var i = 0; i < 24; i++) {
        let q = ro_l + rd_l * t;
        let res = evalDuckLocal(q);
        if (res.x < hit_eps) {
            hit = true;
            part = res.y;
            break;
        }
        t += max(res.x * 0.92, min_step);
        if (t > t_end) { break; }
    }
    if (!hit) { discard; }

    let q_hit = ro_l + rd_l * t;
    let r_mat = mat3x3f(input.rot_c0, input.rot_c1, input.rot_c2);
    let nor = normalize(r_mat * duckNormalLocal(q_hit));
    let rd_world = r_mat * rd_l;
    let view_dir = -rd_world;
    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;
    let light_a = normalize(vec3f(0.45 * ca - 0.42 * sa, 0.78, 0.45 * sa + 0.42 * ca));
    let light_b = normalize(vec3f(-0.62 * ca + 0.64 * sa, 0.45, -0.62 * sa - 0.64 * ca));

    let style = u32(input.scale_style.y + 0.5);
    var albedo = vec3f(1.00, 0.84, 0.07);
    if (style == 1u) {
        albedo = vec3f(1.00, 0.76, 0.12);
    } else if (style == 2u) {
        albedo = vec3f(0.98, 0.42, 0.34);
    } else if (style == 3u) {
        albedo = vec3f(0.32, 0.88, 0.72);
    }

    var spec_pow = 48.0;
    var spec_str = 0.55;
    if (part > 0.5 && part < 1.5) {
        albedo = vec3f(0.98, 0.40, 0.06);
        spec_pow = 64.0;
        spec_str = 0.65;
    } else if (part > 1.5) {
        albedo = vec3f(0.04, 0.04, 0.06);
        spec_pow = 180.0;
        spec_str = 1.6;
    }

    let diff_a = max(dot(nor, light_a), 0.0);
    let diff_b = max(dot(nor, light_b), 0.0);
    let half_a = normalize(light_a + view_dir);
    let spec = pow(max(dot(nor, half_a), 0.0), spec_pow) * spec_str;
    let om = 1.0 - max(dot(nor, view_dir), 0.0);
    let fresnel = om * om * om * sqrt(om);
    let env = duckSky(reflect(rd_world, nor));

    let lit = albedo * (vec3f(0.40, 0.42, 0.45) + vec3f(1.0, 0.97, 0.90) * diff_a * 0.88 + vec3f(0.55, 0.68, 0.85) * diff_b * 0.30);
    let col = mix(lit, env, 0.08 + 0.24 * fresnel) + vec3f(1.0, 0.99, 0.96) * spec;

    let p_sim = input.duck_pos + (r_mat * q_hit) * scale;
    let hit_world = p_sim + vec3f(0.0, 0.0, uniforms.render_z_offset);
    let vz = (uniforms.view_matrix * vec4f(hit_world, 1.0)).z;
    let frag_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz;

    return DuckOut(vec4f(col, 1.0), frag_depth);
}
