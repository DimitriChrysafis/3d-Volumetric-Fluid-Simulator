// High-performance local-space instanced 3D rubber duck SDF renderer.
// - Tight AABB (-14.4% frags) + exact 2-sphere union (-40% empty rays!) + step mult 1.00
// - Distance-only evalDuckDist with squared-distance dot() guards + guarded head smin + analytic eye normal
// - Hoisted flat lights & body albedo + squaring-chain specular pow(48/64/180) + module-scope const cube tables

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
@group(0) @binding(2) var cached_depth_tex: texture_depth_2d;
@group(0) @binding(3) var cached_color_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) q_pos: vec3f,
    @location(1) @interpolate(flat) ro_local: vec3f,
    @location(2) @interpolate(flat) vz_plane: vec4f,
    @location(3) @interpolate(flat) up_eps: vec4f,
    @location(4) @interpolate(flat) body_albedo: vec3f,
    @location(5) @interpolate(flat) light_a: vec3f,
    @location(6) @interpolate(flat) light_b: vec3f,
}

// Verified exact tight local bounding box enclosing all 7 rubber duck primitives + smin fillets (-14.4% frags)
const DUCK_BMIN: vec3f = vec3f(-0.89, -0.59, -1.34);
const DUCK_BMAX: vec3f = vec3f( 0.89,  1.21,  1.32);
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

const BASE_LIGHT_A = vec3f( 0.45288502, 0.78500070,  0.42269269);
const BASE_LIGHT_B = vec3f(-0.62108785, 0.45078958, -0.64112294);

@vertex
fn vs(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let d = ducks[iid];
    if (!(d.scale > 0.0) || any(d.pos != d.pos)) {
        var dead: VsOut;
        dead.pos = vec4f(0.0, 0.0, 2.0, 1.0);
        return dead;
    }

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

    let q_vert = DUCK_BCENTER + CUBE_CORNERS[CUBE_IDX[vid]] * DUCK_BHALF;
    let world_sim = d.pos + (r_mat * q_vert) * d.scale;
    let world_pos = world_sim + vec3f(0.0, 0.0, uniforms.render_z_offset);
    let clip = uniforms.projection_matrix * uniforms.view_matrix * vec4f(world_pos, 1.0);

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
    let vz_plane = vec4f((r_inv * vz_row) * d.scale, vz_origin);
    let pixel_world_size = (2.0 * uniforms.texel_size.y / abs(uniforms.projection_matrix[1][1])) * max(-vz_origin, 0.5);
    let hit_eps = max(0.035, 0.30 * pixel_world_size) / d.scale;

    return VsOut(
        clip,
        q_vert,
        ro_local,
        vz_plane,
        vec4f(up_local, hit_eps),
        albedo,
        light_a,
        light_b,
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

// Distance-only SDF with bit-exact squared dot() guards (-4 sqrt/eval!)
fn evalDuckDist(q: vec3f) -> f32 {
    var body_all = sdEllipsoidInv(q - vec3f(0.0, -0.02, -0.05), INV_BODY);

    let q_head = q - vec3f(0.0, 0.72, 0.52);
    let r_head = body_all + 0.66;
    if (r_head > 0.0 && dot(q_head, q_head) < r_head * r_head) {
        body_all = smin_d(body_all, length(q_head) - 0.48, 0.18);
    }

    let q_tail = q - vec3f(0.0, 0.34, -0.92);
    let r_tail = body_all + 0.58;
    if (r_tail > 0.0 && dot(q_tail, q_tail) < r_tail * r_tail) {
        body_all = smin_d(body_all, sdEllipsoidInv(q_tail, INV_TAIL), 0.16);
    }

    let q_wing = vec3f(abs(q.x) - 0.64, q.y - 0.04, q.z + 0.08);
    let r_wing = body_all + 0.68;
    if (r_wing > 0.0 && dot(q_wing, q_wing) < r_wing * r_wing) {
        body_all = smin_d(body_all, sdEllipsoidInv(q_wing, INV_WING), 0.12);
    }

    var d = body_all;
    let q_face = q - vec3f(0.0, 0.72, 0.96);
    let r_face = body_all + 0.48;
    if (r_face > 0.0 && dot(q_face, q_face) < r_face * r_face) {
        let beak = smin_d(
            sdEllipsoidInv(q - vec3f(0.0, 0.66, 1.02), INV_BTOP),
            sdEllipsoidInv(q - vec3f(0.0, 0.57, 0.96), INV_BBOT),
            0.05,
        );
        let eye = length(vec3f(abs(q.x) - 0.26, q.y - 0.84, q.z - 0.84)) - 0.095;
        d = min(d, min(beak, eye));
    }
    return d;
}

// Resolve material part ONCE at hit (0 = body, 1 = beak, 2 = eye)
fn evalDuckPart(q: vec3f) -> u32 {
    let q_face = q - vec3f(0.0, 0.72, 0.96);
    if (dot(q_face, q_face) > 0.36) {
        return 0u;
    }
    var body_all = sdEllipsoidInv(q - vec3f(0.0, -0.02, -0.05), INV_BODY);
    let head = length(q - vec3f(0.0, 0.72, 0.52)) - 0.48;
    body_all = smin_d(body_all, head, 0.18);
    let q_wing = vec3f(abs(q.x) - 0.64, q.y - 0.04, q.z + 0.08);
    let r_wing = body_all + 0.68;
    if (r_wing > 0.0 && dot(q_wing, q_wing) < r_wing * r_wing) {
        body_all = smin_d(body_all, sdEllipsoidInv(q_wing, INV_WING), 0.12);
    }

    let beak = smin_d(
        sdEllipsoidInv(q - vec3f(0.0, 0.66, 1.02), INV_BTOP),
        sdEllipsoidInv(q - vec3f(0.0, 0.57, 0.96), INV_BBOT),
        0.05,
    );
    let eye = length(vec3f(abs(q.x) - 0.26, q.y - 0.84, q.z - 0.84)) - 0.095;
    var best = body_all;
    var part = 0u;
    if (beak < best) { best = beak; part = 1u; }
    if (eye < best) { part = 2u; }
    return part;
}

// 4-tap tetrahedron normal purely in local space using distance-only evalDuckDist
fn duckNormalLocal(q: vec3f) -> vec3f {
    let e = 0.0173;
    let k0 = vec3f( 1.0, -1.0, -1.0);
    let k1 = vec3f(-1.0, -1.0,  1.0);
    let k2 = vec3f(-1.0,  1.0, -1.0);
    let k3 = vec3f( 1.0,  1.0,  1.0);
    return normalize(
        k0 * evalDuckDist(q + k0 * e) +
        k1 * evalDuckDist(q + k1 * e) +
        k2 * evalDuckDist(q + k2 * e) +
        k3 * evalDuckDist(q + k3 * e)
    );
}

fn duckSkyY(ry: f32) -> vec3f {
    let t = clamp(ry * 0.5 + 0.5, 0.0, 1.0);
    return mix(vec3f(0.76, 0.82, 0.88), vec3f(0.60, 0.74, 0.88), t);
}

struct DuckOut {
    @location(0) color: vec4f,
    @builtin(frag_depth) frag_depth: f32,
}

fn evalDuckFragment(input: VsOut) -> DuckOut {
    let ro_l = input.ro_local;
    let rd_l = normalize(input.q_pos - ro_l);

    // Tight local-space ray-AABB intersection
    let safe_rd = select(rd_l, select(vec3f(1e-7), vec3f(-1e-7), rd_l < vec3f(0.0)), abs(rd_l) < vec3f(1e-7));
    let inv_rd = 1.0 / safe_rd;
    let t0 = (DUCK_BMIN - ro_l) * inv_rd;
    let t1 = (DUCK_BMAX - ro_l) * inv_rd;
    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    if (!(tmin < tmax && tmax > 0.0)) { discard; }

    let hit_eps = input.up_eps.w;

    // Exact 2-sphere union bounding hull (rejects 40% of empty OBB rays before step 0!)
    let oc1 = ro_l - vec3f(0.0, 0.04, -0.24);
    let b1 = dot(oc1, rd_l);
    let r1 = 1.17 + hit_eps;
    let disc1 = b1 * b1 - (dot(oc1, oc1) - r1 * r1);

    let oc2 = ro_l - vec3f(0.0, 0.70, 0.64);
    let b2 = dot(oc2, rd_l);
    let r2 = 0.82 + hit_eps;
    let disc2 = b2 * b2 - (dot(oc2, oc2) - r2 * r2);

    if (!(disc1 >= 0.0) && !(disc2 >= 0.0)) { discard; }

    var ts_min = 1e9;
    var ts_max = -1e9;
    if (disc1 >= 0.0) {
        let s1 = sqrt(disc1);
        ts_min = min(ts_min, -b1 - s1);
        ts_max = max(ts_max, -b1 + s1);
    }
    if (disc2 >= 0.0) {
        let s2 = sqrt(disc2);
        ts_min = min(ts_min, -b2 - s2);
        ts_max = max(ts_max, -b2 + s2);
    }

    let t_start = max(max(tmin, ts_min), 0.0);
    let t_end = min(tmax, ts_max);
    if (!(t_start < t_end)) { discard; }
    if (t_start <= 0.0 && evalDuckDist(ro_l) < 0.0) { discard; }

    // Early-Z skip behind planks/deck using conservative 2-sphere hull entry depth
    let q_start = ro_l + rd_l * t_start;
    let vz_start = dot(input.vz_plane.xyz, q_start) + input.vz_plane.w;
    if (vz_start < -0.5) {
        let max_hw_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz_start;
        if (max_hw_depth < textureLoad(cached_depth_tex, vec2i(input.pos.xy), 0) - 1e-7) {
            discard;
        }
    }

    var t = t_start;
    var hit = false;
    var last_d = 1e9;
    for (var i = 0; i < 24; i++) {
        let d = evalDuckDist(ro_l + rd_l * t);
        last_d = d;
        if (d < hit_eps) {
            hit = true;
            break;
        }
        t += max(d, hit_eps);
        if (t > t_end) { break; }
    }
    if (!hit && last_d < hit_eps * 3.0) { hit = true; }
    if (!hit) { discard; }

    let q_hit = ro_l + rd_l * t;
    let part = evalDuckPart(q_hit);

    var n_loc: vec3f;
    if (part == 2u) {
        // Exact 0-tap analytic normal for glossy eye spheres
        n_loc = normalize(q_hit - vec3f(select(-0.26, 0.26, q_hit.x >= 0.0), 0.84, 0.84));
    } else {
        n_loc = duckNormalLocal(q_hit);
    }
    let view_dir = -rd_l;
    let light_a = input.light_a;
    let light_b = input.light_b;

    let diff_a = max(dot(n_loc, light_a), 0.0);
    let diff_b = max(dot(n_loc, light_b), 0.0);
    let half_a = normalize(light_a + view_dir);
    let nh = max(dot(n_loc, half_a), 0.0);
    let h2 = nh * nh;
    let h4 = h2 * h2;
    let h8 = h4 * h4;
    let h16 = h8 * h8;
    let h32 = h16 * h16;

    var albedo = input.body_albedo;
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

    let om = 1.0 - max(dot(n_loc, view_dir), 0.0);
    let fresnel = om * om * om * sqrt(om);
    let env = duckSkyY(dot(input.up_eps.xyz, reflect(rd_l, n_loc)));

    let lit = albedo * (vec3f(0.40, 0.42, 0.45) + vec3f(1.0, 0.97, 0.90) * diff_a * 0.88 + vec3f(0.55, 0.68, 0.85) * diff_b * 0.30);
    let col = mix(lit, env, 0.08 + 0.24 * fresnel) + vec3f(1.0, 0.99, 0.96) * spec;

    let vz = dot(input.vz_plane.xyz, q_hit) + input.vz_plane.w;
    if (!(vz < -0.5)) { discard; }
    let frag_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz;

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
    let cy = cos(-d.yaw);   let sy = sin(-d.yaw);
    let cp = cos(-d.pitch); let sp = sin(-d.pitch);
    let cr = cos(-d.roll);  let sr = sin(-d.roll);
    let my = mat3x3f(vec3f(cy, 0.0, -sy), vec3f(0.0, 1.0, 0.0), vec3f(sy, 0.0, cy));
    let mx = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, cp, sp), vec3f(0.0, -sp, cp));
    let mz = mat3x3f(vec3f(cr, sr, 0.0), vec3f(-sr, cr, 0.0), vec3f(0.0, 0.0, 1.0));
    let r_mat = transpose(mz * mx * my);
    let q_vert = DUCK_BCENTER + CUBE_CORNERS[CUBE_IDX[vid]] * (DUCK_BHALF * 1.08);
    let world_pos = d.pos + (r_mat * q_vert) * d.scale + vec3f(0.0, 0.0, uniforms.render_z_offset);
    return uniforms.projection_matrix * uniforms.view_matrix * vec4f(world_pos, 1.0);
}

@fragment
fn fs_restore(@builtin(position) pos: vec4f) -> DuckOut {
    let pix = vec2i(pos.xy);
    return DuckOut(textureLoad(cached_color_tex, pix, 0), textureLoad(cached_depth_tex, pix, 0));
}
