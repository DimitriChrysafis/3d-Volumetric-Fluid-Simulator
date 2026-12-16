// High-performance Photorealistic Screen-Space Fluid Rendering (SSFR)
// Pipeline:
//   1. Merged 4-MRT BG + Fluid Depth/Speed pass (bgColor + bgDepthColor r32f + fluidDepthA r32f + fluidSpeedA r8)
//      sharing TRANSIENT depth32float -> hardware depth test replaces fs_depth BG textureLoad (0.0 LSB exact!)
//   2. Half-res additive thickness (stride-32/64 + GPU drawIndirect args + static Early-Z depth)
//   3. 4-pass specialized narrow-range filter (H2 -> V2 -> depth-only H1 -> depth-only V1)
//   4. Physically-based water composite: above-water PBR + deferred bg load + underwater Beer-Lambert/caustics/Snell's Window

struct RenderUniforms {
    texel_size: vec2f,
    sphere_size: f32,
    half_size: f32,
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
    fluid_params: vec4f, // [lightIntensity, rimGlow, cosLightAng, sinLightAng]
}

const QUAD_CORNERS = array<vec2f, 4>(
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0),
    vec2f(-1.0,  1.0),
);

const FULLSCREEN_VERTS = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0),
);

const WS_COARSE = array<f32, 4>(0.91694903, 0.71047763, 0.47928856, 0.29820525);
const WS_FINE   = array<f32, 3>(0.85746492, 0.55315741, 0.29820525);

const BASE_SUN_DIR  = vec3f( 0.45288502, 0.78500070,  0.42269269);
const BASE_FILL_DIR = vec3f(-0.62108785, 0.45078958, -0.64112294);

@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;

fn fluid_splat_radius() -> f32 {
    return select(max(0.45, uniforms.half_size * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
}

fn linearize_depth(hw_depth: f32) -> f32 {
    if (hw_depth <= 1e-6) {
        return 50000.0;
    }
    return uniforms.projection_matrix[3][2] / (hw_depth + uniforms.projection_matrix[2][2]);
}

// =========================================================================
// 1. FLUID SURFACE DEPTH + SPEED SPLAT (Draw 3 of merged 4-MRT BG+Fluid pass)
// =========================================================================

struct DepthVsOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) view_z: f32,
    @location(2) @interpolate(flat) speed_norm: f32,
}

struct DepthFsOut {
    @location(2) depth_out: vec4f,
    @location(3) speed_out: vec4f,
    @builtin(frag_depth) frag_depth: f32,
}

// rect (unorm8x4 x0, x1, y0, y1) clips the quad to the open Hi-Z tiles found by prepare (0xFF00FF00 = full quad)
@vertex
fn vs_depth(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) view_position: vec3f,
    @location(1) color_rim: vec4f,
    @location(2) rect: vec4f,
) -> DepthVsOut {
    if (!(view_position.z < -0.5)) {
        return DepthVsOut(vec4f(2.0, 2.0, 2.0, 1.0), vec2f(2.0, 2.0), 0.0, 0.0);
    }
    let k = QUAD_CORNERS[vertex_index];
    let b = rect * 2.0 - 1.0;
    let c = vec2f(select(b.x, b.y, k.x > 0.0), select(b.z, b.w, k.y > 0.0));
    let r = fluid_splat_radius();
    let p = uniforms.projection_matrix;
    let vx = view_position.x + c.x * r;
    let vy = view_position.y + c.y * r;
    let vz = view_position.z;
    let out_pos = vec4f(p[0][0] * vx, p[1][1] * vy, p[2][2] * vz + p[3][2], -vz);
    return DepthVsOut(out_pos, c, vz, color_rim.a);
}

@fragment
fn fs_depth(input: DepthVsOut) -> DepthFsOut {
    let r2 = dot(input.uv, input.uv);
    if (!(r2 <= 1.0)) {
        discard;
    }
    let nz = sqrt(1.0 - r2);
    let r = fluid_splat_radius();
    let vz = min(input.view_z + nz * r, -0.501);
    let hw_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz;
    return DepthFsOut(
        vec4f(-vz, 0.0, 0.0, 1.0),
        vec4f(input.speed_norm, 0.0, 0.0, 1.0),
        hw_depth,
    );
}

// =========================================================================
// 2. HALF-RES STATIC DEPTH DOWNSAMPLE + ADDITIVE THICKNESS SPLAT
// =========================================================================

override thick_stride_mult: f32 = 1.0;

struct FullscreenVsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenVsOut {
    let p = FULLSCREEN_VERTS[vid];
    let uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return FullscreenVsOut(vec4f(p, 0.0, 1.0), uv);
}

@group(0) @binding(10) var static_depth_tex: texture_depth_2d;

@fragment
fn fs_downsample_static_depth(input: FullscreenVsOut) -> @builtin(frag_depth) f32 {
    let dims = vec2i(textureDimensions(static_depth_tex));
    let max_p = dims - vec2i(1);
    let base = vec2i(input.pos.xy) * 2;
    let d00 = textureLoad(static_depth_tex, min(base, max_p), 0);
    let d10 = textureLoad(static_depth_tex, min(base + vec2i(1, 0), max_p), 0);
    let d01 = textureLoad(static_depth_tex, min(base + vec2i(0, 1), max_p), 0);
    let d11 = textureLoad(static_depth_tex, min(base + vec2i(1, 1), max_p), 0);
    var dmin = min(min(d00, d10), min(d01, d11));
    let tail_x = (dims.x & 1) != 0 && (base.x + 2) == max_p.x;
    let tail_y = (dims.y & 1) != 0 && (base.y + 2) == max_p.y;
    if (tail_x) {
        let d20 = textureLoad(static_depth_tex, vec2i(max_p.x, min(base.y, max_p.y)), 0);
        let d21 = textureLoad(static_depth_tex, vec2i(max_p.x, min(base.y + 1, max_p.y)), 0);
        dmin = min(dmin, min(d20, d21));
    }
    if (tail_y) {
        let d02 = textureLoad(static_depth_tex, vec2i(min(base.x, max_p.x), max_p.y), 0);
        let d12 = textureLoad(static_depth_tex, vec2i(min(base.x + 1, max_p.x), max_p.y), 0);
        dmin = min(dmin, min(d02, d12));
        if (tail_x) {
            dmin = min(dmin, textureLoad(static_depth_tex, max_p, 0));
        }
    }
    return dmin;
}

struct ThickVsOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) r_scale: f32,
}

// Conservative front-face depth baked into position.z/w so Apple TBDR Hardware Early-Z runs without frag_depth.
// absorption.x scales thickness per splat to keep absorption density-invariant across 2M-10M (<= 0 means 1.0).
@vertex
fn vs_thick(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) view_position: vec3f,
) -> ThickVsOut {
    if (!(view_position.z < -0.5)) {
        return ThickVsOut(vec4f(2.0, 2.0, 2.0, 1.0), vec2f(2.0, 2.0), 0.0);
    }
    let c = QUAD_CORNERS[vertex_index];
    let r = fluid_splat_radius();
    let p = uniforms.projection_matrix;
    let r_quad = r * 1.10;
    let vx = view_position.x + c.x * r_quad;
    let vy = view_position.y + c.y * r_quad;
    let dc = -view_position.z;
    let df = max(dc - r, 0.501);
    let s = df / dc;
    let pos = vec4f(p[0][0] * vx * s, p[1][1] * vy * s, p[2][2] * (-df) + p[3][2], df);
    let ts = select(uniforms.absorption.x, 1.0, uniforms.absorption.x <= 0.0);
    return ThickVsOut(pos, c, r * 0.96 * ts * thick_stride_mult);
}

@fragment
fn fs_thick(input: ThickVsOut) -> @location(0) vec4f {
    let f = max(0.0, 1.0 - dot(input.uv, input.uv));
    return vec4f(f * f * input.r_scale, 0.0, 0.0, 0.0);
}

// =========================================================================
// 3. SPECIALIZED 4-PASS NARROW-RANGE FILTER (r32f + r8)
// =========================================================================

@group(0) @binding(1) var smooth_depth_tex: texture_2d<f32>;
@group(0) @binding(2) var smooth_speed_tex: texture_2d<f32>;

struct SmoothFsOut {
    @location(0) depth_out: vec4f,
    @location(1) speed_out: vec4f,
}

fn fast_gauss(x: f32) -> f32 {
    return 1.0 / (1.0 + x + 0.5 * x * x);
}

fn narrow_coarse(pix: vec2i, dir: vec2i) -> SmoothFsOut {
    let d0 = textureLoad(smooth_depth_tex, pix, 0).r;
    if (d0 > 9e4) {
        return SmoothFsOut(vec4f(1e5, 0.0, 0.0, 0.0), vec4f(0.0));
    }
    let s0 = textureLoad(smooth_speed_tex, pix, 0).r;
    let max_p = vec2i(textureDimensions(smooth_depth_tex)) - vec2i(1);
    let r_world = fluid_splat_radius();
    let px_r = clamp(
        uniforms.projection_matrix[1][1] * r_world / (d0 * uniforms.texel_size.y * 2.0),
        1.0,
        18.0,
    );
    let stride = clamp(i32(round(px_r * 0.45)), 1, 5);
    let thr = r_world * 2.70;
    let sigma_r = r_world * 1.32;
    let inv_2sr2 = 0.5 / (sigma_r * sigma_r);
    let step = dir * stride;

    var sum_d = d0;
    var sum_s = s0;
    var sum_w = 1.0;

    for (var i = 1; i <= 4; i++) {
        let off = step * i;
        let ws = WS_COARSE[i - 1];

        let qp = clamp(pix + off, vec2i(0), max_p);
        let dp_v = textureLoad(smooth_depth_tex, qp, 0).r;
        let dp = dp_v - d0;
        if (abs(dp) < thr) {
            let w = ws * fast_gauss(dp * dp * inv_2sr2);
            sum_d += dp_v * w;
            sum_s += textureLoad(smooth_speed_tex, qp, 0).r * w;
            sum_w += w;
        }

        let qn = clamp(pix - off, vec2i(0), max_p);
        let dn_v = textureLoad(smooth_depth_tex, qn, 0).r;
        let dn = dn_v - d0;
        if (abs(dn) < thr) {
            let w = ws * fast_gauss(dn * dn * inv_2sr2);
            sum_d += dn_v * w;
            sum_s += textureLoad(smooth_speed_tex, qn, 0).r * w;
            sum_w += w;
        }
    }

    let inv_w = 1.0 / sum_w;
    return SmoothFsOut(vec4f(sum_d * inv_w, 0.0, 0.0, 0.0), vec4f(sum_s * inv_w, 0.0, 0.0, 0.0));
}

fn narrow_fine(pix: vec2i, dir: vec2i) -> vec4f {
    let d0 = textureLoad(smooth_depth_tex, pix, 0).r;
    if (d0 > 9e4) {
        return vec4f(1e5, 0.0, 0.0, 0.0);
    }
    let max_p = vec2i(textureDimensions(smooth_depth_tex)) - vec2i(1);
    let r_world = fluid_splat_radius();
    let thr = r_world * 2.30;
    let sigma_r = r_world * 1.08;
    let inv_2sr2 = 0.5 / (sigma_r * sigma_r);

    var sum_d = d0;
    var sum_w = 1.0;

    for (var i = 1; i <= 3; i++) {
        let off = dir * i;
        let ws = WS_FINE[i - 1];

        let qp = clamp(pix + off, vec2i(0), max_p);
        let dp_v = textureLoad(smooth_depth_tex, qp, 0).r;
        let dp = dp_v - d0;
        if (abs(dp) < thr) {
            let w = ws * fast_gauss(dp * dp * inv_2sr2);
            sum_d += dp_v * w;
            sum_w += w;
        }

        let qn = clamp(pix - off, vec2i(0), max_p);
        let dn_v = textureLoad(smooth_depth_tex, qn, 0).r;
        let dn = dn_v - d0;
        if (abs(dn) < thr) {
            let w = ws * fast_gauss(dn * dn * inv_2sr2);
            sum_d += dn_v * w;
            sum_w += w;
        }
    }

    return vec4f(sum_d / sum_w, 0.0, 0.0, 0.0);
}

@fragment
fn fs_smooth_h2(input: FullscreenVsOut) -> SmoothFsOut {
    return narrow_coarse(vec2i(input.pos.xy), vec2i(1, 0));
}

@fragment
fn fs_smooth_v2(input: FullscreenVsOut) -> SmoothFsOut {
    return narrow_coarse(vec2i(input.pos.xy), vec2i(0, 1));
}

@fragment
fn fs_smooth_h1(input: FullscreenVsOut) -> @location(0) vec4f {
    return narrow_fine(vec2i(input.pos.xy), vec2i(1, 0));
}

@fragment
fn fs_smooth_v1(input: FullscreenVsOut) -> @location(0) vec4f {
    return narrow_fine(vec2i(input.pos.xy), vec2i(0, 1));
}

// =========================================================================
// 4. PHOTOREALISTIC PHYSICALLY-BASED WATER COMPOSITE (+ UNDERWATER OPTICS)
// =========================================================================

struct CompositeVsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) sun_dir: vec3f,
    @location(2) @interpolate(flat) fill_dir: vec3f,
    @location(3) ray_world_raw: vec3f,
    @location(4) @interpolate(flat) cam_sim: vec3f,
}

@vertex
fn vs_composite(@builtin(vertex_index) vid: u32) -> CompositeVsOut {
    let p = FULLSCREEN_VERTS[vid];
    let uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;
    let sun_dir = vec3f(
        BASE_SUN_DIR.x * ca - BASE_SUN_DIR.z * sa,
        BASE_SUN_DIR.y,
        BASE_SUN_DIR.x * sa + BASE_SUN_DIR.z * ca,
    );
    let fill_dir = vec3f(
        BASE_FILL_DIR.x * ca - BASE_FILL_DIR.z * sa,
        BASE_FILL_DIR.y,
        BASE_FILL_DIR.x * sa + BASE_FILL_DIR.z * ca,
    );
    let ray_view_raw = vec3f(
        p.x * uniforms.inv_projection_matrix[0][0],
        p.y * uniforms.inv_projection_matrix[1][1],
        -1.0,
    );
    let ray_world_raw = (uniforms.inv_view_matrix * vec4f(ray_view_raw, 0.0)).xyz;
    let cam_sim = uniforms.inv_view_matrix[3].xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
    return CompositeVsOut(vec4f(p, 0.0, 1.0), uv, sun_dir, fill_dir, ray_world_raw, cam_sim);
}

@group(0) @binding(1) var comp_depth_tex: texture_2d<f32>;
@group(0) @binding(2) var comp_speed_tex: texture_2d<f32>;
@group(0) @binding(3) var comp_bg_color_tex: texture_2d<f32>;
@group(0) @binding(4) var comp_bg_depth_tex: texture_2d<f32>;
@group(0) @binding(5) var comp_thick_tex: texture_2d<f32>;
@group(0) @binding(6) var linear_samp: sampler;
@group(0) @binding(7) var comp_foam_tex: texture_2d<f32>;
@group(0) @binding(8) var repeat_samp: sampler;
@group(0) @binding(9) var<uniform> comp_cam_water: vec4f;

// Flow-aligned animated capillary micro-ripples (works smoothly on both river deck & vertical waterfalls)
fn capillary_ripple_grad(wp: vec3f, t: f32) -> vec3f {
    let flow_s = wp.z - wp.y * 0.58 - t * 6.8;
    let p = vec2f(wp.x, flow_s);
    let k1 = vec2f(0.34, 0.46);
    let k2 = vec2f(-0.68, 0.54);
    let k3 = vec2f(0.96, -0.82);
    let k4 = vec2f(-1.55, -1.24);

    let ph1 = dot(p, k1) + t * 2.2;
    let ph2 = dot(p, k2) - t * 3.3;
    let ph3 = dot(p, k3) + t * 4.5;
    let ph4 = dot(p, k4) - t * 5.8;

    let g = k1 * (cos(ph1) * 0.40)
          + k2 * (cos(ph2) * 0.28)
          + k3 * (cos(ph3) * 0.19)
          + k4 * (cos(ph4) * 0.11);
    return vec3f(g.x, g.y * 0.28, g.y);
}

// Crisp animated sunlit underwater caustic network projected onto riverbed, planks, and submerged ducks
fn water_caustics(bg_wp: vec3f, t: f32) -> f32 {
    let p = vec2f(bg_wp.x, bg_wp.z - bg_wp.y * 0.35 - t * 5.2);
    let p1 = p * 0.26;
    let w1 = sin(p1.x * 1.35 + sin(p1.y * 1.15 + t * 1.7))
           * cos(p1.y * 1.25 + cos(p1.x * 0.95 - t * 1.3));
    let p2 = vec2f(p.x * 0.72 - p.y * 0.69, p.x * 0.69 + p.y * 0.72) * 0.41 + vec2f(t * 0.38, -t * 1.55);
    let w2 = sin(p2.x * 1.42 + cos(p2.y * 1.32 - t * 1.9))
           * cos(p2.y * 1.18 + sin(p2.x * 1.22 + t * 1.5));
    let r = clamp(1.0 - abs(w1 + w2) * 0.60, 0.0, 1.0);
    // Minimax polynomial for pow(r, 4.6) on [0, 1] (max err 0.010 LSB!)
    let r2 = r * r;
    let r4 = r2 * r2;
    return r4 * (0.1779841 + r * (1.1660563 + r * (-0.4684096 + r * 0.12441)));
}

// Clean daylight studio sky matching scene.wgsl with exact squaring-chain sun halo (0.0 LSB diff)
fn water_studio_sky(rd: vec3f, sun_dir: vec3f) -> vec3f {
    let y = clamp(rd.y, -1.0, 1.0);
    let horizon = vec3f(0.94, 0.97, 1.00);
    let zenith = vec3f(0.46, 0.67, 0.90);
    let nadir = vec3f(0.70, 0.78, 0.86);
    var col = select(mix(horizon, nadir, -y), mix(horizon, zenith, y), y > 0.0);
    let s = max(dot(rd, sun_dir), 0.0);
    let s2 = s * s;
    let s4 = s2 * s2;
    let s8 = s4 * s4;
    let s16 = s8 * s8;
    let s20 = s16 * s4;
    let s22 = s20 * s2;
    let s44 = s22 * s22;
    let s45 = s44 * s;
    let s90 = s45 * s45;
    let s180 = s90 * s90;
    col += vec3f(1.0, 0.98, 0.92) * (s22 * 0.32 + s180 * 0.95);
    return col;
}

fn underwater_inscatter(ray_world: vec3f, sun_dir: vec3f, light_intensity: f32) -> vec3f {
    let up_lit = clamp(ray_world.y * 0.5 + 0.5, 0.0, 1.0);
    let sf = max(dot(ray_world, sun_dir), 0.0);
    let sf2 = sf * sf;
    let sf4 = sf2 * sf2;
    return mix(vec3f(0.025, 0.18, 0.27), vec3f(0.11, 0.44, 0.57), up_lit) * (0.72 + 0.28 * light_intensity)
         + vec3f(0.30, 0.56, 0.64) * (sf4 * 0.32 * light_intensity);
}

fn shade_underwater_solid(
    bg_col_in: vec3f,
    bg_hw: f32,
    d_bg: f32,
    cam_sim: vec3f,
    ray_world_raw: vec3f,
    ray_world: vec3f,
    sun_dir: vec3f,
    light_intensity: f32,
    t: f32,
) -> vec3f {
    var col = bg_col_in;
    if (bg_hw > 1e-6 && d_bg < 95.0) {
        let bg_wp = cam_sim + ray_world_raw * d_bg;
        let caust = water_caustics(bg_wp, t);
        let fade = smoothstep(0.15, 2.0, d_bg) * exp2(-d_bg * 0.032);
        col += vec3f(0.76, 0.96, 1.00) * (caust * fade * 0.72 * light_intensity);
    }
    // Clear mountain-river Beer-Lambert attenuation (sigma_uw = 0.030, 0.009, 0.0046)
    let uw_dist = min(d_bg, 140.0);
    let uw_trans = exp2(-uw_dist * vec3f(0.04328, 0.01298, 0.006636));
    let uw_fog = underwater_inscatter(ray_world, sun_dir, light_intensity);
    return col * uw_trans + uw_fog * (1.0 - uw_trans);
}

fn highlight_rolloff(c: vec3f) -> vec3f {
    let peak = max(max(c.r, c.g), c.b);
    if (peak > 0.92) {
        let compressed = 0.92 + (peak - 0.92) / (1.0 + (peak - 0.92) * 0.62);
        return c * (compressed / peak);
    }
    return c;
}

fn shade_underwater_fluid(
    pix: vec2i, uv: vec2f, texel: vec2f, dims: vec2i, max_pix: vec2i,
    d0: f32, bg_hw: f32, d_bg: f32, uw_solid_cling: bool,
    cam_sim: vec3f, ray_world_raw: vec3f, ray_world: vec3f, v_world: vec3f,
    world_pos: vec3f, n_view: vec3f, n_world: vec3f,
    sun_dir: vec3f, light_intensity: f32, t: f32,
) -> vec3f {
    if (uw_solid_cling) {
        let bg_col_uw = textureLoad(comp_bg_color_tex, pix, 0).rgb;
        return highlight_rolloff(shade_underwater_solid(
            bg_col_uw, bg_hw, d_bg, cam_sim, ray_world_raw, ray_world, sun_dir, light_intensity, t,
        ));
    }
    if (bg_hw > 1e-6 && n_world.y > -0.25) {
        let refr_uv_uw = clamp(uv + n_view.xy * vec2f(-0.014, 0.014), texel, vec2f(1.0) - texel);
        let bg_col_uw = textureSampleLevel(comp_bg_color_tex, linear_samp, refr_uv_uw, 0.0).rgb;
        let base_uw = shade_underwater_solid(
            bg_col_uw, bg_hw, d_bg, cam_sim, ray_world_raw, ray_world, sun_dir, light_intensity, t,
        );
        let om_b = 1.0 - clamp(dot(n_world, v_world), 0.0, 1.0);
        let rim_b = om_b * om_b * om_b;
        return highlight_rolloff(base_uw + vec3f(0.55, 0.88, 0.98) * (rim_b * 0.55 * light_intensity));
    }
    let speed_uw = textureLoad(comp_speed_tex, pix, 0).r;
    let rip_amp = 0.032 + 0.055 * clamp(speed_uw, 0.0, 1.0);
    let n_world_uw = normalize(n_world + capillary_ripple_grad(world_pos, t) * rip_amp);
    let n_view_rip_uw = (uniforms.view_matrix * vec4f(n_world_uw, 0.0)).xyz;
    let cos_i = clamp(dot(n_world_uw, v_world), 0.001, 1.0);
    let sin2_t = 1.776889 * (1.0 - cos_i * cos_i);
    let refl_uw = reflect(-v_world, n_world_uw);
    var caust_r = 0.0;
    if (sin2_t >= 0.70) {
        caust_r = water_caustics(world_pos + refl_uw * 6.0, t);
    }
    let tir_base = mix(vec3f(0.03, 0.24, 0.35), vec3f(0.16, 0.56, 0.68), clamp(refl_uw.y * 0.5 + 0.5, 0.0, 1.0));
    let half_s = normalize(sun_dir + v_world);
    let ndh_u = max(dot(n_world_uw, half_s), 0.0);
    let u2 = ndh_u * ndh_u;
    let u4 = u2 * u2;
    let u16 = u4 * u4 * u4 * u4;
    let tir_col = tir_base * (0.76 + 0.24 * light_intensity)
                + vec3f(0.50, 0.88, 0.96) * (caust_r * 0.24 * light_intensity)
                + vec3f(0.85, 0.98, 1.00) * (u16 * 0.45 * light_intensity);
    var surf_col = tir_col;
    if (sin2_t < 1.0) {
        let cos_t = sqrt(1.0 - sin2_t);
        let refr_air = normalize(-1.333 * v_world + (1.333 * cos_i - cos_t) * n_world_uw);
        let refr_uv_uw = clamp(uv + n_view_rip_uw.xy * vec2f(-0.022, 0.022), texel, vec2f(1.0) - texel);
        let refr_pix_uw = clamp(vec2i(refr_uv_uw * vec2f(dims)), vec2i(0), max_pix);
        let r_bg_hw = textureLoad(comp_bg_depth_tex, refr_pix_uw, 0).r;
        var outside_col: vec3f;
        if (r_bg_hw > 1e-6 && linearize_depth(r_bg_hw) > d0) {
            outside_col = textureSampleLevel(comp_bg_color_tex, linear_samp, refr_uv_uw, 0.0).rgb;
        } else {
            outside_col = water_studio_sky(refr_air, sun_dir) * (0.94 + 0.16 * light_intensity);
        }
        let om_t = 1.0 - cos_t;
        let om_t2 = om_t * om_t;
        let f_uw = 0.02 + 0.98 * (om_t2 * om_t2 * om_t);
        surf_col = mix(outside_col, tir_col, f_uw);
    }
    let uw_dist = min(d0, 140.0);
    let uw_trans = exp2(-uw_dist * vec3f(0.04328, 0.01298, 0.006636));
    let uw_fog = underwater_inscatter(ray_world, sun_dir, light_intensity);
    return highlight_rolloff(surf_col * uw_trans + uw_fog * (1.0 - uw_trans));
}

@fragment
fn fs_composite(input: CompositeVsOut) -> @location(0) vec4f {
    let pix = vec2i(input.pos.xy);
    let d0 = textureLoad(comp_depth_tex, pix, 0).r;

    // Zero-cost above-water bypass: sub_pix is strictly 0.0 whenever camera is outside water
    let cw = comp_cam_water;
    var sub_pix = 0.0;
    var ray_world = vec3f(0.0, 0.0, -1.0);
    var ray_world_ready = false;
    if (cw.x > 0.02 || dot(cw.yzw, cw.yzw) > 1e-4) {
        ray_world = normalize(input.ray_world_raw);
        ray_world_ready = true;
        let rho_pix = cw.x + dot(cw.yzw, ray_world * 0.45);
        sub_pix = smoothstep(0.14, 0.42, rho_pix);
    }

    if (d0 > 9e4) {
        let bg_col = textureLoad(comp_bg_color_tex, pix, 0).rgb;
        if (sub_pix <= 0.0) {
            return vec4f(bg_col, 1.0);
        }
        let bg_hw = textureLoad(comp_bg_depth_tex, pix, 0).r;
        let d_bg = linearize_depth(bg_hw);
        let uw_col = shade_underwater_solid(
            bg_col, bg_hw, d_bg, input.cam_sim, input.ray_world_raw, ray_world, input.sun_dir, uniforms.fluid_params.x, uniforms.sim_time,
        );
        return vec4f(highlight_rolloff(mix(bg_col, uw_col, sub_pix)), 1.0);
    }

    let bg_hw = textureLoad(comp_bg_depth_tex, pix, 0).r;
    let d_bg = linearize_depth(bg_hw);
    let light_intensity = uniforms.fluid_params.x;
    let t = uniforms.sim_time;
    let sun_dir = input.sun_dir;
    let fill_dir = input.fill_dir;

    if (!ray_world_ready) {
        ray_world = normalize(input.ray_world_raw);
    }
    let v_world = -ray_world;

    // Underwater fast path for surface splats clinging to submerged solids (deck, planks, ducks)
    let uw_solid_cling = bg_hw > 1e-6 && (d_bg - d0) < 2.4;
    if (sub_pix >= 0.99 && uw_solid_cling) {
        let bg_col = textureLoad(comp_bg_color_tex, pix, 0).rgb;
        let uw_col = shade_underwater_solid(
            bg_col, bg_hw, d_bg, input.cam_sim, input.ray_world_raw, ray_world, sun_dir, light_intensity, t,
        );
        return vec4f(highlight_rolloff(uw_col), 1.0);
    }

    let inv_p00 = uniforms.inv_projection_matrix[0][0];
    let inv_p11 = uniforms.inv_projection_matrix[1][1];
    let px = (input.uv.x * 2.0 - 1.0) * inv_p00;
    let py = (1.0 - input.uv.y * 2.0) * inv_p11;

    let dims = vec2i(textureDimensions(comp_depth_tex));
    let max_pix = dims - vec2i(1);
    let texel = uniforms.texel_size;
    let r_world = fluid_splat_radius();

    // --- 1. Zero-division algebraic silhouette-safe view-space normal ---
    let sx = 2.0 * texel.x * inv_p00;
    let sy = 2.0 * texel.y * inv_p11;
    let thr_n = r_world * 2.4 + 0.02 * d0;

    let d_r = textureLoad(comp_depth_tex, min(pix + vec2i(1, 0), max_pix), 0).r;
    let d_l = textureLoad(comp_depth_tex, max(pix - vec2i(1, 0), vec2i(0)), 0).r;
    let d_d = textureLoad(comp_depth_tex, min(pix + vec2i(0, 1), max_pix), 0).r;
    let d_u = textureLoad(comp_depth_tex, max(pix - vec2i(0, 1), vec2i(0)), 0).r;

    let ok_r = abs(d_r - d0) < thr_n;
    let ok_l = abs(d_l - d0) < thr_n;
    let ok_d = abs(d_d - d0) < thr_n;
    let ok_u = abs(d_u - d0) < thr_n;

    var ddx: vec3f;
    if (ok_r && ok_l) {
        let dd = 0.5 * (d_r - d_l);
        ddx = vec3f(px * dd + sx * 0.5 * (d_r + d_l), py * dd, -dd);
    } else if (ok_r) {
        let dd = d_r - d0;
        ddx = vec3f(px * dd + sx * d_r, py * dd, -dd);
    } else if (ok_l) {
        let dd = d0 - d_l;
        ddx = vec3f(px * dd + sx * d_l, py * dd, -dd);
    } else {
        ddx = vec3f(1.0, 0.0, 0.0);
    }

    var ddy: vec3f;
    if (ok_d && ok_u) {
        let dd = 0.5 * (d_u - d_d);
        ddy = vec3f(px * dd, py * dd + sy * 0.5 * (d_u + d_d), -dd);
    } else if (ok_u) {
        let dd = d_u - d0;
        ddy = vec3f(px * dd, py * dd + sy * d_u, -dd);
    } else if (ok_d) {
        let dd = d0 - d_d;
        ddy = vec3f(px * dd, py * dd + sy * d_d, -dd);
    } else {
        ddy = vec3f(0.0, 1.0, 0.0);
    }

    var n_view = cross(ddx, ddy);
    let n_len2 = dot(n_view, n_view);
    if (n_len2 > 1e-12) {
        n_view *= inverseSqrt(n_len2);
    } else {
        n_view = vec3f(0.0, 0.0, 1.0);
    }
    if (n_view.z < 0.0) {
        n_view = -n_view;
    }

    let world_pos = input.cam_sim + input.ray_world_raw * d0;
    var n_world = (uniforms.inv_view_matrix * vec4f(n_view, 0.0)).xyz;

    // --- UNDERWATER AIR-WATER INTERFACE: SNELL'S WINDOW + TOTAL INTERNAL REFLECTION ---
    if (sub_pix >= 0.99) {
        return vec4f(shade_underwater_fluid(
            pix, input.uv, texel, dims, max_pix, d0, bg_hw, d_bg, uw_solid_cling,
            input.cam_sim, input.ray_world_raw, ray_world, v_world, world_pos, n_view, n_world,
            sun_dir, light_intensity, t,
        ), 1.0);
    }

    // --- ABOVE-WATER PBR COMPOSITE ---
    let speed_smooth = textureLoad(comp_speed_tex, pix, 0).r;
    let geo_depth = max(0.0, d_bg - d0);
    let thick_raw = min(max(textureSampleLevel(comp_thick_tex, linear_samp, input.uv, 0.0).r, 0.0), 1e4);
    let eff_depth = min(geo_depth, max(thick_raw * 3.4, 0.25));

    // Reuse ±1 depth taps for convex breaking-wave crest & splash-peak detection (physical length 1.15)
    var lap_sum = 0.0;
    var lap_cnt = 0.0;
    if (ok_r) { lap_sum += d_r - d0; lap_cnt += 1.0; }
    if (ok_l) { lap_sum += d_l - d0; lap_cnt += 1.0; }
    if (ok_d) { lap_sum += d_d - d0; lap_cnt += 1.0; }
    if (ok_u) { lap_sum += d_u - d0; lap_cnt += 1.0; }
    let curvature = select(0.0, max(0.0, (lap_sum / lap_cnt) / 1.15), lap_cnt > 1.5);

    var n_view_rip = n_view;
    if (eff_depth > 0.12) {
        let ripple_amp = (0.026 + 0.052 * clamp(speed_smooth, 0.0, 1.0)) * smoothstep(0.12, 1.4, eff_depth);
        let rgrad = capillary_ripple_grad(world_pos, t) * ripple_amp;
        n_world = normalize(n_world + rgrad);
        n_view_rip = (uniforms.view_matrix * vec4f(n_world, 0.0)).xyz;
    }

    let rim_glow = uniforms.fluid_params.y;

    // --- 3. Foreground-guarded Screen-Space Refraction + Gated Chromatic Dispersion ---
    let refr_amp = clamp(eff_depth * 0.0028, 0.0015, 0.028);
    let refr_off = n_view_rip.xy * vec2f(-refr_amp, refr_amp);
    var refr_uv = clamp(input.uv + refr_off, texel, vec2f(1.0) - texel);

    let refr_pix = clamp(vec2i(refr_uv * vec2f(dims)), vec2i(0), max_pix);
    var refr_bg_hw = bg_hw;
    var refr_bg_d = d_bg;
    if (refr_pix.x != pix.x || refr_pix.y != pix.y) {
        refr_bg_hw = textureLoad(comp_bg_depth_tex, refr_pix, 0).r;
        refr_bg_d = linearize_depth(refr_bg_hw);
    }

    var final_bg_d = d_bg;
    var final_bg_hw = bg_hw;
    var bg_col: vec3f;
    var bg_unrefracted = vec3f(0.0);
    var loaded_unrefr = false;
    if (refr_bg_d < d0 - 0.5) {
        refr_uv = input.uv;
        bg_unrefracted = textureLoad(comp_bg_color_tex, pix, 0).rgb;
        loaded_unrefr = true;
        bg_col = bg_unrefracted;
    } else {
        final_bg_d = refr_bg_d;
        final_bg_hw = refr_bg_hw;
        let disp_thr = texel.x * 8.0;
        if (dot(refr_off, refr_off) > disp_thr * disp_thr) {
            let uv_r = clamp(input.uv + refr_off * 1.07, texel, vec2f(1.0) - texel);
            let uv_b = clamp(input.uv + refr_off * 0.93, texel, vec2f(1.0) - texel);
            let cr = textureSampleLevel(comp_bg_color_tex, linear_samp, uv_r, 0.0).r;
            let cg = textureSampleLevel(comp_bg_color_tex, linear_samp, refr_uv, 0.0).g;
            let cb = textureSampleLevel(comp_bg_color_tex, linear_samp, uv_b, 0.0).b;
            bg_col = vec3f(cr, cg, cb);
        } else {
            bg_col = textureSampleLevel(comp_bg_color_tex, linear_samp, refr_uv, 0.0).rgb;
        }
    }

    // --- 4. Animated Sunlit Underwater Caustics on Submerged Deck, Wood Planks & Duck Hulls ---
    let refr_geo_depth = max(0.0, final_bg_d - d0);
    if (final_bg_hw > 1e-6 && refr_geo_depth < 42.0 && refr_geo_depth > 0.12) {
        let bg_vp = vec3f(
            (refr_uv.x * 2.0 - 1.0) * inv_p00 * final_bg_d,
            (1.0 - refr_uv.y * 2.0) * inv_p11 * final_bg_d,
            -final_bg_d,
        );
        let bg_wp = (uniforms.inv_view_matrix * vec4f(bg_vp, 1.0)).xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
        let caust = water_caustics(bg_wp, t);
        let depth_fade = smoothstep(0.12, 1.6, refr_geo_depth) * exp2(-refr_geo_depth * 0.06059319);
        let sun_fac = clamp(n_world.y * 0.65 + 0.35, 0.0, 1.0);
        let caust_dist = mix(0.95, 0.25, smoothstep(100.0, 320.0, d0));
        bg_col += vec3f(0.82, 0.97, 1.00) * (caust * depth_fade * sun_fac * caust_dist * light_intensity);
    }

    // --- 5. Single-exp2 Beer-Lambert Transmission (exact 75:20:8 ratio) + SSS ---
    let e1 = exp2(-eff_depth * 0.0016735262);
    let e2 = e1 * e1;
    let e4 = e2 * e2;
    let e8 = e4 * e4;
    let e16 = e8 * e8;
    let e20 = e16 * e4;
    let e32 = e16 * e16;
    let e64 = e32 * e32;
    let e75 = e64 * e8 * e2 * e1;
    let trans = vec3f(e75, e20, e8);

    let ndl_sun = max(dot(n_world, sun_dir), 0.0);
    let ndl_fill = max(dot(n_world, fill_dir), 0.0);
    let scatter_col = vec3f(0.03, 0.34, 0.48) * (0.48 + 0.52 * ndl_sun + 0.20 * ndl_fill) * light_intensity;

    let e155 = e75 * e75 * e4 * e1;
    let thin_crest = e155 * (1.0 - exp2(-eff_depth * 1.6590993));
    let bl = clamp(dot(-v_world, sun_dir) * 0.5 + 0.5, 0.0, 1.0);
    let bl2 = bl * bl;
    let back_light = bl2 * (0.5877735 + bl * (0.8236904 + bl * (-0.6241839 + bl * 0.2130976)));
    let crest_boost = clamp(curvature * 2.2 + speed_smooth * 0.42, 0.0, 1.3);
    let sss = vec3f(0.08, 0.70, 0.78)
            * (thin_crest * (0.34 + 0.66 * back_light) * (0.44 + 0.56 * crest_boost))
            * (0.55 + 0.70 * rim_glow)
            * light_intensity;

    let body_col = bg_col * trans + scatter_col * (1.0 - trans) + sss;

    // --- 6. Exact Schlick Fresnel (F0 = 0.02) + Studio Sky Reflection + Crisp Sun Sparkle ---
    let ndv = clamp(dot(n_world, v_world), 0.001, 1.0);
    let om = 1.0 - ndv;
    let om2 = om * om;
    let fresnel = 0.02 + 0.98 * (om2 * om2 * om);
    let refl_dir = reflect(-v_world, n_world);
    let env_col = water_studio_sky(refl_dir, sun_dir) * (0.86 + 0.14 * light_intensity);

    let half_sun = normalize(sun_dir + v_world);
    let ndh = max(dot(n_world, half_sun), 0.0);
    let n2 = ndh * ndh;
    let n4 = n2 * n2;
    let n8 = n4 * n4;
    let n16 = n8 * n8;
    let n32 = n16 * n16;
    let n48 = n32 * n16;
    let n52 = n48 * n4;
    let n60 = n52 * n8;
    let n120 = n60 * n60;
    let n240 = n120 * n120;
    let n480 = n240 * n240;
    let spec_sharp = n480 * 4.8;
    let spec_broad = n52 * 0.26;

    let half_fill = normalize(fill_dir + v_world);
    let ndh_fill = max(dot(n_world, half_fill), 0.0);
    let f2 = ndh_fill * ndh_fill;
    let f4 = f2 * f2;
    let f8 = f4 * f4;
    let f9 = f8 * ndh_fill;
    let f18 = f9 * f9;
    let f36 = f18 * f18;
    let f72 = f36 * f36;
    let spec_fill = f72 * 0.16 * (0.4 + 0.6 * rim_glow);

    let spec_col = vec3f(1.0, 0.99, 0.96) * (spec_sharp + spec_broad) * light_intensity
                 + vec3f(0.76, 0.90, 1.0) * spec_fill * light_intensity;

    var water_col = mix(body_col, env_col, clamp(fresnel * 0.92, 0.02, 0.94)) + spec_col;

    // --- 7. Selective Breaking-Crest & Aerated-Streamline Whitewater Foam (2-tap tileable LUT!) ---
    // All three cues are exactly 0 when curvature <= 0.24 and speed <= 0.62
    var foam_energy = 0.0;
    if (curvature > 0.24 || speed_smooth > 0.62) {
        let crest_cue = smoothstep(0.24, 0.72, curvature);
        let cascade_cue = smoothstep(0.78, 1.00, speed_smooth) * smoothstep(0.08, 0.36, curvature + (1.0 - n_world.y) * 0.55);
        let spray_cue = smoothstep(0.62, 0.98, speed_smooth) * (1.0 - smoothstep(0.35, 1.8, eff_depth));
        foam_energy = clamp(crest_cue * 0.78 + cascade_cue * 0.68 + spray_cue * 0.52, 0.0, 1.0);
    }

    if (foam_energy > 0.08) {
        let f_uv = vec2f(world_pos.x * 0.34, (world_pos.z - world_pos.y * 0.68 - t * 8.2) * 0.14);
        let fw = textureSampleLevel(comp_foam_tex, repeat_samp, f_uv * (1.0 / 30.0), 0.0).rg;
        let fq = f_uv + vec2f((fw.x - 0.5) * 1.4, (fw.y - 0.5) * 1.2);
        let f_tex = textureSampleLevel(comp_foam_tex, repeat_samp, fq * (1.0 / 20.0), 0.0).b;

        let soft_froth = smoothstep(0.62 - foam_energy * 0.42, 0.86 - foam_energy * 0.26, f_tex)
                       * smoothstep(0.08, 0.36, foam_energy);
        let white_core = smoothstep(0.74 - foam_energy * 0.36, 0.92 - foam_energy * 0.20, f_tex)
                       * smoothstep(0.32, 0.82, foam_energy);
        let foam_lit_scale = (0.64 + 0.32 * ndl_sun + 0.14 * ndl_fill) * (0.76 + 0.24 * light_intensity);
        let aerated_tint = vec3f(0.80, 0.95, 0.99) * foam_lit_scale;
        let crest_white = vec3f(0.98, 0.99, 1.00) * foam_lit_scale;
        let foam_col = mix(aerated_tint, crest_white, white_core);
        let foam_alpha = clamp(soft_froth * 0.42 + white_core * 0.40, 0.0, 0.76);
        water_col = mix(water_col, foam_col, foam_alpha);
    }

    // --- 8. Soft Shoreline Feathering & Clean Highlight Roll-Off ---
    water_col = highlight_rolloff(water_col);

    var final_col = water_col;
    if (eff_depth < 0.20) {
        if (!loaded_unrefr) {
            bg_unrefracted = textureLoad(comp_bg_color_tex, pix, 0).rgb;
        }
        final_col = mix(bg_unrefracted, water_col, smoothstep(0.0, 0.20, eff_depth));
    }
    if (sub_pix > 0.01) {
        let under_col = shade_underwater_fluid(
            pix, input.uv, texel, dims, max_pix, d0, bg_hw, d_bg, uw_solid_cling,
            input.cam_sim, input.ray_world_raw, ray_world, v_world, world_pos, n_view, n_world,
            sun_dir, light_intensity, t,
        );
        final_col = mix(final_col, under_col, sub_pix);
    }
    return vec4f(final_col, 1.0);
}
