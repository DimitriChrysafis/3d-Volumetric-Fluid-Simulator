// High-performance Photorealistic Screen-Space Fluid Rendering (SSFR)
// Pipeline:
//   1. vs_depth / fs_depth : Splat Hi-Z-culled visible surface particles into rg32float (linear_depth, speed),
//                            depth-tested against opaque scene+ducks (bg_depth_tex) for exact waterline intersection.
//   2. vs_thick / fs_thick : Half-res additive thickness into r16float (keeps airborne droplets crystal-clear).
//   3. fs_smooth_h2/v2/h1/v1: 4-pass fast adaptive separable narrow-range filter over depth + speed (1-tap early out on empty pixels).
//   4. fs_composite        : Silhouette-safe normals + flow-aligned capillary ripples + depth-guarded refraction +
//                            underwater sunlit caustics + crystal Beer-Lambert volume + SSS wave crests +
//                            Schlick Fresnel sky reflections + crisp dual-lobe sun specular + aerated whitewater froth.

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

@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;

fn fluid_splat_radius() -> f32 {
    return max(0.88, uniforms.half_size * 1.50);
}

fn linearize_depth(hw_depth: f32) -> f32 {
    if (hw_depth >= 0.999999) {
        return 50000.0;
    }
    return uniforms.projection_matrix[3][2] / (hw_depth + uniforms.projection_matrix[2][2]);
}

fn view_pos_from_depth(uv: vec2f, d: f32) -> vec3f {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    return vec3f(
        ndc_x * d / uniforms.projection_matrix[0][0],
        ndc_y * d / uniforms.projection_matrix[1][1],
        -d,
    );
}

// =========================================================================
// 1. FLUID SURFACE DEPTH + SPEED SPLAT (rg32float + hardware depth32float)
// =========================================================================

@group(0) @binding(1) var bg_depth_for_splat: texture_depth_2d;

struct DepthVsOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) view_z: f32,
    @location(2) @interpolate(flat) speed_norm: f32,
}

struct DepthFsOut {
    @location(0) depth_speed: vec4f,
    @builtin(frag_depth) frag_depth: f32,
}

@vertex
fn vs_depth(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) view_position: vec3f,
    @location(1) color_rim: vec4f,
) -> DepthVsOut {
    let corners = array<vec2f, 4>(
        vec2f( 1.0, -1.0),
        vec2f( 1.0,  1.0),
        vec2f(-1.0, -1.0),
        vec2f(-1.0,  1.0),
    );
    let c = corners[vertex_index];
    let r = fluid_splat_radius();
    let out_pos = uniforms.projection_matrix * vec4f(view_position + vec3f(c * r, 0.0), 1.0);
    return DepthVsOut(out_pos, c, view_position.z, color_rim.a);
}

@fragment
fn fs_depth(input: DepthVsOut) -> DepthFsOut {
    let r2 = dot(input.uv, input.uv);
    if (r2 > 1.0) {
        discard;
    }
    let nz = sqrt(1.0 - r2);
    let r = fluid_splat_radius();
    let vz = input.view_z + nz * r;
    if (vz >= -0.15) {
        discard;
    }
    let hw_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz;
    let pix = vec2i(input.position.xy);
    let bg_hw = textureLoad(bg_depth_for_splat, pix, 0);
    if (hw_depth >= bg_hw) {
        discard;
    }
    return DepthFsOut(vec4f(-vz, input.speed_norm, 0.0, 1.0), hw_depth);
}

// =========================================================================
// 2. HALF-RES ADDITIVE THICKNESS SPLAT (r16float)
// =========================================================================

struct ThickVsOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) view_z: f32,
}

@vertex
fn vs_thick(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
    @location(0) view_position: vec3f,
) -> ThickVsOut {
    if ((instance_index & 1u) != 0u) {
        return ThickVsOut(vec4f(2.0, 2.0, 2.0, 1.0), vec2f(2.0, 2.0), 0.0);
    }
    let corners = array<vec2f, 4>(
        vec2f( 1.0, -1.0),
        vec2f( 1.0,  1.0),
        vec2f(-1.0, -1.0),
        vec2f(-1.0,  1.0),
    );
    let c = corners[vertex_index];
    let r = fluid_splat_radius() * 1.25;
    let out_pos = uniforms.projection_matrix * vec4f(view_position + vec3f(c * r, 0.0), 1.0);
    return ThickVsOut(out_pos, c, view_position.z);
}

@fragment
fn fs_thick(input: ThickVsOut) -> @location(0) vec4f {
    let r2 = dot(input.uv, input.uv);
    if (r2 > 1.0) {
        discard;
    }
    let r = fluid_splat_radius();
    let vz = input.view_z + sqrt(1.0 - r2) * r;
    if (vz >= -0.15) {
        discard;
    }
    let hw_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz;
    let bg_dims = vec2i(textureDimensions(bg_depth_for_splat));
    let bg_pix = clamp(vec2i(input.position.xy) * 2, vec2i(0), bg_dims - vec2i(1));
    let bg_hw = textureLoad(bg_depth_for_splat, bg_pix, 0);
    if (hw_depth >= bg_hw) {
        discard;
    }
    let falloff = 1.0 - r2;
    let t = falloff * falloff * r * 0.96;
    return vec4f(t, 0.0, 0.0, 0.0);
}

// =========================================================================
// 3. FULLSCREEN TRIANGLE + 4-PASS FAST ADAPTIVE NARROW-RANGE FILTER
// =========================================================================

struct FullscreenVsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenVsOut {
    let p = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f( 3.0, -1.0),
        vec2f(-1.0,  3.0),
    )[vid];
    let uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return FullscreenVsOut(vec4f(p, 0.0, 1.0), uv);
}

@group(0) @binding(1) var smooth_src_tex: texture_2d<f32>;

fn fast_gauss(x: f32) -> f32 {
    return 1.0 / (1.0 + x + 0.5 * x * x);
}

fn narrow_range_1d(pix: vec2i, dir: vec2i, coarse: bool) -> vec4f {
    let c = textureLoad(smooth_src_tex, pix, 0).rg;
    let d0 = c.x;
    if (d0 > 9e4) {
        return vec4f(1e5, 0.0, 0.0, 0.0);
    }

    let dims = vec2i(textureDimensions(smooth_src_tex));
    let max_p = dims - vec2i(1);
    let r_world = fluid_splat_radius();
    let px_r = clamp(
        uniforms.projection_matrix[1][1] * r_world / (d0 * uniforms.texel_size.y * 2.0),
        1.0,
        18.0,
    );

    let stride = select(1, clamp(i32(round(px_r * 0.45)), 1, 5), coarse);
    let taps = select(3, 4, coarse);
    let thr = r_world * select(2.30, 2.70, coarse);
    let sigma_r = r_world * select(1.08, 1.32, coarse);
    let inv_2sr2 = 0.5 / (sigma_r * sigma_r);
    let inv_2ss2 = 0.5 / (f32(taps * taps) * 0.36);

    var sum_d = d0;
    var sum_s = c.y;
    var sum_w = 1.0;

    for (var i = 1; i <= taps; i++) {
        let off = dir * (i * stride);
        let ws = fast_gauss(f32(i * i) * inv_2ss2);

        let qp = clamp(pix + off, vec2i(0), max_p);
        let sp = textureLoad(smooth_src_tex, qp, 0).rg;
        if (sp.x < 9e4) {
            let dp = sp.x - d0;
            if (abs(dp) < thr) {
                let w = ws * fast_gauss(dp * dp * inv_2sr2);
                sum_d += sp.x * w;
                sum_s += sp.y * w;
                sum_w += w;
            }
        }

        let qn = clamp(pix - off, vec2i(0), max_p);
        let sn = textureLoad(smooth_src_tex, qn, 0).rg;
        if (sn.x < 9e4) {
            let dn = sn.x - d0;
            if (abs(dn) < thr) {
                let w = ws * fast_gauss(dn * dn * inv_2sr2);
                sum_d += sn.x * w;
                sum_s += sn.y * w;
                sum_w += w;
            }
        }
    }

    let inv_w = 1.0 / sum_w;
    return vec4f(sum_d * inv_w, sum_s * inv_w, 0.0, 0.0);
}

@fragment
fn fs_smooth_h2(input: FullscreenVsOut) -> @location(0) vec4f {
    return narrow_range_1d(vec2i(input.pos.xy), vec2i(1, 0), true);
}

@fragment
fn fs_smooth_v2(input: FullscreenVsOut) -> @location(0) vec4f {
    return narrow_range_1d(vec2i(input.pos.xy), vec2i(0, 1), true);
}

@fragment
fn fs_smooth_h1(input: FullscreenVsOut) -> @location(0) vec4f {
    return narrow_range_1d(vec2i(input.pos.xy), vec2i(1, 0), false);
}

@fragment
fn fs_smooth_v1(input: FullscreenVsOut) -> @location(0) vec4f {
    return narrow_range_1d(vec2i(input.pos.xy), vec2i(0, 1), false);
}

// =========================================================================
// 4. PHOTOREALISTIC PHYSICALLY-BASED WATER COMPOSITE
// =========================================================================

@group(0) @binding(1) var comp_fluid_tex: texture_2d<f32>;
@group(0) @binding(2) var comp_bg_color_tex: texture_2d<f32>;
@group(0) @binding(3) var comp_bg_depth_tex: texture_depth_2d;
@group(0) @binding(4) var comp_thick_tex: texture_2d<f32>;
@group(0) @binding(5) var linear_samp: sampler;

fn hash21(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn vnoise2(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2f(1.0, 0.0));
    let c = hash21(i + vec2f(0.0, 1.0));
    let d = hash21(i + vec2f(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// Natural elongated streamline foam (current streaks + fine frothy crest bubbles)
fn foam_streaks(p: vec2f) -> f32 {
    let n1 = vnoise2(p);
    // Warp slightly sideways so streaks meander organically around planks & waves
    let warp = vec2f((n1 - 0.5) * 1.4, (vnoise2(p * 0.7 + vec2f(4.2, 11.8)) - 0.5) * 1.2);
    let q = p + warp;
    let streak = vnoise2(vec2f(q.x * 1.85, q.y * 0.65));
    let fine = vnoise2(vec2f(q.x * 3.6 - q.y * 1.4, q.x * 1.4 + q.y * 2.8) + vec2f(9.3, 17.1));
    return streak * 0.62 + fine * 0.38;
}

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
    let ridge = 1.0 - abs(w1 + w2) * 0.60;
    return pow(clamp(ridge, 0.0, 1.0), 4.6);
}

// Clean daylight studio sky matching scene.wgsl with crisp horizon contrast for glossy water reflections
fn water_studio_sky(rd: vec3f, sun_dir: vec3f) -> vec3f {
    let t = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    let horizon = vec3f(0.94, 0.97, 1.00);
    let zenith = vec3f(0.46, 0.67, 0.90);
    let nadir = vec3f(0.70, 0.78, 0.86);
    var col = select(mix(nadir, horizon, t * 2.0), mix(horizon, zenith, (t - 0.5) * 2.0), t > 0.5);
    let s = max(dot(rd, sun_dir), 0.0);
    col += vec3f(1.0, 0.98, 0.92) * (pow(s, 22.0) * 0.32 + pow(s, 180.0) * 0.95);
    return col;
}

@fragment
fn fs_composite(input: FullscreenVsOut) -> @location(0) vec4f {
    let pix = vec2i(input.pos.xy);
    let bg_unrefracted = textureLoad(comp_bg_color_tex, pix, 0).rgb;

    let ds = textureLoad(comp_fluid_tex, pix, 0).rg;
    let d0 = ds.x;
    if (d0 > 9e4) {
        return vec4f(bg_unrefracted, 1.0);
    }

    let dims = vec2i(textureDimensions(comp_fluid_tex));
    let max_pix = dims - vec2i(1);
    let texel = uniforms.texel_size;
    let r_world = fluid_splat_radius();
    let speed_smooth = ds.y;

    let bg_hw = textureLoad(comp_bg_depth_tex, pix, 0);
    let d_bg = linearize_depth(bg_hw);
    let geo_depth = max(0.0, d_bg - d0);

    // Hybrid physical water depth: exact riverbed/duck/plank contact depth capped by half-res droplet thickness
    let thick_raw = textureSampleLevel(comp_thick_tex, linear_samp, input.uv, 0.0).r;
    let eff_depth = min(geo_depth, max(thick_raw * 3.4, 0.25));

    // --- 1. Silhouette-safe view-space normal + wave-crest curvature ---
    let vp0 = view_pos_from_depth(input.uv, d0);
    let thr_n = r_world * 2.4;

    let d_r = textureLoad(comp_fluid_tex, min(pix + vec2i(1, 0), max_pix), 0).x;
    let d_l = textureLoad(comp_fluid_tex, max(pix - vec2i(1, 0), vec2i(0)), 0).x;
    let d_d = textureLoad(comp_fluid_tex, min(pix + vec2i(0, 1), max_pix), 0).x;
    let d_u = textureLoad(comp_fluid_tex, max(pix - vec2i(0, 1), vec2i(0)), 0).x;

    let ok_r = (d_r < 9e4) && (abs(d_r - d0) < thr_n);
    let ok_l = (d_l < 9e4) && (abs(d_l - d0) < thr_n);
    let ok_d = (d_d < 9e4) && (abs(d_d - d0) < thr_n);
    let ok_u = (d_u < 9e4) && (abs(d_u - d0) < thr_n);

    var ddx: vec3f;
    if (ok_r && ok_l) {
        let vr = view_pos_from_depth(input.uv + vec2f(texel.x, 0.0), d_r);
        let vl = view_pos_from_depth(input.uv - vec2f(texel.x, 0.0), d_l);
        ddx = (vr - vl) * 0.5;
    } else if (ok_r) {
        ddx = view_pos_from_depth(input.uv + vec2f(texel.x, 0.0), d_r) - vp0;
    } else if (ok_l) {
        ddx = vp0 - view_pos_from_depth(input.uv - vec2f(texel.x, 0.0), d_l);
    } else {
        ddx = vec3f(1.0, 0.0, 0.0);
    }

    var ddy: vec3f;
    if (ok_d && ok_u) {
        let vd = view_pos_from_depth(input.uv + vec2f(0.0, texel.y), d_d);
        let vu = view_pos_from_depth(input.uv - vec2f(0.0, texel.y), d_u);
        ddy = (vu - vd) * 0.5;
    } else if (ok_u) {
        ddy = view_pos_from_depth(input.uv - vec2f(0.0, texel.y), d_u) - vp0;
    } else if (ok_d) {
        ddy = vp0 - view_pos_from_depth(input.uv + vec2f(0.0, texel.y), d_d);
    } else {
        ddy = vec3f(0.0, 1.0, 0.0);
    }

    var n_view = cross(ddx, ddy);
    let n_len = length(n_view);
    if (n_len > 1e-6) {
        n_view = n_view / n_len;
    } else {
        n_view = vec3f(0.0, 0.0, 1.0);
    }
    if (n_view.z < 0.0) {
        n_view = -n_view;
    }

    // 2-pixel Laplacian for crisp convex breaking-wave crest & splash-peak detection
    let d_r2 = textureLoad(comp_fluid_tex, min(pix + vec2i(2, 0), max_pix), 0).x;
    let d_l2 = textureLoad(comp_fluid_tex, max(pix - vec2i(2, 0), vec2i(0)), 0).x;
    let d_d2 = textureLoad(comp_fluid_tex, min(pix + vec2i(0, 2), max_pix), 0).x;
    let d_u2 = textureLoad(comp_fluid_tex, max(pix - vec2i(0, 2), vec2i(0)), 0).x;
    var lap_sum = 0.0;
    var lap_cnt = 0.0;
    if (d_r2 < 9e4 && abs(d_r2 - d0) < thr_n) { lap_sum += d_r2 - d0; lap_cnt += 1.0; }
    if (d_l2 < 9e4 && abs(d_l2 - d0) < thr_n) { lap_sum += d_l2 - d0; lap_cnt += 1.0; }
    if (d_d2 < 9e4 && abs(d_d2 - d0) < thr_n) { lap_sum += d_d2 - d0; lap_cnt += 1.0; }
    if (d_u2 < 9e4 && abs(d_u2 - d0) < thr_n) { lap_sum += d_u2 - d0; lap_cnt += 1.0; }
    let curvature = select(0.0, max(0.0, (lap_sum / lap_cnt) / r_world), lap_cnt > 1.5);

    // World-space position, normal, view vector, and animated micro-ripples
    let world_pos_ren = (uniforms.inv_view_matrix * vec4f(vp0, 1.0)).xyz;
    let world_pos = world_pos_ren - vec3f(0.0, 0.0, uniforms.render_z_offset);
    let v_world = normalize(uniforms.inv_view_matrix[3].xyz - world_pos_ren);

    var n_world = normalize((uniforms.inv_view_matrix * vec4f(n_view, 0.0)).xyz);
    let t = uniforms.sim_time;
    let ripple_amp = (0.026 + 0.052 * clamp(speed_smooth, 0.0, 1.0)) * smoothstep(0.12, 1.4, eff_depth);
    let rgrad = capillary_ripple_grad(world_pos, t) * ripple_amp;
    n_world = normalize(n_world + rgrad);
    let n_view_rip = normalize((uniforms.view_matrix * vec4f(n_world, 0.0)).xyz);

    // --- 2. Lighting matching scene.wgsl + live Light Angle / Intensity / Rim sliders ---
    let light_intensity = uniforms.fluid_params.x;
    let rim_glow = uniforms.fluid_params.y;
    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;

    let base_sun = normalize(vec3f(0.45, 0.78, 0.42));
    let sun_dir = normalize(vec3f(
        base_sun.x * ca - base_sun.z * sa,
        base_sun.y,
        base_sun.x * sa + base_sun.z * ca,
    ));
    let fill_dir = normalize(vec3f(
        -0.62 * ca + 0.64 * sa,
        0.45,
        -0.62 * sa - 0.64 * ca,
    ));

    // --- 3. Foreground-guarded Screen-Space Refraction + Subtle Chromatic Dispersion ---
    let refr_amp = clamp(eff_depth * 0.0028, 0.0015, 0.028);
    let refr_off = n_view_rip.xy * vec2f(-refr_amp, refr_amp);
    var refr_uv = clamp(input.uv + refr_off, texel, vec2f(1.0) - texel);

    let refr_pix = clamp(vec2i(refr_uv * vec2f(dims)), vec2i(0), max_pix);
    var refr_bg_hw = bg_hw;
    var refr_bg_d = d_bg;
    if (refr_pix.x != pix.x || refr_pix.y != pix.y) {
        refr_bg_hw = textureLoad(comp_bg_depth_tex, refr_pix, 0);
        refr_bg_d = linearize_depth(refr_bg_hw);
    }

    var final_bg_d = d_bg;
    var final_bg_hw = bg_hw;
    var bg_col: vec3f;
    if (refr_bg_d < d0 - 0.5) {
        refr_uv = input.uv;
        bg_col = bg_unrefracted;
    } else {
        final_bg_d = refr_bg_d;
        final_bg_hw = refr_bg_hw;
        let uv_r = clamp(input.uv + refr_off * 1.07, texel, vec2f(1.0) - texel);
        let uv_b = clamp(input.uv + refr_off * 0.93, texel, vec2f(1.0) - texel);
        let cr = textureSampleLevel(comp_bg_color_tex, linear_samp, uv_r, 0.0).r;
        let cg = textureSampleLevel(comp_bg_color_tex, linear_samp, refr_uv, 0.0).g;
        let cb = textureSampleLevel(comp_bg_color_tex, linear_samp, uv_b, 0.0).b;
        bg_col = vec3f(cr, cg, cb);
    }

    // --- 4. Animated Sunlit Underwater Caustics on Submerged Deck, Wood Planks & Duck Hulls ---
    let refr_geo_depth = max(0.0, final_bg_d - d0);
    if (final_bg_hw < 0.9992 && refr_geo_depth < 42.0 && refr_geo_depth > 0.12) {
        let bg_vp = view_pos_from_depth(refr_uv, final_bg_d);
        let bg_wp = (uniforms.inv_view_matrix * vec4f(bg_vp, 1.0)).xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
        let caust = water_caustics(bg_wp, t);
        let depth_fade = smoothstep(0.12, 1.6, refr_geo_depth) * exp(-refr_geo_depth * 0.042);
        let sun_fac = clamp(n_world.y * 0.65 + 0.35, 0.0, 1.0);
        bg_col += vec3f(0.82, 0.97, 1.00) * (caust * depth_fade * sun_fac * 0.95 * light_intensity);
    }

    // --- 5. Crystal-Clear Alpine Beer-Lambert Transmission + Volumetric Scattering + SSS ---
    // Clear turquoise-azure water that reveals submerged planks, riverbed caustics, and duck hulls cleanly
    let sigma_a = vec3f(0.150, 0.040, 0.016);
    let trans = exp(-eff_depth * sigma_a * 0.58);

    let ndl_sun = max(dot(n_world, sun_dir), 0.0);
    let ndl_fill = max(dot(n_world, fill_dir), 0.0);
    let scatter_col = vec3f(0.03, 0.34, 0.48) * (0.48 + 0.52 * ndl_sun + 0.20 * ndl_fill) * light_intensity;

    // Luminous aqua-emerald subsurface scattering through thin wave crests, splashes, and waterfalls
    let thin_crest = exp(-eff_depth * 0.18) * (1.0 - exp(-eff_depth * 1.15));
    let back_light = pow(clamp(dot(-v_world, sun_dir) * 0.5 + 0.5, 0.0, 1.0), 2.2);
    let crest_boost = clamp(curvature * 2.2 + speed_smooth * 0.42, 0.0, 1.3);
    let sss = vec3f(0.08, 0.70, 0.78)
            * (thin_crest * (0.34 + 0.66 * back_light) * (0.44 + 0.56 * crest_boost))
            * (0.55 + 0.70 * rim_glow)
            * light_intensity;

    let body_col = bg_col * trans + scatter_col * (1.0 - trans) + sss;

    // --- 6. Exact Schlick Fresnel (F0 = 0.02) + Studio Sky Reflection + Crisp Sun Sparkle ---
    let ndv = clamp(dot(n_world, v_world), 0.001, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
    let refl_dir = reflect(-v_world, n_world);
    let env_col = water_studio_sky(refl_dir, sun_dir) * (0.86 + 0.14 * light_intensity);

    let half_sun = normalize(sun_dir + v_world);
    let ndh = max(dot(n_world, half_sun), 0.0);
    let spec_sharp = pow(ndh, 480.0) * 4.8;
    let spec_broad = pow(ndh, 52.0) * 0.26;

    let half_fill = normalize(fill_dir + v_world);
    let ndh_fill = max(dot(n_world, half_fill), 0.0);
    let spec_fill = pow(ndh_fill, 72.0) * 0.16 * (0.4 + 0.6 * rim_glow);

    let spec_col = vec3f(1.0, 0.99, 0.96) * (spec_sharp + spec_broad) * light_intensity
                 + vec3f(0.76, 0.90, 1.0) * spec_fill * light_intensity;

    var water_col = mix(body_col, env_col, clamp(fresnel * 0.92, 0.02, 0.94)) + spec_col;

    // --- 7. Selective Breaking-Crest & Aerated-Streamline Whitewater Foam ---
    // Keeps flat rushing water 100% glossy & glassy; foam forms cleanly on breaking crests, wakes, and falling cascades
    let crest_cue = smoothstep(0.24, 0.72, curvature);
    let cascade_cue = smoothstep(0.78, 1.00, speed_smooth) * smoothstep(0.08, 0.36, curvature + (1.0 - n_world.y) * 0.55);
    let spray_cue = smoothstep(0.62, 0.98, speed_smooth) * (1.0 - smoothstep(0.35, 1.8, eff_depth));
    let foam_energy = clamp(crest_cue * 0.78 + cascade_cue * 0.68 + spray_cue * 0.52, 0.0, 1.0);

    if (foam_energy > 0.08) {
        let f_uv = vec2f(world_pos.x * 0.34, (world_pos.z - world_pos.y * 0.68 - t * 8.2) * 0.14);
        let f_tex = foam_streaks(f_uv);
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
    let peak = max(max(water_col.r, water_col.g), water_col.b);
    if (peak > 0.92) {
        let compressed = 0.92 + (peak - 0.92) / (1.0 + (peak - 0.92) * 0.62);
        water_col *= compressed / peak;
    }

    let edge_alpha = smoothstep(0.0, 0.20, eff_depth);
    let final_col = mix(bg_unrefracted, water_col, edge_alpha);
    return vec4f(final_col, 1.0);
}
