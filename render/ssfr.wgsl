// High-performance Photorealistic Screen-Space Fluid Rendering (SSFR)
// Pipeline:
//   1. Minimal-MRT 5 B/px Fluid Depth+Speed pass (fluidSpeedA r8 + fluidZ depth32f; BG+Ducks pass skipped when 0 ducks)
//      Raw linear fluid depth reconstructed directly from depth32float in ssfrSmooth.wgsl
//   3. Single-pass tiled compute narrow-range filter in ssfrSmooth.wgsl (classify -> H2 -> V2 -> fused H1+V1)
//   4. Physically-based water composite (optional f16 color path): above-water PBR + underwater Beer-Lambert/caustics/Snell's Window

/*COMP_F16_ALIAS*/alias cf = f32; alias c3 = vec3f;/*END_COMP_F16_ALIAS*/

const FULLSCREEN_VERTS = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0),
);

const BASE_SUN_DIR  = vec3f( 0.6202, 0.6202,  0.4802);
const BASE_FILL_DIR = vec3f(-0.6514, 0.4209, -0.6313);

@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;

@group(0) @binding(13) var<storage, read> splat_particles: array<vec2<u32>>;

fn load_view_position(pid: u32) -> vec3f {
    let world = unpackPos(splat_particles[pid]) + vec3f(0.0, 0.0, uniforms.render_z_offset);
    return (uniforms.view_matrix * vec4f(world, 1.0)).xyz;
}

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
// 1. FLUID SURFACE DEPTH + SPEED SPLAT (5 B/px: r8unorm speed + depth32float)
// =========================================================================

struct DepthVsOut {
    @builtin(position) position: vec4f,
    @location(0) uv: /*DEPTH_UV_T*/vec2f/*END_DEPTH_UV_T*/,
    @location(1) @interpolate(flat) speed_norm: /*DEPTH_SPD_T*/f32/*END_DEPTH_SPD_T*/,
}

// packed_rect_spd packs 4x6-bit open-tile quad rect (x0, x1, y0, y1) in bits 0..23 and 8-bit speed_norm in bits 24..31
@vertex
fn vs_depth(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) pid: u32,
    @location(1) packed_rect_spd: u32,
) -> DepthVsOut {
    let view_position = load_view_position(pid);
    if (!(view_position.z < -0.5)) {
        return DepthVsOut(vec4f(2.0, 2.0, 2.0, 1.0), /*DEPTH_UV_T*/vec2f/*END_DEPTH_UV_T*/(2.0, 2.0), /*DEPTH_SPD_T*/f32/*END_DEPTH_SPD_T*/(0.0));
    }
    let bx = select(packed_rect_spd & 63u, (packed_rect_spd >> 6u) & 63u, (vertex_index & 2u) == 0u);
    let by = select((packed_rect_spd >> 12u) & 63u, (packed_rect_spd >> 18u) & 63u, (vertex_index & 1u) != 0u);
    let c = vec2f(f32(bx), f32(by)) * (2.0 / 63.0) - 1.0;
    let speed_norm = f32(packed_rect_spd >> 24u) * (1.0 / 255.0);
    let r = fluid_splat_radius();
    let p = uniforms.projection_matrix;
    let vx = view_position.x + c.x * r;
    let vy = view_position.y + c.y * r;
    let vz = view_position.z;
    let z_front = min(vz + r, -0.501);
    let out_pos = vec4f(p[0][0] * vx, p[1][1] * vy, (p[2][2] * z_front + p[3][2]) * (vz / z_front), -vz);
    return DepthVsOut(out_pos, /*DEPTH_UV_T*/vec2f/*END_DEPTH_UV_T*/(c), /*DEPTH_SPD_T*/f32/*END_DEPTH_SPD_T*/(speed_norm));
}

@fragment
fn fs_depth(input: DepthVsOut) -> @location(0) vec4f {
    /*DEPTH_FS_BODY*/let r2 = dot(input.uv, input.uv);
    if (!(r2 <= 1.0)) {
        discard;
    }
    return vec4f(input.speed_norm, 0.0, 0.0, 1.0);/*END_DEPTH_FS_BODY*/
}

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
    return vec4f(FULLSCREEN_VERTS[vid], 0.0, 1.0);
}

// =========================================================================
// 3. PHOTOREALISTIC PHYSICALLY-BASED WATER COMPOSITE (+ UNDERWATER OPTICS)
// =========================================================================

struct CompositeVsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) sun_dir: vec3f,
    @location(2) @interpolate(flat) fill_dir: vec3f,
    @location(3) ray_world_raw: vec3f,
    @location(4) @interpolate(flat) cam_sim: vec3f,
}

fn composite_vertex(p: vec2f, uv: vec2f) -> CompositeVsOut {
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

@vertex
fn vs_composite(@builtin(vertex_index) vid: u32) -> CompositeVsOut {
    let p = FULLSCREEN_VERTS[vid];
    let uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return composite_vertex(p, uv);
}

struct SmoothParams {
    w: u32,
    h: u32,
    tiles_x: u32,
    tiles_y: u32,
    speed_row_words: u32,
}

@group(0) @binding(1) var comp_depth_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> smooth_tile_mask: array<u32>;
@group(0) @binding(3) var comp_bg_color_tex: texture_2d<f32>;
@group(0) @binding(4) var comp_bg_depth_tex: texture_depth_2d;
@group(0) @binding(5) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(6) var linear_samp: sampler;
@group(0) @binding(7) var comp_foam_tex: texture_2d<f32>;
@group(0) @binding(8) var repeat_samp: sampler;
@group(0) @binding(9) var<uniform> comp_cam_water: vec4f;
@group(0) @binding(11) var<storage, read> smooth_speed_buf: array<u32>;
@group(0) @binding(12) var<uniform> smooth_params: SmoothParams;
@group(0) @binding(14) var<storage, read> smooth_active_tiles: array<u32>;

@fragment
fn fs_bg_copy(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return textureLoad(comp_bg_color_tex, vec2i(pos.xy), 0);
}

@vertex
fn vs_composite_tile(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> CompositeVsOut {
    let entry = smooth_active_tiles[iid];
    let tx = entry & 0xFFFu;
    let ty = (entry >> 12u) & 0xFFFu;
    let x0 = f32(tx * 16u);
    let y0 = f32(ty * 16u);
    let fw = f32(smooth_params.w);
    let fh = f32(smooth_params.h);
    let px = select(x0, min(x0 + 16.0, fw), (vid & 2u) == 0u);
    let py = select(y0, min(y0 + 16.0, fh), (vid & 1u) != 0u);
    let uv = vec2f(px / fw, py / fh);
    let p = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return composite_vertex(p, uv);
}

fn load_fluid_depth(p: vec2i) -> f32 {
    let ti = (u32(p.y) >> 4u) * smooth_params.tiles_x + (u32(p.x) >> 4u);
    if (smooth_tile_mask[ti] == 0u) { return 1e5; }
    return textureLoad(comp_depth_tex, p, 0).r;
}

fn load_fluid_depth_nb(p: vec2i, cur_tx: u32, cur_ty: u32) -> f32 {
    let ntx = u32(p.x) >> 4u;
    let nty = u32(p.y) >> 4u;
    if (ntx != cur_tx || nty != cur_ty) {
        if (smooth_tile_mask[nty * smooth_params.tiles_x + ntx] == 0u) { return 1e5; }
    }
    return textureLoad(comp_depth_tex, p, 0).r;
}

fn load_fluid_speed(p: vec2i) -> f32 {
    let w = smooth_speed_buf[(u32(p.y) >> 1u) * smooth_params.speed_row_words + (u32(p.x) >> 3u)];
    return f32((w >> (((u32(p.x) >> 1u) & 3u) * 8u)) & 255u) * (1.0 / 255.0);
}

// Flow-aligned animated capillary micro-ripples (zero-SFU C1 smoothstep cosine, vectorized vec4f)
fn capillary_ripple_grad(wp: vec3f, t: f32) -> vec3f {
    let flow_s = wp.z - wp.y * 0.58 - t * 6.4;
    let kx = vec4f(0.22, -0.44, 0.64, -0.96);
    let ky = vec4f(0.30, 0.36, -0.54, -0.80);
    let kt = vec4f(1.5, -2.2, 3.0, -3.8);
    let ph = wp.x * kx + flow_s * ky + t * kt;
    let u = fract(ph * 0.15915494);
    let s = abs(u * 2.0 - 1.0);
    let cs = (s * s * (6.0 - 4.0 * s) - 1.0) * vec4f(0.42, 0.30, 0.18, 0.10);
    let gx = dot(kx, cs);
    let gy = dot(ky, cs);
    return vec3f(gx, gy * 0.25, gy);
}

// Zero-SFU C1 cos(2 pi c) for 4 phases in cycles: even cubic in x^2 = (2 fract(c) - 1)^2, zero slope at the wrap,
// max error 0.0026 (vs 0.02 for the smoothstep curve in capillary_ripple_grad, same ALU cost)
fn cos_cycles4(c: vec4f) -> vec4f {
    let x = fract(c) * 2.0 - 1.0;
    let y = x * x;
    return -0.99745266 + y * (4.8631235 + y * (-3.7415361 + y * 0.87331622));
}

// Crisp animated sunlit underwater caustic network projected onto riverbed, planks, and submerged ducks
fn water_caustics(bg_wp: vec3f, t: f32) -> f32 {
    let p = vec2f(bg_wp.x, bg_wp.z - bg_wp.y * 0.35 - t * 14.0);
    let p1 = p * 0.21;
    let p2 = vec2f(p.x * 0.72 - p.y * 0.69, p.x * 0.69 + p.y * 0.72) * 0.34 + vec2f(t * 0.30, -t * 1.25);
    let inv_tau = 0.15915494;
    let inner = cos_cycles4(
        (vec4f(p1.y, p1.x, p2.y, p2.x) * vec4f(1.15, 0.95, 1.32, 1.22) + t * vec4f(1.3, -1.0, -1.5, 1.1)) * inv_tau
        + vec4f(-0.25, 0.0, 0.0, -0.25),
    );
    let outer = cos_cycles4(
        (vec4f(p1.x, p1.y, p2.x, p2.y) * vec4f(1.35, 1.25, 1.42, 1.18) + inner) * inv_tau
        + vec4f(-0.25, 0.0, -0.25, 0.0),
    );
    let r = clamp(1.0 - abs(outer.x * outer.y + outer.z * outer.w) * 0.60, 0.0, 1.0);
    let r2 = r * r;
    let r4 = r2 * r2;
    return r4 * (0.1779841 + r * (1.1660563 + r * (-0.4684096 + r * 0.12441)));
}

fn water_studio_sky(rd: vec3f, sun_dir: vec3f) -> c3 {
    let y = clamp(rd.y, -1.0, 1.0);
    let horizon = c3(0.95, 0.98, 1.00);
    let zenith = c3(0.40, 0.66, 0.93);
    let nadir = c3(0.48, 0.66, 0.80);
    let up_t = smoothstep(0.0, 0.85, y);
    let dn_t = smoothstep(0.0, 0.78, -y);
    var col = mix(horizon, zenith, cf(up_t));
    col = mix(col, nadir, cf(dn_t));
    let softbox = smoothstep(0.52, 0.92, y) * (0.50 + 0.50 * clamp(dot(rd.xz, sun_dir.xz), -1.0, 1.0));
    col = mix(col, c3(0.98, 0.995, 1.00), cf(softbox * 0.46));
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
    let horiz_band = exp2(-abs(y) * 5.2);
    col += c3(1.00, 0.86, 0.70) * cf(s4 * horiz_band * 0.18);
    col += c3(1.00, 0.97, 0.90) * cf(s22 * 0.30 + s180 * 1.40);
    return col;
}

fn underwater_inscatter(ray_world: vec3f, sun_dir: vec3f, light_intensity: cf) -> c3 {
    let up_lit = cf(clamp(ray_world.y * 0.5 + 0.5, 0.0, 1.0));
    let sf = cf(max(dot(ray_world, sun_dir), 0.0));
    let sf2 = sf * sf;
    let sf4 = sf2 * sf2;
    return mix(c3(0.025, 0.18, 0.27), c3(0.11, 0.44, 0.57), up_lit) * (cf(0.72) + cf(0.28) * light_intensity)
         + c3(0.30, 0.56, 0.64) * (sf4 * cf(0.32) * light_intensity);
}

fn shade_underwater_solid(
    bg_col_in: c3,
    bg_hw: f32,
    d_bg: f32,
    cam_sim: vec3f,
    ray_world_raw: vec3f,
    ray_world: vec3f,
    sun_dir: vec3f,
    light_intensity: cf,
    t: f32,
) -> c3 {
    var col = bg_col_in;
    if (bg_hw > 1e-6 && d_bg < 95.0) {
        let bg_wp = cam_sim + ray_world_raw * d_bg;
        let caust = water_caustics(bg_wp, t);
        let fade = smoothstep(0.15, 2.0, d_bg) * exp2(-d_bg * 0.032);
        col += c3(0.76, 0.96, 1.00) * (cf(caust * fade * 0.72) * light_intensity);
    }
    // Clear mountain-river Beer-Lambert attenuation (sigma_uw = 0.030, 0.009, 0.0046)
    let uw_dist = min(d_bg, 140.0);
    let uw_trans = c3(exp2(-uw_dist * vec3f(0.04328, 0.01298, 0.006636)));
    let uw_fog = underwater_inscatter(ray_world, sun_dir, light_intensity);
    return col * uw_trans + uw_fog * (c3(1.0) - uw_trans);
}

fn highlight_rolloff(c: c3) -> c3 {
    let peak = max(max(c.r, c.g), c.b);
    if (peak > cf(0.94)) {
        let excess = peak - cf(0.94);
        let compressed = cf(0.94) + excess / (cf(1.0) + excess * cf(0.75));
        return c * (compressed / peak);
    }
    return c;
}

fn edge_tap(q: vec2i, hw_occ: f32) -> f32 {
    if (load_fluid_depth(q) <= 9e4) { return 1.0; }
    return select(0.0, 1.0, textureLoad(comp_bg_depth_tex, q, 0) > hw_occ);
}

fn edge_tap_known(d_nb: f32, q: vec2i, hw_occ: f32) -> f32 {
    if (d_nb <= 9e4) { return 1.0; }
    return select(0.0, 1.0, textureLoad(comp_bg_depth_tex, q, 0) > hw_occ);
}

fn shade_underwater_fluid(
    pix: vec2i, uv: vec2f, texel: vec2f, dims: vec2i, max_pix: vec2i,
    d0: f32, bg_hw: f32, d_bg: f32, uw_solid_cling: bool,
    cam_sim: vec3f, ray_world_raw: vec3f, ray_world: vec3f, v_world: vec3f,
    world_pos: vec3f, n_view: vec3f, n_world: vec3f,
    sun_dir: vec3f, light_intensity: cf, t: f32,
) -> c3 {
    let uw_solid_refr = !uw_solid_cling && bg_hw > 1e-6 && n_world.y > -0.25;
    if (uw_solid_cling || uw_solid_refr) {
        var bg_col_uw: c3;
        if (uw_solid_cling) {
            bg_col_uw = c3(textureLoad(comp_bg_color_tex, pix, 0).rgb);
        } else {
            let refr_uv_uw = clamp(uv + n_view.xy * vec2f(-0.014, 0.014), texel, vec2f(1.0) - texel);
            bg_col_uw = c3(textureSampleLevel(comp_bg_color_tex, linear_samp, refr_uv_uw, 0.0).rgb);
        }
        var out_uw = shade_underwater_solid(
            bg_col_uw, bg_hw, d_bg, cam_sim, ray_world_raw, ray_world, sun_dir, light_intensity, t,
        );
        if (uw_solid_refr) {
            let om_b = cf(1.0 - clamp(dot(n_world, v_world), 0.0, 1.0));
            let rim_b = om_b * om_b * om_b;
            out_uw += c3(0.55, 0.88, 0.98) * (rim_b * cf(0.55) * light_intensity);
        }
        return highlight_rolloff(out_uw);
    }
    let speed_uw = load_fluid_speed(pix);
    let rip_amp = 0.032 + 0.055 * clamp(speed_uw, 0.0, 1.0);
    let n_world_uw = normalize(n_world + capillary_ripple_grad(world_pos, t) * rip_amp);
    let cos_i = clamp(dot(n_world_uw, v_world), 0.001, 1.0);
    let sin2_t = 1.776889 * (1.0 - cos_i * cos_i);
    let refl_uw = reflect(-v_world, n_world_uw);
    var caust_r = 0.0;
    if (sin2_t >= 0.70) {
        caust_r = water_caustics(world_pos + refl_uw * 6.0, t);
    }
    let tir_base = mix(c3(0.03, 0.24, 0.35), c3(0.16, 0.56, 0.68), cf(clamp(refl_uw.y * 0.5 + 0.5, 0.0, 1.0)));
    let half_s = normalize(sun_dir + v_world);
    let ndh_u = max(dot(n_world_uw, half_s), 0.0);
    let u2 = ndh_u * ndh_u;
    let u4 = u2 * u2;
    let u16 = u4 * u4 * u4 * u4;
    let tir_col = tir_base * (cf(0.76) + cf(0.24) * light_intensity)
                + c3(0.50, 0.88, 0.96) * (cf(caust_r * 0.24) * light_intensity)
                + c3(0.85, 0.98, 1.00) * (cf(u16 * 0.45) * light_intensity);
    var surf_col = tir_col;
    if (sin2_t < 1.0) {
        let cos_t = sqrt(1.0 - sin2_t);
        let refr_air = normalize(-1.333 * v_world + (1.333 * cos_i - cos_t) * n_world_uw);
        let n_view_rip_uw_xy = uniforms.view_matrix[0].xy * n_world_uw.x
                             + uniforms.view_matrix[1].xy * n_world_uw.y
                             + uniforms.view_matrix[2].xy * n_world_uw.z;
        let refr_uv_uw = clamp(uv + n_view_rip_uw_xy * vec2f(-0.022, 0.022), texel, vec2f(1.0) - texel);
        let refr_pix_uw = clamp(vec2i(refr_uv_uw * vec2f(dims)), vec2i(0), max_pix);
        let r_bg_hw = textureLoad(comp_bg_depth_tex, refr_pix_uw, 0);
        var outside_col: c3;
        if (r_bg_hw > 1e-6 && linearize_depth(r_bg_hw) > d0) {
            outside_col = c3(textureSampleLevel(comp_bg_color_tex, linear_samp, refr_uv_uw, 0.0).rgb);
        } else {
            outside_col = water_studio_sky(refr_air, sun_dir) * (cf(0.94) + cf(0.16) * light_intensity);
        }
        let om_t = cf(1.0 - cos_t);
        let om_t2 = om_t * om_t;
        let f_uw = cf(0.02) + cf(0.98) * (om_t2 * om_t2 * om_t);
        surf_col = mix(outside_col, tir_col, f_uw);
    }
    let uw_dist = min(d0, 140.0);
    let uw_trans = c3(exp2(-uw_dist * vec3f(0.04328, 0.01298, 0.006636)));
    let uw_fog = underwater_inscatter(ray_world, sun_dir, light_intensity);
    return highlight_rolloff(surf_col * uw_trans + uw_fog * (c3(1.0) - uw_trans));
}

@fragment
fn fs_composite(input: CompositeVsOut) -> @location(0) vec4f {
    let pix = vec2i(input.pos.xy);
    let d0 = load_fluid_depth(pix);
    return composite(input, d0, comp_cam_water);
}

fn density(p: vec3f) -> f32 {
    if (any(p < vec3f(0.0)) || any(p >= uniforms.box_size)) { return 0.0; }
    let g = vec3i(p);
    return min(1.0, unpack2x16float(load_mass(g.x, g.y, g.z)).x * 0.25);
}

fn composite(input: CompositeVsOut, d0: f32, cw: vec4f) -> vec4f {
    let pix = vec2i(input.pos.xy);
    // Zero-cost above-water bypass: sub_pix is strictly 0.0 whenever camera is outside water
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
        let bg_col = c3(textureLoad(comp_bg_color_tex, pix, 0).rgb);
        if (sub_pix <= 0.0) {
            return vec4f(vec3f(bg_col), 1.0);
        }
        let bg_hw = textureLoad(comp_bg_depth_tex, pix, 0);
        let d_bg = linearize_depth(bg_hw);
        let uw_col = shade_underwater_solid(
            bg_col, bg_hw, d_bg, input.cam_sim, input.ray_world_raw, ray_world, input.sun_dir, cf(uniforms.fluid_params.x), uniforms.sim_time,
        );
        return vec4f(vec3f(highlight_rolloff(mix(bg_col, uw_col, cf(sub_pix)))), 1.0);
    }

    let bg_hw = textureLoad(comp_bg_depth_tex, pix, 0);
    let d_bg = linearize_depth(bg_hw);
    let light_intensity = cf(uniforms.fluid_params.x);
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
        let bg_col = c3(textureLoad(comp_bg_color_tex, pix, 0).rgb);
        let uw_col = shade_underwater_solid(
            bg_col, bg_hw, d_bg, input.cam_sim, input.ray_world_raw, ray_world, sun_dir, light_intensity, t,
        );
        return vec4f(vec3f(highlight_rolloff(uw_col)), 1.0);
    }

    let inv_p00 = uniforms.inv_projection_matrix[0][0];
    let inv_p11 = uniforms.inv_projection_matrix[1][1];
    let px = (input.uv.x * 2.0 - 1.0) * inv_p00;
    let py = (1.0 - input.uv.y * 2.0) * inv_p11;

    let dims = vec2i(i32(smooth_params.w), i32(smooth_params.h));
    let max_pix = dims - vec2i(1);
    let texel = uniforms.texel_size;
    let r_world = fluid_splat_radius();

    // --- 1. Zero-division algebraic silhouette-safe view-space normal ---
    let sx = 2.0 * texel.x * inv_p00;
    let sy = 2.0 * texel.y * inv_p11;
    let thr_n = r_world * 2.4 + 0.002 * d0;

    let pr = min(pix + vec2i(1, 0), max_pix);
    let pl = max(pix - vec2i(1, 0), vec2i(0));
    let pd = min(pix + vec2i(0, 1), max_pix);
    let pu = max(pix - vec2i(0, 1), vec2i(0));
    var d_r: f32;
    var d_l: f32;
    var d_d: f32;
    var d_u: f32;
    if (((u32(pix.x) + 1u) & 15u) > 1u && ((u32(pix.y) + 1u) & 15u) > 1u) {
        d_r = textureLoad(comp_depth_tex, pr, 0).r;
        d_l = textureLoad(comp_depth_tex, pl, 0).r;
        d_d = textureLoad(comp_depth_tex, pd, 0).r;
        d_u = textureLoad(comp_depth_tex, pu, 0).r;
    } else {
        let cur_tx = u32(pix.x) >> 4u;
        let cur_ty = u32(pix.y) >> 4u;
        d_r = load_fluid_depth_nb(pr, cur_tx, cur_ty);
        d_l = load_fluid_depth_nb(pl, cur_tx, cur_ty);
        d_d = load_fluid_depth_nb(pd, cur_tx, cur_ty);
        d_u = load_fluid_depth_nb(pu, cur_tx, cur_ty);
    }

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
    if (n_len2 > 1e-20) {
        n_view *= inverseSqrt(n_len2);
    } else {
        n_view = vec3f(0.0, 0.0, 1.0);
    }

    let world_pos = input.cam_sim + input.ray_world_raw * d0;
    var n_world = (uniforms.inv_view_matrix * vec4f(n_view, 0.0)).xyz;

    // --- UNDERWATER AIR-WATER INTERFACE: SNELL'S WINDOW + TOTAL INTERNAL REFLECTION ---
    if (sub_pix >= 0.99) {
        return vec4f(vec3f(shade_underwater_fluid(
            pix, input.uv, texel, dims, max_pix, d0, bg_hw, d_bg, uw_solid_cling,
            input.cam_sim, input.ray_world_raw, ray_world, v_world, world_pos, n_view, n_world,
            sun_dir, light_intensity, t,
        )), 1.0);
    }

    let speed_smooth = load_fluid_speed(pix);
    let geo_depth = max(0.0, d_bg - d0);
    let m0 = density(world_pos + ray_world * 1.4);
    let m1 = density(world_pos + ray_world * 4.8);
    let m2 = density(world_pos + ray_world * 11.5);
    let scale = select(1.0, uniforms.thick_scale, uniforms.thick_scale > 0.0);
    let detail = smoothstep(26.0, 72.0, d0);
    let radius_scale = min(1.0, r_world);
    let water_path = 2.8 * m0 + 5.6 * m1 + 11.5 * m2;
    let geo_corr = max(0.0, geo_depth - 0.55 * r_world);
    let on_solid = smoothstep(12.0, 3.0, geo_corr);
    let path_s = scale * radius_scale * radius_scale * water_path;
    let eff_depth = min(geo_corr, max(path_s, geo_corr * 0.45 * on_solid));

    var edge_alpha = 1.0;
    let any_empty = d_r > 9e4 || d_l > 9e4 || d_d > 9e4 || d_u > 9e4;
    if (any_empty) {
        let p22 = uniforms.projection_matrix[2][2];
        let p32 = uniforms.projection_matrix[3][2];
        let hw_occ = max(1e-6, p32 / max(0.5, d0 - 0.8) - p22);
        let cr = edge_tap_known(d_r, pr, hw_occ);
        let cl = edge_tap_known(d_l, pl, hw_occ);
        let cd = edge_tap_known(d_d, pd, hw_occ);
        let cu = edge_tap_known(d_u, pu, hw_occ);
        let c_diag = edge_tap(clamp(pix + vec2i(1, -1), vec2i(0), max_pix), hw_occ)
                   + edge_tap(clamp(pix + vec2i(-1, -1), vec2i(0), max_pix), hw_occ)
                   + edge_tap(clamp(pix + vec2i(1, 1), vec2i(0), max_pix), hw_occ)
                   + edge_tap(clamp(pix + vec2i(-1, 1), vec2i(0), max_pix), hw_occ);
        let cov = (1.0 + cr + cl + cd + cu + 0.72 * c_diag) * (1.0 / 7.88);
        edge_alpha = smoothstep(0.24, 0.90, cov);
    }

    // Reuse ±1 depth taps for convex breaking-wave crest & splash-peak detection
    let lap_sum = select(0.0, d_r - d0, ok_r)
                + select(0.0, d_l - d0, ok_l)
                + select(0.0, d_d - d0, ok_d)
                + select(0.0, d_u - d0, ok_u);
    let lap_cnt = u32(ok_r) + u32(ok_l) + u32(ok_d) + u32(ok_u);
    let curv_scale = select(0.0, select(select(0.43478261, 0.28985507, lap_cnt == 3u), 0.21739130, lap_cnt == 4u), lap_cnt >= 2u);
    let curvature = max(0.0, lap_sum * curv_scale) * edge_alpha;

    var n_view_rip_xy = n_view.xy;
    if (eff_depth > 0.50) {
        let dist_damp = mix(1.0, 0.35, smoothstep(260.0, 720.0, d0));
        let ripple_amp = (0.005 + 0.013 * clamp(speed_smooth, 0.0, 1.0)) * smoothstep(0.50, 2.8, eff_depth) * dist_damp * edge_alpha;
        let rgrad = capillary_ripple_grad(world_pos, t) * ripple_amp;
        n_world = normalize(n_world + rgrad);
        n_view_rip_xy = uniforms.view_matrix[0].xy * n_world.x
                      + uniforms.view_matrix[1].xy * n_world.y
                      + uniforms.view_matrix[2].xy * n_world.z;
    }

    var final_col: c3;
    {
        let rim_glow = cf(uniforms.fluid_params.y);

        // --- 3. Foam cues (waterfall, fast rapids, block impact, breaking crests) ---
        let cascade_cue = smoothstep(0.46, 0.88, speed_smooth) * (1.0 - smoothstep(0.52, 0.86, n_world.y));
        var speed_shear = 0.0;
        var obs_contact = 0.0;
        if (speed_smooth > 0.18 && edge_alpha > 0.15 && cascade_cue < 0.85) {
            let sr = load_fluid_speed(min(pix + vec2i(4, 0), max_pix));
            let sl = load_fluid_speed(max(pix - vec2i(4, 0), vec2i(0)));
            let sd_s = load_fluid_speed(min(pix + vec2i(0, 4), max_pix));
            let su_s = load_fluid_speed(max(pix - vec2i(0, 4), vec2i(0)));
            speed_shear = max(abs(sr - sl), abs(sd_s - su_s));
            if (bg_hw > 1e-6 && eff_depth < 16.0) {
                let p22 = uniforms.projection_matrix[2][2];
                let p32 = uniforms.projection_matrix[3][2];
                let hw_far = max(1e-6, p32 / max(0.5, d0 - 0.35) - p22);
                let hw_nb = max(
                    max(textureLoad(comp_bg_depth_tex, min(pix + vec2i(4, 0), max_pix), 0),
                        textureLoad(comp_bg_depth_tex, max(pix - vec2i(4, 0), vec2i(0)), 0)),
                    max(textureLoad(comp_bg_depth_tex, min(pix + vec2i(0, 4), max_pix), 0),
                        textureLoad(comp_bg_depth_tex, max(pix - vec2i(0, 4), vec2i(0)), 0)),
                );
                if (hw_nb > hw_far) {
                    let diff = d0 - linearize_depth(hw_nb);
                    obs_contact = select(0.0, 1.0 - smoothstep(3.5, 9.5, diff), diff < 9.5);
                }
            }
        }
        let fast_cue = smoothstep(0.76, 0.99, speed_smooth) * (0.24 + 0.76 * smoothstep(0.08, 0.44, curvature + speed_shear));
        let crest_cue = smoothstep(0.20, 0.64, curvature) * smoothstep(0.32, 0.74, speed_smooth);
        let impact_cue = clamp(
            obs_contact * smoothstep(0.26, 0.72, speed_smooth) * 0.85
            + smoothstep(0.16, 0.46, speed_shear) * smoothstep(0.36, 0.78, speed_smooth) * 0.55,
            0.0, 1.0,
        );
        let foam_energy = clamp(cascade_cue * 0.92 + impact_cue * 0.74 + crest_cue * 0.52 + fast_cue * 0.34, 0.0, 1.0)
                        * detail * smoothstep(0.14, 0.64, edge_alpha);

        let refr_amp = min(eff_depth * 0.0020, 0.022) * edge_alpha;
        let refr_off = n_view_rip_xy * vec2f(-refr_amp * inv_p11 / inv_p00, refr_amp);
        var refr_uv = clamp(input.uv + refr_off, texel, vec2f(1.0) - texel);
        let refr_pix = clamp(vec2i(refr_uv * vec2f(dims)), vec2i(0), max_pix);
        var final_bg_hw = textureLoad(comp_bg_depth_tex, refr_pix, 0);
        var final_bg_d = linearize_depth(final_bg_hw);
        if (final_bg_d < d0) {
            refr_uv = input.uv;
            final_bg_d = d_bg;
            final_bg_hw = bg_hw;
        }
        var bg_col = c3(textureSampleLevel(comp_bg_color_tex, linear_samp, refr_uv, 0.0).rgb);

        // --- 4. Wet Bed Darkening, Soft Water Shadows & Sunlit Underwater Caustics ---
        let refr_geo_depth = max(0.0, final_bg_d - d0);
        if (final_bg_hw > 1e-6 && refr_geo_depth < 45.0 && refr_geo_depth > 0.10) {
            let wet_fac = smoothstep(0.0, 1.6, eff_depth) * smoothstep(45.0, 24.0, refr_geo_depth);
            let bed_sh = clamp(
                smoothstep(4.0, 22.0, eff_depth) * 0.12
                + foam_energy * 0.19
                + (1.0 - clamp(dot(n_world, sun_dir), 0.0, 1.0)) * smoothstep(2.0, 9.0, eff_depth) * 0.06,
                0.0, 0.32,
            );
            bg_col *= mix(c3(1.0), c3(0.91, 0.925, 0.935), cf(wet_fac))
                    * (c3(1.0) - c3(0.90, 0.85, 0.78) * cf(bed_sh * wet_fac));

            if (eff_depth > 0.95 && refr_geo_depth > 0.75 && foam_energy < 0.82) {
                let duv = refr_uv - input.uv;
                let refr_ray = input.ray_world_raw
                             + uniforms.inv_view_matrix[0].xyz * (duv.x * 2.0 * inv_p00)
                             - uniforms.inv_view_matrix[1].xyz * (duv.y * 2.0 * inv_p11);
                var bg_wp = input.cam_sim + refr_ray * final_bg_d;
                let sun_shift = refr_geo_depth * 0.22 / max(sun_dir.y, 0.35);
                bg_wp.x -= sun_dir.x * sun_shift;
                bg_wp.z -= sun_dir.z * sun_shift;
                let caust = water_caustics(bg_wp, t);
                let depth_fade = smoothstep(0.8, 3.0, refr_geo_depth) * exp2(-refr_geo_depth * 0.045) * (1.0 - foam_energy * 0.80);
                let sun_fac = clamp(n_world.y * 0.65 + 0.35, 0.0, 1.0);
                let caust_dist = mix(0.50, 0.32, smoothstep(240.0, 860.0, d0));
                let caust_net = (caust - 0.07) * smoothstep(1.0, 3.2, eff_depth) * depth_fade * sun_fac * caust_dist;
                let caust_tint = mix(c3(0.76, 0.92, 0.97), c3(1.00, 0.99, 0.94), cf(caust));
                bg_col = max(c3(0.0), bg_col + caust_tint * (cf(caust_net) * light_intensity));
            }
        }

        // --- 5. Clear Beer-Lambert Absorption (thin nearly clear, deep richer) + Subtle Deep Scatter ---
        let sigma = vec3f(0.132, 0.037, 0.023) * mix(0.88, 1.0, radius_scale);
        let trans_f = exp2(-eff_depth * sigma * 1.442695);
        let trans = c3(trans_f);

        let ndl_sun = cf(max(dot(n_world, sun_dir), 0.0));
        let ndl_fill = cf(max(dot(n_world, fill_dir), 0.0));
        let scatter_col = (mix(c3(0.020, 0.13, 0.19), c3(0.052, 0.31, 0.41), ndl_sun) + c3(0.014, 0.10, 0.15) * ndl_fill) * light_intensity;

        let thin_crest = trans_f.r * (1.0 - trans_f.r * trans_f.r * trans_f.r);
        let bl = clamp(dot(ray_world, sun_dir) * 0.5 + 0.5, 0.0, 1.0);
        let bl2 = bl * bl;
        let back_light = bl2 * (0.5877735 + bl * (0.8236904 + bl * (-0.6241839 + bl * 0.2130976)));
        let crest_boost = clamp(curvature * 1.8 + speed_smooth * 0.38, 0.0, 1.30);
        let sss = c3(0.08, 0.36, 0.44)
                * (cf(thin_crest * (0.30 + 0.70 * back_light) * (0.35 + 0.65 * crest_boost))
                   * (cf(0.36) + cf(0.52) * rim_glow)
                   * light_intensity);

        let body_col = bg_col * trans + scatter_col * (c3(1.0) - trans) + sss * (c3(1.0) - min(bg_col, c3(1.0)) * cf(0.85));

        // --- 6. Exact Schlick Fresnel (F0 = 0.02) + Clean Studio Sky Reflection + Crisp Sun Glints ---
        let ndv = clamp(dot(n_world, v_world), 0.001, 1.0);
        let om = cf(1.0 - ndv);
        let om2 = om * om;
        let fresnel_raw = cf(0.02) + cf(0.98) * (om2 * om2 * om);
        let fresnel = fresnel_raw * cf(mix(0.28, 1.0, edge_alpha));
        let refl_dir = reflect(-v_world, n_world);
        let env_col = water_studio_sky(refl_dir, sun_dir) * (cf(0.93) + cf(0.13) * light_intensity);

        let half_sun = normalize(sun_dir + v_world);
        let ndh = max(dot(n_world, half_sun), 0.0);
        let n2 = ndh * ndh;
        let n4 = n2 * n2;
        let n8 = n4 * n4;
        let n16 = n8 * n8;
        let n32 = n16 * n16;
        let n48 = n32 * n16;
        let n64 = n32 * n32;
        let n128 = n64 * n64;
        let n256 = n128 * n128;
        let rough_damp = 1.0 / (1.0 + curvature * 2.2);
        let spec_sharp = n256 * 2.5 * rough_damp * edge_alpha;
        let spec_broad = n48 * 0.22 * edge_alpha;

        let half_fill = normalize(fill_dir + v_world);
        let ndh_fill = max(dot(n_world, half_fill), 0.0);
        let f2 = ndh_fill * ndh_fill;
        let f4 = f2 * f2;
        let f8 = f4 * f4;
        let f16 = f8 * f8;
        let f64 = f16 * f16 * f16 * f16;
        let spec_fill = cf(f64 * 0.16 * edge_alpha) * (cf(0.4) + cf(0.6) * rim_glow);

        let spec_col = c3(1.0, 0.97, 0.90) * (cf(spec_sharp + spec_broad) * light_intensity)
                     + c3(0.76, 0.89, 1.0) * (spec_fill * light_intensity);

        var water_col = mix(body_col, env_col, clamp(fresnel * cf(0.90), cf(0.02), cf(0.90))) + spec_col;

        // --- 7. Soft White Aerated Foam (Waterfall, Fast Rapids, Block Impacts, Crests) ---
        var foam_alpha = cf(0.0);
        if (foam_energy > 0.06) {
            let f_uv = vec2f(world_pos.x * 0.38, (world_pos.z - world_pos.y * 0.34 - t * 42.0) * 0.115);
            let fw = textureSampleLevel(comp_foam_tex, repeat_samp, f_uv * (1.0 / 30.0), 0.0).rg;
            let fq = f_uv + vec2f((fw.x - 0.5) * 1.35, (fw.y - 0.5) * 1.15);
            let f_tex = cf(textureSampleLevel(comp_foam_tex, repeat_samp, fq * (1.0 / 20.0), 0.0).b);
            let fe = cf(foam_energy);

            let soft_froth = smoothstep(cf(0.56) - fe * cf(0.42), cf(0.84) - fe * cf(0.24), f_tex)
                           * smoothstep(cf(0.06), cf(0.36), fe);
            let white_core = smoothstep(cf(0.68) - fe * cf(0.36), cf(0.90) - fe * cf(0.20), f_tex)
                           * smoothstep(cf(0.26), cf(0.76), fe);
            let foam_sun = clamp(cf(0.44) + cf(0.48) * ndl_sun + cf(0.14) * ndl_fill, cf(0.0), cf(1.0));
            let foam_col = mix(c3(0.84, 0.93, 0.97), c3(0.995, 0.998, 1.00), foam_sun) * (cf(0.88) + cf(0.12) * light_intensity);
            foam_alpha = clamp(soft_froth * cf(0.42) + white_core * cf(0.48), cf(0.0), cf(0.88));
            water_col = mix(water_col, foam_col, foam_alpha);
        }

        // --- 8. Smooth Silhouette & Shoreline Feathering + Clean Highlight Roll-Off ---
        water_col = highlight_rolloff(water_col);

        final_col = water_col;
        let depth_alpha = smoothstep(0.0, 0.92, eff_depth);
        let total_alpha = edge_alpha * max(depth_alpha, f32(foam_alpha) * 0.72);
        if (total_alpha < 0.995) {
            let bg_unrefracted = c3(textureLoad(comp_bg_color_tex, pix, 0).rgb);
            final_col = mix(bg_unrefracted, water_col, cf(total_alpha));
        }
    }
    if (sub_pix > 0.01) {
        let under_col = shade_underwater_fluid(
            pix, input.uv, texel, dims, max_pix, d0, bg_hw, d_bg, uw_solid_cling,
            input.cam_sim, input.ray_world_raw, ray_world, v_world, world_pos, n_view, n_world,
            sun_dir, light_intensity, t,
        );
        final_col = mix(final_col, under_col, cf(sub_pix));
    }
    return vec4f(vec3f(final_col), 1.0);
}

@fragment
fn fs_composite_above_tile(input: CompositeVsOut) -> @location(0) vec4f {
    let pix = vec2i(input.pos.xy);
    let d0 = textureLoad(comp_depth_tex, pix, 0).r;
    if (d0 > 9e4) {
        discard;
    }
    return composite(input, d0, vec4f(0.0));
}
