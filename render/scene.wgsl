// Minimalist studio raymarcher for the wall-free slanted deck and tall snap-together wood planks.
// Includes fast shadow AABB early-out, distance-only march, and 1-tap cached color+depth blit!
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

@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(1) var<uniform> blocks: BlockUniforms;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VsOut {
    let p = array<vec2f, 3>(
        vec2f(-1.0, -1.0),
        vec2f( 3.0, -1.0),
        vec2f(-1.0,  3.0),
    )[vid];
    let uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return VsOut(vec4f(p, 0.0, 1.0), uv);
}

fn studioSky(rd: vec3f) -> vec3f {
    let t = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
    let horizon = vec3f(0.90, 0.93, 0.96);
    let zenith = vec3f(0.68, 0.78, 0.89);
    let nadir = vec3f(0.82, 0.85, 0.89);
    var col = select(mix(nadir, horizon, t * 2.0), mix(horizon, zenith, (t - 0.5) * 2.0), t > 0.5);
    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;
    let sun_dir = normalize(vec3f(0.45 * ca - 0.42 * sa, 0.78, 0.45 * sa + 0.42 * ca));
    let s = max(dot(rd, sun_dir), 0.0);
    col += vec3f(1.0, 0.98, 0.94) * (pow(s, 28.0) * 0.22 + pow(s, 180.0) * 0.45);
    return col;
}

fn intersectBox(ro: vec3f, rd: vec3f, bmin: vec3f, bmax: vec3f) -> vec2f {
    let inv = 1.0 / rd;
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    return vec2f(max(tmin, 0.0), tmax);
}

// Fast soft shadow with padded AABB early-out (skips 16 SDF steps on ~85% of floor pixels!)
fn calcSoftShadow(ro: vec3f, rd: vec3f) -> f32 {
    let sb_min = vec3f(0.0, -8.0, -8.0);
    let sb_max = vec3f(230.0, 254.0, 326.0);
    let hit = intersectBox(ro, rd, sb_min, sb_max);
    if (hit.x >= hit.y || hit.y <= 1.2 || hit.x > 340.0) {
        return 1.0;
    }
    var res = 1.0;
    var t = max(1.2, hit.x);
    let tmax = min(340.0, hit.y);
    for (var i = 0; i < 16; i++) {
        let h = sceneSdfDist(ro + rd * t);
        if (h < 0.07) { return 0.30; }
        res = min(res, 7.0 * h / t);
        t += clamp(h, 1.4, 24.0);
        if (t > tmax) { break; }
    }
    return clamp(res, 0.30, 1.0);
}

fn calcAO(pos: vec3f, nor: vec3f) -> f32 {
    var occ = 0.0;
    var sca = 1.0;
    for (var i = 1; i <= 3; i++) {
        let h = 1.0 + 2.4 * f32(i);
        let d = sceneSdfDist(pos + nor * h);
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
        let subtle = 0.97 + 0.03 * sin(p.x * 0.15 + p.z * 0.12);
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
fn fs_opaque(input: VsOut) -> SceneOut {
    let ndc = vec2f(input.uv.x * 2.0 - 1.0, 1.0 - input.uv.y * 2.0);
    let clip_near = uniforms.inv_projection_matrix * vec4f(ndc, 0.0, 1.0);
    let view_dir_v = normalize(clip_near.xyz / clip_near.w);
    let ro_world = uniforms.inv_view_matrix[3].xyz;
    let rd = normalize((uniforms.inv_view_matrix * vec4f(view_dir_v, 0.0)).xyz);

    let z_off = uniforms.render_z_offset;
    let ro = ro_world - vec3f(0.0, 0.0, z_off);

    let bmin = vec3f(10.0, 0.0, 0.0);
    let bmax = vec3f(218.0, 250.0, 318.0);
    let hit_box = intersectBox(ro, rd, bmin, bmax);

    var best_t = 1e5;
    var hit_scene = false;

    if (hit_box.x < hit_box.y && hit_box.y > 0.0) {
        var t = hit_box.x;
        let tmax = hit_box.y;
        for (var i = 0; i < 64; i++) {
            let d = sceneSdfDist(ro + rd * t);
            if (d < 0.06) {
                best_t = t;
                hit_scene = true;
                break;
            }
            t += d;
            if (t > tmax) { break; }
        }
    }

    // Minimalist studio floor at y = 0.0
    var hit_floor = false;
    if (rd.y < -1e-4) {
        let tf = (0.0 - ro.y) / rd.y;
        if (tf > 0.0 && tf < best_t && tf < 1500.0) {
            best_t = tf;
            hit_scene = false;
            hit_floor = true;
        }
    }

    if (!hit_scene && !hit_floor) {
        return SceneOut(vec4f(studioSky(rd), 1.0), 1.0);
    }

    let p = ro + rd * best_t;
    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;
    let light_a = normalize(vec3f(0.45 * ca - 0.42 * sa, 0.78, 0.45 * sa + 0.42 * ca));
    let light_b = normalize(vec3f(-0.62 * ca + 0.64 * sa, 0.45, -0.62 * sa - 0.64 * ca));

    var color: vec3f;
    if (hit_floor) {
        let sky = studioSky(rd);
        let sh = calcSoftShadow(p + vec3f(0.0, 0.3, 0.0), light_a);
        let floor_base = vec3f(0.88, 0.90, 0.93);
        let lit = floor_base * (0.70 + 0.30 * sh);
        let fog = 1.0 - exp(-best_t * 0.0014);
        color = mix(lit, sky, clamp(fog, 0.0, 0.92));
    } else {
        let h_hit = evalRiverScene(p);
        let best_mat = h_hit.y;
        let best_bid = h_hit.z;
        let nor = sceneSdfNormalAt(p, h_hit.x);
        let mat_info = materialAlbedo(best_mat, p);
        let albedo = mat_info.rgb;
        let metallic = mat_info.a;

        let diff_a = max(dot(nor, light_a), 0.0);
        let diff_b = max(dot(nor, light_b), 0.0);
        var sh = 1.0;
        if (diff_a > 0.01) {
            sh = calcSoftShadow(p + nor * 0.4, light_a);
        }
        let ao = calcAO(p, nor);

        let view_dir = -rd;
        let half_a = normalize(light_a + view_dir);
        let spec_pow = mix(36.0, 96.0, metallic);
        let spec = pow(max(dot(nor, half_a), 0.0), spec_pow) * mix(0.22, 0.95, metallic) * sh;

        let env = studioSky(reflect(rd, nor));
        let fresnel = pow(1.0 - max(dot(nor, view_dir), 0.0), 4.0);
        let refl_mix = mix(0.03 + 0.12 * fresnel, 0.40 + 0.42 * fresnel, metallic);

        let diffuse_lit = albedo * (vec3f(0.35, 0.39, 0.44) * ao + vec3f(1.0, 0.98, 0.94) * diff_a * 0.85 * sh + vec3f(0.58, 0.70, 0.84) * diff_b * 0.30);
        color = mix(diffuse_lit, env, refl_mix) + vec3f(1.0, 0.98, 0.95) * spec;

        let b_idx = i32(best_bid) - 1;
        if (b_idx >= 0 && u32(b_idx) < min(blocks.count, 8u)) {
            let blk = blocks.items[u32(b_idx)];
            let rim = pow(1.0 - max(dot(nor, view_dir), 0.0), 2.3);
            if (blk.snapped != 0u && blocks.selected_idx >= 0) {
                color += vec3f(0.18, 0.92, 0.62) * (0.14 + 0.60 * rim);
            } else if (b_idx == blocks.selected_idx) {
                color += vec3f(1.0, 0.78, 0.22) * (0.12 + 0.55 * rim);
            } else if (b_idx == blocks.hovered_idx) {
                color += vec3f(0.26, 0.82, 1.0) * (0.08 + 0.48 * rim);
            }
        }
    }

    let hit_world = p + vec3f(0.0, 0.0, z_off);
    let vz = (uniforms.view_matrix * vec4f(hit_world, 1.0)).z;
    let frag_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz;

    return SceneOut(vec4f(color, 1.0), frag_depth);
}

// 1-tap cached static scene blit (color + exact depth32float -> frag_depth)
@group(0) @binding(0) var cached_color_tex: texture_2d<f32>;
@group(0) @binding(1) var cached_depth_tex: texture_depth_2d;

@fragment
fn fs_blit(input: VsOut) -> SceneOut {
    let pix = vec2i(input.pos.xy);
    let col = textureLoad(cached_color_tex, pix, 0);
    let dep = textureLoad(cached_depth_tex, pix, 0);
    return SceneOut(col, dep);
}
