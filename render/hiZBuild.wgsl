// Hi-Z occlusion auxiliary compute kernels + camera submergence probe + tileable foam LUT bake:
// - bake_static_cover     : Exact 1-texel copy of cachedDepthTex (W x H bottom-up into padW x padH) ONLY on sceneDirty
// - probe_cam_water       : 1-thread trilinear cell_mass density + gradient probe at camera position
// - build_coarse          : Single-pass 16x16 Push-Down + Pull-Up pyramid inside ONE unified hiz buffer
//                           (cover -> coarse -> super -> mega) + pure 4x4 coarse_fmin + pure 2x2 fmin2 + 2D bin_cull args
// - finalize_survive_args : surviving[0] header + 2D prepare dispatch args from the bin_cull survivor count
// - finalize_thick_args   : GPU-written stride-32/64 thickness drawIndirect args (0 instances underwater)
// - bake_foam_lut         : One-time 512x512 rgba8unorm periodic tileable foam LUT (Lw=30, Lf=20, exact HNF lattice wrap)

override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override inv_rest_mass_fp: f32 = 2.384185791015625e-7;
override thick_stride_shift: u32 = 1u;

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
    fluid_params: vec4f,
}

struct HiZParams {
    w: u32,
    h: u32,
    pad_w: u32,
    pad_h: u32,
    coarse_w: u32,
    coarse_h: u32,
    super_w: u32,
    super_h: u32,
    mega_w: u32,
    mega_h: u32,
    off_coarse: u32,
    off_super: u32,
    off_mega: u32,
    gen_base: u32,
    off_fmin2: u32,
    fmin2_w: u32,
}

// --- 1. Static Scene Depth -> 2x2 fmin2W x fmin2H staticCoverBuffer (baked ONLY when sceneDirty) ---
@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(1) var cached_depth_tex: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> static_cover: array<u32>;
@group(0) @binding(7) var<uniform> hiz_params: HiZParams;

@compute @workgroup_size(16, 16)
fn bake_static_cover(@builtin(global_invocation_id) id: vec3<u32>) {
    let bx = id.x;
    let by = id.y;
    let f2w = hiz_params.fmin2_w;
    let f2h = hiz_params.pad_h >> 1u;
    if (bx >= f2w || by >= f2h) { return; }

    let x0 = bx << 1u;
    let y0 = by << 1u;
    let w = hiz_params.w;
    let h = hiz_params.h;
    var key = 0u;
    if (x0 + 1u < w && y0 + 1u < h) {
        let ix0 = i32(x0);
        let ix1 = ix0 + 1;
        let ty0 = i32(h - 1u - y0);
        let ty1 = ty0 - 1;
        let hw00 = textureLoad(cached_depth_tex, vec2i(ix0, ty0), 0);
        let hw10 = textureLoad(cached_depth_tex, vec2i(ix1, ty0), 0);
        let hw01 = textureLoad(cached_depth_tex, vec2i(ix0, ty1), 0);
        let hw11 = textureLoad(cached_depth_tex, vec2i(ix1, ty1), 0);
        let hw_min = min(min(hw00, hw10), min(hw01, hw11));
        if (hw_min > 1e-6) {
            let d_max = uniforms.projection_matrix[3][2] / (hw_min + uniforms.projection_matrix[2][2]);
            let d_safe = max(0.01, d_max * 1.0001 + 0.08);
            key = (0x7f800000u - bitcast<u32>(d_safe)) >> 7u;
        }
    }
    static_cover[by * f2w + bx] = key;
}

// --- 2. 1-Thread Camera Water Submergence Probe from Live MLS-MPM brick_mass ---
struct BrickMass {
    map: array<i32, 35964>,
    bricks: array<u32, 24576>,
    hdr: array<u32, 4>,
    cells: array<i32>,
}

@group(0) @binding(10) var<storage, read> brick_mass: BrickMass;
@group(0) @binding(11) var<storage, read_write> cam_water_out: array<vec4f>;

fn fetch_mass_norm(ix: i32, iy: i32, iz: i32) -> f32 {
    if (ix < 0 || ix >= box_x || iy < 0 || iy >= box_y || iz < 0 || iz >= box_z) {
        return 0.0;
    }
    let bi = ((u32(ix) >> 3u) * blocks_y + (u32(iy) >> 3u)) * blocks_z + (u32(iz) >> 3u);
    let s1 = brick_mass.map[bi];
    if (s1 <= 0) { return 0.0; }
    let ci = ((u32(s1) - 1u) << 9u) | ((u32(ix) & 7u) << 6u) | ((u32(iy) & 7u) << 3u) | (u32(iz) & 7u);
    return f32(brick_mass.cells[ci]) * inv_rest_mass_fp;
}

fn sample_mass_trilin(p: vec3f) -> f32 {
    let g = p - vec3f(0.5);
    let i0 = vec3i(floor(g));
    let f = g - vec3f(i0);
    let c000 = fetch_mass_norm(i0.x,     i0.y,     i0.z);
    let c100 = fetch_mass_norm(i0.x + 1, i0.y,     i0.z);
    let c010 = fetch_mass_norm(i0.x,     i0.y + 1, i0.z);
    let c110 = fetch_mass_norm(i0.x + 1, i0.y + 1, i0.z);
    let c001 = fetch_mass_norm(i0.x,     i0.y,     i0.z + 1);
    let c101 = fetch_mass_norm(i0.x + 1, i0.y,     i0.z + 1);
    let c011 = fetch_mass_norm(i0.x,     i0.y + 1, i0.z + 1);
    let c111 = fetch_mass_norm(i0.x + 1, i0.y + 1, i0.z + 1);
    let c00 = mix(c000, c100, f.x);
    let c10 = mix(c010, c110, f.x);
    let c01 = mix(c001, c101, f.x);
    let c11 = mix(c011, c111, f.x);
    return mix(mix(c00, c10, f.y), mix(c01, c11, f.y), f.z);
}

@compute @workgroup_size(1)
fn probe_cam_water() {
    let cam_sim = uniforms.inv_view_matrix[3].xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
    if (cam_sim.x < -2.0 || cam_sim.x > f32(box_x) + 2.0
        || cam_sim.y < -2.0 || cam_sim.y > f32(box_y) + 2.0
        || cam_sim.z < -2.0 || cam_sim.z > f32(box_z) + 2.0) {
        cam_water_out[0] = vec4f(0.0);
        return;
    }
    let rho0 = sample_mass_trilin(cam_sim);
    let h = 0.75;
    let gx = (sample_mass_trilin(cam_sim + vec3f(h, 0.0, 0.0)) - sample_mass_trilin(cam_sim - vec3f(h, 0.0, 0.0))) * (0.5 / h);
    let gy = (sample_mass_trilin(cam_sim + vec3f(0.0, h, 0.0)) - sample_mass_trilin(cam_sim - vec3f(0.0, h, 0.0))) * (0.5 / h);
    let gz = (sample_mass_trilin(cam_sim + vec3f(0.0, 0.0, h)) - sample_mass_trilin(cam_sim - vec3f(0.0, 0.0, h))) * (0.5 / h);
    cam_water_out[0] = vec4f(rho0, gx, gy, gz);
}

// --- 3. Single-Pass Push-Down + Pull-Up Hi-Z Pyramid in ONE buffer (coarse -> super -> mega) + fmin2 merge ---
@group(0) @binding(2) var<storage, read> static_fmin2: array<u32>;
@group(0) @binding(3) var<storage, read_write> hiz: array<u32>;

var<workgroup> wg_c: array<u32, 256>;
var<workgroup> wg_s: array<u32, 16>;

@compute @workgroup_size(16, 16)
fn build_coarse(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let cx = id.x;
    let cy = id.y;
    let pw = hiz_params.pad_w;
    let cw = hiz_params.coarse_w;
    let sw = hiz_params.super_w;
    let mw = hiz_params.mega_w;
    let f2w = hiz_params.fmin2_w;
    let gb = hiz_params.gen_base;

    // 4x4 fine block: rows fy = cy*4 .. cy*4+3 (stride pw), cols fx = cx*4 .. cx*4+3
    let r0 = (cy << 2u) * pw + (cx << 2u);
    let r1 = r0 + pw;
    let r2 = r1 + pw;
    let r3 = r2 + pw;
    let s2_0 = (cy << 1u) * f2w + (cx << 1u);
    let s2_1 = s2_0 + f2w;
    let f00 = max(min(min(hiz[r0], hiz[r0 + 1u]), min(hiz[r1], hiz[r1 + 1u])), gb | static_fmin2[s2_0]);
    let f10 = max(min(min(hiz[r0 + 2u], hiz[r0 + 3u]), min(hiz[r1 + 2u], hiz[r1 + 3u])), gb | static_fmin2[s2_0 + 1u]);
    let f01 = max(min(min(hiz[r2], hiz[r2 + 1u]), min(hiz[r3], hiz[r3 + 1u])), gb | static_fmin2[s2_1]);
    let f11 = max(min(min(hiz[r2 + 2u], hiz[r2 + 3u]), min(hiz[r3 + 2u], hiz[r3 + 3u])), gb | static_fmin2[s2_1 + 1u]);
    let m_fine = min(min(f00, f10), min(f01, f11));

    let cidx = cy * cw + cx;

    let sx = cx >> 2u;
    let sy = cy >> 2u;
    let midx = wg_id.y * mw + wg_id.x;
    let sidx = sy * sw + sx;
    let mega_in = max(hiz[hiz_params.off_mega + midx], gb);
    let super_in = max(hiz[hiz_params.off_super + sidx], gb);
    let top_push = max(super_in, mega_in);
    storageBarrier();

    let c_off = hiz_params.off_coarse + cidx;
    let c_push = max(max(hiz[c_off], gb), top_push);
    let m = max(m_fine, c_push);
    hiz[c_off] = m;

    let b2 = hiz_params.off_fmin2 + s2_0;
    hiz[b2] = max(f00, c_push);
    hiz[b2 + 1u] = max(f10, c_push);
    hiz[b2 + f2w] = max(f01, c_push);
    hiz[b2 + f2w + 1u] = max(f11, c_push);

    let li = (lid.y << 4u) + lid.x;
    wg_c[li] = m;
    workgroupBarrier();

    // Reduce each 4x4 coarse quadrant inside the 16x16 workgroup -> 4x4 super writes
    if ((lid.x & 3u) == 0u && (lid.y & 3u) == 0u) {
        var sm = 0xffffffffu;
        for (var dy = 0u; dy < 4u; dy++) {
            let row = ((lid.y + dy) << 4u) + lid.x;
            let a = min(wg_c[row], wg_c[row + 1u]);
            let b = min(wg_c[row + 2u], wg_c[row + 3u]);
            sm = min(sm, min(a, b));
        }
        sm = max(sm, top_push);
        hiz[hiz_params.off_super + sidx] = sm;
        wg_s[((lid.y >> 2u) << 2u) + (lid.x >> 2u)] = sm;
    }
    workgroupBarrier();

    // Reduce 4x4 super cells -> 1 mega cell
    if (lid.x == 0u && lid.y == 0u) {
        var mm = 0xffffffffu;
        for (var i = 0u; i < 16u; i++) {
            mm = min(mm, wg_s[i]);
        }
        hiz[hiz_params.off_mega + midx] = max(mm, mega_in);
    }
}

// --- 3b. surviving[0] header + 2D prepare dispatch args (after bin_cull) ---
@group(0) @binding(12) var<storage, read> survive_count_in: array<u32>;
@group(0) @binding(13) var<storage, read_write> surviving_out: array<vec2<u32>>;
@group(0) @binding(14) var<storage, read_write> survive_args: array<u32, 3>;

@compute @workgroup_size(1)
fn finalize_survive_args() {
    let n = min(survive_count_in[0], arrayLength(&surviving_out) - 1u);
    surviving_out[0] = vec2<u32>(n, 0u);
    survive_args[0] = min(n, 32768u);
    survive_args[1] = (n + 32767u) / 32768u;
    survive_args[2] = 1u;
}

// --- 3c. Stride-32/64 thickness drawIndirect args (after prepare): strided records, none underwater ---
@group(0) @binding(15) var<storage, read> draw_args_in: array<u32, 4>;
@group(0) @binding(16) var<uniform> cam_water_u: vec4f;
@group(0) @binding(17) var<storage, read_write> thick_args: array<u32, 4>;

@compute @workgroup_size(1)
fn finalize_thick_args() {
    let n = draw_args_in[1];
    thick_args[0] = 4u;
    let min_rho_pix = cam_water_u.x - length(cam_water_u.yzw) * 0.45;
    let step_mask = (1u << thick_stride_shift) - 1u;
    thick_args[1] = select((n + step_mask) >> thick_stride_shift, 0u, min_rho_pix > 0.42);
    thick_args[2] = 0u;
    thick_args[3] = 0u;
}

// --- 4. One-time 512x512 Tileable Foam Noise LUT (matches ssfr foam_streaks) ---
@group(0) @binding(6) var foam_lut_out: texture_storage_2d<rgba8unorm, write>;

fn hash21_lut(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn mod_pos_i32(x: i32, m: i32) -> i32 {
    let r = x % m;
    return select(r, r + m, r < 0);
}

fn vnoise2_periodic(p: vec2f, px: i32, py: i32) -> f32 {
    let i0 = vec2i(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let x0 = f32(mod_pos_i32(i0.x, px));
    let x1 = f32(mod_pos_i32(i0.x + 1, px));
    let y0 = f32(mod_pos_i32(i0.y, py));
    let y1 = f32(mod_pos_i32(i0.y + 1, py));
    let a = hash21_lut(vec2f(x0, y0));
    let b = hash21_lut(vec2f(x1, y0));
    let c = hash21_lut(vec2f(x0, y1));
    let d = hash21_lut(vec2f(x1, y1));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn floor_div_i32(num: i32, den: i32) -> i32 {
    return select(num / den, (num - den + 1) / den, num < 0);
}

fn reduce_fine_lattice(i: vec2i) -> vec2f {
    // Exact integer reduction modulo M = [[72, -28], [28, 56]], det = 4816
    let a = floor_div_i32(56 * i.x + 28 * i.y, 4816);
    let b = floor_div_i32(-28 * i.x + 72 * i.y, 4816);
    return vec2f(f32(i.x - (72 * a - 28 * b)), f32(i.y - (28 * a + 56 * b)));
}

fn vnoise2_fine_periodic(p: vec2f) -> f32 {
    let i0 = vec2i(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21_lut(reduce_fine_lattice(i0));
    let b = hash21_lut(reduce_fine_lattice(i0 + vec2i(1, 0)));
    let c = hash21_lut(reduce_fine_lattice(i0 + vec2i(0, 1)));
    let d = hash21_lut(reduce_fine_lattice(i0 + vec2i(1, 1)));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@compute @workgroup_size(16, 16)
fn bake_foam_lut(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 512u || id.y >= 512u) { return; }
    let uv = (vec2f(f32(id.x), f32(id.y)) + 0.5) * (1.0 / 512.0);

    // Warp octaves at period Lw = 30 (exact periods 30 and 21 = 30 * 0.7)
    let w1 = vnoise2_periodic(uv * 30.0, 30, 30);
    let w2 = vnoise2_periodic(uv * 21.0 + vec2f(4.2, 11.8), 21, 21);

    // Streak + fine combined at period Lf = 20 (37x13 and rotated M=[[72,-28],[28,56]])
    let q = uv * 20.0;
    let streak = vnoise2_periodic(vec2f(q.x * 1.85, q.y * 0.65), 37, 13);
    let fine = vnoise2_fine_periodic(vec2f(q.x * 3.6 - q.y * 1.4, q.x * 1.4 + q.y * 2.8) + vec2f(9.3, 17.1));
    let f_tex = streak * 0.62 + fine * 0.38;

    textureStore(foam_lut_out, vec2i(id.xy), vec4f(w1, w2, f_tex, 1.0));
}
