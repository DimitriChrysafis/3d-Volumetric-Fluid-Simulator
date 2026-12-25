// Hi-Z occlusion auxiliary compute kernels + camera submergence probe + tileable foam LUT bake:
// - bake_static_cover     : Exact 1-texel copy of cachedDepthTex (W x H bottom-up into padW x padH) ONLY on sceneDirty
// - probe_cam_water       : 1-thread trilinear cell_mass density + gradient probe at camera position
// - build_coarse          : Single-pass 16x16 Push-Down + Pull-Up pyramid inside ONE unified hiz buffer
//                           (cover -> coarse -> super -> mega) + pure 4x4 coarse_fmin + pure 2x2 fmin2 + 2D bin_cull args
// - finalize_survive_args : surviving[0] header + 2D prepare dispatch args from the bin_cull survivor count
// - bake_foam_lut         : One-time 512x512 rgba8unorm periodic tileable foam LUT (Lw=30, Lf=20, exact HNF lattice wrap)

override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override inv_rest_mass_fp: f32 = 0.25;

// --- 1. Static Scene Depth -> 2x2 fmin2W x fmin2H staticCoverBuffer (baked ONLY when sceneDirty) ---
@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(1) var cached_depth_tex: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> static_cover: array<u32>;
@group(0) @binding(7) var<uniform> hiz_params: HiZParams;

var<workgroup> wg_has_static: atomic<u32>;

@compute @workgroup_size(16, 16)
fn bake_static_cover(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (lid == 0u) {
        atomicStore(&wg_has_static, 0u);
    }
    workgroupBarrier();

    let bx = id.x;
    let by = id.y;
    let f2w = hiz_params.fmin2_w;
    let f2h = hiz_params.pad_h >> 1u;
    if (bx < f2w && by < f2h) {
        let td = textureDimensions(cached_depth_tex);
        let half_hiz = hiz_params.w < td.x;
        let w = td.x;
        let h = td.y;
        let step = select(2u, 4u, half_hiz);
        let x0 = bx * step;
        let y0 = by * step;
        var key = 0u;
        if (x0 + step - 1u < w && y0 + step - 1u < h) {
            let ix0 = i32(x0);
            let ty0 = i32(h - 1u - y0);
            let n = i32(step);
            var hw_min = 1.0;
            for (var dy = 0; dy < n; dy++) {
                let ty = ty0 - dy;
                for (var dx = 0; dx < n; dx++) {
                    hw_min = min(hw_min, textureLoad(cached_depth_tex, vec2i(ix0 + dx, ty), 0));
                }
            }
            if (hw_min > 1e-6) {
                let d_max = uniforms.projection_matrix[3][2] / (hw_min + uniforms.projection_matrix[2][2]);
                let d_safe = max(0.01, d_max * 1.0001 + 0.08);
                key = (0x7f800000u - bitcast<u32>(d_safe)) >> 7u;
            }
        }
        static_cover[by * f2w + bx] = key;
        if (key != 0u) {
            atomicStore(&wg_has_static, 1u);
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        let sq_w = hiz_params.mega_w << 1u;
        let sq_h = hiz_params.mega_h << 1u;
        if (wg_id.x < sq_w && wg_id.y < sq_h) {
            static_cover[f2w * f2h + wg_id.y * sq_w + wg_id.x] = atomicLoad(&wg_has_static);
        }
    }
}

// --- 2. 1-Thread Camera Water Submergence Probe from Live MLS-MPM brick_mass ---
@group(0) @binding(10) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(11) var<storage, read_write> cam_water_out: array<vec4f>;

fn fetch_mass_norm(ix: i32, iy: i32, iz: i32) -> f32 {
    if (ix < 0 || ix >= box_x || iy < 0 || iy >= box_y || iz < 0 || iz >= box_z) {
        return 0.0;
    }
    let bi = ((u32(ix) >> 3u) * blocks_y + (u32(iy) >> 3u)) * blocks_z + (u32(iz) >> 3u);
    let s1 = brick_vel_f16.map[bi];
    if (s1 == 0u) { return 0.0; }
    let ci = ((s1 - 1u) << 9u) | ((u32(ix) & 7u) << 6u) | ((u32(iy) & 7u) << 3u) | (u32(iz) & 7u);
    return unpack2x16float(brick_vel_f16.cells[ci].y).y * inv_rest_mass_fp;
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
@group(0) @binding(2) var<storage, read> static_fmin2: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> hiz: array<u32>;

/*HIZ_WG_DECLS*/
var<workgroup> wg_c: array<u32, 256>;
var<workgroup> wg_s4: array<u32, 64>;
/*END_HIZ_WG_DECLS*/
var<workgroup> wg_s: array<u32, 16>;
var<workgroup> wg_s_out: array<u32, 16>;
var<workgroup> wg_mega: u32;
var<workgroup> wg_flags: u32;

fn reduce2x2(r_a: u32, r_b: u32, floor_key: u32) -> u32 {
    let v0 = hiz[r_a];
    if (v0 <= floor_key) { return floor_key; }
    let v1 = min(v0, hiz[r_a + 1u]);
    if (v1 <= floor_key) { return floor_key; }
    let v2 = min(v1, hiz[r_b]);
    if (v2 <= floor_key) { return floor_key; }
    return max(min(v2, hiz[r_b + 1u]), floor_key);
}

@compute @workgroup_size(256)
fn build_coarse(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let pw = hiz_params.pad_w;
    let cw = hiz_params.coarse_w;
    let sw = hiz_params.super_w;
    let mw = hiz_params.mega_w;
    let f2w = hiz_params.fmin2_w;
    let gb = hiz_params.gen_base;
    let f2h = hiz_params.pad_h >> 1u;

    let midx = wg_id.y * mw + wg_id.x;
    if (lid == 0u) {
        let off_touched = hiz_params.off_fmin2 + f2w * f2h;
        let touched = hiz[off_touched + midx] == gb;
        let sq_base = cw * f2h + (wg_id.y << 1u) * mw + wg_id.x;
        let q0 = static_fmin2[sq_base];
        let q1 = static_fmin2[sq_base + mw];
        let st_mask = select(0u, 1u, q0.x != 0u)
            | select(0u, 2u, q0.y != 0u)
            | select(0u, 4u, q1.x != 0u)
            | select(0u, 8u, q1.y != 0u);
        wg_flags = st_mask | select(0u, 16u, touched);
        wg_mega = gb;
        if (touched) {
            wg_mega = max(hiz[hiz_params.off_mega + midx], gb);
        }
    }
    let flags = workgroupUniformLoad(&wg_flags);
    if (flags == 0u) { return; }

    let si = lid >> 4u;
    let ci = lid & 15u;
    let lx = ((si & 3u) << 2u) | (ci & 3u);
    let ly = ((si >> 2u) << 2u) | (ci >> 2u);
    let cx = (wg_id.x << 4u) + lx;
    let cy = (wg_id.y << 4u) + ly;
    let sidx = (cy >> 2u) * sw + (cx >> 2u);
    let s2_0 = (cy << 1u) * f2w + (cx << 1u);
    let sv0 = (cy << 1u) * cw + cx;
    let c_off = hiz_params.off_coarse + cy * cw + cx;
    let b2 = hiz_params.off_fmin2 + s2_0;
    let qbit = 1u << (((si >> 1u) & 1u) | ((si >> 2u) & 2u));
    let has_q_static = (flags & qbit) != 0u;

    var mega_in = gb;
    var super_in = gb;
    var top_push = gb;
    var m = gb;

    if ((flags & 16u) == 0u) {
        if (has_q_static) {
            let st0 = static_fmin2[sv0];
            let st1 = static_fmin2[sv0 + cw];
            let g00 = gb | st0.x;
            let g10 = gb | st0.y;
            let g01 = gb | st1.x;
            let g11 = gb | st1.y;
            if (g00 > gb) { hiz[b2] = g00; }
            if (g10 > gb) { hiz[b2 + 1u] = g10; }
            if (g01 > gb) { hiz[b2 + f2w] = g01; }
            if (g11 > gb) { hiz[b2 + f2w + 1u] = g11; }
            m = min(min(g00, g10), min(g01, g11));
            if (m > gb) { hiz[c_off] = m; }
        }
    } else {
        if (ci == 0u) {
            wg_s[si] = max(hiz[hiz_params.off_super + sidx], gb);
        }
        workgroupBarrier();

        mega_in = wg_mega;
        super_in = wg_s[si];
        top_push = max(super_in, mega_in);
        let c_base = max(hiz[c_off], gb);
        let c_push = max(c_base, top_push);

        var f00_fl = c_push;
        var f10_fl = c_push;
        var f01_fl = c_push;
        var f11_fl = c_push;
        if (has_q_static) {
            let st0 = static_fmin2[sv0];
            let st1 = static_fmin2[sv0 + cw];
            f00_fl = max(gb | st0.x, c_push);
            f10_fl = max(gb | st0.y, c_push);
            f01_fl = max(gb | st1.x, c_push);
            f11_fl = max(gb | st1.y, c_push);
        }

        let r0 = (cy << 2u) * pw + (cx << 2u);
        let r1 = r0 + pw;
        let r2 = r1 + pw;
        let r3 = r2 + pw;
        let g00 = reduce2x2(r0, r1, f00_fl);
        let g10 = reduce2x2(r0 + 2u, r1 + 2u, f10_fl);
        let g01 = reduce2x2(r2, r3, f01_fl);
        let g11 = reduce2x2(r2 + 2u, r3 + 2u, f11_fl);

        if (g00 > gb) { hiz[b2] = g00; }
        if (g10 > gb) { hiz[b2 + 1u] = g10; }
        if (g01 > gb) { hiz[b2 + f2w] = g01; }
        if (g11 > gb) { hiz[b2 + f2w + 1u] = g11; }

        m = min(min(g00, g10), min(g01, g11));
        if (m > c_base) { hiz[c_off] = m; }
    }

    /*HIZ_REDUCE_BODY*/
    wg_c[lid] = m;
    workgroupBarrier();

    if (ci < 4u) {
        let b = (si << 4u) + (ci << 2u);
        wg_s4[(si << 2u) + ci] = min(min(wg_c[b], wg_c[b + 1u]), min(wg_c[b + 2u], wg_c[b + 3u]));
    }
    workgroupBarrier();

    if (ci == 0u) {
        let b = si << 2u;
        let sm = max(min(min(wg_s4[b], wg_s4[b + 1u]), min(wg_s4[b + 2u], wg_s4[b + 3u])), top_push);
        if (sm > super_in) { hiz[hiz_params.off_super + sidx] = sm; }
        wg_s_out[si] = sm;
    }
    workgroupBarrier();

    if (lid == 0u) {
        let m0 = min(min(wg_s_out[0], wg_s_out[1]), min(wg_s_out[2], wg_s_out[3]));
        let m1 = min(min(wg_s_out[4], wg_s_out[5]), min(wg_s_out[6], wg_s_out[7]));
        let m2 = min(min(wg_s_out[8], wg_s_out[9]), min(wg_s_out[10], wg_s_out[11]));
        let m3 = min(min(wg_s_out[12], wg_s_out[13]), min(wg_s_out[14], wg_s_out[15]));
        let mm = max(min(min(m0, m1), min(m2, m3)), mega_in);
        if (mm > mega_in) { hiz[hiz_params.off_mega + midx] = mm; }
    }
    /*END_HIZ_REDUCE_BODY*/
}

// --- 3b. surviving[0] header + 2D prepare dispatch args (after bin_cull) ---
@group(0) @binding(12) var<storage, read> survive_count_in: array<u32>;
@group(0) @binding(13) var<storage, read_write> surviving_out: array<vec2<u32>>;
@group(0) @binding(14) var<storage, read_write> survive_args: array<u32>;

@compute @workgroup_size(1)
fn finalize_survive_args() {
    let n = min(survive_count_in[0], arrayLength(&surviving_out) - 1u);
    surviving_out[0] = vec2<u32>(n, 0u);
    survive_args[0] = min(n, 32768u);
    survive_args[1] = (n + 32767u) / 32768u;
    survive_args[2] = 1u;
}

@compute @workgroup_size(1)
fn finalize_cand_args() {
    let n = survive_count_in[0];
    let cap = arrayLength(&surviving_out) >> 1u;
    if (n <= cap) {
        let wg = (n + 127u) >> 7u;
        survive_args[0] = min(wg, 32768u);
        survive_args[1] = (wg + 32767u) >> 15u;
        survive_args[2] = 1u;
        survive_args[4] = 0u;
        survive_args[5] = 1u;
        survive_args[6] = 1u;
    } else {
        let sc = bs_surv_out[0].x;
        survive_args[0] = 0u;
        survive_args[1] = 1u;
        survive_args[2] = 1u;
        survive_args[4] = min(sc, 32768u);
        survive_args[5] = (sc + 32767u) / 32768u;
        survive_args[6] = 1u;
    }
}

override depth_bucket_count: u32 = 16u;
@group(0) @binding(12) var<storage, read_write> survive_count_rw: array<u32>;
@group(0) @binding(20) var<storage, read_write> bs_cnts_rw: array<u32>;
@group(0) @binding(21) var<storage, read_write> bs_surv_out: array<vec2<u32>>;
@group(0) @binding(22) var<storage, read_write> bs_bucket_args: array<u32>;
@group(0) @binding(23) var<uniform> bs_cull_params: vec4<u32>;

var<workgroup> wg_fb_pc: array<u32, 16>;
var<workgroup> wg_fb_poff: array<u32, 16>;

@compute @workgroup_size(16)
fn finalize_buckets(@builtin(local_invocation_index) lid: u32) {
    let nb = depth_bucket_count;
    if (lid < nb) {
        wg_fb_pc[lid] = bs_cnts_rw[nb + lid];
        bs_cnts_rw[lid] = 0u;
        bs_cnts_rw[nb + lid] = 0u;
    }
    workgroupBarrier();
    if (lid == 0u) {
        let n = min(survive_count_rw[0], arrayLength(&surviving_out) - 1u);
        survive_count_rw[0] = 0u;
        var raw_total = 0u;
        var pad_total = 0u;
        for (var b = 0u; b < nb; b++) {
            let pc = wg_fb_pc[b];
            raw_total += pc;
            pad_total += (pc + 7u) & ~7u;
        }
        let use_pad = pad_total <= bs_cull_params.x;
        let collapse = select(0u, 1u, n == 0u || nb <= 1u || raw_total > bs_cull_params.x);
        var poff = 0u;
        for (var b = 0u; b < nb; b++) {
            let raw_pc = wg_fb_pc[b];
            let pc = select(raw_pc, (raw_pc + 7u) & ~7u, use_pad);
            wg_fb_poff[b] = select(poff, 0u, collapse != 0u);
            poff += pc;
        }
        surviving_out[0] = vec2<u32>(n, collapse);
        survive_args[0] = min(n, 32768u);
        survive_args[1] = (n + 32767u) / 32768u;
        survive_args[2] = 1u;
    }
    workgroupBarrier();
    if (lid < nb) {
        let base = lid * 4u;
        bs_bucket_args[base + 0u] = 4u;
        bs_bucket_args[base + 1u] = 0u;
        bs_bucket_args[base + 2u] = 0u;
        bs_bucket_args[base + 3u] = wg_fb_poff[lid];
    }
}

var<workgroup> wg_bs_chunk_cur: array<atomic<u32>, 16>;
var<workgroup> wg_bs_hdr: vec2<u32>;

@compute @workgroup_size(256)
fn bucket_sort_bins(
    @builtin(local_invocation_index) lid: u32,
    /*BS_BUILTIN*/ /*END_BS_BUILTIN*/
) {
    let nb = depth_bucket_count;
    let cap = arrayLength(&bs_surv_out) - 1u;
    if (lid == 0u) {
        let n = min(survive_count_rw[0], cap);
        survive_count_rw[0] = 0u;
        var raw_total = 0u;
        var pad_total = 0u;
        for (var b = 0u; b < nb; b++) {
            let pc = bs_cnts_rw[nb + b];
            raw_total += pc;
            pad_total += (pc + 7u) & ~7u;
        }
        let use_pad = pad_total <= bs_cull_params.x;
        let collapse = select(0u, 1u, n == 0u || nb <= 1u || raw_total > bs_cull_params.x);
        let hdr_w = vec2<u32>(n, collapse);
        wg_bs_hdr = hdr_w;
        var coff = 0u;
        var poff = 0u;
        for (var b = 0u; b < nb; b++) {
            let cc = bs_cnts_rw[b];
            let raw_pc = bs_cnts_rw[nb + b];
            bs_cnts_rw[b] = 0u;
            bs_cnts_rw[nb + b] = 0u;
            let pc = select(raw_pc, (raw_pc + 7u) & ~7u, use_pad);
            atomicStore(&wg_bs_chunk_cur[b], coff);
            coff += cc;
            bs_bucket_args[b * 4u + 0u] = 4u;
            bs_bucket_args[b * 4u + 1u] = 0u;
            bs_bucket_args[b * 4u + 2u] = 0u;
            bs_bucket_args[b * 4u + 3u] = select(poff, 0u, collapse != 0u);
            poff += pc;
        }
        bs_surv_out[0] = hdr_w;
        surviving_out[0] = hdr_w;
        survive_args[0] = min(n, 32768u);
        survive_args[1] = (n + 32767u) / 32768u;
        survive_args[2] = 1u;
    }
    let hdr = workgroupUniformLoad(&wg_bs_hdr);
    let n = hdr.x;
    if (n == 0u) { return; }
    let col = hdr.y;
    if (col != 0u) {
        for (var i = lid; i < n; i += 256u) {
            let s = surviving_out[1u + i];
            bs_surv_out[1u + i] = vec2<u32>(s.x, s.y & 0x07FFFFFFu);
        }
    } else {
        /*BS_SCATTER_BODY*/
        for (var i = lid; i < n; i += 256u) {
            let s = surviving_out[1u + i];
            let b = s.y >> 27u;
            let dst = atomicAdd(&wg_bs_chunk_cur[b], 1u);
            if (dst < cap) {
                bs_surv_out[1u + dst] = s;
            }
        }
        /*END_BS_SCATTER_BODY*/
    }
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
