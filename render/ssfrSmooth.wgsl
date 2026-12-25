// Tiled Compute SSFR Narrow-Range Filter + Fused H1+V1 (100% Core WebGPU):
// 1. classify_tiles   : 16x16 per-tile max coarse stride from splat_depth vs bg_depth -> tile_mask + indirect active tile list
// 2. smooth_h2        : active-tile indirect SMEM-staged horizontal coarse filter -> depth_b (r32f) + packed 4x u8 speed_buf_b
// 3. smooth_v2        : active-tile indirect SMEM-staged vertical coarse filter (tile_mask guarded) -> depth_a + packed 4x u8 speed_buf_a
// 4. smooth_hv1_fused : active-tile indirect 22x22 SMEM-staged fused H1+V1 fine filter (tile_mask guarded, !fastSmooth) -> depth_b

struct SmoothParams {
    w: u32,
    h: u32,
    tiles_x: u32,
    tiles_y: u32,
    speed_row_words: u32,
}

const LOG2_WS_COARSE = array<f32, 4>(-0.12508655, -0.49313888, -1.0610336, -1.7456224);
const LOG2_WS_FINE   = array<f32, 3>(-0.22185044, -0.85423803, -1.7456224);

@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(1) var<uniform> params: SmoothParams;
@group(0) @binding(2) var depth_in: texture_2d<f32>;
@group(0) @binding(3) var speed_tex_in: texture_2d<f32>;
@group(0) @binding(4) var depth_out: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var<storage, read_write> tile_mask_rw: array<u32>;
@group(0) @binding(6) var<storage, read_write> active_tiles_rw: array<u32>;
@group(0) @binding(7) var<storage, read_write> tile_indirect: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read> tile_mask_ro: array<u32>;
@group(0) @binding(9) var<storage, read> active_tiles_ro: array<u32>;
@group(0) @binding(10) var<storage, read> speed_in: array<u32>;
@group(0) @binding(11) var<storage, read_write> speed_out: array<u32>;
@group(0) @binding(12) var<storage, read> tile_indirect_ro: array<u32>;
@group(0) @binding(13) var splat_depth: texture_depth_2d;
@group(0) @binding(14) var bg_depth: texture_depth_2d;
@group(0) @binding(15) var<uniform> cam_water_u: vec4f;
@group(0) @binding(16) var<storage, read_write> comp_draw_args: array<u32, 12>;
@group(0) @binding(17) var gather_samp: sampler;

const filter_params = vec3f(0.45, 2.70, 1.32);

fn rawFluidDepth(p: vec2i) -> f32 {
    let hw = textureLoad(splat_depth, p, 0);
    if (hw <= 0.0) { return 1e5; }
    let bg = textureLoad(bg_depth, p, 0);
    if (hw <= bg) { return 1e5; }
    return uniforms.projection_matrix[3][2] / (hw + uniforms.projection_matrix[2][2]);
}

fn fluid_splat_radius() -> f32 {
    return select(max(0.45, uniforms.half_size * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
}

// =========================================================================
// 1. TILE CLASSIFICATION (16x16 tiles -> mask + active indirect list)
// =========================================================================

var<workgroup> wg_max_stride: atomic<u32>;

@compute @workgroup_size(8, 8)
fn classify_tiles(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lx = lid_v.x;
    let ly = lid_v.y;
    let lid = ly * 8u + lx;
    let tx = wg.x;
    let ty = wg.y;
    let bx = tx * 16u + lx * 2u;
    let by = ty * 16u + ly * 2u;

    var max_hw = 0.0;
    if (bx < params.w && by < params.h) {
        let uv = (vec2f(f32(bx), f32(by)) + 1.0) * uniforms.texel_size;
        let hw = textureGather(splat_depth, gather_samp, uv);
        if (max(max(hw.x, hw.y), max(hw.z, hw.w)) > 0.0) {
            let bg = textureGather(bg_depth, gather_samp, uv);
            let hw_w = select(vec4f(0.0), hw, hw > bg);
            max_hw = max(max(hw_w.x, hw_w.y), max(hw_w.z, hw_w.w));
        }
    }
    /*CLASSIFY_MAX_BODY*/if (max_hw > 0.0) {
        let hw_u = bitcast<u32>(max_hw);
        if (hw_u > atomicLoad(&wg_max_stride)) {
            atomicMax(&wg_max_stride, hw_u);
        }
    }/*END_CLASSIFY_MAX_BODY*/
    workgroupBarrier();

    if (lid == 0u) {
        let mhw = bitcast<f32>(atomicLoad(&wg_max_stride));
        var ms = 0u;
        if (mhw > 0.0) {
            let p22 = uniforms.projection_matrix[2][2];
            let r_to_px = (uniforms.projection_matrix[1][1] * fluid_splat_radius())
                        / (uniforms.projection_matrix[3][2] * uniforms.texel_size.y * 2.0);
            let px_r = clamp((mhw + p22) * r_to_px, 1.0, 18.0);
            ms = u32(clamp(i32(round(px_r * filter_params.x)), 1, 5));
        }
        tile_mask_rw[ty * params.tiles_x + tx] = ms;
        if (ms > 0u) {
            let slot = atomicAdd(&tile_indirect[0], 1u);
            active_tiles_rw[slot] = tx | (ty << 12u) | (ms << 24u);
        }
    }
}

@compute @workgroup_size(1)
fn finalize_smooth_args() {
    let n = atomicLoad(&tile_indirect[0]);
    atomicStore(&tile_indirect[0], min(n, 32768u));
    atomicStore(&tile_indirect[1], select((n + 32767u) >> 15u, 1u, n == 0u));
    atomicStore(&tile_indirect[2], 1u);
    atomicStore(&tile_indirect[3], n);
    let cw = cam_water_u;
    let is_above = cw.x <= 0.02 && dot(cw.yzw, cw.yzw) <= 1e-4;
    comp_draw_args[0] = 3u;
    comp_draw_args[1] = select(0u, 1u, is_above);
    comp_draw_args[2] = 0u;
    comp_draw_args[3] = 0u;
    comp_draw_args[4] = 4u;
    comp_draw_args[5] = select(0u, n, is_above);
    comp_draw_args[6] = 0u;
    comp_draw_args[7] = 0u;
    comp_draw_args[8] = 3u;
    comp_draw_args[9] = select(1u, 0u, is_above);
    comp_draw_args[10] = 0u;
    comp_draw_args[11] = 0u;
}

// =========================================================================
// 2 & 3. COARSE HORIZONTAL + VERTICAL NARROW-RANGE FILTER (SMEM STAGED)
// =========================================================================

var<workgroup> s_d: array<f32, 896>;
var<workgroup> s_s: array<f32, 896>;
var<workgroup> s_s_packed: array<u32, 56>;
/*SMOOTH_PACK_DECL*/var<workgroup> s_pack: array<u32, 256>;
const INV_CNT = array<u32, 5>(0u, 32768u, 16384u, 10923u, 8192u);/*END_SMOOTH_PACK_DECL*/

@compute @workgroup_size(256)
fn smooth_h2(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let tile_idx = wg.x + wg.y * 32768u;
    if (tile_idx >= tile_indirect_ro[3]) { return; }
    let lx = lid & 15u;
    let ly = lid >> 4u;

    let entry = active_tiles_ro[tile_idx];
    let tx = entry & 0xFFFu;
    let ty = (entry >> 12u) & 0xFFFu;
    let tile_stride = entry >> 24u;
    let halo = i32(tile_stride * 4u);
    let span_x = 16u + tile_stride * 8u;

    let base_x = i32(tx * 16u);
    let base_y = i32(ty * 16u);
    let max_x = i32(params.w) - 1;
    let max_y = i32(params.h) - 1;

    let row_off = ly * span_x;
    let gy = clamp(base_y + i32(ly), 0, max_y);
    for (var sx = lx; sx < span_x; sx += 16u) {
        let idx = row_off + sx;
        let p = vec2i(clamp(base_x + i32(sx) - halo, 0, max_x), gy);
        let d = rawFluidDepth(p);
        s_d[idx] = d;
        var s = 0.0;
        if (d <= 9e4) {
            s = textureLoad(speed_tex_in, p, 0).r;
        }
        s_s[idx] = s;
    }
    workgroupBarrier();

    let r_world = fluid_splat_radius();
    let thr = r_world * filter_params.y;
    let thr2 = thr * thr;
    let sigma_r = r_world * filter_params.z;
    let neg_inv_2sr2 = -0.72134752 / (sigma_r * sigma_r);
    let stride_num = uniforms.projection_matrix[1][1] * r_world * filter_params.x / (uniforms.texel_size.y * 2.0);

    let px = base_x + i32(lx);
    let py = base_y + i32(ly);
    let in_bounds = px < i32(params.w) && py < i32(params.h);
    let c_idx = row_off + lx + u32(halo);

    var out_d = 1e5;
    var out_s = 0.0;

    if (in_bounds) {
        let d0 = s_d[c_idx];
        if (d0 <= 9e4) {
            var stride = 1u;
            if (tile_stride > 1u) {
                stride = u32(clamp(round(stride_num / d0), 1.0, f32(tile_stride)));
            }

            let o1 = stride;
            let o2 = stride * 2u;
            let o3 = stride * 3u;
            let o4 = stride * 4u;
            var sum_dd = 0.0;
            var sum_s = s_s[c_idx];
            var sum_w = 1.0;
            var dp: f32;
            var dp2: f32;
            var w: f32;
            var ti: u32;

            ti = c_idx + o1; dp = s_d[ti] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[0]), dp2 < thr2); sum_dd += dp * w; sum_s += s_s[ti] * w; sum_w += w;
            ti = c_idx - o1; dp = s_d[ti] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[0]), dp2 < thr2); sum_dd += dp * w; sum_s += s_s[ti] * w; sum_w += w;
            ti = c_idx + o2; dp = s_d[ti] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[1]), dp2 < thr2); sum_dd += dp * w; sum_s += s_s[ti] * w; sum_w += w;
            ti = c_idx - o2; dp = s_d[ti] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[1]), dp2 < thr2); sum_dd += dp * w; sum_s += s_s[ti] * w; sum_w += w;
            ti = c_idx + o3; dp = s_d[ti] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[2]), dp2 < thr2); sum_dd += dp * w; sum_s += s_s[ti] * w; sum_w += w;
            ti = c_idx - o3; dp = s_d[ti] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[2]), dp2 < thr2); sum_dd += dp * w; sum_s += s_s[ti] * w; sum_w += w;
            ti = c_idx + o4; dp = s_d[ti] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[3]), dp2 < thr2); sum_dd += dp * w; sum_s += s_s[ti] * w; sum_w += w;
            ti = c_idx - o4; dp = s_d[ti] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[3]), dp2 < thr2); sum_dd += dp * w; sum_s += s_s[ti] * w; sum_w += w;

            let inv_w = 1.0 / sum_w;
            let coverage = mix(1.0, smoothstep(2.4, 5.7, sum_w), smoothstep(36.0, 60.0, d0));
            out_d = d0 + sum_dd * inv_w + 0.72 * r_world * (1.0 - coverage);
            out_s = sum_s * inv_w * mix(0.55, 1.0, coverage);
        }
        textureStore(depth_out, vec2i(px, py), vec4f(out_d, 0.0, 0.0, 0.0));
    }

    /*SMOOTH_PACK_BODY*/s_pack[lid] = select(0u, 0x10000u | u32(round(clamp(out_s, 0.0, 1.0) * 255.0)), in_bounds && out_d <= 9e4);
    workgroupBarrier();

    if ((lx & 7u) == 0u && (ly & 1u) == 0u && in_bounds) {
        var packed = 0u;
        for (var b = 0u; b < 4u; b++) {
            let bx = lx + b * 2u;
            let q = s_pack[ly * 16u + bx] + s_pack[ly * 16u + bx + 1u]
                  + s_pack[(ly + 1u) * 16u + bx] + s_pack[(ly + 1u) * 16u + bx + 1u];
            let cnt = q >> 16u;
            let v = (((q & 0xFFFFu) + (cnt >> 1u)) * INV_CNT[cnt]) >> 15u;
            packed |= v << (b * 8u);
        }
        speed_out[(u32(py) >> 1u) * params.speed_row_words + (u32(px) >> 3u)] = packed;
    }/*END_SMOOTH_PACK_BODY*/
}

@compute @workgroup_size(256)
fn smooth_v2(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let tile_idx = wg.x + wg.y * 32768u;
    if (tile_idx >= tile_indirect_ro[3]) { return; }
    let lx = lid & 15u;
    let ly = lid >> 4u;

    let entry = active_tiles_ro[tile_idx];
    let tx = entry & 0xFFFu;
    let ty = (entry >> 12u) & 0xFFFu;
    let tile_stride = entry >> 24u;
    let row_t = ty * params.tiles_x;
    var m_nb = tile_stride;
    if (tile_stride < 5u) {
        if (tx > 0u) { m_nb = max(m_nb, tile_mask_ro[row_t + tx - 1u]); }
        if (tx + 1u < params.tiles_x) { m_nb = max(m_nb, tile_mask_ro[row_t + tx + 1u]); }
    }
    var v_mask = 4u;
    if (ty > 0u && tile_mask_ro[row_t - params.tiles_x + tx] != 0u) { v_mask |= 2u; }
    if (ty + 1u < params.tiles_y && tile_mask_ro[row_t + params.tiles_x + tx] != 0u) { v_mask |= 8u; }
    let v_stride = min(m_nb, min(tile_stride + 1u, 5u));
    if (v_stride == 5u) {
        if (ty > 1u && tile_mask_ro[row_t - 2u * params.tiles_x + tx] != 0u) { v_mask |= 1u; }
        if (ty + 2u < params.tiles_y && tile_mask_ro[row_t + 2u * params.tiles_x + tx] != 0u) { v_mask |= 16u; }
    }
    let halo = i32(v_stride * 4u);
    let span_y = 16u + v_stride * 8u;

    let base_x = i32(tx * 16u);
    let base_y = i32(ty * 16u);
    let max_x = i32(params.w) - 1;
    let max_y = i32(params.h) - 1;

    let s_idx = 255u - lid;
    if (s_idx < span_y) {
        let hy = s_idx >> 1u;
        let wx = (tx << 1u) + (s_idx & 1u);
        let gy_c = clamp(base_y + i32(hy * 2u) - halo, 0, max_y);
        let row_bit = u32(i32(u32(gy_c) >> 4u) - i32(ty) + 2);
        var sw = 0u;
        if (((v_mask >> row_bit) & 1u) != 0u && wx < params.speed_row_words) {
            sw = speed_in[(u32(gy_c) >> 1u) * params.speed_row_words + wx];
        }
        s_s_packed[s_idx] = sw;
    }

    let gx = clamp(base_x + i32(lx), 0, max_x);
    for (var sy = ly; sy < span_y; sy += 16u) {
        let gy = clamp(base_y + i32(sy) - halo, 0, max_y);
        let row_bit = u32(i32(u32(gy) >> 4u) - i32(ty) + 2);
        var d = 1e5;
        if (((v_mask >> row_bit) & 1u) != 0u) {
            d = textureLoad(depth_in, vec2i(gx, gy), 0).r;
        }
        s_d[sy * 16u + lx] = d;
    }
    workgroupBarrier();

    let r_world = fluid_splat_radius();
    let thr = r_world * filter_params.y;
    let thr2 = thr * thr;
    let sigma_r = r_world * filter_params.z;
    let neg_inv_2sr2 = -0.72134752 / (sigma_r * sigma_r);
    let stride_num = uniforms.projection_matrix[1][1] * r_world * filter_params.x / (uniforms.texel_size.y * 2.0);

    let px = base_x + i32(lx);
    let py = base_y + i32(ly);
    let in_bounds = px < i32(params.w) && py < i32(params.h);
    let cy = ly + u32(halo);

    var out_d = 1e5;
    var out_s = 0.0;

    if (in_bounds) {
        let d0 = s_d[cy * 16u + lx];
        if (d0 <= 9e4) {
            let s_col = lx >> 3u;
            let s_shift = ((lx >> 1u) & 3u) * 8u;
            var stride = 1u;
            if (v_stride > 1u) {
                stride = u32(clamp(round(stride_num / d0), 1.0, f32(v_stride)));
            }

            let o1 = stride;
            let o2 = stride * 2u;
            let o3 = stride * 3u;
            let o4 = stride * 4u;
            var sum_dd = 0.0;
            var sum_s = f32((s_s_packed[(cy & ~1u) | s_col] >> s_shift) & 255u);
            var sum_w = 1.0;
            var dp: f32;
            var dp2: f32;
            var w: f32;
            var ty_i: u32;

            ty_i = cy + o1; dp = s_d[ty_i * 16u + lx] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[0]), dp2 < thr2); sum_dd += dp * w; sum_s += f32((s_s_packed[(ty_i & ~1u) | s_col] >> s_shift) & 255u) * w; sum_w += w;
            ty_i = cy - o1; dp = s_d[ty_i * 16u + lx] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[0]), dp2 < thr2); sum_dd += dp * w; sum_s += f32((s_s_packed[(ty_i & ~1u) | s_col] >> s_shift) & 255u) * w; sum_w += w;
            ty_i = cy + o2; dp = s_d[ty_i * 16u + lx] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[1]), dp2 < thr2); sum_dd += dp * w; sum_s += f32((s_s_packed[(ty_i & ~1u) | s_col] >> s_shift) & 255u) * w; sum_w += w;
            ty_i = cy - o2; dp = s_d[ty_i * 16u + lx] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[1]), dp2 < thr2); sum_dd += dp * w; sum_s += f32((s_s_packed[(ty_i & ~1u) | s_col] >> s_shift) & 255u) * w; sum_w += w;
            ty_i = cy + o3; dp = s_d[ty_i * 16u + lx] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[2]), dp2 < thr2); sum_dd += dp * w; sum_s += f32((s_s_packed[(ty_i & ~1u) | s_col] >> s_shift) & 255u) * w; sum_w += w;
            ty_i = cy - o3; dp = s_d[ty_i * 16u + lx] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[2]), dp2 < thr2); sum_dd += dp * w; sum_s += f32((s_s_packed[(ty_i & ~1u) | s_col] >> s_shift) & 255u) * w; sum_w += w;
            ty_i = cy + o4; dp = s_d[ty_i * 16u + lx] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[3]), dp2 < thr2); sum_dd += dp * w; sum_s += f32((s_s_packed[(ty_i & ~1u) | s_col] >> s_shift) & 255u) * w; sum_w += w;
            ty_i = cy - o4; dp = s_d[ty_i * 16u + lx] - d0; dp2 = dp * dp; w = select(0.0, exp2(dp2 * neg_inv_2sr2 + LOG2_WS_COARSE[3]), dp2 < thr2); sum_dd += dp * w; sum_s += f32((s_s_packed[(ty_i & ~1u) | s_col] >> s_shift) & 255u) * w; sum_w += w;

            let inv_w = 1.0 / sum_w;
            let coverage = mix(1.0, smoothstep(2.4, 5.7, sum_w), smoothstep(36.0, 60.0, d0));
            out_d = d0 + sum_dd * inv_w + 0.72 * r_world * (1.0 - coverage);
            out_s = sum_s * inv_w * mix(0.55 / 255.0, 1.0 / 255.0, coverage);
        }
        textureStore(depth_out, vec2i(px, py), vec4f(out_d, 0.0, 0.0, 0.0));
    }

    /*SMOOTH_PACK_BODY*/s_pack[lid] = select(0u, 0x10000u | u32(round(clamp(out_s, 0.0, 1.0) * 255.0)), in_bounds && out_d <= 9e4);
    workgroupBarrier();

    if ((lx & 7u) == 0u && (ly & 1u) == 0u && in_bounds) {
        var packed = 0u;
        for (var b = 0u; b < 4u; b++) {
            let bx = lx + b * 2u;
            let q = s_pack[ly * 16u + bx] + s_pack[ly * 16u + bx + 1u]
                  + s_pack[(ly + 1u) * 16u + bx] + s_pack[(ly + 1u) * 16u + bx + 1u];
            let cnt = q >> 16u;
            let v = (((q & 0xFFFFu) + (cnt >> 1u)) * INV_CNT[cnt]) >> 15u;
            packed |= v << (b * 8u);
        }
        speed_out[(u32(py) >> 1u) * params.speed_row_words + (u32(px) >> 3u)] = packed;
    }/*END_SMOOTH_PACK_BODY*/
}

// =========================================================================
// 4. FUSED H1 + V1 FINE NARROW-RANGE FILTER (22x22 -> 16x22 -> 16x16 SMEM)
// =========================================================================

var<workgroup> s_d22: array<f32, 484>;
var<workgroup> s_h1: array<f32, 352>;

fn fine_tap(dv: f32, d0: f32, thr2: f32, neg_inv_2sr2: f32, log2_ws: f32) -> vec2f {
    let dp = dv - d0;
    let dp2 = dp * dp;
    let w = select(0.0, exp2(dp2 * neg_inv_2sr2 + log2_ws), dp2 < thr2);
    return vec2f(dp * w, w);
}

fn eval_h1(hy: u32, hx: u32, thr2: f32, neg_inv_2sr2: f32) -> f32 {
    let c = hy * 22u + hx + 3u;
    let d0 = s_d22[c];
    if (d0 > 9e4) { return 1e5; }
    var acc = vec2f(0.0, 1.0);
    acc += fine_tap(s_d22[c + 1u], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[0]);
    acc += fine_tap(s_d22[c - 1u], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[0]);
    acc += fine_tap(s_d22[c + 2u], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[1]);
    acc += fine_tap(s_d22[c - 2u], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[1]);
    acc += fine_tap(s_d22[c + 3u], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[2]);
    acc += fine_tap(s_d22[c - 3u], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[2]);
    return d0 + acc.x / acc.y;
}

@compute @workgroup_size(16, 16)
fn smooth_hv1_fused(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let tile_idx = wg.x + wg.y * 32768u;
    if (tile_idx >= tile_indirect_ro[3]) { return; }
    let lx = lid_v.x;
    let ly = lid_v.y;
    let lid = ly * 16u + lx;

    let entry = active_tiles_ro[tile_idx];
    let tx = entry & 0xFFFu;
    let ty = (entry >> 12u) & 0xFFFu;
    let base_x = i32(tx * 16u);
    let base_y = i32(ty * 16u);
    let max_x = i32(params.w) - 1;
    let max_y = i32(params.h) - 1;

    let cgx = clamp(base_x + i32(lx), 0, max_x);
    let cgy = clamp(base_y + i32(ly), 0, max_y);
    s_d22[(ly + 3u) * 22u + (lx + 3u)] = textureLoad(depth_in, vec2i(cgx, cgy), 0).r;

    if (lid < 228u) {
        var sx = 0u;
        var sy = 0u;
        if (lid < 132u) {
            let r = (lid * 2979u) >> 16u;
            sx = lid - r * 22u;
            sy = select(r, r + 16u, r >= 3u);
        } else {
            let k = lid - 132u;
            let is_r = k >= 48u;
            let m = select(k, k - 48u, is_r);
            sy = 3u + (m & 15u);
            sx = select(m >> 4u, 19u + (m >> 4u), is_r);
        }
        let gx = clamp(base_x + i32(sx) - 3, 0, max_x);
        let gy = clamp(base_y + i32(sy) - 3, 0, max_y);
        let ntx = u32(gx) >> 4u;
        let nty = u32(gy) >> 4u;
        var d = 1e5;
        if ((ntx == tx && nty == ty) || tile_mask_ro[nty * params.tiles_x + ntx] != 0u) {
            d = textureLoad(depth_in, vec2i(gx, gy), 0).r;
        }
        s_d22[sy * 22u + sx] = d;
    }
    workgroupBarrier();

    let r_world = fluid_splat_radius();
    let thr = r_world * 2.30;
    let thr2 = thr * thr;
    let sigma_r = r_world * 1.08;
    let neg_inv_2sr2 = -0.72134752 / (sigma_r * sigma_r);

    let cy = ly + 3u;
    let center_h = eval_h1(cy, lx, thr2, neg_inv_2sr2);
    s_h1[cy * 16u + lx] = center_h;

    if (lid < 96u) {
        let r = lid >> 4u;
        let hy = select(r, r + 16u, r >= 3u);
        let hx = lid & 15u;
        s_h1[hy * 16u + hx] = eval_h1(hy, hx, thr2, neg_inv_2sr2);
    }
    workgroupBarrier();

    let px = base_x + i32(lx);
    let py = base_y + i32(ly);
    if (px < i32(params.w) && py < i32(params.h)) {
        let d0 = center_h;
        var out_v = 1e5;
        if (d0 <= 9e4) {
            var acc = vec2f(0.0, 1.0);
            acc += fine_tap(s_h1[(cy + 1u) * 16u + lx], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[0]);
            acc += fine_tap(s_h1[(cy - 1u) * 16u + lx], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[0]);
            acc += fine_tap(s_h1[(cy + 2u) * 16u + lx], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[1]);
            acc += fine_tap(s_h1[(cy - 2u) * 16u + lx], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[1]);
            acc += fine_tap(s_h1[(cy + 3u) * 16u + lx], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[2]);
            acc += fine_tap(s_h1[(cy - 3u) * 16u + lx], d0, thr2, neg_inv_2sr2, LOG2_WS_FINE[2]);
            out_v = d0 + acc.x / acc.y;
        }
        textureStore(depth_out, vec2i(px, py), vec4f(out_v, 0.0, 0.0, 0.0));
    }
}
