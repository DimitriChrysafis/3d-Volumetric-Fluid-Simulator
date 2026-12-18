// Tiled Compute SSFR Narrow-Range Filter + Fused H1+V1 (100% Core WebGPU):
// 1. classify_tiles   : 16x16 per-tile max coarse stride from splat_depth vs bg_depth -> tile_mask + indirect active tile list
// 2. smooth_h2        : active-tile indirect SMEM-staged horizontal coarse filter -> depth_b (r32f) + packed 4x u8 speed_buf_b
// 3. smooth_v2        : active-tile indirect SMEM-staged vertical coarse filter (tile_mask guarded) -> depth_a + packed 4x u8 speed_buf_a
// 4. smooth_hv1_fused : active-tile indirect 22x22 SMEM-staged fused H1+V1 fine filter (tile_mask guarded, !fastSmooth) -> depth_b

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

struct SmoothParams {
    w: u32,
    h: u32,
    tiles_x: u32,
    tiles_y: u32,
    speed_row_words: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

const WS_COARSE = array<f32, 4>(0.91694903, 0.71047763, 0.47928856, 0.29820525);
const WS_FINE   = array<f32, 3>(0.85746492, 0.55315741, 0.29820525);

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

fn rawFluidDepth(p: vec2i) -> f32 {
    let hw = textureLoad(splat_depth, p, 0);
    let bg = textureLoad(bg_depth, p, 0);
    if (!(hw > bg)) { return 1e5; }
    return uniforms.projection_matrix[3][2] / (hw + uniforms.projection_matrix[2][2]);
}

fn fluid_splat_radius() -> f32 {
    return select(max(0.45, uniforms.half_size * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
}

fn fast_gauss(x: f32) -> f32 {
    return 1.0 / (1.0 + x + 0.5 * x * x);
}

// =========================================================================
// 1. TILE CLASSIFICATION (16x16 tiles -> mask + active indirect list)
// =========================================================================

var<workgroup> wg_max_stride: atomic<u32>;

@compute @workgroup_size(16, 16)
fn classify_tiles(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lx = lid_v.x;
    let ly = lid_v.y;
    let lid = ly * 16u + lx;
    let tx = wg.x;
    let ty = wg.y;
    let px = tx * 16u + lx;
    let py = ty * 16u + ly;

    if (lid == 0u) {
        atomicStore(&wg_max_stride, 0u);
    }
    workgroupBarrier();

    var stride = 0u;
    if (px < params.w && py < params.h) {
        let d0 = rawFluidDepth(vec2i(i32(px), i32(py)));
        if (d0 <= 9e4) {
            let r_world = fluid_splat_radius();
            let px_r = clamp(
                uniforms.projection_matrix[1][1] * r_world / (d0 * uniforms.texel_size.y * 2.0),
                1.0,
                18.0,
            );
            stride = u32(clamp(i32(round(px_r * 0.45)), 1, 5));
        }
    }
    if (stride > 0u) {
        atomicMax(&wg_max_stride, stride);
    }
    workgroupBarrier();

    if (lid == 0u) {
        let ms = atomicLoad(&wg_max_stride);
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
}

// =========================================================================
// 2 & 3. COARSE HORIZONTAL + VERTICAL NARROW-RANGE FILTER (SMEM STAGED)
// =========================================================================

var<workgroup> s_d: array<f32, 896>;
var<workgroup> s_s: array<f32, 896>;
var<workgroup> s_pack: array<u32, 256>;

@compute @workgroup_size(16, 16)
fn smooth_h2(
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
    let tile_stride = entry >> 24u;
    let halo = i32(tile_stride * 4u);
    let span_x = 16u + tile_stride * 8u;

    let base_x = i32(tx * 16u);
    let base_y = i32(ty * 16u);
    let max_x = i32(params.w) - 1;
    let max_y = i32(params.h) - 1;

    // Row ly of the 16-row stage, columns lx, lx + 16, ... (no runtime integer division)
    let sy = ly;
    for (var sx = lx; sx < span_x; sx += 16u) {
        let idx = sy * span_x + sx;
        let gx = clamp(base_x + i32(sx) - halo, 0, max_x);
        let gy = clamp(base_y + i32(sy), 0, max_y);
        let p = vec2i(gx, gy);
        let d = rawFluidDepth(p);
        s_d[idx] = d;
        if (d <= 9e4) {
            s_s[idx] = textureLoad(speed_tex_in, p, 0).r;
        } else {
            s_s[idx] = 0.0;
        }
    }
    workgroupBarrier();

    let px = base_x + i32(lx);
    let py = base_y + i32(ly);
    let in_bounds = px < i32(params.w) && py < i32(params.h);
    let row_off = ly * span_x;
    let cx = i32(lx) + halo;

    var out_d = 1e5;
    var out_s = 0.0;

    if (in_bounds) {
        let d0 = s_d[row_off + u32(cx)];
        if (d0 <= 9e4) {
            let s0 = s_s[row_off + u32(cx)];
            let r_world = fluid_splat_radius();
            let px_r = clamp(
                uniforms.projection_matrix[1][1] * r_world / (d0 * uniforms.texel_size.y * 2.0),
                1.0,
                18.0,
            );
            let stride = clamp(i32(round(px_r * 0.45)), 1, i32(tile_stride));
            let thr = r_world * 2.70;
            let sigma_r = r_world * 1.32;
            let inv_2sr2 = 0.5 / (sigma_r * sigma_r);

            var sum_d = d0;
            var sum_s = s0;
            var sum_w = 1.0;

            for (var i = 1; i <= 4; i++) {
                let off = stride * i;
                let ws = WS_COARSE[i - 1];

                let ip = row_off + u32(cx + off);
                let dp_v = s_d[ip];
                let dp = dp_v - d0;
                if (abs(dp) < thr) {
                    let w = ws * fast_gauss(dp * dp * inv_2sr2);
                    sum_d += dp_v * w;
                    sum_s += s_s[ip] * w;
                    sum_w += w;
                }

                let in_ = row_off + u32(cx - off);
                let dn_v = s_d[in_];
                let dn = dn_v - d0;
                if (abs(dn) < thr) {
                    let w = ws * fast_gauss(dn * dn * inv_2sr2);
                    sum_d += dn_v * w;
                    sum_s += s_s[in_] * w;
                    sum_w += w;
                }
            }

            let inv_w = 1.0 / sum_w;
            out_d = sum_d * inv_w;
            out_s = sum_s * inv_w;
        }
        textureStore(depth_out, vec2i(px, py), vec4f(out_d, 0.0, 0.0, 0.0));
    }

    s_pack[lid] = u32(round(clamp(out_s, 0.0, 1.0) * 255.0));
    workgroupBarrier();

    if ((lx & 3u) == 0u && in_bounds) {
        let packed = s_pack[lid]
                   | (s_pack[lid + 1u] << 8u)
                   | (s_pack[lid + 2u] << 16u)
                   | (s_pack[lid + 3u] << 24u);
        speed_out[u32(py) * params.speed_row_words + (u32(px) >> 2u)] = packed;
    }
}

@compute @workgroup_size(16, 16)
fn smooth_v2(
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
    let tile_stride = entry >> 24u;
    let v_stride = min(tile_stride + 1u, 5u);
    let halo = i32(v_stride * 4u);
    let span_y = 16u + v_stride * 8u;
    let total_stage = 16u * span_y;

    let base_x = i32(tx * 16u);
    let base_y = i32(ty * 16u);
    let max_x = i32(params.w) - 1;
    let max_y = i32(params.h) - 1;

    for (var idx = lid; idx < total_stage; idx += 256u) {
        let sy = idx >> 4u;
        let sx = idx & 15u;
        let gx = clamp(base_x + i32(sx), 0, max_x);
        let gy = clamp(base_y + i32(sy) - halo, 0, max_y);
        let ti = (u32(gy) >> 4u) * params.tiles_x + (u32(gx) >> 4u);
        if (tile_mask_ro[ti] == 0u) {
            s_d[idx] = 1e5;
            s_s[idx] = 0.0;
        } else {
            let d = textureLoad(depth_in, vec2i(gx, gy), 0).r;
            s_d[idx] = d;
            if (d <= 9e4) {
                let w = speed_in[u32(gy) * params.speed_row_words + (u32(gx) >> 2u)];
                s_s[idx] = f32((w >> ((u32(gx) & 3u) * 8u)) & 255u) * (1.0 / 255.0);
            } else {
                s_s[idx] = 0.0;
            }
        }
    }
    workgroupBarrier();

    let px = base_x + i32(lx);
    let py = base_y + i32(ly);
    let in_bounds = px < i32(params.w) && py < i32(params.h);
    let cy = i32(ly) + halo;

    var out_d = 1e5;
    var out_s = 0.0;

    if (in_bounds) {
        let d0 = s_d[u32(cy) * 16u + lx];
        if (d0 <= 9e4) {
            let s0 = s_s[u32(cy) * 16u + lx];
            let r_world = fluid_splat_radius();
            let px_r = clamp(
                uniforms.projection_matrix[1][1] * r_world / (d0 * uniforms.texel_size.y * 2.0),
                1.0,
                18.0,
            );
            let stride = clamp(i32(round(px_r * 0.45)), 1, i32(v_stride));
            let thr = r_world * 2.70;
            let sigma_r = r_world * 1.32;
            let inv_2sr2 = 0.5 / (sigma_r * sigma_r);

            var sum_d = d0;
            var sum_s = s0;
            var sum_w = 1.0;

            for (var i = 1; i <= 4; i++) {
                let off = stride * i;
                let ws = WS_COARSE[i - 1];

                let ip = u32(cy + off) * 16u + lx;
                let dp_v = s_d[ip];
                let dp = dp_v - d0;
                if (abs(dp) < thr) {
                    let w = ws * fast_gauss(dp * dp * inv_2sr2);
                    sum_d += dp_v * w;
                    sum_s += s_s[ip] * w;
                    sum_w += w;
                }

                let in_ = u32(cy - off) * 16u + lx;
                let dn_v = s_d[in_];
                let dn = dn_v - d0;
                if (abs(dn) < thr) {
                    let w = ws * fast_gauss(dn * dn * inv_2sr2);
                    sum_d += dn_v * w;
                    sum_s += s_s[in_] * w;
                    sum_w += w;
                }
            }

            let inv_w = 1.0 / sum_w;
            out_d = sum_d * inv_w;
            out_s = sum_s * inv_w;
        }
        textureStore(depth_out, vec2i(px, py), vec4f(out_d, 0.0, 0.0, 0.0));
    }

    s_pack[lid] = u32(round(clamp(out_s, 0.0, 1.0) * 255.0));
    workgroupBarrier();

    if ((lx & 3u) == 0u && in_bounds) {
        let packed = s_pack[lid]
                   | (s_pack[lid + 1u] << 8u)
                   | (s_pack[lid + 2u] << 16u)
                   | (s_pack[lid + 3u] << 24u);
        speed_out[u32(py) * params.speed_row_words + (u32(px) >> 2u)] = packed;
    }
}

// =========================================================================
// 4. FUSED H1 + V1 FINE NARROW-RANGE FILTER (22x22 -> 16x22 -> 16x16 SMEM)
// =========================================================================

var<workgroup> s_d22: array<f32, 484>;
var<workgroup> s_h1: array<f32, 352>;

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

    for (var idx = lid; idx < 484u; idx += 256u) {
        // idx / 22 as (idx * 2979) >> 16, exact for idx < 484
        let sy = (idx * 2979u) >> 16u;
        let sx = idx - sy * 22u;
        let gx = clamp(base_x + i32(sx) - 3, 0, max_x);
        let gy = clamp(base_y + i32(sy) - 3, 0, max_y);
        let ti = (u32(gy) >> 4u) * params.tiles_x + (u32(gx) >> 4u);
        var d = 1e5;
        if (tile_mask_ro[ti] != 0u) {
            d = textureLoad(depth_in, vec2i(gx, gy), 0).r;
        }
        s_d22[idx] = d;
    }
    workgroupBarrier();

    let r_world = fluid_splat_radius();
    let thr = r_world * 2.30;
    let sigma_r = r_world * 1.08;
    let inv_2sr2 = 0.5 / (sigma_r * sigma_r);

    for (var idx = lid; idx < 352u; idx += 256u) {
        let hy = idx >> 4u;
        let hx = idx & 15u;
        let row22 = hy * 22u;
        let cx = hx + 3u;
        let d0 = s_d22[row22 + cx];
        var out_h = 1e5;
        if (d0 <= 9e4) {
            var sum_d = d0;
            var sum_w = 1.0;
            for (var i = 1u; i <= 3u; i++) {
                let ws = WS_FINE[i - 1u];

                let dp_v = s_d22[row22 + cx + i];
                let dp = dp_v - d0;
                if (abs(dp) < thr) {
                    let w = ws * fast_gauss(dp * dp * inv_2sr2);
                    sum_d += dp_v * w;
                    sum_w += w;
                }

                let dn_v = s_d22[row22 + cx - i];
                let dn = dn_v - d0;
                if (abs(dn) < thr) {
                    let w = ws * fast_gauss(dn * dn * inv_2sr2);
                    sum_d += dn_v * w;
                    sum_w += w;
                }
            }
            out_h = sum_d / sum_w;
        }
        s_h1[idx] = out_h;
    }
    workgroupBarrier();

    let px = base_x + i32(lx);
    let py = base_y + i32(ly);
    if (px < i32(params.w) && py < i32(params.h)) {
        let cy = ly + 3u;
        let d0 = s_h1[cy * 16u + lx];
        var out_v = 1e5;
        if (d0 <= 9e4) {
            var sum_d = d0;
            var sum_w = 1.0;
            for (var i = 1u; i <= 3u; i++) {
                let ws = WS_FINE[i - 1u];

                let dp_v = s_h1[(cy + i) * 16u + lx];
                let dp = dp_v - d0;
                if (abs(dp) < thr) {
                    let w = ws * fast_gauss(dp * dp * inv_2sr2);
                    sum_d += dp_v * w;
                    sum_w += w;
                }

                let dn_v = s_h1[(cy - i) * 16u + lx];
                let dn = dn_v - d0;
                if (abs(dn) < thr) {
                    let w = ws * fast_gauss(dn * dn * inv_2sr2);
                    sum_d += dn_v * w;
                    sum_w += w;
                }
            }
            out_v = sum_d / sum_w;
        }
        textureStore(depth_out, vec2i(px, py), vec4f(out_v, 0.0, 0.0, 0.0));
    }
}
