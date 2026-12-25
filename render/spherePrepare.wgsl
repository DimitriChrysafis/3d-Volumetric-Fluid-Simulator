// Bin-driven Hi-Z visibility prepare + compaction (@workgroup_size(256), dispatchWorkgroupsIndirect):
// - One workgroup per surviving 256-particle sub-chunk from bin_cull (surviving[0].x = chunk count, 2D grid)
// - Read-only unified dynamic W x H hiz pyramid: mega (64px), super (16px), coarse (4px), fmin2 (2px), fine cover (1px)
// - Zero-bypass close-up mega culling + exact near-plane frustum culling + submerged interior culling (Fluid mode)
// - Pixel-center exact fine scan with fmin2 2x2-min open bbox + circle-span + interior px-skip emitting a per-splat rect (unorm8x4)
// - Zero-barrier subgroupBallot compaction (subgroups) or portable workgroup atomic compaction

override is_fluid: bool = false;

struct CullParams {
    particle_count: u32,
    vis_ctrl: u32,
}

// Rect edges sit 1/8 px past open pixel centers so rasterizer vertex snapping never drops a covered pixel
const RECT_LO_OFF: f32 = 0.375;
const RECT_HI_OFF: f32 = 0.625;

@group(0) @binding(0) var<storage, read> particles: array<vec2<u32>>;

@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(2) var<uniform> cull_params: CullParams;
@group(0) @binding(3) var<storage, read> hiz: array<u32>;
@group(0) @binding(4) var<storage, read_write> visible: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> surviving: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> rects: array<u32>;
@group(0) @binding(8) var<uniform> hiz_params: HiZParams;
@group(0) @binding(9) var<uniform> cam_water: vec4f;
@group(0) @binding(10) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(11) var<storage, read_write> vis_bits: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> bucket_args: array<atomic<u32>>;

fn depth_key(dist: f32) -> u32 {
    return hiz_params.gen_base | (((0x7f800000u - bitcast<u32>(dist)) + 127u) >> 7u);
}

/*WG_DECLS*/
var<workgroup> wg_base: u32;
var<workgroup> wg_vis: array<atomic<u32>, 9>;
var<workgroup> wg_word_base: array<u32, 9>;
/*END_WG_DECLS*/

@compute @workgroup_size(256)
fn prepare(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    /*PREP_BUILTIN*/ /*END_PREP_BUILTIN*/
) {
    let lid = lid_v.x;
    let hdr = surviving[0];
    let n_chunks = hdr.x;
    let chunk_lin = wg.x + wg.y * 32768u;

    let base_r = uniforms.half_size;
    let fluid_r = select(max(0.45, base_r * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
    let radius = select(base_r, fluid_r, is_fluid);
    let r2_sq = radius * radius * 1.0002;
    let max_d = 50000.0 + radius;
    let d_hiz_min = radius + 0.2;
    let submerge = select(0.0, smoothstep(0.26, 0.52, cam_water.x), is_fluid);
    let submerge_active = is_fluid && submerge > 0.35;
    let near_cull = mix(0.5, 2.8, submerge);
    let fx = uniforms.projection_matrix[0][0];
    let fy = uniforms.projection_matrix[1][1];
    let abs_fx_r = abs(fx) * radius;
    let abs_fy_r = abs(fy) * radius;
    let half_hiz = f32(hiz_params.w) * uniforms.texel_size.x < 0.75;
    let wf = select(f32(hiz_params.w), 0.5 / uniforms.texel_size.x, half_hiz);
    let hf = select(f32(hiz_params.h), 0.5 / uniforms.texel_size.y, half_hiz);
    let edge_lo = select(0.52, 0.77, half_hiz);
    let edge_hi = select(0.48, 0.23, half_hiz);
    let f2_pad = select(0.52, 0.77, half_hiz);
    let f2_lo = select(1.5, 1.75, half_hiz);
    let f2_hi = select(0.5, 0.25, half_hiz);
    let near_pad = select(0.02, 0.27, half_hiz);
    let span_pad = select(0.025, 0.275, half_hiz);
    let rect_lo = select(RECT_LO_OFF, 0.1875, half_hiz);
    let rect_hi = select(RECT_HI_OFF, 0.8125, half_hiz);
    let half_w = wf * 0.5;
    let half_h = hf * 0.5;
    let fx_hw = fx * half_w;
    let fy_hh = fy * half_h;
    let rx_px_k = abs_fx_r * half_w;
    let ry_px_k = abs_fy_r * half_h;
    let max_px = i32(hiz_params.w) - 1;
    let max_py = i32(hiz_params.h) - 1;
    let gen_base = hiz_params.gen_base;

    var is_visible = false;
    var vis_pid = 0u;
    var vis_base_pid = 0u;
    var vis_end_pid = 0u;
    var vis_raw = vec2<u32>(0u);
    var rect = select(0xFF00FF00u, 0x00FC0FC0u, is_fluid);
    var bucket = 0u;

    if (chunk_lin < n_chunks) {
        let raw_span = surviving[1u + chunk_lin];
        bucket = select(raw_span.y >> 27u, 0u, hdr.y != 0u);
        let span_y = raw_span.y & 0x07FFFFFFu;
        let cnt = span_y - raw_span.x;
        let pid = raw_span.x + lid;
        vis_base_pid = raw_span.x;
        vis_end_pid = span_y;
        if (lid < cnt && pid < cull_params.particle_count) {
            is_visible = true;
            vis_pid = pid;
            let raw = particles[pid];
            vis_raw = raw;
            let pos_sim = unpackPos(raw);
            let real_position = pos_sim + vec3f(0.0, 0.0, uniforms.render_z_offset);
            let view_pos = (uniforms.view_matrix * vec4f(real_position, 1.0)).xyz;
            let d = -view_pos.z;

            if (!(d > near_cull && d <= max_d)) {
                is_visible = false;
            } else if (!(abs(fx * view_pos.x) <= d + abs_fx_r && abs(fy * view_pos.y) <= d + abs_fy_r)) {
                is_visible = false;
            } else if (submerge_active && is_submerged_interior(pos_sim)) {
                is_visible = false;
            } else if (d > d_hiz_min) {
                let inv_d = 1.0 / d;
                let cx = fx_hw * view_pos.x * inv_d + half_w;
                let cy = fy_hh * view_pos.y * inv_d + half_h;
                let rx_px = rx_px_k * inv_d;
                let ry_px = ry_px_k * inv_d;

                var px0 = max(0, i32(ceil(cx - rx_px - edge_lo)));
                var px1 = min(max_px, i32(floor(cx + rx_px - edge_hi)));
                var py0 = max(0, i32(ceil(cy - ry_px - edge_lo)));
                var py1 = min(max_py, i32(floor(cy + ry_px - edge_hi)));

                if (px0 > px1 || py0 > py1) {
                    is_visible = false;
                } else {
                    let d_m01 = d - 0.01;
                    let front_dist = max(0.01, d_m01 - radius);
                    let front_key = depth_key(front_dist);

                    let cx0 = u32(px0) >> 2u;
                    let cx1 = u32(px1) >> 2u;
                    let cy0 = u32(py0) >> 2u;
                    let cy1 = u32(py1) >> 2u;
                    let sx0 = cx0 >> 2u;
                    let sx1 = cx1 >> 2u;
                    let sy0 = cy0 >> 2u;
                    let sy1 = cy1 >> 2u;
                    let dx_c = cx1 - cx0;
                    let dy_c = cy1 - cy0;
                    let dx_s = sx1 - sx0;
                    let dy_s = sy1 - sy0;

                    var higher_occluded = false;
                    if (dx_s >= 2u || dy_s >= 2u) {
                        let mx0 = sx0 >> 2u;
                        let mx1 = sx1 >> 2u;
                        let my0 = sy0 >> 2u;
                        let my1 = sy1 >> 2u;
                        let m_off = hiz_params.off_mega;
                        let mw = hiz_params.mega_w;
                        higher_occluded = true;
                        for (var my = my0; my <= my1; my++) {
                            let mrow = m_off + my * mw;
                            for (var mx = mx0; mx <= mx1; mx++) {
                                if (hiz[mrow + mx] <= front_key) {
                                    higher_occluded = false;
                                    break;
                                }
                            }
                            if (!higher_occluded) { break; }
                        }
                    }

                    if (!higher_occluded && (dx_c != dx_s || dy_c != dy_s)) {
                        if (dx_s <= 1u && dy_s <= 1u) {
                            let s_off = hiz_params.off_super;
                            let sw = hiz_params.super_w;
                            let srow0 = s_off + sy0 * sw;
                            if (dx_s == 0u && dy_s == 0u) {
                                higher_occluded = hiz[srow0 + sx0] > front_key;
                            } else {
                                let srow1 = srow0 + select(0u, sw, dy_s != 0u);
                                higher_occluded = !(
                                    hiz[srow0 + sx0] <= front_key
                                    || (dx_s != 0u && hiz[srow0 + sx1] <= front_key)
                                    || (dy_s != 0u && hiz[srow1 + sx0] <= front_key)
                                    || (dx_s != 0u && dy_s != 0u && hiz[srow1 + sx1] <= front_key)
                                );
                            }
                        } else if (dx_s <= 8u && dy_s <= 8u) {
                            let s_off = hiz_params.off_super;
                            let sw = hiz_params.super_w;
                            higher_occluded = true;
                            for (var sy = sy0; sy <= sy1; sy++) {
                                let srow = s_off + sy * sw;
                                for (var sx = sx0; sx <= sx1; sx++) {
                                    if (hiz[srow + sx] <= front_key) {
                                        higher_occluded = false;
                                        break;
                                    }
                                }
                                if (!higher_occluded) { break; }
                            }
                        }
                    }

                    var coarse_occluded = higher_occluded;
                    if (!higher_occluded) {
                        let c_off = hiz_params.off_coarse;
                        let cw = hiz_params.coarse_w;
                        if (dx_c == 0u && dy_c == 0u) {
                            coarse_occluded = hiz[c_off + cy0 * cw + cx0] > front_key;
                        } else if (dx_c <= 1u && dy_c <= 1u) {
                            let crow0 = c_off + cy0 * cw;
                            let crow1 = crow0 + select(0u, cw, dy_c != 0u);
                            let o00 = hiz[crow0 + cx0] <= front_key;
                            let o10 = (dx_c != 0u) && hiz[crow0 + cx1] <= front_key;
                            let o01 = (dy_c != 0u) && hiz[crow1 + cx0] <= front_key;
                            let o11 = (dx_c != 0u && dy_c != 0u) && hiz[crow1 + cx1] <= front_key;
                            if (!(o00 || o10 || o01 || o11)) {
                                coarse_occluded = true;
                            } else {
                                let ocx0 = select(cx1, cx0, o00 || o01);
                                let ocx1 = select(cx0, cx1, o10 || o11);
                                let ocy0 = select(cy1, cy0, o00 || o10);
                                let ocy1 = select(cy0, cy1, o01 || o11);
                                px0 = max(px0, i32(ocx0 << 2u));
                                px1 = min(px1, i32((ocx1 << 2u) + 3u));
                                py0 = max(py0, i32(ocy0 << 2u));
                                py1 = min(py1, i32((ocy1 << 2u) + 3u));
                            }
                        } else if (dx_c <= 8u && dy_c <= 8u) {
                            var ocx0 = cw;
                            var ocx1 = 0u;
                            var ocy0 = hiz_params.coarse_h;
                            var ocy1 = 0u;
                            var any_open = false;
                            for (var cy_i = cy0; cy_i <= cy1; cy_i++) {
                                let crow = c_off + cy_i * cw;
                                for (var cx_i = cx0; cx_i <= cx1; cx_i++) {
                                    if (hiz[crow + cx_i] <= front_key) {
                                        any_open = true;
                                        ocx0 = min(ocx0, cx_i);
                                        ocx1 = max(ocx1, cx_i);
                                        ocy0 = min(ocy0, cy_i);
                                        ocy1 = cy_i;
                                        cx_i = ocx1;
                                    }
                                }
                            }
                            if (!any_open) {
                                coarse_occluded = true;
                            } else {
                                px0 = max(px0, i32(ocx0 << 2u));
                                px1 = min(px1, i32((ocx1 << 2u) + 3u));
                                py0 = max(py0, i32(ocy0 << 2u));
                                py1 = min(py1, i32((ocy1 << 2u) + 3u));
                            }
                        }
                    }

                    if (coarse_occluded || px0 > px1 || py0 > py1) {
                        is_visible = false;
                    } else if ((px1 - px0) <= 24 && (py1 - py0) <= 24) {
                        let f2_off = hiz_params.off_fmin2;
                        let f2w = hiz_params.fmin2_w;
                        let f2x0 = px0 >> 1u;
                        let f2x1 = px1 >> 1u;
                        let f2y0 = py0 >> 1u;
                        let f2y1 = py1 >> 1u;
                        var fmin2_open = true;
                        if (f2x0 == f2x1 && f2y0 == f2y1) {
                            fmin2_open = hiz[f2_off + u32(f2y0) * f2w + u32(f2x0)] <= front_key;
                        } else if ((f2x1 - f2x0) <= 1 && (f2y1 - f2y0) <= 1) {
                            let br0 = f2_off + u32(f2y0) * f2w;
                            let br1 = br0 + select(0u, f2w, f2y1 != f2y0);
                            let m00 = hiz[br0 + u32(f2x0)] <= front_key;
                            let m10 = (f2x1 != f2x0) && hiz[br0 + u32(f2x1)] <= front_key;
                            let m01 = (f2y1 != f2y0) && hiz[br1 + u32(f2x0)] <= front_key;
                            let m11 = (f2x1 != f2x0 && f2y1 != f2y0) && hiz[br1 + u32(f2x1)] <= front_key;
                            if (!(m00 || m10 || m01 || m11)) {
                                fmin2_open = false;
                            } else {
                                px0 = max(px0, select(f2x1, f2x0, m00 || m01) << 1u);
                                px1 = min(px1, (select(f2x0, f2x1, m10 || m11) << 1u) + 1);
                                py0 = max(py0, select(f2y1, f2y0, m00 || m10) << 1u);
                                py1 = min(py1, (select(f2y0, f2y1, m01 || m11) << 1u) + 1);
                            }
                        } else {
                            let inv_ry_f2 = 1.0 / max(ry_px, 1e-4);
                            var bx2_0 = i32(hiz_params.w);
                            var bx2_1 = -1;
                            var by2_0 = i32(hiz_params.h);
                            var by2_1 = -1;
                            for (var fy2 = f2y0; fy2 <= f2y1; fy2++) {
                                let dy_f2 = max(0.0, abs(f32(fy2 << 1u) + 1.0 - cy) - f2_pad) * inv_ry_f2;
                                let dy2 = dy_f2 * dy_f2;
                                if (dy2 >= 1.0) { continue; }
                                let x_span = sqrt(1.0 - dy2) * rx_px + 0.025;
                                let rx2_0 = max(f2x0, i32(ceil((cx - x_span - f2_lo) * 0.5)));
                                let rx2_1 = min(f2x1, i32(floor((cx + x_span - f2_hi) * 0.5)));
                                let brow = f2_off + u32(fy2) * f2w;
                                for (var fx2 = rx2_0; fx2 <= rx2_1; fx2++) {
                                    if (hiz[brow + u32(fx2)] <= front_key) {
                                        bx2_0 = min(bx2_0, fx2);
                                        bx2_1 = max(bx2_1, fx2);
                                        by2_0 = min(by2_0, fy2);
                                        by2_1 = fy2;
                                        fx2 = bx2_1;
                                    }
                                }
                            }
                            if (bx2_1 < 0) {
                                fmin2_open = false;
                            } else {
                                px0 = max(px0, bx2_0 << 1u);
                                px1 = min(px1, (bx2_1 << 1u) + 1);
                                py0 = max(py0, by2_0 << 1u);
                                py1 = min(py1, (by2_1 << 1u) + 1);
                            }
                        }

                        if (!fmin2_open || px0 > px1 || py0 > py1) {
                            is_visible = false;
                        } else {
                            let inv_rx = 1.0 / max(rx_px, 1e-4);
                            let inv_ry = 1.0 / max(ry_px, 1e-4);
                            let pw = hiz_params.pad_w;
                            var ox0 = i32(hiz_params.w);
                            var ox1 = -1;
                            var oy0 = i32(hiz_params.h);
                            var oy1 = -1;
                            for (var py = py0; py <= py1; py++) {
                                let dy_near = max(0.0, abs(f32(py) + 0.5 - cy) - near_pad) * inv_ry;
                                let dy2 = dy_near * dy_near;
                                if (dy2 >= 1.0) { continue; }
                                let x_span = sqrt(1.0 - dy2) * rx_px + span_pad;
                                let rx0 = max(px0, i32(ceil(cx - x_span - 0.5)));
                                let rx1 = min(px1, i32(floor(cx + x_span - 0.5)));
                                let row = u32(py) * pw;
                                for (var px = rx0; px <= rx1; px++) {
                                    let c = hiz[row + u32(px)];
                                    if (c > front_key) { continue; }
                                    if (!is_fluid && c > gen_base) {
                                        let dx_near = max(0.0, abs(f32(px) + 0.5 - cx) - near_pad) * inv_rx;
                                        let r2_near = dx_near * dx_near + dy2;
                                        if (r2_near >= 1.0) { continue; }
                                        let d_occ = bitcast<f32>(0x7f800000u - ((c & 0x00FFFFFFu) << 7u));
                                        let dz = d_m01 - d_occ;
                                        if (dz > 0.0 && dz * dz > r2_sq * (1.0 - r2_near)) { continue; }
                                    }
                                    ox0 = min(ox0, px);
                                    ox1 = max(ox1, px);
                                    oy0 = min(oy0, py);
                                    oy1 = py;
                                    px = ox1;
                                }
                            }
                            if (ox1 < 0) {
                                is_visible = false;
                            } else if (rx_px >= 1e-4 && ry_px >= 1e-4) {
                                let c0 = vec2f(cx, cy);
                                let sc = vec2f(inv_rx, inv_ry);
                                let lo = clamp((vec2f(f32(ox0), f32(oy0)) + rect_lo - c0) * sc, vec2f(-1.0), vec2f(1.0));
                                let hi = clamp((vec2f(f32(ox1), f32(oy1)) + rect_hi - c0) * sc, vec2f(-1.0), vec2f(1.0));
                                if (is_fluid) {
                                    let ql6 = vec2u(clamp(floor((lo + 1.0) * 31.5 - 0.05), vec2f(0.0), vec2f(63.0)));
                                    let qh6 = vec2u(clamp(ceil((hi + 1.0) * 31.5 + 0.05), vec2f(0.0), vec2f(63.0)));
                                    rect = ql6.x | (qh6.x << 6u) | (ql6.y << 12u) | (qh6.y << 18u);
                                } else {
                                    let ql = vec2u(clamp(floor((lo + 1.0) * 127.5 - 0.05), vec2f(0.0), vec2f(255.0)));
                                    let qh = vec2u(clamp(ceil((hi + 1.0) * 127.5 + 0.05), vec2f(0.0), vec2f(255.0)));
                                    rect = ql.x | (qh.x << 8u) | (ql.y << 16u) | (qh.y << 24u);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /*COMPACT_BODY*/
    let vis_w0 = vis_base_pid >> 5u;
    if (is_visible) {
        atomicOr(&wg_vis[(vis_pid >> 5u) - vis_w0], 1u << (vis_pid & 31u));
    }
    workgroupBarrier();

    if (lid < 9u) {
        let m = atomicLoad(&wg_vis[lid]);
        if (m != 0u) {
            atomicOr(&vis_bits[vis_w0 + lid], m);
        }
    }
    if (lid == 0u) {
        var n = 0u;
        for (var w = 0u; w < 9u; w++) {
            wg_word_base[w] = n;
            n += countOneBits(atomicLoad(&wg_vis[w]));
        }
        if (n > 0u) {
            wg_base = atomicAdd(&bucket_args[bucket * 4u + 1u], n) + atomicLoad(&bucket_args[bucket * 4u + 3u]);
        }
    }
    workgroupBarrier();

    if (is_visible) {
        let w = (vis_pid >> 5u) - vis_w0;
        let b = vis_pid & 31u;
        let slot = wg_base + wg_word_base[w] + countOneBits(atomicLoad(&wg_vis[w]) & ((1u << b) - 1u));
        if (is_fluid) {
            visible[slot] = vec2<u32>(vis_pid, rect | (min(unpackSpeed9(vis_raw), 255u) << 24u));
        } else {
            visible[slot] = vis_raw;
            rects[slot] = rect;
        }
    }
    /*END_COMPACT_BODY*/
}
