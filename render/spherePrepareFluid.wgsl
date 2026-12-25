enable subgroups;

// Two-stage Fluid prepare for 32-wide subgroups: prepare_coarse drops hidden splats against the coarse Hi-Z levels,
// prepare_fine scans the pixels of the survivors and writes the visible list. spherePrepare.wgsl is the one-pass version.

struct VisibleInstance { pid: u32, packed_color_rim: u32, }
struct CullParams { particle_count: u32, vis_ctrl: u32, }
const RECT_PAD_PX: f32 = 0.0625;
@group(0) @binding(0) var<storage, read> particles: array<vec2<u32>>;
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(2) var<uniform> cull_params: CullParams;
@group(0) @binding(3) var<storage, read> hiz: array<u32>;
@group(0) @binding(4) var<storage, read_write> visible: array<VisibleInstance>;
@group(0) @binding(6) var<storage, read> surviving: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> cand_data: array<vec4<u32>>;
@group(0) @binding(8) var<uniform> hiz_params: HiZParams;
@group(0) @binding(9) var<uniform> cam_water: vec4f;
@group(0) @binding(10) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(11) var<storage, read_write> vis_bits: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> cand_count: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> bucket_args: array<atomic<u32>>;

fn depth_key(dist: f32) -> u32 { return hiz_params.gen_base | (((0x7f800000u - bitcast<u32>(dist)) + 127u) >> 7u); }

@compute @workgroup_size(256)
fn prepare_coarse(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid_v: vec3<u32>, @builtin(subgroup_invocation_id) sg_lid: u32) {
    let lid = lid_v.x;
    let n_chunks = surviving[0].x;
    let chunk_lin = wg.x + wg.y * 32768u;
    var keep = false;
    var packed = vec4<u32>(0u);
    if (chunk_lin < n_chunks) {
        let raw_span = surviving[1u + chunk_lin];
        let bucket = raw_span.y >> 27u;
        let span_y = raw_span.y & 0x07FFFFFFu;
        let pid = raw_span.x + lid;
        if (lid < (span_y - raw_span.x) && pid < cull_params.particle_count) {
            let base_r = uniforms.half_size;
            let radius = select(max(0.45, base_r * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
            let submerge = smoothstep(0.26, 0.52, cam_water.x);
            let near_cull = mix(0.5, 2.8, submerge);
            let fx = uniforms.projection_matrix[0][0];
            let fy = uniforms.projection_matrix[1][1];
            let half_hiz = f32(hiz_params.w) * uniforms.texel_size.x < 0.75;
            let wf = select(f32(hiz_params.w), 0.5 / uniforms.texel_size.x, half_hiz);
            let hf = select(f32(hiz_params.h), 0.5 / uniforms.texel_size.y, half_hiz);
            let edge_lo = select(0.52, 0.77, half_hiz);
            let edge_hi = select(0.48, 0.23, half_hiz);
            let raw = particles[pid];
            let pos_sim = unpackPos(raw);
            let spd8 = min(raw.y >> 23u, 255u);
            let vp = (uniforms.view_matrix * vec4f(pos_sim + vec3f(0.0, 0.0, uniforms.render_z_offset), 1.0)).xyz;
            let d = -vp.z;
            if (d > near_cull && d - radius <= 50000.0) {
                let inv_d = 1.0 / d;
                let nx = fx * vp.x * inv_d;
                let ny = fy * vp.y * inv_d;
                let rx = abs(fx) * radius * inv_d;
                let ry = abs(fy) * radius * inv_d;
                if (nx + rx >= -1.0 && nx - rx <= 1.0 && ny + ry >= -1.0 && ny - ry <= 1.0 && !(submerge > 0.35 && is_submerged_interior(pos_sim))) {
                    keep = true;
                    if (d <= radius + 0.2) {
                        packed = vec4<u32>(pid | (bucket << 25u), spd8, 0u, 0u);
                    } else {
                        let cx = (nx * 0.5 + 0.5) * wf;
                        let cy = (ny * 0.5 + 0.5) * hf;
                        let rx_px = rx * wf * 0.5;
                        let ry_px = ry * hf * 0.5;
                        var px0 = max(0, i32(ceil(cx - rx_px - edge_lo)));
                        var px1 = min(i32(hiz_params.w) - 1, i32(floor(cx + rx_px - edge_hi)));
                        var py0 = max(0, i32(ceil(cy - ry_px - edge_lo)));
                        var py1 = min(i32(hiz_params.h) - 1, i32(floor(cy + ry_px - edge_hi)));
                        if (px0 > px1 || py0 > py1) {
                            keep = false;
                        } else {
                            let front_key = depth_key(max(0.01, (d - 0.01) - radius));
                            let cx0 = u32(px0) >> 2u;
                            let cx1 = u32(px1) >> 2u;
                            let cy0 = u32(py0) >> 2u;
                            let cy1 = u32(py1) >> 2u;
                            let sx0 = cx0 >> 2u;
                            let sx1 = cx1 >> 2u;
                            let sy0 = cy0 >> 2u;
                            let sy1 = cy1 >> 2u;
                            var occ = false;
                            if ((sx1 - sx0) >= 2u || (sy1 - sy0) >= 2u) {
                                let m_off = hiz_params.off_mega;
                                let mw = hiz_params.mega_w;
                                occ = true;
                                for (var my = sy0 >> 2u; my <= (sy1 >> 2u); my++) {
                                    let mrow = m_off + my * mw;
                                    for (var mx = sx0 >> 2u; mx <= (sx1 >> 2u); mx++) {
                                        if (hiz[mrow + mx] <= front_key) { occ = false; break; }
                                    }
                                    if (!occ) { break; }
                                }
                            }
                            if (!occ && (sx1 - sx0) <= 1u && (sy1 - sy0) <= 1u) {
                                let srow0 = hiz_params.off_super + sy0 * hiz_params.super_w;
                                if (sx0 == sx1 && sy0 == sy1) {
                                    occ = hiz[srow0 + sx0] > front_key;
                                } else {
                                    let srow1 = srow0 + select(0u, hiz_params.super_w, sy1 != sy0);
                                    occ = !(hiz[srow0 + sx0] <= front_key || ((sx1 != sx0) && hiz[srow0 + sx1] <= front_key) || ((sy1 != sy0) && hiz[srow1 + sx0] <= front_key) || ((sx1 != sx0 && sy1 != sy0) && hiz[srow1 + sx1] <= front_key));
                                }
                            } else if (!occ && (sx1 - sx0) <= 8u && (sy1 - sy0) <= 8u) {
                                let sw = hiz_params.super_w;
                                occ = true;
                                for (var sy = sy0; sy <= sy1; sy++) {
                                    let srow = hiz_params.off_super + sy * sw;
                                    for (var sx = sx0; sx <= sx1; sx++) {
                                        if (hiz[srow + sx] <= front_key) { occ = false; break; }
                                    }
                                    if (!occ) { break; }
                                }
                            }
                            if (!occ) {
                                let dx_c = cx1 - cx0;
                                let dy_c = cy1 - cy0;
                                let cw = hiz_params.coarse_w;
                                let c_off = hiz_params.off_coarse;
                                if (dx_c == 0u && dy_c == 0u) {
                                    occ = hiz[c_off + cy0 * cw + cx0] > front_key;
                                } else if (dx_c <= 1u && dy_c <= 1u) {
                                    let r0 = c_off + cy0 * cw;
                                    let r1 = r0 + select(0u, cw, dy_c != 0u);
                                    let o00 = hiz[r0 + cx0] <= front_key;
                                    let o10 = (dx_c != 0u) && hiz[r0 + cx1] <= front_key;
                                    let o01 = (dy_c != 0u) && hiz[r1 + cx0] <= front_key;
                                    let o11 = (dx_c != 0u && dy_c != 0u) && hiz[r1 + cx1] <= front_key;
                                    if (!(o00 || o10 || o01 || o11)) {
                                        occ = true;
                                    } else {
                                        px0 = max(px0, i32(select(cx1, cx0, o00 || o01) << 2u));
                                        px1 = min(px1, i32((select(cx0, cx1, o10 || o11) << 2u) + 3u));
                                        py0 = max(py0, i32(select(cy1, cy0, o00 || o10) << 2u));
                                        py1 = min(py1, i32((select(cy0, cy1, o01 || o11) << 2u) + 3u));
                                    }
                                } else if (dx_c <= 8u && dy_c <= 8u) {
                                    occ = true;
                                    for (var cy_i = cy0; cy_i <= cy1; cy_i++) {
                                        let crow = c_off + cy_i * cw;
                                        for (var cx_i = cx0; cx_i <= cx1; cx_i++) {
                                            if (hiz[crow + cx_i] <= front_key) { occ = false; break; }
                                        }
                                        if (!occ) { break; }
                                    }
                                }
                            }
                            if (occ || px0 > px1 || py0 > py1) {
                                keep = false;
                            } else if ((px1 - px0) <= 24 && (py1 - py0) <= 24 && rx_px <= 14.0 && ry_px <= 14.0) {
                                let dw = u32(px1 - px0);
                                let dh = u32(py1 - py0);
                                let cx_q15 = u32(clamp(floor((cx - f32(px0) + 16.0) * 1024.0 + 0.5), 0.0, 32767.0));
                                let cy_q15 = u32(clamp(floor((cy - f32(py0) + 16.0) * 1024.0 + 0.5), 0.0, 32767.0));
                                let d_u24 = (bitcast<u32>(d) >> 7u) & 0x00FFFFFFu;
                                packed = vec4<u32>(
                                    pid | 0x01000000u | (bucket << 25u),
                                    u32(px0) | (u32(py0) << 12u) | (dw << 24u) | ((dh & 7u) << 29u),
                                    d_u24 | (spd8 << 24u),
                                    cx_q15 | (cy_q15 << 15u) | ((dh >> 3u) << 30u),
                                );
                            } else {
                                packed = vec4<u32>(pid | (bucket << 25u), spd8, 0u, 0u);
                            }
                        }
                    }
                }
            }
        }
    }
    let m = subgroupBallot(keep).x;
    let sg_cnt = countOneBits(m);
    let sg_rank = countOneBits(m & ((1u << sg_lid) - 1u));
    let is_elect = subgroupElect();
    var sg_base = 0u;
    if (is_elect && sg_cnt > 0u) {
        sg_base = atomicAdd(&cand_count[0], sg_cnt);
    }
    let base = subgroupBroadcastFirst(sg_base);
    let slot = base + sg_rank;
    if (keep && slot < arrayLength(&cand_data)) {
        cand_data[slot] = packed;
    }
}

@compute @workgroup_size(128)
fn prepare_fine(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid_v: vec3<u32>, @builtin(subgroup_invocation_id) sg_lid: u32) {
    let idx = (wg.x + wg.y * 32768u) * 128u + lid_v.x;
    let n_cand = min(atomicLoad(&cand_count[0]), arrayLength(&cand_data));
    var is_visible = false;
    var emit_pid = 0u;
    var bucket = 0u;
    var spd8 = 0u;
    var rect = 0x00FC0FC0u;
    if (idx < n_cand) {
        let cd = cand_data[idx];
        let base_r = uniforms.half_size;
        let radius = select(max(0.45, base_r * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
        let fx = uniforms.projection_matrix[0][0];
        let fy = uniforms.projection_matrix[1][1];
        let half_hiz = f32(hiz_params.w) * uniforms.texel_size.x < 0.75;
        let wf = select(f32(hiz_params.w), 0.5 / uniforms.texel_size.x, half_hiz);
        let hf = select(f32(hiz_params.h), 0.5 / uniforms.texel_size.y, half_hiz);
        let f2_pad = select(0.52, 0.77, half_hiz);
        let f2_lo = select(1.5, 1.75, half_hiz);
        let f2_hi = select(0.5, 0.25, half_hiz);
        let near_pad = select(0.02, 0.27, half_hiz);
        let span_pad = select(0.025, 0.275, half_hiz);
        let rect_lo = select(-RECT_PAD_PX, 0.1875, half_hiz);
        let rect_hi = select(1.0 + RECT_PAD_PX, 0.8125, half_hiz);
        let gen_base = hiz_params.gen_base;
        var do_fine = false;
        var px0 = 0; var px1 = 0; var py0 = 0; var py1 = 0;
        var cx = 0.0; var cy = 0.0; var rx_px = 0.0; var ry_px = 0.0; var d_m01 = 0.0; var front_key = 0u;
        is_visible = true;
        emit_pid = cd.x & 0x00FFFFFFu;
        bucket = (cd.x >> 25u) & 15u;
        if ((cd.x & 0x01000000u) != 0u) {
            do_fine = true;
            px0 = i32(cd.y & 0xFFFu);
            py0 = i32((cd.y >> 12u) & 0xFFFu);
            px1 = px0 + i32((cd.y >> 24u) & 31u);
            py1 = py0 + i32(((cd.y >> 29u) & 7u) | ((cd.w >> 30u) << 3u));
            let d = bitcast<f32>((cd.z & 0x00FFFFFFu) << 7u);
            spd8 = cd.z >> 24u;
            cx = f32(cd.w & 0x7FFFu) * (1.0 / 1024.0) + f32(px0) - 16.0;
            cy = f32((cd.w >> 15u) & 0x7FFFu) * (1.0 / 1024.0) + f32(py0) - 16.0;
            let inv_d = 1.0 / d;
            rx_px = abs(fx) * radius * inv_d * wf * 0.5;
            ry_px = abs(fy) * radius * inv_d * hf * 0.5;
            d_m01 = d - 0.01;
            front_key = depth_key(max(0.01, d_m01 - radius));
        } else {
            spd8 = cd.y;
        }
        if (do_fine) {
            let inv_rx = 1.0 / max(rx_px, 1e-4);
            let inv_ry = 1.0 / max(ry_px, 1e-4);
            var fmin2_open = true;
            {
                let f2_off = hiz_params.off_fmin2; let f2w = hiz_params.fmin2_w;
                let f2x0 = px0 >> 1u; let f2x1 = px1 >> 1u;
                let f2y0 = py0 >> 1u; let f2y1 = py1 >> 1u;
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
                    var bx2_0 = i32(hiz_params.w); var bx2_1 = -1; var by2_0 = i32(hiz_params.h); var by2_1 = -1;
                    for (var fy2 = f2y0; fy2 <= f2y1; fy2++) {
                        let dy_f2 = max(0.0, abs(f32(fy2 << 1u) + 1.0 - cy) - f2_pad) * inv_ry;
                        let dy2 = dy_f2 * dy_f2;
                        if (dy2 >= 1.0) { continue; }
                        let x_span = (1.0 - dy2 * (0.5 + dy2 * (0.125 + 0.0625 * dy2))) * rx_px + 0.025;
                        let rx2_0 = max(f2x0, i32(ceil((cx - x_span - f2_lo) * 0.5)));
                        let rx2_1 = min(f2x1, i32(floor((cx + x_span - f2_hi) * 0.5)));
                        let brow = f2_off + u32(fy2) * f2w;
                        for (var fx2 = rx2_0; fx2 <= rx2_1; fx2++) {
                            if (hiz[brow + u32(fx2)] <= front_key) {
                                bx2_0 = min(bx2_0, fx2); bx2_1 = max(bx2_1, fx2);
                                by2_0 = min(by2_0, fy2); by2_1 = fy2; fx2 = bx2_1;
                            }
                        }
                    }
                    if (bx2_1 < 0) { fmin2_open = false; }
                    else {
                        px0 = max(px0, bx2_0 << 1u); px1 = min(px1, (bx2_1 << 1u) + 1);
                        py0 = max(py0, by2_0 << 1u); py1 = min(py1, (by2_1 << 1u) + 1);
                    }
                }
            }
            if (!fmin2_open || px0 > px1 || py0 > py1) {
                is_visible = false;
            } else {
                let pw = hiz_params.pad_w;
                var ox0 = i32(hiz_params.w); var ox1 = -1; var oy0 = i32(hiz_params.h); var oy1 = -1;
                for (var py = py0; py <= py1; py++) {
                    let dy_near = max(0.0, abs(f32(py) + 0.5 - cy) - near_pad) * inv_ry;
                    let dy2 = dy_near * dy_near;
                    if (dy2 >= 1.0) { continue; }
                    let x_span = (1.0 - dy2 * (0.5 + dy2 * (0.125 + 0.0625 * dy2))) * rx_px + span_pad;
                    let rx0 = max(px0, i32(ceil(cx - x_span - 0.5)));
                    let rx1 = min(px1, i32(floor(cx + x_span - 0.5)));
                    let row = u32(py) * pw;
                    for (var px = rx0; px <= rx1; px++) {
                        let dx_near = max(0.0, abs(f32(px) + 0.5 - cx) - near_pad) * inv_rx;
                        let r2_near = dx_near * dx_near + dy2;
                        if (r2_near >= 1.0) { continue; }
                        let c = hiz[row + u32(px)];
                        if (c > gen_base && c > front_key) { continue; }
                        ox0 = min(ox0, px); ox1 = max(ox1, px); oy0 = min(oy0, py); oy1 = py; px = ox1;
                    }
                }
                if (ox1 < 0) {
                    is_visible = false;
                } else if (rx_px >= 1e-4 && ry_px >= 1e-4) {
                    let c0 = vec2f(cx, cy); let sc = vec2f(inv_rx, inv_ry);
                    let lo = clamp((vec2f(f32(ox0), f32(oy0)) + rect_lo - c0) * sc, vec2f(-1.0), vec2f(1.0));
                    let hi = clamp((vec2f(f32(ox1), f32(oy1)) + rect_hi - c0) * sc, vec2f(-1.0), vec2f(1.0));
                    let ql6 = vec2u(clamp(floor((lo + 1.0) * 31.5 - 0.05), vec2f(0.0), vec2f(63.0)));
                    let qh6 = vec2u(clamp(ceil((hi + 1.0) * 31.5 + 0.05), vec2f(0.0), vec2f(63.0)));
                    rect = ql6.x | (qh6.x << 6u) | (ql6.y << 12u) | (qh6.y << 18u);
                }
            }
        }
    }
    let m = subgroupBallot(is_visible).x;
    let sg_cnt = countOneBits(m);
    let sg_rank = countOneBits(m & ((1u << sg_lid) - 1u));
    let b_first = subgroupMin(select(0xFFFFFFFFu, bucket, is_visible));
    let same_b = subgroupAll(!is_visible || bucket == b_first);
    let v_word = emit_pid >> 5u;
    let v_bit = 1u << (emit_pid & 31u);
    let vw0 = subgroupMin(select(0xFFFFFFFFu, v_word, is_visible));
    let vm0 = is_visible && (v_word == vw0);
    let vo0 = subgroupOr(select(0u, v_bit, vm0));
    let vrem = is_visible && !vm0;
    let vw1 = subgroupMin(select(0xFFFFFFFFu, v_word, vrem));
    let vm1 = vrem && (v_word == vw1);
    let vo1 = subgroupOr(select(0u, v_bit, vm1));
    let is_elect = subgroupElect();
    var sg_base = 0u;
    if (is_elect) {
        if (vw0 != 0xFFFFFFFFu) { atomicOr(&vis_bits[vw0], vo0); }
        if (vw1 != 0xFFFFFFFFu) { atomicOr(&vis_bits[vw1], vo1); }
        if (same_b && sg_cnt > 0u) {
            sg_base = atomicAdd(&bucket_args[b_first * 4u + 1u], sg_cnt) + atomicLoad(&bucket_args[b_first * 4u + 3u]);
        }
    }
    if (vrem && !vm1) {
        atomicOr(&vis_bits[v_word], v_bit);
    }
    let base = subgroupBroadcastFirst(sg_base);
    if (is_visible) {
        var slot = base + sg_rank;
        if (!same_b) {
            slot = atomicAdd(&bucket_args[bucket * 4u + 1u], 1u) + atomicLoad(&bucket_args[bucket * 4u + 3u]);
        }
        visible[slot] = VisibleInstance(emit_pid, rect | (spd8 << 24u));
    }
}
