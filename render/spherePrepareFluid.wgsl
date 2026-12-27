enable subgroups;

// Two-stage Fluid prepare for 32-wide subgroups: prepare_coarse drops hidden splats against the coarse Hi-Z levels,
// prepare_fine scans the pixels of the survivors and writes the visible list. spherePrepare.wgsl is the one-pass version.

@group(0) @binding(0) var<storage, read> particles: array<vec2<u32>>;
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(2) var<uniform> cull_params: CullParams;
@group(0) @binding(3) var<storage, read> hiz: array<u32>;
@group(0) @binding(4) var<storage, read_write> visible: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> surviving: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> cand_data: array<vec4<u32>>;
@group(0) @binding(8) var<uniform> hiz_params: HiZParams;
@group(0) @binding(9) var<uniform> cam_water: vec4f;
@group(0) @binding(10) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(11) var<storage, read_write> vis_bits: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> cand_count: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read_write> bucket_args: array<atomic<u32>>;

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
            let radius = fluidSplatRadius(uniforms.half_size, uniforms.sphere_size);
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
            let spd8 = min(unpackSpeed9(raw), 255u);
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
                        let px0 = max(0, i32(ceil(cx - rx_px - edge_lo)));
                        let px1 = min(i32(hiz_params.w) - 1, i32(floor(cx + rx_px - edge_hi)));
                        let py0 = max(0, i32(ceil(cy - ry_px - edge_lo)));
                        let py1 = min(i32(hiz_params.h) - 1, i32(floor(cy + ry_px - edge_hi)));
                        if (px0 > px1 || py0 > py1) {
                            keep = false;
                        } else {
                            let front_key = depth_key(max(0.01, (d - 0.01) - radius));
                            let box = coarse_hiz_test(vec4<i32>(px0, py0, px1, py1), front_key);
                            if (box.x > box.z || box.y > box.w) {
                                keep = false;
                            } else if ((box.z - box.x) <= 24 && (box.w - box.y) <= 24 && rx_px <= 14.0 && ry_px <= 14.0) {
                                let dw = u32(box.z - box.x);
                                let dh = u32(box.w - box.y);
                                let cx_q15 = u32(clamp(floor((cx - f32(box.x) + 16.0) * 1024.0 + 0.5), 0.0, 32767.0));
                                let cy_q15 = u32(clamp(floor((cy - f32(box.y) + 16.0) * 1024.0 + 0.5), 0.0, 32767.0));
                                let d_u24 = (bitcast<u32>(d) >> 7u) & 0x00FFFFFFu;
                                packed = vec4<u32>(
                                    pid | 0x01000000u | (bucket << 25u),
                                    u32(box.x) | (u32(box.y) << 12u) | (dw << 24u) | ((dh & 7u) << 29u),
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
        is_visible = true;
        emit_pid = cd.x & 0x00FFFFFFu;
        bucket = (cd.x >> 25u) & 15u;
        if ((cd.x & 0x01000000u) != 0u) {
            let radius = fluidSplatRadius(uniforms.half_size, uniforms.sphere_size);
            let fx = uniforms.projection_matrix[0][0];
            let fy = uniforms.projection_matrix[1][1];
            let half_hiz = f32(hiz_params.w) * uniforms.texel_size.x < 0.75;
            let wf = select(f32(hiz_params.w), 0.5 / uniforms.texel_size.x, half_hiz);
            let hf = select(f32(hiz_params.h), 0.5 / uniforms.texel_size.y, half_hiz);
            let px0 = i32(cd.y & 0xFFFu);
            let py0 = i32((cd.y >> 12u) & 0xFFFu);
            let px1 = px0 + i32((cd.y >> 24u) & 31u);
            let py1 = py0 + i32(((cd.y >> 29u) & 7u) | ((cd.w >> 30u) << 3u));
            let d = bitcast<f32>((cd.z & 0x00FFFFFFu) << 7u);
            spd8 = cd.z >> 24u;
            let cx = f32(cd.w & 0x7FFFu) * (1.0 / 1024.0) + f32(px0) - 16.0;
            let cy = f32((cd.w >> 15u) & 0x7FFFu) * (1.0 / 1024.0) + f32(py0) - 16.0;
            let inv_d = 1.0 / d;
            let rx_px = abs(fx) * radius * inv_d * wf * 0.5;
            let ry_px = abs(fy) * radius * inv_d * hf * 0.5;
            let front_key = depth_key(max(0.01, (d - 0.01) - radius));
            let fine = fine_hiz_rect(vec4<i32>(px0, py0, px1, py1), cx, cy, rx_px, ry_px, front_key, half_hiz, true);
            is_visible = fine.x != 0u;
            rect = fine.y;
        } else {
            spd8 = cd.y;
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
        visible[slot] = vec2<u32>(emit_pid, rect | (spd8 << 24u));
    }
}
