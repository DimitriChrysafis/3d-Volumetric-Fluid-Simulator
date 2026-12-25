struct CullParams {
    particle_count: u32,
    vis_ctrl: u32,
}


@group(0) @binding(0) var<storage, read> particles: array<vec2<u32>>;
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(2) var<uniform> cull_params: CullParams;
@group(0) @binding(3) var<storage, read_write> hiz: array<atomic<u32>>;
@group(0) @binding(7) var<uniform> cam_water: vec4f;
@group(0) @binding(8) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(9) var<uniform> hiz_params: HiZParams;
@group(0) @binding(10) var<storage, read> vis_bits: array<u32>;
@group(0) @binding(11) var<storage, read> static_cover: array<u32>;

fn depth_key(dist: f32) -> u32 {
    return hiz_params.gen_base | ((0x7f800000u - bitcast<u32>(dist)) >> 7u);
}

fn mark_mega(mx: u32, my: u32, gb: u32) {
    let off_touched = hiz_params.off_fmin2 + hiz_params.fmin2_w * (hiz_params.pad_h >> 1u);
    let idx = off_touched + my * hiz_params.mega_w + mx;
    if (atomicLoad(&hiz[idx]) != gb) {
        atomicStore(&hiz[idx], gb);
    }
}

// Camera-aware F2B traversal over B6-sorted particles (X > Y > Z priority)
fn f2b_reversed() -> bool {
    let v02 = uniforms.view_matrix[0][2];
    let v12 = uniforms.view_matrix[1][2];
    return select(
        select(uniforms.view_matrix[2][2] > 0.0, v12 > 0.0, abs(v12) >= 0.15),
        v02 > 0.0,
        abs(v02) >= 0.15,
    );
}

var<workgroup> wg_w: array<u32, 32>;
var<workgroup> wg_any: atomic<u32>;
var<workgroup> wg_cnt: atomic<u32>;
var<workgroup> wg_pids: array<u32, 1024>;

fn mark_particle(pid: u32) {
    let pw = hiz_params.pad_w;
    let cw = hiz_params.coarse_w;
    let c_off = hiz_params.off_coarse;

    let is_fluid = uniforms.fluid_style != 0u;
    let base_r = uniforms.half_size;
    let fluid_r = select(max(0.45, base_r * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
    let radius = select(base_r, fluid_r, is_fluid);
    let p_sim = unpackPos(particles[pid]);
    let real_position = p_sim + vec3f(0.0, 0.0, uniforms.render_z_offset);
    let view_pos = (uniforms.view_matrix * vec4f(real_position, 1.0)).xyz;
    let d = -view_pos.z;

    let submerge = select(0.0, smoothstep(0.26, 0.52, cam_water.x), is_fluid);
    let min_d = max(radius + 0.2, mix(0.5, 2.8, submerge));
    if (!(d > min_d && d < 50000.0)) { return; }

    let fx = uniforms.projection_matrix[0][0];
    let fy = uniforms.projection_matrix[1][1];
    let abs_fx_r = abs(fx) * radius;
    let abs_fy_r = abs(fy) * radius;
    if (!(abs(fx * view_pos.x) <= d + abs_fx_r && abs(fy * view_pos.y) <= d + abs_fy_r)) { return; }
    if (submerge > 0.35 && is_submerged_interior(p_sim)) { return; }

    let inv_d = 1.0 / d;
    let nx = fx * view_pos.x * inv_d;
    let ny = fy * view_pos.y * inv_d;
    let rx = abs_fx_r * inv_d;
    let ry = abs_fy_r * inv_d;

    let half_hiz = f32(hiz_params.w) * uniforms.texel_size.x < 0.75;
    let wf = select(f32(hiz_params.w), 0.5 / uniforms.texel_size.x, half_hiz);
    let hf = select(f32(hiz_params.h), 0.5 / uniforms.texel_size.y, half_hiz);
    let hiz_pad = select(0.02, 0.26, half_hiz);
    let max_hx = i32(select(hiz_params.w, u32(floor(wf)), half_hiz)) - 1;
    let max_hy = i32(select(hiz_params.h, u32(floor(hf)), half_hiz)) - 1;
    let rx_px = rx * wf * 0.5;
    let ry_px = ry * hf * 0.5;
    let min_r = min(rx_px, ry_px);
    if (half_hiz && min_r <= 0.26) { return; }
    let cx = (nx * 0.5 + 0.5) * wf;
    let cy = (ny * 0.5 + 0.5) * hf;
    let max_key = select(depth_key(max(0.501, d - radius * 0.99)), depth_key(max(0.501, d - radius) + 0.01), is_fluid);
    let px_i = i32(floor(cx));
    let py_i = i32(floor(cy));

    if (min_r < select(12.0, 6.0, half_hiz) && px_i >= 0 && px_i <= max_hx && py_i >= 0 && py_i <= max_hy) {
        let sc = static_cover[u32(py_i >> 1u) * hiz_params.fmin2_w + u32(px_i >> 1u)];
        if (sc != 0u && (hiz_params.gen_base | sc) >= max_key) { return; }
    }

    if (min_r < 0.50) {
        if (px_i >= 0 && px_i <= max_hx && py_i >= 0 && py_i <= max_hy) {
            let dx = (abs(f32(px_i) + 0.5 - cx) + hiz_pad) / max(rx_px, 1e-4);
            let dy = (abs(f32(py_i) + 0.5 - cy) + hiz_pad) / max(ry_px, 1e-4);
            let r2 = dx * dx + dy * dy;
            if (r2 < 0.985) {
                let idx = u32(py_i) * pw + u32(px_i);
                let cur = atomicLoad(&hiz[idx]);
                if (cur < max_key) {
                    var key = max_key;
                    if (!is_fluid) {
                        key = depth_key(max(0.501, d - radius * sqrt(1.0 - r2) * 0.99));
                    }
                    if (cur < key) {
                        atomicMax(&hiz[idx], key);
                        mark_mega(u32(px_i) >> 6u, u32(py_i) >> 6u, hiz_params.gen_base);
                    }
                }
            }
        }
        return;
    }

    if (min_r >= 4.0) {
        var scale = 0.25;
        var tw = cw;
        var th = hiz_params.coarse_h;
        var t_off = c_off;
        var m_shift = 4u;
        if (min_r >= 96.0) {
            scale = 0.015625;
            tw = hiz_params.mega_w;
            th = hiz_params.mega_h;
            t_off = hiz_params.off_mega;
            m_shift = 0u;
        } else if (min_r >= 24.0) {
            scale = 0.0625;
            tw = hiz_params.super_w;
            th = hiz_params.super_h;
            t_off = hiz_params.off_super;
            m_shift = 2u;
        }
        let u = cx * scale;
        let v = cy * scale;
        let tr_x = rx_px * scale;
        let tr_y = ry_px * scale;
        let tx_c = u32(clamp(i32(floor(u)), 0, i32(tw) - 1));
        let ty_c = u32(clamp(i32(floor(v)), 0, i32(th) - 1));
        if (atomicLoad(&hiz[t_off + ty_c * tw + tx_c]) >= max_key) { return; }
        if (min_r >= 10.0) {
            if (min_r < 24.0) {
                if (atomicLoad(&hiz[hiz_params.off_super + (ty_c >> 2u) * hiz_params.super_w + (tx_c >> 2u)]) >= max_key) { return; }
                if (atomicLoad(&hiz[hiz_params.off_mega + (ty_c >> 4u) * hiz_params.mega_w + (tx_c >> 4u)]) >= max_key) { return; }
            } else if (min_r < 96.0) {
                if (atomicLoad(&hiz[hiz_params.off_mega + (ty_c >> 2u) * hiz_params.mega_w + (tx_c >> 2u)]) >= max_key) { return; }
            }
        }
        let x0 = max(0, i32(ceil(u - tr_x)));
        let x1 = min(i32(tw) - 1, i32(floor(u + tr_x)) - 1);
        let y0 = max(0, i32(ceil(v - tr_y)));
        let y1 = min(i32(th) - 1, i32(floor(v + tr_y)) - 1);
        if (x0 <= x1 && y0 <= y1) {
            let inv_try = 1.0 / tr_y;
            var wx0 = tw;
            var wx1 = 0u;
            var wy0 = th;
            var wy1 = 0u;
            if (is_fluid) {
                for (var ty = y0; ty <= y1; ty++) {
                    let dy_far = (abs(f32(ty) + 0.5 - v) + 0.5) * inv_try;
                    let dy2 = dy_far * dy_far;
                    if (dy2 >= 0.959) { continue; }
                    let x_span = sqrt(0.959 - dy2) * tr_x - 0.5;
                    if (x_span <= 0.0) { continue; }
                    let rx0 = max(x0, i32(ceil(u - x_span - 0.5)));
                    let rx1 = min(x1, i32(floor(u + x_span - 0.5)));
                    let row = t_off + u32(ty) * tw;
                    for (var tx = rx0; tx <= rx1; tx++) {
                        let idx = row + u32(tx);
                        if (atomicLoad(&hiz[idx]) < max_key) {
                            atomicMax(&hiz[idx], max_key);
                            wx0 = min(wx0, u32(tx));
                            wx1 = max(wx1, u32(tx));
                            wy0 = min(wy0, u32(ty));
                            wy1 = max(wy1, u32(ty));
                        }
                    }
                }
            } else {
                let inv_trx = 1.0 / tr_x;
                for (var ty = y0; ty <= y1; ty++) {
                    let dy_far = (abs(f32(ty) + 0.5 - v) + 0.5) * inv_try;
                    let dy2 = dy_far * dy_far;
                    if (dy2 >= 0.96) { continue; }
                    let x_span = sqrt(0.96 - dy2) * tr_x - 0.5;
                    if (x_span <= 0.0) { continue; }
                    let rx0 = max(x0, i32(ceil(u - x_span - 0.5)));
                    let rx1 = min(x1, i32(floor(u + x_span - 0.5)));
                    let row = t_off + u32(ty) * tw;
                    for (var tx = rx0; tx <= rx1; tx++) {
                        let dx_far = (abs(f32(tx) + 0.5 - u) + 0.5) * inv_trx;
                        let r2_far = dx_far * dx_far + dy2;
                        if (r2_far >= 0.96) { continue; }
                        let idx = row + u32(tx);
                        let cur = atomicLoad(&hiz[idx]);
                        if (cur < max_key) {
                            let key = depth_key(max(0.501, d - radius * sqrt(1.0 - r2_far) * 0.98));
                            if (cur < key) {
                                atomicMax(&hiz[idx], key);
                                wx0 = min(wx0, u32(tx));
                                wx1 = max(wx1, u32(tx));
                                wy0 = min(wy0, u32(ty));
                                wy1 = max(wy1, u32(ty));
                            }
                        }
                    }
                }
            }
            if (wx0 <= wx1) {
                let gb = hiz_params.gen_base;
                let my0 = wy0 >> m_shift;
                let my1 = wy1 >> m_shift;
                let mx0 = wx0 >> m_shift;
                let mx1 = wx1 >> m_shift;
                for (var my = my0; my <= my1; my++) {
                    for (var mx = mx0; mx <= mx1; mx++) {
                        mark_mega(mx, my, gb);
                    }
                }
            }
        }
        if (min_r >= select(10.0, 6.0, is_fluid)) { return; }
    }

    let px0 = max(0, max(i32(ceil(cx - rx_px - 0.52)), px_i - 8));
    let px1 = min(max_hx, min(i32(floor(cx + rx_px - 0.48)), px_i + 8));
    let py0 = max(0, max(i32(ceil(cy - ry_px - 0.52)), py_i - 8));
    let py1 = min(max_hy, min(i32(floor(cy + ry_px - 0.48)), py_i + 8));
    if (px0 > px1 || py0 > py1) { return; }
    let ccx = clamp(px_i, px0, px1);
    let ccy = clamp(py_i, py0, py1);
    if (atomicLoad(&hiz[u32(ccy) * pw + u32(ccx)]) >= max_key) { return; }

    var wrote = false;
    if (is_fluid) {
        let inv_ry = 1.0 / ry_px;
        for (var py = py0; py <= py1; py++) {
            let dy_far = (abs(f32(py) + 0.5 - cy) + hiz_pad) * inv_ry;
            let dy2 = dy_far * dy_far;
            if (dy2 >= 0.984) { continue; }
            let x_span = sqrt(0.984 - dy2) * rx_px - hiz_pad;
            if (x_span <= 0.0) { continue; }
            let rx0 = max(px0, i32(ceil(cx - x_span - 0.5)));
            let rx1 = min(px1, i32(floor(cx + x_span - 0.5)));
            let row = u32(py) * pw;
            for (var px = rx0; px <= rx1; px++) {
                let idx = row + u32(px);
                if (atomicLoad(&hiz[idx]) < max_key) {
                    atomicMax(&hiz[idx], max_key);
                    wrote = true;
                }
            }
        }
    } else {
        let inv_rx = 1.0 / rx_px;
        let inv_ry = 1.0 / ry_px;
        for (var py = py0; py <= py1; py++) {
            let dy_far = (abs(f32(py) + 0.5 - cy) + hiz_pad) * inv_ry;
            let dy2 = dy_far * dy_far;
            if (dy2 >= 0.985) { continue; }
            let x_span = sqrt(0.985 - dy2) * rx_px - hiz_pad;
            if (x_span <= 0.0) { continue; }
            let rx0 = max(px0, i32(ceil(cx - x_span - 0.5)));
            let rx1 = min(px1, i32(floor(cx + x_span - 0.5)));
            let row = u32(py) * pw;
            for (var px = rx0; px <= rx1; px++) {
                let dx_far = (abs(f32(px) + 0.5 - cx) + hiz_pad) * inv_rx;
                let r2_far = dx_far * dx_far + dy2;
                if (r2_far >= 0.985) { continue; }
                let idx = row + u32(px);
                let cur = atomicLoad(&hiz[idx]);
                if (cur < max_key) {
                    let key = depth_key(max(0.501, d - radius * sqrt(1.0 - r2_far) * 0.99));
                    if (cur < key) {
                        atomicMax(&hiz[idx], key);
                        wrote = true;
                    }
                }
            }
        }
    }
    if (wrote) {
        let gb = hiz_params.gen_base;
        let mx0 = u32(px0) >> 6u;
        let mx1 = u32(px1) >> 6u;
        let my0 = u32(py0) >> 6u;
        let my1 = u32(py1) >> 6u;
        for (var my = my0; my <= my1; my++) {
            for (var mx = mx0; mx <= mx1; mx++) {
                mark_mega(mx, my, gb);
            }
        }
    }
}

@compute @workgroup_size(256)
fn mark_bins(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let n_p = cull_params.particle_count;
    let n_blocks = (n_p + 1023u) >> 10u;
    let blk_lin = wg.x + wg.y * 32768u;
    if (blk_lin >= n_blocks) { return; }
    let lid = lid_v.x;
    let rev = f2b_reversed();
    let blk = select(blk_lin, n_blocks - 1u - blk_lin, rev);
    let base_pid = blk << 10u;

    if ((cull_params.vis_ctrl & 1u) == 0u) {
        let num_words = (n_p + 31u) >> 5u;
        let w0 = blk << 5u;
        if (lid < 32u) {
            let wi = w0 + lid;
            var w = 0u;
            if (wi < num_words) { w = vis_bits[wi]; }
            wg_w[lid] = w;
            if (w != 0u) { atomicStore(&wg_any, 1u); }
        }
        workgroupBarrier();
        let steps = select(0u, 4u, atomicLoad(&wg_any) != 0u);
        for (var k = 0u; k < steps; k++) {
            let off = k * 256u + lid;
            let loc = select(off, 1023u - off, rev);
            let pid = base_pid + loc;
            if (pid < n_p && ((wg_w[loc >> 5u] >> (loc & 31u)) & 1u) != 0u) {
                let s = atomicAdd(&wg_cnt, 1u);
                wg_pids[s] = pid;
            }
        }
        workgroupBarrier();
        let n_vis = atomicLoad(&wg_cnt);
        for (var i = lid; i < n_vis; i += 256u) {
            mark_particle(wg_pids[i]);
        }
    } else {
        for (var k = 0u; k < 4u; k++) {
            let off = k * 256u + lid;
            let loc = select(off, 1023u - off, rev);
            let pid = base_pid + loc;
            if (pid < n_p) {
                mark_particle(pid);
            }
        }
    }
}

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: /*F16_UV_T*/vec2f/*END_F16_UV_T*/,
    @location(1) @interpolate(flat) color_rim: /*F16_COLOR_T*/vec4f/*END_F16_COLOR_T*/,
}

const QUAD_CORNERS = array<vec2f, 4>(
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0),
    vec2f(-1.0,  1.0),
);

const L1_S = 0.46188022;
const L2_X = -0.16329932;
const L2_Y = 0.32659863;
const L3_Y = -0.26832816;
const L3_Z = 0.13416408;

fn value_to_color(value: f32) -> vec3<f32> {
    let col0 = vec3f(0.05, 0.0, 0.15);
    let col1 = vec3f(0.4, 0.1, 0.6);
    let col2 = vec3f(0.8, 0.2, 0.9);
    let col3 = vec3f(1.0, 0.4, 0.2);
    let col4 = vec3f(1.0, 0.9, 0.1);
    let col5 = vec3f(1.0, 0.0, 0.0);

    var base_color: vec3f;
    if (value < 0.15) {
        base_color = mix(col0, col1, value * 6.6666667);
    } else if (value < 0.35) {
        base_color = mix(col1, col2, (value - 0.15) * 5.0);
    } else if (value < 0.55) {
        base_color = mix(col2, col3, (value - 0.35) * 5.0);
    } else if (value < 0.8) {
        base_color = mix(col3, col4, (value - 0.55) * 4.0);
    } else {
        base_color = mix(col4, col5, (value - 0.8) * 5.0);
    }

    if (value > 0.7) {
        let shimmer = sin(value * 20.0) * 0.1;
        let intensity = min((value - 0.7) * 3.3333333, 1.5);
        let s = shimmer * intensity;
        base_color += vec3f(s, s * 0.5, s * 0.2);
    }

    return base_color;
}

// rect (unorm8x4 x0, x1, y0, y1) clips the quad to the open Hi-Z tiles found by prepare (0xFF00FF00 = full quad)
@vertex
fn vs(
    @builtin(vertex_index) vertex_index: u32,
    @location(0) raw: vec2<u32>,
    @location(1) rect: vec4f,
) -> VertexOutput {
    let world_pos = unpackPos(raw) + vec3f(0.0, 0.0, uniforms.render_z_offset);
    let view_position = (uniforms.view_matrix * vec4f(world_pos, 1.0)).xyz;
    let k = QUAD_CORNERS[vertex_index];
    let b = rect * 2.0 - 1.0;
    let c = select(b.xz, b.yw, k > vec2f(0.0));
    var out_position = vec4f(0.0, 0.0, 2.0, 1.0);
    var rim_fade = 0.0;
    if (view_position.z < -0.5) {
        let p = uniforms.projection_matrix;
        let r = uniforms.half_size;
        let vz = view_position.z;
        let z_front = min(vz + r, -0.501);
        out_position = vec4f(p[0][0] * (view_position.x + c.x * r), p[1][1] * (view_position.y + c.y * r), (p[2][2] * z_front + p[3][2]) * (vz / z_front), -vz);
        if (uniforms.fluid_params.y > 0.0) {
            let px_r = abs(p[1][1]) * r / (-vz * uniforms.texel_size.y * 2.0);
            rim_fade = smoothstep(0.65, 1.8, px_r);
        }
    }
    let speed = f32(unpackSpeed9(raw)) * (1.0 / 89.25);
    let color_rim = unpack4x8unorm(pack4x8unorm(vec4f(value_to_color(clamp((speed - 0.45) * 0.32786885, 0.0, 1.0)), speed * 0.35)));
    return VertexOutput(
        out_position, /*F16_UV_OUT*/c/*END_F16_UV_OUT*/,
        /*F16_COLOR_OUT*/vec4f(color_rim.rgb * uniforms.fluid_params.x, color_rim.a * uniforms.fluid_params.y * rim_fade)/*END_F16_COLOR_OUT*/,
    );
}

@fragment
fn fs(input: VertexOutput) -> @location(0) vec4f {
    /*F16_FS_SHADE*/
    let normalxy = input.uv;
    let r2 = dot(normalxy, normalxy);
    if (!(r2 <= 1.0)) {
        discard;
    }
    let normalz = sqrt(1.0 - r2);

    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;
    let cm = ca - sa;
    let cp = ca + sa;
    let total_lighting = 0.4
        + max(0.0, normalxy.x * (L1_S * cm) + normalxy.y * L1_S + normalz * (L1_S * cp))
        + max(0.0, normalxy.x * (L2_X * cm) + normalxy.y * L2_Y + normalz * (L2_X * cp))
        + max(0.0, normalxy.y * L3_Y + normalz * L3_Z);

    let rim_base = 1.0 - normalz;
    let rim_lighting = rim_base * rim_base * input.color_rim.a;

    return vec4f(input.color_rim.rgb * total_lighting + vec3f(rim_lighting), 1.0);
    /*END_F16_FS_SHADE*/
}
