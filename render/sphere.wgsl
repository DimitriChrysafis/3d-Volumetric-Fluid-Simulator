override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override submerge_thr: i32 = 943718;
override submerge_center_thr: i32 = 1468006;

struct BrickMass {
    map: array<i32, 35964>,
    bricks: array<u32, 24576>,
    hdr: array<u32, 4>,
    cells: array<i32>,
}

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

struct CullParams {
    particle_count: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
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

/*PACKED_PARTICLES_DECL*/
@group(0) @binding(0) var<storage, read> particles: array<vec2<u32>>;
/*END_PACKED_PARTICLES_DECL*/
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(2) var<uniform> cull_params: CullParams;
@group(0) @binding(3) var<storage, read_write> hiz: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> surviving: array<vec2<u32>>;
@group(0) @binding(7) var<uniform> cam_water: vec4f;
@group(0) @binding(8) var<storage, read> brick_mass: BrickMass;
@group(0) @binding(9) var<uniform> hiz_params: HiZParams;

/*PACKED_UNPACK_FNS*/
fn unpackQ(p: vec2<u32>) -> vec3<u32> {
    return vec3<u32>(
        p.x & 0x3FFFFu,
        (p.x >> 18u) | ((p.y & 15u) << 14u),
        (p.y >> 4u) & 0x7FFFFu
    );
}
fn unpackPos(p: vec2<u32>) -> vec3f {
    return vec3f(unpackQ(p)) * (1.0 / 1024.0);
}
/*END_PACKED_UNPACK_FNS*/

fn depth_key(dist: f32) -> u32 {
    return hiz_params.gen_base | ((0x7f800000u - bitcast<u32>(dist)) >> 7u);
}

fn load_mass(gx: i32, gy: i32, gz: i32) -> i32 {
    let bi = ((u32(gx) >> 3u) * blocks_y + (u32(gy) >> 3u)) * blocks_z + (u32(gz) >> 3u);
    let s1 = brick_mass.map[bi];
    if (s1 <= 0) { return 0; }
    let ci = ((u32(s1) - 1u) << 9u) | ((u32(gx) & 7u) << 6u) | ((u32(gy) & 7u) << 3u) | (u32(gz) & 7u);
    return brick_mass.cells[ci];
}

fn is_submerged_interior(pos_sim: vec3f) -> bool {
    let gc = vec3i(floor(pos_sim));
    if (gc.x < 1 || gc.x >= box_x - 1 || gc.y < 1 || gc.y >= box_y - 1 || gc.z < 1 || gc.z >= box_z - 1) {
        return false;
    }
    let thr = submerge_thr;
    return load_mass(gc.x, gc.y, gc.z) >= submerge_center_thr
        && load_mass(gc.x, gc.y + 1, gc.z) >= thr
        && load_mass(gc.x, gc.y, gc.z + 1) >= thr
        && load_mass(gc.x, gc.y, gc.z - 1) >= thr
        && load_mass(gc.x + 1, gc.y, gc.z) >= thr
        && load_mass(gc.x - 1, gc.y, gc.z) >= thr;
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

@compute @workgroup_size(256)
fn mark(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let idx_lin = (wg.x + wg.y * 32768u) * 256u + lid_v.x;
    let count = cull_params.particle_count;
    let alive = idx_lin < count;
    let pid = select(idx_lin, count - 1u - idx_lin, f2b_reversed());
    mark_particle(pid, alive);
}

// Same Hi-Z mark, only over the surviving sub-chunks from bin_pre_cull (2D indirect grid, one workgroup per sub-chunk)
@compute @workgroup_size(256)
fn mark_bins(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let n_chunks = surviving[0].x;
    let chunk_lin = wg.x + wg.y * 32768u;
    let rev = f2b_reversed();
    var pid = 0u;
    var alive = false;
    if (chunk_lin < n_chunks) {
        let span = surviving[1u + select(chunk_lin, n_chunks - 1u - chunk_lin, rev)];
        let cnt = span.y - span.x;
        pid = select(span.x + lid, span.y - 1u - lid, rev);
        alive = lid < cnt && pid < cull_params.particle_count;
    }
    mark_particle(pid, alive);
}

fn mark_particle(pid: u32, alive_in: bool) {
    var alive = alive_in;

    var d = 0.0;
    var radius = 0.0;
    var cx = 0.0;
    var cy = 0.0;
    var rx_px = 0.0;
    var ry_px = 0.0;
    var min_r = 0.0;
    var max_key = 0u;
    var px0 = 0;
    var px1 = -1;
    var py0 = 0;
    var py1 = -1;
    var center_idx = 0u;
    var has_fine = false;

    let pw = hiz_params.pad_w;
    let cw = hiz_params.coarse_w;
    let c_off = hiz_params.off_coarse;

    if (alive) {
        let base_r = uniforms.half_size;
        let fluid_r = select(max(0.45, base_r * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
        radius = select(base_r, fluid_r, uniforms.fluid_style != 0u);
        /*PACKED_MARK_POS*/let p_sim = unpackPos(particles[pid]);/*END_PACKED_MARK_POS*/
        let real_position = p_sim + vec3f(0.0, 0.0, uniforms.render_z_offset);
        let view_pos = (uniforms.view_matrix * vec4f(real_position, 1.0)).xyz;
        d = -view_pos.z;

        let submerge = select(0.0, smoothstep(0.26, 0.52, cam_water.x), uniforms.fluid_style != 0u);
        let min_d = max(radius + 0.2, mix(0.5, 2.8, submerge));
        if (!(d > min_d && d < 50000.0)) {
            alive = false;
        } else {
            let inv_d = 1.0 / d;
            let fx = uniforms.projection_matrix[0][0];
            let fy = uniforms.projection_matrix[1][1];
            let nx = fx * view_pos.x * inv_d;
            let ny = fy * view_pos.y * inv_d;
            let rx = abs(fx) * radius * inv_d;
            let ry = abs(fy) * radius * inv_d;

            if (!(nx + rx >= -1.0 && nx - rx <= 1.0 && ny + ry >= -1.0 && ny - ry <= 1.0)) {
                alive = false;
            } else {
                let wf = f32(hiz_params.w);
                let hf = f32(hiz_params.h);
                rx_px = rx * wf * 0.5;
                ry_px = ry * hf * 0.5;
                min_r = min(rx_px, ry_px);
                if (submerge > 0.35 && is_submerged_interior(p_sim)) {
                    alive = false;
                } else {
                    cx = (nx * 0.5 + 0.5) * wf;
                    cy = (ny * 0.5 + 0.5) * hf;
                    max_key = depth_key(max(0.01, d - radius * 0.99));

                    if (min_r < 0.50) {
                        let px = i32(floor(cx));
                        let py = i32(floor(cy));
                        if (px >= 0 && px < i32(hiz_params.w) && py >= 0 && py < i32(hiz_params.h)) {
                            let dx = (abs(f32(px) + 0.5 - cx) + 0.02) / max(rx_px, 1e-4);
                            let dy = (abs(f32(py) + 0.5 - cy) + 0.02) / max(ry_px, 1e-4);
                            let r2 = dx * dx + dy * dy;
                            if (r2 < 0.985) {
                                let idx = u32(py) * pw + u32(px);
                                let cur = atomicLoad(&hiz[idx]);
                                if (cur < max_key) {
                                    let key = depth_key(max(0.01, d - radius * sqrt(1.0 - r2) * 0.99));
                                    if (cur < key) { atomicMax(&hiz[idx], key); }
                                }
                            }
                        }
                        alive = false;
                    } else {
                        // Pre-stamp coarse center (min_r >= 4) and fine center (min_r < 10) before intra-WG storageBarrier
                        if (min_r >= 4.0) {
                            let cu = cx * 0.25;
                            let cv = cy * 0.25;
                            let cr_x = rx_px * 0.25;
                            let cr_y = ry_px * 0.25;
                            let ccx4 = clamp(i32(floor(cu)), 0, i32(cw) - 1);
                            let ccy4 = clamp(i32(floor(cv)), 0, i32(hiz_params.coarse_h) - 1);
                            let cidx4 = c_off + u32(ccy4) * cw + u32(ccx4);
                            let cur4 = atomicLoad(&hiz[cidx4]);
                            if (cur4 >= max_key) {
                                alive = false;
                            } else {
                                let dxc4 = (abs(f32(ccx4) + 0.5 - cu) + 0.5) / cr_x;
                                let dyc4 = (abs(f32(ccy4) + 0.5 - cv) + 0.5) / cr_y;
                                let r2c4 = dxc4 * dxc4 + dyc4 * dyc4;
                                if (r2c4 < 0.96) {
                                    let ck4 = depth_key(max(0.01, d - radius * sqrt(1.0 - r2c4) * 0.98));
                                    if (cur4 < ck4) { atomicMax(&hiz[cidx4], ck4); }
                                }
                            }
                        }
                        if (alive && min_r < 10.0) {
                            let px_i = i32(floor(cx));
                            let py_i = i32(floor(cy));
                            px0 = max(0, max(i32(ceil(cx - rx_px - 0.52)), px_i - 8));
                            px1 = min(i32(hiz_params.w) - 1, min(i32(floor(cx + rx_px - 0.48)), px_i + 8));
                            py0 = max(0, max(i32(ceil(cy - ry_px - 0.52)), py_i - 8));
                            py1 = min(i32(hiz_params.h) - 1, min(i32(floor(cy + ry_px - 0.48)), py_i + 8));
                            if (px0 <= px1 && py0 <= py1) {
                                let ccx = clamp(px_i, px0, px1);
                                let ccy = clamp(py_i, py0, py1);
                                center_idx = u32(ccy) * pw + u32(ccx);
                                let cur0 = atomicLoad(&hiz[center_idx]);
                                if (cur0 >= max_key) {
                                    alive = false;
                                } else {
                                    has_fine = true;
                                    let dxc = (abs(f32(ccx) + 0.5 - cx) + 0.02) / rx_px;
                                    let dyc = (abs(f32(ccy) + 0.5 - cy) + 0.02) / ry_px;
                                    let r2c = dxc * dxc + dyc * dyc;
                                    if (r2c < 0.985) {
                                        let ck = depth_key(max(0.01, d - radius * sqrt(1.0 - r2c) * 0.99));
                                        if (cur0 < ck) { atomicMax(&hiz[center_idx], ck); }
                                    }
                                }
                            } else if (min_r < 4.0) {
                                alive = false;
                            }
                        }
                    }
                }
            }
        }
    }

    storageBarrier();
    if (!alive) { return; }

    // Close-up 4-tier O(1) screen-clamped stamping (mega 64px -> super 16px -> coarse 4px -> fine 1px exact)
    if (min_r >= 4.0) {
        if (min_r >= 16.0) {
            let cmx_c = u32(clamp(i32(floor(cx * 0.015625)), 0, i32(hiz_params.mega_w) - 1));
            let cmy_c = u32(clamp(i32(floor(cy * 0.015625)), 0, i32(hiz_params.mega_h) - 1));
            if (atomicLoad(&hiz[hiz_params.off_mega + cmy_c * hiz_params.mega_w + cmx_c]) >= max_key) { return; }

            let csx_c = u32(clamp(i32(floor(cx * 0.0625)), 0, i32(hiz_params.super_w) - 1));
            let csy_c = u32(clamp(i32(floor(cy * 0.0625)), 0, i32(hiz_params.super_h) - 1));
            if (atomicLoad(&hiz[hiz_params.off_super + csy_c * hiz_params.super_w + csx_c]) >= max_key) { return; }
        }

        // Tier 4: mega (1 cell = 64x64 fine pixels)
        if (min_r >= 64.0) {
            let mu = cx * 0.015625;
            let mv = cy * 0.015625;
            let mr_x = rx_px * 0.015625;
            let mr_y = ry_px * 0.015625;
            let mw = hiz_params.mega_w;
            let mx0 = max(0, i32(ceil(mu - mr_x)));
            let mx1 = min(i32(mw) - 1, i32(floor(mu + mr_x)) - 1);
            let my0 = max(0, i32(ceil(mv - mr_y)));
            let my1 = min(i32(hiz_params.mega_h) - 1, i32(floor(mv + mr_y)) - 1);
            if (mx0 <= mx1 && my0 <= my1) {
                let inv_mrx = 1.0 / mr_x;
                let inv_mry = 1.0 / mr_y;
                let m_off = hiz_params.off_mega;
                for (var my = my0; my <= my1; my++) {
                    let dy_far = (abs(f32(my) + 0.5 - mv) + 0.5) * inv_mry;
                    let dy2 = dy_far * dy_far;
                    if (dy2 >= 0.96) { continue; }
                    let x_span = sqrt(0.96 - dy2) * mr_x - 0.5;
                    if (x_span <= 0.0) { continue; }
                    let rx0 = max(mx0, i32(ceil(mu - x_span - 0.5)));
                    let rx1 = min(mx1, i32(floor(mu + x_span - 0.5)));
                    let row = m_off + u32(my) * mw;
                    for (var mx = rx0; mx <= rx1; mx++) {
                        let dx_far = (abs(f32(mx) + 0.5 - mu) + 0.5) * inv_mrx;
                        let r2_far = dx_far * dx_far + dy2;
                        if (r2_far >= 0.96) { continue; }
                        let idx = row + u32(mx);
                        let cur = atomicLoad(&hiz[idx]);
                        if (cur < max_key) {
                            let key = depth_key(max(0.01, d - radius * sqrt(1.0 - r2_far) * 0.98));
                            if (cur < key) { atomicMax(&hiz[idx], key); }
                        }
                    }
                }
            }
            if (min_r >= 96.0) { return; }
        }

        // Tier 3: super (1 cell = 16x16 fine pixels)
        if (min_r >= 16.0) {
            let su = cx * 0.0625;
            let sv = cy * 0.0625;
            let sr_x = rx_px * 0.0625;
            let sr_y = ry_px * 0.0625;
            let sw = hiz_params.super_w;
            let sx0 = max(0, i32(ceil(su - sr_x)));
            let sx1 = min(i32(sw) - 1, i32(floor(su + sr_x)) - 1);
            let sy0 = max(0, i32(ceil(sv - sr_y)));
            let sy1 = min(i32(hiz_params.super_h) - 1, i32(floor(sv + sr_y)) - 1);
            if (sx0 <= sx1 && sy0 <= sy1) {
                let inv_srx = 1.0 / sr_x;
                let inv_sry = 1.0 / sr_y;
                let s_off = hiz_params.off_super;
                for (var sy = sy0; sy <= sy1; sy++) {
                    let dy_far = (abs(f32(sy) + 0.5 - sv) + 0.5) * inv_sry;
                    let dy2 = dy_far * dy_far;
                    if (dy2 >= 0.96) { continue; }
                    let x_span = sqrt(0.96 - dy2) * sr_x - 0.5;
                    if (x_span <= 0.0) { continue; }
                    let rx0 = max(sx0, i32(ceil(su - x_span - 0.5)));
                    let rx1 = min(sx1, i32(floor(su + x_span - 0.5)));
                    let row = s_off + u32(sy) * sw;
                    for (var sx = rx0; sx <= rx1; sx++) {
                        let dx_far = (abs(f32(sx) + 0.5 - su) + 0.5) * inv_srx;
                        let r2_far = dx_far * dx_far + dy2;
                        if (r2_far >= 0.96) { continue; }
                        let idx = row + u32(sx);
                        let cur = atomicLoad(&hiz[idx]);
                        if (cur < max_key) {
                            let key = depth_key(max(0.01, d - radius * sqrt(1.0 - r2_far) * 0.98));
                            if (cur < key) { atomicMax(&hiz[idx], key); }
                        }
                    }
                }
            }
            if (min_r >= 24.0) { return; }
        }

        // Tier 2: coarse (1 cell = 4x4 fine pixels)
        let cu = cx * 0.25;
        let cv = cy * 0.25;
        let cr_x = rx_px * 0.25;
        let cr_y = ry_px * 0.25;
        let cx0 = max(0, i32(ceil(cu - cr_x)));
        let cx1 = min(i32(cw) - 1, i32(floor(cu + cr_x)) - 1);
        let cy0 = max(0, i32(ceil(cv - cr_y)));
        let cy1 = min(i32(hiz_params.coarse_h) - 1, i32(floor(cv + cr_y)) - 1);
        if (cx0 <= cx1 && cy0 <= cy1) {
            let ccx = clamp(i32(floor(cu)), cx0, cx1);
            let ccy = clamp(i32(floor(cv)), cy0, cy1);
            if (atomicLoad(&hiz[c_off + u32(ccy) * cw + u32(ccx)]) > max_key) {
                return;
            }
            let inv_crx = 1.0 / cr_x;
            let inv_cry = 1.0 / cr_y;
            for (var cy_i = cy0; cy_i <= cy1; cy_i++) {
                let dy_far = (abs(f32(cy_i) + 0.5 - cv) + 0.5) * inv_cry;
                let dy2 = dy_far * dy_far;
                if (dy2 >= 0.96) { continue; }
                let x_span = sqrt(0.96 - dy2) * cr_x - 0.5;
                if (x_span <= 0.0) { continue; }
                let rx0 = max(cx0, i32(ceil(cu - x_span - 0.5)));
                let rx1 = min(cx1, i32(floor(cu + x_span - 0.5)));
                let row = c_off + u32(cy_i) * cw;
                for (var cx_i = rx0; cx_i <= rx1; cx_i++) {
                    let dx_far = (abs(f32(cx_i) + 0.5 - cu) + 0.5) * inv_crx;
                    let r2_far = dx_far * dx_far + dy2;
                    if (r2_far >= 0.96) { continue; }
                    let idx = row + u32(cx_i);
                    let cur = atomicLoad(&hiz[idx]);
                    if (cur < max_key) {
                        let key = depth_key(max(0.01, d - radius * sqrt(1.0 - r2_far) * 0.98));
                        if (cur < key) { atomicMax(&hiz[idx], key); }
                    }
                }
            }
        }
        if (min_r >= 10.0) { return; }
    }

    // Tier 0: pixel-center exact fine cover (W x H in padW x padH)
    if (!has_fine) { return; }
    if (atomicLoad(&hiz[center_idx]) > max_key) { return; }

    let inv_rx = 1.0 / rx_px;
    let inv_ry = 1.0 / ry_px;
    for (var py = py0; py <= py1; py++) {
        let dy_far = (abs(f32(py) + 0.5 - cy) + 0.02) * inv_ry;
        let dy2 = dy_far * dy_far;
        if (dy2 >= 0.985) { continue; }
        let x_span = sqrt(0.985 - dy2) * rx_px - 0.02;
        if (x_span <= 0.0) { continue; }
        let rx0 = max(px0, i32(ceil(cx - x_span - 0.5)));
        let rx1 = min(px1, i32(floor(cx + x_span - 0.5)));
        let row = u32(py) * pw;
        for (var px = rx0; px <= rx1; px++) {
            let dx_far = (abs(f32(px) + 0.5 - cx) + 0.02) * inv_rx;
            let r2_far = dx_far * dx_far + dy2;
            if (r2_far >= 0.985) { continue; }
            let idx = row + u32(px);
            let cur = atomicLoad(&hiz[idx]);
            if (cur < max_key) {
                let key = depth_key(max(0.01, d - radius * sqrt(1.0 - r2_far) * 0.99));
                if (cur < key) { atomicMax(&hiz[idx], key); }
            }
        }
    }
}

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) view_z: f32,
    @location(2) @interpolate(flat) color_rim: /*F16_COLOR_T*/vec4f/*END_F16_COLOR_T*/,
}

struct FragmentOutput {
    @location(0) frag_color: vec4f,
    @builtin(frag_depth) frag_depth: f32,
}

const QUAD_CORNERS = array<vec2f, 4>(
    vec2f( 1.0, -1.0),
    vec2f( 1.0,  1.0),
    vec2f(-1.0, -1.0),
    vec2f(-1.0,  1.0),
);

// Pre-scaled by directional weights (0.8, 0.4, 0.3)
const LIGHT1_SCALED = vec3f(0.46188022, 0.46188022, 0.46188022);
const LIGHT2_SCALED = vec3f(-0.16329932, 0.32659863, -0.16329932);
const LIGHT3_SCALED = vec3f(0.0, -0.26832816, 0.13416408);

// rect (unorm8x4 x0, x1, y0, y1) clips the quad to the open Hi-Z tiles found by prepare (0xFF00FF00 = full quad)
@vertex
fn vs(
    @builtin(vertex_index) vertex_index: u32,
    /*PACKED_VS_IN*/@location(0) pid: u32,/*END_PACKED_VS_IN*/
    @location(1) color_rim: vec4f,
    @location(2) rect: vec4f,
) -> VertexOutput {
    /*PACKED_VS_POS*/
    let world_pos = unpackPos(particles[pid]) + vec3f(0.0, 0.0, uniforms.render_z_offset);
    let view_position = (uniforms.view_matrix * vec4f(world_pos, 1.0)).xyz;
    /*END_PACKED_VS_POS*/
    let k = QUAD_CORNERS[vertex_index];
    let b = rect * 2.0 - 1.0;
    let c = vec2f(select(b.x, b.y, k.x > 0.0), select(b.z, b.w, k.y > 0.0));
    var out_position = vec4f(0.0, 0.0, 2.0, 1.0);
    var rim_fade = 0.0;
    if (view_position.z < -0.5) {
        let p = uniforms.projection_matrix;
        let vx = view_position.x + c.x * uniforms.half_size;
        let vy = view_position.y + c.y * uniforms.half_size;
        let vz = view_position.z;
        out_position = vec4f(p[0][0] * vx, p[1][1] * vy, p[2][2] * vz + p[3][2], -vz);
        let px_r = abs(p[1][1]) * uniforms.half_size / (-vz * uniforms.texel_size.y * 2.0);
        rim_fade = smoothstep(0.65, 1.8, px_r);
    }
    return VertexOutput(
        out_position, c, view_position.z,
        /*F16_COLOR_OUT*/vec4f(color_rim.rgb * uniforms.fluid_params.x, color_rim.a * uniforms.fluid_params.y * rim_fade)/*END_F16_COLOR_OUT*/,
    );
}

@fragment
fn fs(input: VertexOutput) -> FragmentOutput {
    let normalxy = input.uv;
    let r2 = dot(normalxy, normalxy);
    if (!(r2 <= 1.0)) {
        discard;
    }
    let normalz = sqrt(1.0 - r2);

    let vz = input.view_z + normalz * uniforms.half_size;
    if (!(vz < -0.5)) {
        discard;
    }
    let frag_depth = -uniforms.projection_matrix[2][2] - uniforms.projection_matrix[3][2] / vz;

    /*F16_FS_SHADE*/
    let ca = uniforms.fluid_params.z;
    let sa = uniforms.fluid_params.w;
    let l1 = vec3f(LIGHT1_SCALED.x * ca - LIGHT1_SCALED.z * sa, LIGHT1_SCALED.y, LIGHT1_SCALED.x * sa + LIGHT1_SCALED.z * ca);
    let l2 = vec3f(LIGHT2_SCALED.x * ca - LIGHT2_SCALED.z * sa, LIGHT2_SCALED.y, LIGHT2_SCALED.x * sa + LIGHT2_SCALED.z * ca);
    let normal = vec3f(normalxy, normalz);
    let total_lighting = 0.4
        + max(0.0, dot(normal, l1))
        + max(0.0, dot(normal, l2))
        + max(0.0, dot(normal, LIGHT3_SCALED));

    let rim_base = 1.0 - normalz;
    let rim_lighting = rim_base * rim_base * input.color_rim.a;

    return FragmentOutput(
        vec4f(input.color_rim.rgb * total_lighting + vec3f(rim_lighting), 1.0),
        frag_depth,
    );
    /*END_F16_FS_SHADE*/
}
