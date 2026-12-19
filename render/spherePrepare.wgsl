// Bin-driven Hi-Z visibility prepare + compaction (@workgroup_size(256), dispatchWorkgroupsIndirect):
// - One workgroup per surviving 256-particle sub-chunk from bin_cull (surviving[0].x = chunk count, 2D grid)
// - Read-only unified dynamic W x H hiz pyramid: mega (64px), super (16px), coarse (4px), fmin2 (2px), fine cover (1px)
// - Zero-bypass close-up mega culling + exact near-plane frustum culling + submerged interior culling (Fluid mode)
// - Pixel-center exact fine scan with fmin2 2x2-min open bbox + circle-span + interior px-skip emitting a per-splat rect (unorm8x4)
// - Zero-barrier subgroupBallot compaction (subgroups) or portable workgroup atomic compaction

override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override submerge_thr: u32 = 0x3B33u;
override submerge_center_thr: u32 = 0x3D9Au;
override is_fluid: bool = false;

struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec2<u32>>,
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

/*PACKED_VIS_STRUCT*/
struct VisibleInstance {
    pid: u32,
    packed_color_rim: u32,
}
/*END_PACKED_VIS_STRUCT*/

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

// Rect edges sit 1/16 px past the open pixel box so rasterizer vertex snapping never drops a covered pixel
const RECT_PAD_PX: f32 = 0.0625;

/*PACKED_PARTICLES_DECL*/
@group(0) @binding(0) var<storage, read> particles: array<vec2<u32>>;
/*END_PACKED_PARTICLES_DECL*/
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(2) var<uniform> cull_params: CullParams;
@group(0) @binding(3) var<storage, read> hiz: array<u32>;
@group(0) @binding(4) var<storage, read_write> visible: array<VisibleInstance>;
@group(0) @binding(5) var<storage, read_write> draw_args: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> surviving: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> rects: array<u32>;
@group(0) @binding(8) var<uniform> hiz_params: HiZParams;
@group(0) @binding(9) var<uniform> cam_water: vec4f;
@group(0) @binding(10) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(11) var<storage, read_write> vis_bits: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> bucket_args: array<atomic<u32>>;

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
fn unpackSpeed9(p: vec2<u32>) -> u32 {
    return p.y >> 23u;
}
/*END_PACKED_UNPACK_FNS*/

fn depth_key(dist: f32) -> u32 {
    return hiz_params.gen_base | (((0x7f800000u - bitcast<u32>(dist)) + 127u) >> 7u);
}

fn load_mass(gx: i32, gy: i32, gz: i32) -> u32 {
    let bi = ((u32(gx) >> 3u) * blocks_y + (u32(gy) >> 3u)) * blocks_z + (u32(gz) >> 3u);
    let s1 = brick_vel_f16.map[bi];
    if (s1 == 0u) { return 0u; }
    let ci = ((s1 - 1u) << 9u) | ((u32(gx) & 7u) << 6u) | ((u32(gy) & 7u) << 3u) | (u32(gz) & 7u);
    return brick_vel_f16.cells[ci].y >> 16u;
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

/*WG_DECLS*/
var<workgroup> wg_base: u32;
var<workgroup> wg_vis: array<atomic<u32>, 9>;
var<workgroup> wg_warp_cnt: array<atomic<u32>, 8>;
var<workgroup> wg_warp_base: array<u32, 8>;
/*END_WG_DECLS*/

@compute @workgroup_size(256)
fn prepare(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
    /*PREP_BUILTIN*/ /*END_PREP_BUILTIN*/
) {
    let lid = lid_v.x;
    let n_chunks = surviving[0].x;
    let chunk_lin = wg.x + wg.y * 32768u;

    // Camera-aware F2B traversal emits visible spheres front-to-back (X > Y > Z priority):
    // reversed views walk the surviving sub-chunks and their lanes backwards
    let v02 = uniforms.view_matrix[0][2];
    let v12 = uniforms.view_matrix[1][2];
    let rev = select(
        select(uniforms.view_matrix[2][2] > 0.0, v12 > 0.0, abs(v12) >= 0.15),
        v02 > 0.0,
        abs(v02) >= 0.15,
    );

    let base_r = uniforms.half_size;
    let fluid_r = select(max(0.45, base_r * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
    let radius = select(base_r, fluid_r, is_fluid);
    let r2_sq = radius * radius * 1.0002;
    let submerge = select(0.0, smoothstep(0.26, 0.52, cam_water.x), is_fluid);
    let near_cull = mix(0.5, 2.8, submerge);
    let fx = uniforms.projection_matrix[0][0];
    let fy = uniforms.projection_matrix[1][1];
    let wf = f32(hiz_params.w);
    let hf = f32(hiz_params.h);
    let gen_base = hiz_params.gen_base;

    var is_visible = false;
    var vis_pid = 0u;
    var vis_base_pid = 0u;
    var vis_end_pid = 0u;
    /*PACKED_PREP_VARS*/
    var emit_pid = 0u;
    var speed9 = 0u;
    /*END_PACKED_PREP_VARS*/
    var emit_packed = 0u;
    var rect = select(0xFF00FF00u, 0x00FC0FC0u, is_fluid);
    var bucket = 0u;

    if (chunk_lin < n_chunks) {
        let raw_span = surviving[1u + chunk_lin];
        bucket = raw_span.y >> 27u;
        let span_y = raw_span.y & 0x07FFFFFFu;
        let cnt = span_y - raw_span.x;
        let pid = raw_span.x + lid;
        vis_base_pid = raw_span.x;
        vis_end_pid = span_y;
        if (lid < cnt && pid < cull_params.particle_count) {
            is_visible = true;
            vis_pid = pid;
            /*PACKED_PREP_LOAD*/
            emit_pid = pid;
            let raw = particles[pid];
            let pos_sim = unpackPos(raw);
            speed9 = unpackSpeed9(raw);
            let real_position = pos_sim + vec3f(0.0, 0.0, uniforms.render_z_offset);
            let view_pos = (uniforms.view_matrix * vec4f(real_position, 1.0)).xyz;
            /*END_PACKED_PREP_LOAD*/
            let d = -view_pos.z;

            if (!(d > near_cull && d - radius <= 50000.0)) {
                is_visible = false;
            } else {
                let inv_d = 1.0 / d;
                let nx = fx * view_pos.x * inv_d;
                let ny = fy * view_pos.y * inv_d;
                let rx = abs(fx) * radius * inv_d;
                let ry = abs(fy) * radius * inv_d;

                if (!(nx + rx >= -1.0 && nx - rx <= 1.0 && ny + ry >= -1.0 && ny - ry <= 1.0)) {
                    is_visible = false;
                } else if (is_fluid && submerge > 0.35 && is_submerged_interior(pos_sim)) {
                    is_visible = false;
                } else if (d > radius + 0.2) {
                    let cx = (nx * 0.5 + 0.5) * wf;
                    let cy = (ny * 0.5 + 0.5) * hf;
                    let rx_px = rx * wf * 0.5;
                    let ry_px = ry * hf * 0.5;

                    var px0 = max(0, i32(ceil(cx - rx_px - 0.52)));
                    var px1 = min(i32(hiz_params.w) - 1, i32(floor(cx + rx_px - 0.48)));
                    var py0 = max(0, i32(ceil(cy - ry_px - 0.52)));
                    var py1 = min(i32(hiz_params.h) - 1, i32(floor(cy + ry_px - 0.48)));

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

                        var higher_occluded = false;
                        if ((sx1 - sx0) >= 2u || (sy1 - sy0) >= 2u) {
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

                        if (!higher_occluded && (sx1 - sx0) <= 1u && (sy1 - sy0) <= 1u) {
                            let s_off = hiz_params.off_super;
                            let sw = hiz_params.super_w;
                            let srow0 = s_off + sy0 * sw;
                            if (sx0 == sx1 && sy0 == sy1) {
                                higher_occluded = hiz[srow0 + sx0] > front_key;
                            } else {
                                let srow1 = srow0 + select(0u, sw, sy1 != sy0);
                                let sd00 = hiz[srow0 + sx0] <= front_key;
                                let sd10 = (sx1 != sx0) && hiz[srow0 + sx1] <= front_key;
                                let sd01 = (sy1 != sy0) && hiz[srow1 + sx0] <= front_key;
                                let sd11 = (sx1 != sx0 && sy1 != sy0) && hiz[srow1 + sx1] <= front_key;
                                higher_occluded = !(sd00 || sd10 || sd01 || sd11);
                            }
                        } else if (!higher_occluded && (sx1 - sx0) <= 8u && (sy1 - sy0) <= 8u) {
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

                        var coarse_occluded = higher_occluded;
                        if (!higher_occluded) {
                            let dx_c = cx1 - cx0;
                            let dy_c = cy1 - cy0;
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
                            let inv_rx = 1.0 / max(rx_px, 1e-4);
                            let inv_ry = 1.0 / max(ry_px, 1e-4);
                            var fmin2_open = true;
                            if ((px1 - px0) > 2 || (py1 - py0) > 2) {
                                let f2_off = hiz_params.off_fmin2;
                                let f2w = hiz_params.fmin2_w;
                                let f2x0 = px0 >> 1u;
                                let f2x1 = px1 >> 1u;
                                let f2y0 = py0 >> 1u;
                                let f2y1 = py1 >> 1u;
                                if ((f2x1 - f2x0) <= 1 && (f2y1 - f2y0) <= 1) {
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
                                    var bx2_0 = i32(hiz_params.w);
                                    var bx2_1 = -1;
                                    var by2_0 = i32(hiz_params.h);
                                    var by2_1 = -1;
                                    for (var fy2 = f2y0; fy2 <= f2y1; fy2++) {
                                        let dy_f2 = max(0.0, abs(f32(fy2 << 1u) + 1.0 - cy) - 0.52) * inv_ry;
                                        let dy2 = dy_f2 * dy_f2;
                                        if (dy2 >= 1.0) { continue; }
                                        let x_span = (1.0 - dy2 * (0.5 + dy2 * (0.125 + 0.0625 * dy2))) * rx_px + 0.025;
                                        let rx2_0 = max(f2x0, i32(ceil((cx - x_span - 1.5) * 0.5)));
                                        let rx2_1 = min(f2x1, i32(floor((cx + x_span - 0.5) * 0.5)));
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
                            }

                            if (!fmin2_open || px0 > px1 || py0 > py1) {
                                is_visible = false;
                            } else {
                                let pw = hiz_params.pad_w;
                                var ox0 = i32(hiz_params.w);
                                var ox1 = -1;
                                var oy0 = i32(hiz_params.h);
                                var oy1 = -1;
                                for (var py = py0; py <= py1; py++) {
                                    let dy_near = max(0.0, abs(f32(py) + 0.5 - cy) - 0.02) * inv_ry;
                                    let dy2 = dy_near * dy_near;
                                    if (dy2 >= 1.0) { continue; }
                                    let x_span = (1.0 - dy2 * (0.5 + dy2 * (0.125 + 0.0625 * dy2))) * rx_px + 0.025;
                                    let rx0 = max(px0, i32(ceil(cx - x_span - 0.5)));
                                    let rx1 = min(px1, i32(floor(cx + x_span - 0.5)));
                                    let row = u32(py) * pw;
                                    for (var px = rx0; px <= rx1; px++) {
                                        let dx_near = max(0.0, abs(f32(px) + 0.5 - cx) - 0.02) * inv_rx;
                                        let r2_near = dx_near * dx_near + dy2;
                                        if (r2_near >= 1.0) { continue; }
                                        let c = hiz[row + u32(px)];
                                        if (c > gen_base) {
                                            if (c > front_key) { continue; }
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
                                    let lo = clamp((vec2f(f32(ox0), f32(oy0)) - RECT_PAD_PX - c0) * sc, vec2f(-1.0), vec2f(1.0));
                                    let hi = clamp((vec2f(f32(ox1 + 1), f32(oy1 + 1)) + RECT_PAD_PX - c0) * sc, vec2f(-1.0), vec2f(1.0));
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
    }

    /*COMPACT_BODY*/
    let warp_id = lid >> 5u;
    let vis_w0 = vis_base_pid >> 5u;
    var local_slot = 0u;
    if (is_visible) {
        atomicOr(&wg_vis[(vis_pid >> 5u) - vis_w0], 1u << (vis_pid & 31u));
        local_slot = atomicAdd(&wg_warp_cnt[warp_id], 1u);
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
        for (var w = 0u; w < 8u; w++) {
            wg_warp_base[w] = n;
            n += atomicLoad(&wg_warp_cnt[w]);
        }
        if (n > 0u) {
            wg_base = atomicAdd(&bucket_args[bucket * 4u + 1u], n) + atomicLoad(&bucket_args[bucket * 4u + 3u]);
            atomicAdd(&draw_args[1], n);
        }
    }
    workgroupBarrier();

    if (is_visible) {
        /*PACKED_PREP_PACK*/
        if (is_fluid) {
            let spd8 = min(speed9, 255u);
            emit_packed = rect | (spd8 << 24u);
        } else {
            let speed = f32(speed9) * (1.0 / 89.25);
            let color = value_to_color(clamp((speed - 0.45) * 0.32786885, 0.0, 1.0));
            emit_packed = pack4x8unorm(vec4f(color, speed * 0.35));
        }
        /*END_PACKED_PREP_PACK*/
        let slot = wg_base + wg_warp_base[warp_id] + local_slot;
        /*PACKED_PREP_EMIT*/
        visible[slot] = VisibleInstance(emit_pid, emit_packed);
        /*END_PACKED_PREP_EMIT*/
        if (!is_fluid) {
            rects[slot] = rect;
        }
    }
    /*END_COMPACT_BODY*/
}
