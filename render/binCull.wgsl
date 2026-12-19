// Exact row-by-row slab B6 bin cull (@workgroup_size(64), one workgroup per active bin, 2D indirect grid):
// - Bin box = floor-decoded integer AABB of the bin's final particle centers (g2p_sub1) padded by r + 1e-3
// - Whole-box frustum / near-plane rejection; near, oversized, screen-edge, non-finite or garbage bins are kept
// - Otherwise every coarse row's slab (expanded by r / zmin) is clipped against the box (8 corners + 12 edges x 2
//   planes) for the row's min depth and NDC x span, then tested against coarse_fmin (pure 4x4 min of the cover)
// - A bin is culled only when every particle in it would fail prepare's fine-tile test, so the visible set is unchanged
// - Survivors are split into <= 256-particle sub-chunks appended to `surviving` for the indirect prepare dispatch
// bin_pre_cull (before mark, same grid): whole-bin frustum cull in both modes plus, in Fluid mode above water,
// a buried-interior cull when both 1-cell shells around the bin are dense water; writes bin_keep and the
// survivor sub-chunks that mark_bins walks. bin_cull_kept is bin_cull gated by bin_keep.

override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;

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

struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec2<u32>>,
}

struct CullParams {
    particle_count: u32,
    shell_mass_thresh: u32,
    shell_cull_enable: u32,
    pad0: u32,
}

const MAX_SUB_CHUNKS: u32 = 64u;

@group(0) @binding(0) var<uniform> uniforms: RenderUniforms;
@group(0) @binding(1) var<uniform> cam_water: vec4f;
@group(0) @binding(2) var<storage, read> active_bins: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> bin_bounds: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> hiz: array<u32>;
@group(0) @binding(5) var<uniform> bin_args: vec4<u32>;
@group(0) @binding(6) var<storage, read_write> surviving: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> survive_count: array<atomic<u32>>;
@group(0) @binding(8) var<uniform> hiz_params: HiZParams;
@group(0) @binding(9) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(10) var<storage, read_write> bin_keep: array<u32>;
@group(0) @binding(11) var<uniform> cull_params: CullParams;
@group(0) @binding(12) var<storage, read_write> bucket_cnts: array<atomic<u32>>;
override depth_bucket_count: u32 = 16u;

// Box corner i = (x: bit 0, y: bit 1, z: bit 2); edges along x, then y, then z
const EDGES = array<vec2<u32>, 12>(
    vec2<u32>(0u, 1u), vec2<u32>(2u, 3u), vec2<u32>(4u, 5u), vec2<u32>(6u, 7u),
    vec2<u32>(0u, 2u), vec2<u32>(1u, 3u), vec2<u32>(4u, 6u), vec2<u32>(5u, 7u),
    vec2<u32>(0u, 4u), vec2<u32>(1u, 5u), vec2<u32>(2u, 6u), vec2<u32>(3u, 7u),
);

var<workgroup> wc: array<vec3f, 8>;     // view-space corners of the padded box
var<workgroup> w_mode: u32;             // 0 cull, 1 keep, 2 run the row test
var<workgroup> w_rows: vec4<i32>;       // cy0, cy1, cx0, cx1
var<workgroup> w_pad: f32;
var<workgroup> w_zmin: f32;
var<workgroup> w_r: f32;
var<workgroup> w_fplane: array<vec4f, 3>;
var<workgroup> w_bplane: array<vec4f, 3>;
var<workgroup> w_keep: atomic<u32>;
var<workgroup> w_slot: u32;
var<workgroup> w_bucket: u32;
var<workgroup> w_open: atomic<u32>;

fn depth_key(dist: f32) -> u32 {
    return hiz_params.gen_base | (((0x7f800000u - bitcast<u32>(dist)) + 127u) >> 7u);
}

fn non_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn splat_radius() -> f32 {
    let fluid_r = select(max(0.45, uniforms.half_size * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
    return select(uniforms.half_size, fluid_r, uniforms.fluid_style != 0u);
}

fn load_mass(c: vec3<i32>) -> u32 {
    let u = vec3<u32>(c);
    let bi = ((u.x >> 3u) * blocks_y + (u.y >> 3u)) * blocks_z + (u.z >> 3u);
    let s1 = brick_vel_f16.map[bi];
    if (s1 == 0u) { return 0u; }
    let ci = ((s1 - 1u) << 9u) | ((u.x & 7u) << 6u) | ((u.y & 7u) << 3u) | (u.z & 7u);
    return brick_vel_f16.cells[ci].y >> 16u;
}

// Survivors: split [ab.y, ab.z) into 256-particle sub-chunks (<= 8 for <= 2048-particle bins)
fn emit_survivors(keep: bool, ab: vec4<u32>, lid: u32) {
    let n_sub = min((ab.z - ab.y + 255u) >> 8u, MAX_SUB_CHUNKS);
    if (keep && lid == 0u) {
        w_slot = atomicAdd(&survive_count[0], n_sub);
    }
    workgroupBarrier();
    let slot = 1u + w_slot + lid;
    if (keep && lid < n_sub && slot < arrayLength(&surviving)) {
        let s0 = ab.y + (lid << 8u);
        surviving[slot] = vec2<u32>(s0, min(s0 + 256u, ab.z));
    }
}

// acc = (min depth, min NDC x, max NDC x) over the clipped polytope's vertices
fn take(acc: vec3f, q: vec3f, fx: f32) -> vec3f {
    let d = -q.z;
    let nx = fx * q.x / d;
    return vec3f(min(acc.x, d), min(acc.y, nx), max(acc.z, nx));
}

// True when coarse row cy may hold an open pixel for some particle of the bin
fn row_open(cy: i32, cx_lo: i32, cx_hi: i32, pad: f32, fx: f32, fy: f32) -> bool {
    let wf = f32(hiz_params.w);
    let inv_h2 = 2.0 / f32(hiz_params.h);
    let y0 = f32(cy * 4) * inv_h2 - 1.0 - pad;
    let y1 = f32((cy + 1) * 4) * inv_h2 - 1.0 + pad;
    var acc = vec3f(1e30, 1e30, -1e30);
    // g0 = fy*y + y0*z >= 0 inside the lower plane, g1 = -y1*z - fy*y >= 0 inside the upper plane (view z < 0)
    for (var i = 0u; i < 8u; i++) {
        let v = wc[i];
        if (fy * v.y + y0 * v.z >= 0.0 && -y1 * v.z - fy * v.y >= 0.0) {
            acc = take(acc, v, fx);
        }
    }
    for (var e = 0u; e < 12u; e++) {
        let ed = EDGES[e];
        let a = wc[ed.x];
        let b = wc[ed.y];
        let a0 = fy * a.y + y0 * a.z;
        let b0 = fy * b.y + y0 * b.z;
        let a1 = -y1 * a.z - fy * a.y;
        let b1 = -y1 * b.z - fy * b.y;
        if ((a0 < 0.0) != (b0 < 0.0)) {
            let q = mix(a, b, a0 / (a0 - b0));
            if (-y1 * q.z - fy * q.y >= 1e-4 * q.z) {
                acc = take(acc, q, fx);
            }
        }
        if ((a1 < 0.0) != (b1 < 0.0)) {
            let q = mix(a, b, a1 / (a1 - b1));
            if (fy * q.y + y0 * q.z >= 1e-4 * q.z) {
                acc = take(acc, q, fx);
            }
        }
    }
    if (acc.x >= 1e29) {
        return false;
    }
    let key = depth_key(max(0.01, acc.x - 0.01));
    let c0 = max(cx_lo, i32(floor(((acc.y - pad) * 0.5 + 0.5) * wf * 0.25)));
    let c1 = min(cx_hi, i32(floor(((acc.z + pad) * 0.5 + 0.5) * wf * 0.25)));
    if (c0 > c1) {
        return false;
    }
    let inv_w2 = 2.0 / wf;
    let inv_fx = 1.0 / fx;
    let inv_fy = 1.0 / fy;
    let zmin = w_zmin;
    let r = w_r;
    let rx_pad = 1.02 * r / zmin + 0.55 * inv_w2 * inv_fx;
    let ry_pad = 1.02 * r / zmin + 0.55 * inv_h2 * inv_fy;
    let vy0 = (f32(cy * 4) * inv_h2 - 1.0) * inv_fy - ry_pad;
    let vy1 = (f32((cy + 1) * 4) * inv_h2 - 1.0) * inv_fy + ry_pad;
    var fy_max = array<f32, 3>(0.0, 0.0, 0.0);
    var by_min = array<f32, 3>(0.0, 0.0, 0.0);
    for (var k = 0u; k < 3u; k++) {
        let fp = w_fplane[k];
        if (fp.w > 0.0) { fy_max[k] = max(fp.y * vy0, fp.y * vy1) - fp.z; }
        let bp = w_bplane[k];
        if (bp.w > 0.0) { by_min[k] = min(bp.y * vy0, bp.y * vy1) - bp.z; }
    }
    let row = hiz_params.off_coarse + u32(cy) * hiz_params.coarse_w;
    for (var cx = c0; cx <= c1; cx++) {
        let h = hiz[row + u32(cx)];
        if (h <= key) {
            let vx0 = (f32(cx * 4) * inv_w2 - 1.0) * inv_fx - rx_pad;
            let vx1 = (f32((cx + 1) * 4) * inv_w2 - 1.0) * inv_fx + rx_pad;
            var t_min = zmin;
            var t_exit = 1e30;
            for (var k = 0u; k < 3u; k++) {
                let fp = w_fplane[k];
                if (fp.w > 0.0) {
                    let s = max(fp.x * vx0, fp.x * vx1) + fy_max[k];
                    if (s <= 0.0) { t_min = 1e30; break; }
                    t_min = max(t_min, fp.w / s);
                }
                let bp = w_bplane[k];
                if (bp.w > 0.0) {
                    let sb = min(bp.x * vx0, bp.x * vx1) + by_min[k];
                    if (sb > 0.0) {
                        t_exit = min(t_exit, bp.w / sb);
                    }
                }
            }
            if (t_min <= t_exit && t_min < 1e29) {
                let t_key = depth_key(max(0.01, t_min - r - 0.02));
                if (h <= t_key) {
                    return true;
                }
            }
        }
    }
    return false;
}

fn bin_cull_body(e: u32, lid: u32) {
    if (e >= bin_args.w) { return; }
    let ab = active_bins[e];
    if (ab.z <= ab.y) { return; }
    let bb = bin_bounds[e];

    // Synced with prepare: splat radius and near-plane cull distance
    let fluid = uniforms.fluid_style != 0u;
    let r = splat_radius();
    let fx = uniforms.projection_matrix[0][0];
    let fy = uniforms.projection_matrix[1][1];

    // Floor-decoded bounds: every particle center lies in [lo, hi_raw + 1)
    let lo = vec3f(f32((bb.x >> 20u) & 1023u), f32((bb.x >> 10u) & 1023u), f32(bb.x & 1023u));
    let hi_raw = vec3f(f32((bb.y >> 20u) & 1023u), f32((bb.y >> 10u) & 1023u), f32(bb.y & 1023u));
    let hi = hi_raw + 1.0;

    if (lid < 8u) {
        let s = vec3<bool>((lid & 1u) != 0u, (lid & 2u) != 0u, (lid & 4u) != 0u);
        let p = select(lo - (r + 1e-3), hi + (r + 1e-3), s) + vec3f(0.0, 0.0, uniforms.render_z_offset);
        wc[lid] = (uniforms.view_matrix * vec4f(p, 1.0)).xyz;
    }
    if (lid == 0u) {
        atomicStore(&w_keep, 0u);
    }
    workgroupBarrier();

    if (lid == 0u) {
        var bad = bb.x == 0x3FFFFFFFu || (bb.x == 0u && bb.y == 0u)
            || lo.x > hi_raw.x || lo.y > hi_raw.y || lo.z > hi_raw.z
            || !(fx > 0.0) || !(fy > 0.0)
            || non_finite(fx) || non_finite(fy) || non_finite(r) || non_finite(cam_water.x);
        var zmin = 1e30;
        var zmax = -1e30;
        var out_l = true;
        var out_r = true;
        var out_b = true;
        var out_t = true;
        var nx0 = 1e30;
        var nx1 = -1e30;
        var ny0 = 1e30;
        var ny1 = -1e30;
        for (var i = 0u; i < 8u; i++) {
            let v = wc[i];
            bad = bad || non_finite(v.x) || non_finite(v.y) || non_finite(v.z);
            let d = -v.z;
            zmin = min(zmin, d);
            zmax = max(zmax, d);
            out_l = out_l && (fx * v.x < -d - 1e-3);
            out_r = out_r && (fx * v.x > d + 1e-3);
            out_b = out_b && (fy * v.y < -d - 1e-3);
            out_t = out_t && (fy * v.y > d + 1e-3);
            if (d > 1e-3) {
                let ex = fx * v.x / d;
                let ey = fy * v.y / d;
                nx0 = min(nx0, ex);
                nx1 = max(nx1, ex);
                ny0 = min(ny0, ey);
                ny1 = max(ny1, ey);
            }
        }
        let submerge = select(0.0, smoothstep(0.26, 0.52, cam_water.x), fluid);
        let near_cull = mix(0.5, 2.8, submerge);
        let bs = uniforms.box_size;
        let rz = uniforms.render_z_offset;
        let m02 = uniforms.view_matrix[0][2];
        let m12 = uniforms.view_matrix[1][2];
        let m22 = uniforms.view_matrix[2][2];
        let m32 = uniforms.view_matrix[3][2];
        let zlo = max(-(m02 * select(0.0, bs.x, m02 > 0.0) + m12 * select(0.0, bs.y, m12 > 0.0) + m22 * select(rz, bs.z + rz, m22 > 0.0) + m32), 0.5);
        let zhi = max(-(m02 * select(0.0, bs.x, m02 < 0.0) + m12 * select(0.0, bs.y, m12 < 0.0) + m22 * select(rz, bs.z + rz, m22 < 0.0) + m32), zlo + 1.0);
        let f_b = select(0.0, (zmin - zlo) * (f32(depth_bucket_count) / (zhi - zlo)), !bad);
        w_bucket = min(u32(max(f_b, 0.0)), depth_bucket_count - 1u);

        var mode = 2u;
        if (bad) {
            mode = 1u;
        } else if (out_l || out_r || out_b || out_t || zmax < near_cull - 1e-3) {
            mode = 0u;
        } else if (zmin <= max(near_cull, r + 0.2) + 1e-3) {
            mode = 1u;
        } else {
            let wf = f32(hiz_params.w);
            let hf = f32(hiz_params.h);
            let max_cx = i32((hiz_params.w - 1u) >> 2u);
            let max_cy = i32((hiz_params.h - 1u) >> 2u);
            let pad = 1.01 * r / zmin + 0.1 / min(wf, hf) + 1e-4;
            let raw_cx0 = i32(floor(((nx0 - pad) * 0.5 + 0.5) * wf * 0.25));
            let raw_cx1 = i32(floor(((nx1 + pad) * 0.5 + 0.5) * wf * 0.25));
            let raw_cy0 = i32(floor(((ny0 - pad) * 0.5 + 0.5) * hf * 0.25));
            let raw_cy1 = i32(floor(((ny1 + pad) * 0.5 + 0.5) * hf * 0.25));
            if (raw_cx1 < 0 || raw_cx0 > max_cx || raw_cy1 < 0 || raw_cy0 > max_cy) {
                mode = 0u;
            } else {
                let cx0 = max(0, raw_cx0);
                let cx1 = min(max_cx, raw_cx1);
                let cy0 = max(0, raw_cy0);
                let cy1 = min(max_cy, raw_cy1);
                let box_key = depth_key(max(0.01, zmin - 0.01));
                let sx0 = u32(cx0) >> 2u;
                let sx1 = u32(cx1) >> 2u;
                let sy0 = u32(cy0) >> 2u;
                let sy1 = u32(cy1) >> 2u;
                var occluded = false;
                if ((sx1 - sx0) >= 2u || (sy1 - sy0) >= 2u) {
                    let mx0 = sx0 >> 2u;
                    let mx1 = sx1 >> 2u;
                    let my0 = sy0 >> 2u;
                    let my1 = sy1 >> 2u;
                    occluded = true;
                    for (var my = my0; my <= my1; my++) {
                        let mrow = hiz_params.off_mega + my * hiz_params.mega_w;
                        for (var mx = mx0; mx <= mx1; mx++) {
                            if (hiz[mrow + mx] <= box_key) {
                                occluded = false;
                                break;
                            }
                        }
                        if (!occluded) { break; }
                    }
                }
                if (!occluded && (sx1 - sx0) <= 8u && (sy1 - sy0) <= 8u) {
                    occluded = true;
                    for (var sy = sy0; sy <= sy1; sy++) {
                        let srow = hiz_params.off_super + sy * hiz_params.super_w;
                        for (var sx = sx0; sx <= sx1; sx++) {
                            if (hiz[srow + sx] <= box_key) {
                                occluded = false;
                                break;
                            }
                        }
                        if (!occluded) { break; }
                    }
                }
                if (occluded) {
                    mode = 0u;
                } else if ((cx1 - cx0 + 1) * (cy1 - cy0 + 1) > 1024) {
                    mode = 1u;
                } else {
                    let cam_sim = uniforms.inv_view_matrix[3].xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
                    let ax = uniforms.view_matrix[0].xyz;
                    let ay = uniforms.view_matrix[1].xyz;
                    let az = uniforms.view_matrix[2].xyz;
                    w_fplane[0] = select(select(vec4f(0.0), vec4f(-ax, cam_sim.x - hi.x), cam_sim.x > hi.x), vec4f(ax, lo.x - cam_sim.x), cam_sim.x < lo.x);
                    w_fplane[1] = select(select(vec4f(0.0), vec4f(-ay, cam_sim.y - hi.y), cam_sim.y > hi.y), vec4f(ay, lo.y - cam_sim.y), cam_sim.y < lo.y);
                    w_fplane[2] = select(select(vec4f(0.0), vec4f(-az, cam_sim.z - hi.z), cam_sim.z > hi.z), vec4f(az, lo.z - cam_sim.z), cam_sim.z < lo.z);
                    w_bplane[0] = select(select(vec4f(0.0), vec4f(-ax, cam_sim.x - lo.x), cam_sim.x > lo.x), vec4f(ax, hi.x - cam_sim.x), cam_sim.x < lo.x);
                    w_bplane[1] = select(select(vec4f(0.0), vec4f(-ay, cam_sim.y - lo.y), cam_sim.y > lo.y), vec4f(ay, hi.y - cam_sim.y), cam_sim.y < hi.y);
                    w_bplane[2] = select(select(vec4f(0.0), vec4f(-az, cam_sim.z - lo.z), cam_sim.z > lo.z), vec4f(az, hi.z - cam_sim.z), cam_sim.z < lo.z);
                    w_rows = vec4<i32>(cy0, cy1, cx0, cx1);
                    w_pad = pad;
                    w_zmin = zmin;
                    w_r = r;
                }
            }
        }
        w_mode = mode;
    }
    let mode = workgroupUniformLoad(&w_mode);

    if (mode == 2u) {
        let rows = w_rows;
        let pad = w_pad;
        let nrow = u32(rows.y - rows.x + 1);
        for (var ri = lid; ri < nrow; ri += 64u) {
            if (atomicLoad(&w_keep) != 0u) { break; }
            if (row_open(rows.x + i32(ri), rows.z, rows.w, pad, fx, fy)) {
                atomicStore(&w_keep, 1u);
                break;
            }
        }
        workgroupBarrier();
    }
    let keep = mode == 1u || (mode == 2u && atomicLoad(&w_keep) != 0u);
    let n_sub = min((ab.z - ab.y + 255u) >> 8u, MAX_SUB_CHUNKS);
    if (keep && lid == 0u) {
        w_slot = atomicAdd(&survive_count[0], n_sub);
        atomicAdd(&bucket_cnts[w_bucket], n_sub);
        atomicAdd(&bucket_cnts[depth_bucket_count + w_bucket], min(ab.z - ab.y, n_sub << 8u));
    }
    workgroupBarrier();
    let slot = 1u + w_slot + lid;
    if (keep && lid < n_sub && slot < arrayLength(&surviving)) {
        let s0 = ab.y + (lid << 8u);
        surviving[slot] = vec2<u32>(s0, min(s0 + 256u, ab.z) | (w_bucket << 27u));
    }
}

@compute @workgroup_size(64)
fn bin_cull(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    bin_cull_body(wg.x + wg.y * 32768u, lid);
}

// Same as bin_cull, skipping bins that bin_pre_cull rejected this frame
@compute @workgroup_size(64)
fn bin_cull_kept(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let e = wg.x + wg.y * 32768u;
    if (e >= bin_args.w) { return; }
    if (lid == 0u) {
        w_mode = bin_keep[e];
    }
    if (workgroupUniformLoad(&w_mode) == 0u) { return; }
    bin_cull_body(e, lid);
}

fn test_shell_k(k: i32, lo_i: vec3<i32>, hi_i: vec3<i32>, thr: u32, lid: u32) {
    let a0 = lo_i - vec3<i32>(k);
    let a1 = hi_i + vec3<i32>(k);
    let dim = a1 - a0 + vec3<i32>(1);
    let dy = u32(dim.y);
    let dz = u32(dim.z);
    let dx_in = u32(dim.x - 2);
    let dy_in = u32(dim.y - 2);
    var open = false;
    let nx = dy * dz;
    for (var i = lid; i < nx; i += 64u) {
        let vz = i32(i / dy);
        let uy = i32(i - u32(vz) * dy);
        if (load_mass(vec3<i32>(a0.x, a0.y + uy, a0.z + vz)) < thr
            || load_mass(vec3<i32>(a1.x, a0.y + uy, a0.z + vz)) < thr) {
            open = true;
            break;
        }
    }
    if (!open && atomicLoad(&w_open) == 0u) {
        let ny = dx_in * dz;
        for (var i = lid; i < ny; i += 64u) {
            let vz = i32(i / dx_in);
            let ux = i32(i - u32(vz) * dx_in);
            if (load_mass(vec3<i32>(a0.x + 1 + ux, a0.y, a0.z + vz)) < thr
                || load_mass(vec3<i32>(a0.x + 1 + ux, a1.y, a0.z + vz)) < thr) {
                open = true;
                break;
            }
        }
    }
    if (!open && atomicLoad(&w_open) == 0u) {
        let nz = dx_in * dy_in;
        for (var i = lid; i < nz; i += 64u) {
            let vy = i32(i / dx_in);
            let ux = i32(i - u32(vy) * dx_in);
            if (load_mass(vec3<i32>(a0.x + 1 + ux, a0.y + 1 + vy, a0.z)) < thr
                || load_mass(vec3<i32>(a0.x + 1 + ux, a0.y + 1 + vy, a1.z)) < thr) {
                open = true;
                break;
            }
        }
    }
    if (open) { atomicStore(&w_open, 1u); }
}

@compute @workgroup_size(64)
fn bin_pre_cull(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let e = wg.x + wg.y * 32768u;
    if (e >= bin_args.w) { return; }
    let ab = active_bins[e];
    if (ab.z <= ab.y) {
        if (lid == 0u) { bin_keep[e] = 0u; }
        return;
    }
    let bb = bin_bounds[e];

    let fluid = uniforms.fluid_style != 0u;
    let r = splat_radius();
    let fx = uniforms.projection_matrix[0][0];
    let fy = uniforms.projection_matrix[1][1];

    let lo_i = vec3<i32>(vec3<u32>((bb.x >> 20u) & 1023u, (bb.x >> 10u) & 1023u, bb.x & 1023u));
    let hi_i = vec3<i32>(vec3<u32>((bb.y >> 20u) & 1023u, (bb.y >> 10u) & 1023u, bb.y & 1023u));
    let lo = vec3f(lo_i);
    let hi = vec3f(hi_i) + 1.0;

    if (lid < 8u) {
        let s = vec3<bool>((lid & 1u) != 0u, (lid & 2u) != 0u, (lid & 4u) != 0u);
        let p = select(lo - (r + 1e-3), hi + (r + 1e-3), s) + vec3f(0.0, 0.0, uniforms.render_z_offset);
        wc[lid] = (uniforms.view_matrix * vec4f(p, 1.0)).xyz;
    }
    if (lid == 0u) {
        atomicStore(&w_open, 0u);
    }
    workgroupBarrier();

    // mode: 0 cull, 1 keep, 2 run the buried-interior shell test
    if (lid == 0u) {
        var bad = bb.x == 0x3FFFFFFFu || (bb.x == 0u && bb.y == 0u)
            || any(lo_i > hi_i)
            || !(fx > 0.0) || !(fy > 0.0)
            || non_finite(fx) || non_finite(fy) || non_finite(r) || non_finite(cam_water.x);
        var zmin = 1e30;
        var zmax = -1e30;
        var out_l = true;
        var out_r = true;
        var out_b = true;
        var out_t = true;
        for (var i = 0u; i < 8u; i++) {
            let v = wc[i];
            bad = bad || non_finite(v.x) || non_finite(v.y) || non_finite(v.z);
            let d = -v.z;
            zmin = min(zmin, d);
            zmax = max(zmax, d);
            out_l = out_l && (fx * v.x < -d - 1e-3);
            out_r = out_r && (fx * v.x > d + 1e-3);
            out_b = out_b && (fy * v.y < -d - 1e-3);
            out_t = out_t && (fy * v.y > d + 1e-3);
        }
        let submerge = select(0.0, smoothstep(0.26, 0.52, cam_water.x), fluid);
        let near_cull = mix(0.5, 2.8, submerge);

        var mode = 1u;
        if (bad) {
            mode = 1u;
        } else if (out_l || out_r || out_b || out_t || zmax < near_cull - 1e-3) {
            mode = 0u;
        } else if (cull_params.shell_cull_enable != 0u && cull_params.shell_mass_thresh > 0u
            && fluid && cam_water.x < 0.05 && r <= 2.0) {
            // Interior candidate: away from the box walls, <= 12 cells wide (shells <= 16), camera and near plane far away
            let cam_sim = uniforms.inv_view_matrix[3].xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
            let lim = vec3<i32>(box_x - 4, box_y - 4, box_z - 4);
            if (all(lo_i >= vec3<i32>(3)) && all(hi_i <= lim) && all((hi_i - lo_i) <= vec3<i32>(11))
                && (any(cam_sim < lo - 18.0) || any(cam_sim > hi + 18.0))
                && zmin > max(near_cull, r + 2.0) + 18.0) {
                mode = 2u;
            }
        }
        w_mode = mode;
    }
    let mode = workgroupUniformLoad(&w_mode);

    if (mode == 2u) {
        let thr = cull_params.shell_mass_thresh;
        let mid = (lo_i + hi_i) >> vec3<u32>(1u);
        if (lid < 28u) {
            let k = select(1, 2, lid >= 14u);
            let j = select(lid, lid - 14u, lid >= 14u);
            let a0 = lo_i - vec3<i32>(k);
            let a1 = hi_i + vec3<i32>(k);
            var c: vec3<i32>;
            if (j < 8u) {
                c = vec3<i32>(
                    select(a0.x, a1.x, (j & 1u) != 0u),
                    select(a0.y, a1.y, (j & 2u) != 0u),
                    select(a0.z, a1.z, (j & 4u) != 0u),
                );
            } else {
                let f = j - 8u;
                let s = (f & 1u) != 0u;
                if (f < 2u) {
                    c = vec3<i32>(select(a0.x, a1.x, s), mid.y, mid.z);
                } else if (f < 4u) {
                    c = vec3<i32>(mid.x, select(a0.y, a1.y, s), mid.z);
                } else {
                    c = vec3<i32>(mid.x, mid.y, select(a0.z, a1.z, s));
                }
            }
            if (load_mass(c) < thr) {
                atomicStore(&w_open, 1u);
            }
        }
        workgroupBarrier();
        if (atomicLoad(&w_open) == 0u) {
            test_shell_k(1, lo_i, hi_i, thr, lid);
        }
        workgroupBarrier();
        if (atomicLoad(&w_open) == 0u) {
            test_shell_k(2, lo_i, hi_i, thr, lid);
        }
        workgroupBarrier();
    }
    let keep = mode == 1u || (mode == 2u && atomicLoad(&w_open) != 0u);
    if (lid == 0u) {
        bin_keep[e] = select(0u, 1u, keep);
    }
    emit_survivors(keep, ab, lid);
}
