// Exact row-by-row slab B6 bin cull (@workgroup_size(64), one workgroup per active bin, 2D indirect grid):
// - Bin box = floor-decoded integer AABB of the bin's final particle centers (g2p_sub1) padded by r + 1e-3
// - Whole-box frustum / near-plane rejection; near, oversized, screen-edge, non-finite or garbage bins are kept
// - Otherwise every coarse row's slab (expanded by r / zmin) is clipped against the box (8 corners + 12 edges x 2
//   planes) for the row's min depth and NDC x span, then tested against coarse_fmin (pure 4x4 min of the cover)
// - A bin is culled only when every particle in it would fail prepare's fine-tile test, so the visible set is unchanged
// - Survivors are split into <= 256-particle sub-chunks appended to `surviving` for the indirect prepare dispatch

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
var<workgroup> w_keep: atomic<u32>;
var<workgroup> w_slot: u32;

fn depth_key(dist: f32) -> u32 {
    return hiz_params.gen_base | (((0x7f800000u - bitcast<u32>(dist)) + 127u) >> 7u);
}

fn non_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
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
    let row = hiz_params.off_coarse + u32(cy) * hiz_params.coarse_w;
    for (var cx = c0; cx <= c1; cx++) {
        if (hiz[row + u32(cx)] <= key) {
            return true;
        }
    }
    return false;
}

@compute @workgroup_size(64)
fn bin_cull(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let e = wg.x + wg.y * 32768u;
    if (e >= bin_args.w) { return; }
    let ab = active_bins[e];
    if (ab.z <= ab.y) { return; }
    let bb = bin_bounds[e];

    // Synced with prepare: splat radius and near-plane cull distance
    let fluid = uniforms.fluid_style != 0u;
    let fluid_r = select(max(0.45, uniforms.half_size * 1.50), uniforms.sphere_size, uniforms.sphere_size > 0.0);
    let r = select(uniforms.half_size, fluid_r, fluid);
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
                    w_rows = vec4<i32>(cy0, cy1, cx0, cx1);
                    w_pad = pad;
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
            if (row_open(rows.x + i32(ri), rows.z, rows.w, pad, fx, fy)) {
                atomicStore(&w_keep, 1u);
            }
        }
        workgroupBarrier();
    }
    let keep = mode == 1u || (mode == 2u && atomicLoad(&w_keep) != 0u);

    // Survivors: split [ab.y, ab.z) into 256-particle sub-chunks (<= 4 for <= 1024-particle bins)
    let n_sub = min((ab.z - ab.y + 255u) >> 8u, MAX_SUB_CHUNKS);
    if (keep && lid == 0u) {
        w_slot = atomicAdd(&survive_count[0], n_sub);
    }
    workgroupBarrier();
    if (keep && lid < n_sub) {
        let s0 = ab.y + (lid << 8u);
        surviving[1u + w_slot + lid] = vec2<u32>(s0, min(s0 + 256u, ab.z));
    }
}
