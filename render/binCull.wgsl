// 32-wide 2D coarse-tile B6 bin cull (@workgroup_size(32), one workgroup per active bin, 2D indirect grid):
// - Bin box = floor-decoded integer AABB of the bin's final particle centers (g2p_sub1)
// - Whole-box near-plane / frustum / screen bounds check; near, oversized, non-finite or garbage bins are kept
// - Parallel mega + super Hi-Z scans with open-super bbox clamp, then 32-wide 2D coarse-tile cone test
// - A bin is culled only when every particle in it would fail prepare's fine-tile test, so the visible set is unchanged
// - Survivors are split into <= 256-particle sub-chunks appended to `surviving` for the indirect prepare dispatch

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
@group(0) @binding(12) var<storage, read_write> bucket_cnts: array<atomic<u32>>;
override depth_bucket_count: u32 = 16u;
override count_bucket_chunks: bool = false;

struct ConeCtx {
    fp0: vec4f,
    fp1: vec4f,
    fp2: vec4f,
    bp0: vec4f,
    bp1: vec4f,
    bp2: vec4f,
    fpc: vec3f,
    dx_tile: f32,
    bpc: vec3f,
    dy_tile: f32,
    vx_base: f32,
    vy_base: f32,
    zmin: f32,
    r: f32,
}

/*BC_WG_DECLS*/
var<workgroup> w_mode: u32;
var<workgroup> w_keep: atomic<u32>;
var<workgroup> w_smin_x: atomic<u32>;
var<workgroup> w_smax_x: atomic<u32>;
var<workgroup> w_smin_y: atomic<u32>;
var<workgroup> w_smax_y: atomic<u32>;
var<workgroup> w_sbox: vec4<u32>;
var<workgroup> w_slot: u32;
/*END_BC_WG_DECLS*/

fn depth_key(dist: f32) -> u32 {
    return hiz_params.gen_base | (((0x7f800000u - bitcast<u32>(dist)) + 127u) >> 7u);
}

fn non_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn make_cone(lo: vec3f, hi: vec3f, zmin: f32, r: f32, fx: f32, fy: f32, inv_w2: f32, inv_h2: f32) -> ConeCtx {
    let cam_sim = uniforms.inv_view_matrix[3].xyz - vec3f(0.0, 0.0, uniforms.render_z_offset);
    let ax = uniforms.view_matrix[0].xyz;
    let ay = uniforms.view_matrix[1].xyz;
    let az = uniforms.view_matrix[2].xyz;
    let fp0 = select(select(vec4f(0.0), vec4f(-ax, cam_sim.x - hi.x), cam_sim.x > hi.x), vec4f(ax, lo.x - cam_sim.x), cam_sim.x < lo.x);
    let fp1 = select(select(vec4f(0.0), vec4f(-ay, cam_sim.y - hi.y), cam_sim.y > hi.y), vec4f(ay, lo.y - cam_sim.y), cam_sim.y < lo.y);
    let fp2 = select(select(vec4f(0.0), vec4f(-az, cam_sim.z - hi.z), cam_sim.z > hi.z), vec4f(az, lo.z - cam_sim.z), cam_sim.z < lo.z);
    let bp0 = select(select(vec4f(0.0), vec4f(-ax, cam_sim.x - lo.x), cam_sim.x > lo.x), vec4f(ax, hi.x - cam_sim.x), cam_sim.x < lo.x);
    let bp1 = select(select(vec4f(0.0), vec4f(-ay, cam_sim.y - lo.y), cam_sim.y > lo.y), vec4f(ay, hi.y - cam_sim.y), cam_sim.y < lo.y);
    let bp2 = select(select(vec4f(0.0), vec4f(-az, cam_sim.z - lo.z), cam_sim.z > lo.z), vec4f(az, hi.z - cam_sim.z), cam_sim.z < lo.z);

    let half_hiz = f32(hiz_params.w) * uniforms.texel_size.x < 0.75;
    let c_base = select(0.47, 0.22, half_hiz);
    let c_span = select(3.06, 3.56, half_hiz);
    let inv_fx = 1.0 / fx;
    let inv_fy = 1.0 / fy;
    let r_pad = 1.005 * r / zmin;
    let dx_tile = 4.0 * inv_w2 * inv_fx;
    let dy_tile = 4.0 * inv_h2 * inv_fy;
    let wx_span = c_span * inv_w2 * inv_fx + 2.0 * r_pad;
    let wy_span = c_span * inv_h2 * inv_fy + 2.0 * r_pad;
    let vx_base = (c_base * inv_w2 - 1.0) * inv_fx - r_pad;
    let vy_base = (c_base * inv_h2 - 1.0) * inv_fy - r_pad;

    let fpc = vec3f(
        max(fp0.x, 0.0) * wx_span + max(fp0.y, 0.0) * wy_span - fp0.z,
        max(fp1.x, 0.0) * wx_span + max(fp1.y, 0.0) * wy_span - fp1.z,
        max(fp2.x, 0.0) * wx_span + max(fp2.y, 0.0) * wy_span - fp2.z,
    );
    let bpc = vec3f(
        min(bp0.x, 0.0) * wx_span + min(bp0.y, 0.0) * wy_span - bp0.z,
        min(bp1.x, 0.0) * wx_span + min(bp1.y, 0.0) * wy_span - bp1.z,
        min(bp2.x, 0.0) * wx_span + min(bp2.y, 0.0) * wy_span - bp2.z,
    );
    return ConeCtx(fp0, fp1, fp2, bp0, bp1, bp2, fpc, dx_tile, bpc, dy_tile, vx_base, vy_base, zmin, r);
}

fn tile_open(cx: u32, cy: u32, box_key: u32, c: ConeCtx) -> bool {
    let h = hiz[hiz_params.off_coarse + cy * hiz_params.coarse_w + cx];
    if (h > box_key) { return false; }
    let vx0 = f32(cx) * c.dx_tile + c.vx_base;
    let vy0 = f32(cy) * c.dy_tile + c.vy_base;
    let has_occ = h > hiz_params.gen_base;
    let d_lim = bitcast<f32>(0x7f800000u - (max(h & 0x00FFFFFFu, 1u) << 7u) + 127u) + c.r + 0.02;
    var s0 = 0.0;
    var s1 = 0.0;
    var s2 = 0.0;
    if (c.fp0.w > 0.0) {
        s0 = c.fp0.x * vx0 + c.fp0.y * vy0 + c.fpc.x;
        if (s0 <= 0.0 || (has_occ && c.fp0.w > d_lim * s0)) { return false; }
    }
    if (c.fp1.w > 0.0) {
        s1 = c.fp1.x * vx0 + c.fp1.y * vy0 + c.fpc.y;
        if (s1 <= 0.0 || (has_occ && c.fp1.w > d_lim * s1)) { return false; }
    }
    if (c.fp2.w > 0.0) {
        s2 = c.fp2.x * vx0 + c.fp2.y * vy0 + c.fpc.z;
        if (s2 <= 0.0 || (has_occ && c.fp2.w > d_lim * s2)) { return false; }
    }
    var t_min = c.zmin;
    if (c.fp0.w > 0.0) { t_min = max(t_min, c.fp0.w / s0); }
    if (c.fp1.w > 0.0) { t_min = max(t_min, c.fp1.w / s1); }
    if (c.fp2.w > 0.0) { t_min = max(t_min, c.fp2.w / s2); }
    if (c.bp0.w > 0.0) {
        let sb = c.bp0.x * vx0 + c.bp0.y * vy0 + c.bpc.x;
        if (sb > 0.0 && t_min * sb > c.bp0.w * 1.0001 + 1e-4) { return false; }
    }
    if (c.bp1.w > 0.0) {
        let sb = c.bp1.x * vx0 + c.bp1.y * vy0 + c.bpc.y;
        if (sb > 0.0 && t_min * sb > c.bp1.w * 1.0001 + 1e-4) { return false; }
    }
    if (c.bp2.w > 0.0) {
        let sb = c.bp2.x * vx0 + c.bp2.y * vy0 + c.bpc.z;
        if (sb > 0.0 && t_min * sb > c.bp2.w * 1.0001 + 1e-4) { return false; }
    }
    return true;
}

@compute @workgroup_size(32)
fn bin_cull(
    @builtin(workgroup_id) wg: vec3<u32>,
    /*BC_LID*/@builtin(local_invocation_index) lid: u32,/*END_BC_LID*/
) {
    let e = wg.x + wg.y * 32768u;
    if (e >= bin_args.w) { return; }
    let ab = active_bins[e];
    if (ab.z <= ab.y) { return; }
    let bb = bin_bounds[e];

    let fluid = uniforms.fluid_style != 0u;
    let r = splatRadius(uniforms.half_size, uniforms.sphere_size, fluid);
    let fx = uniforms.projection_matrix[0][0];
    let fy = uniforms.projection_matrix[1][1];

    let lo_i = vec3<i32>(vec3<u32>((bb.x >> 20u) & 1023u, (bb.x >> 10u) & 1023u, bb.x & 1023u));
    let hi_i = vec3<i32>(vec3<u32>((bb.y >> 20u) & 1023u, (bb.y >> 10u) & 1023u, bb.y & 1023u));
    let lo = vec3f(lo_i);
    let hi = vec3f(hi_i) + 1.0;

    let v000 = (uniforms.view_matrix * vec4f(lo + vec3f(0.0, 0.0, uniforms.render_z_offset), 1.0)).xyz;
    let dvx = uniforms.view_matrix[0].xyz * (hi.x - lo.x);
    let dvy = uniforms.view_matrix[1].xyz * (hi.y - lo.y);
    let dvz = uniforms.view_matrix[2].xyz * (hi.z - lo.z);
    let zmin = -v000.z - max(dvx.z, 0.0) - max(dvy.z, 0.0) - max(dvz.z, 0.0);
    let zmax = -v000.z - min(dvx.z, 0.0) - min(dvy.z, 0.0) - min(dvz.z, 0.0);

    let bad = bb.x == 0x3FFFFFFFu || (bb.x == 0u && bb.y == 0u)
        || any(lo_i > hi_i)
        || !(fx > 0.0) || !(fy > 0.0)
        || non_finite(fx) || non_finite(fy) || non_finite(r) || non_finite(cam_water.x)
        || non_finite(zmin) || non_finite(zmax) || non_finite(v000.x) || non_finite(v000.y)
        || non_finite(dvx.x) || non_finite(dvx.y) || non_finite(dvy.x) || non_finite(dvy.y)
        || non_finite(dvz.x) || non_finite(dvz.y);

    let submerge = select(0.0, smoothstep(0.26, 0.52, cam_water.x), fluid);
    let near_cull = mix(0.5, 2.8, submerge);
    if (!bad && zmax + r < near_cull - 1e-3) { return; }

    var bucket = 0u;
    if (depth_bucket_count > 1u && !bad) {
        let bs = uniforms.box_size;
        let rz = uniforms.render_z_offset;
        let m02 = uniforms.view_matrix[0][2];
        let m12 = uniforms.view_matrix[1][2];
        let m22 = uniforms.view_matrix[2][2];
        let m32 = uniforms.view_matrix[3][2];
        let zlo = max(-(m02 * select(0.0, bs.x, m02 > 0.0) + m12 * select(0.0, bs.y, m12 > 0.0) + m22 * select(rz, bs.z + rz, m22 > 0.0) + m32), 0.5);
        let zhi = max(-(m02 * select(0.0, bs.x, m02 < 0.0) + m12 * select(0.0, bs.y, m12 < 0.0) + m22 * select(rz, bs.z + rz, m22 < 0.0) + m32), zlo + 1.0);
        let f_b = log2(max(zmin, zlo) / zlo) * (f32(depth_bucket_count) / log2(zhi / zlo));
        bucket = min(u32(max(f_b, 0.0)), depth_bucket_count - 1u);
    }

    let keep_near = bad || zmin <= max(near_cull, r + 0.2) + 1e-3;
    var keep = keep_near;

    if (!bad && keep_near) {
        let rp = r + 1e-3;
        let p000 = (uniforms.view_matrix * vec4f(lo - rp + vec3f(0.0, 0.0, uniforms.render_z_offset), 1.0)).xyz;
        let pdx = uniforms.view_matrix[0].xyz * (hi.x - lo.x + 2.0 * rp);
        let pdy = uniforms.view_matrix[1].xyz * (hi.y - lo.y + 2.0 * rp);
        let pdz = uniforms.view_matrix[2].xyz * (hi.z - lo.z + 2.0 * rp);
        var out_l = true;
        var out_r = true;
        var out_b = true;
        var out_t = true;
        for (var i = 0u; i < 8u; i++) {
            var v = p000;
            if ((i & 1u) != 0u) { v += pdx; }
            if ((i & 2u) != 0u) { v += pdy; }
            if ((i & 4u) != 0u) { v += pdz; }
            let d = -v.z;
            out_l = out_l && (fx * v.x < -d - 1e-3);
            out_r = out_r && (fx * v.x > d + 1e-3);
            out_b = out_b && (fy * v.y < -d - 1e-3);
            out_t = out_t && (fy * v.y > d + 1e-3);
        }
        if (out_l || out_r || out_b || out_t) { return; }
    }

    if (!keep_near) {
        var nx0 = 1e30;
        var nx1 = -1e30;
        var ny0 = 1e30;
        var ny1 = -1e30;
        for (var i = 0u; i < 8u; i++) {
            var v = v000;
            if ((i & 1u) != 0u) { v += dvx; }
            if ((i & 2u) != 0u) { v += dvy; }
            if ((i & 4u) != 0u) { v += dvz; }
            let inv_d = 1.0 / (-v.z);
            let ex = fx * v.x * inv_d;
            let ey = fy * v.y * inv_d;
            nx0 = min(nx0, ex);
            nx1 = max(nx1, ex);
            ny0 = min(ny0, ey);
            ny1 = max(ny1, ey);
        }

        let half_hiz = f32(hiz_params.w) * uniforms.texel_size.x < 0.75;
        let wf = select(f32(hiz_params.w), 0.5 / uniforms.texel_size.x, half_hiz);
        let hf = select(f32(hiz_params.h), 0.5 / uniforms.texel_size.y, half_hiz);
        let inv_w2 = 2.0 / wf;
        let inv_h2 = 2.0 / hf;
        let pad_x = abs(fx) * r / zmin + 0.025 * inv_w2 + 1e-4;
        let pad_y = abs(fy) * r / zmin + 0.025 * inv_h2 + 1e-4;
        let edge_lo = select(0.52, 0.77, half_hiz);
        let edge_hi = select(0.48, 0.23, half_hiz);
        let cpx0 = max(0, i32(ceil(((nx0 - pad_x) * 0.5 + 0.5) * wf - edge_lo)));
        let cpx1 = min(i32(hiz_params.w) - 1, i32(floor(((nx1 + pad_x) * 0.5 + 0.5) * wf - edge_hi)));
        let cpy0 = max(0, i32(ceil(((ny0 - pad_y) * 0.5 + 0.5) * hf - edge_lo)));
        let cpy1 = min(i32(hiz_params.h) - 1, i32(floor(((ny1 + pad_y) * 0.5 + 0.5) * hf - edge_hi)));
        if (cpx0 > cpx1 || cpy0 > cpy1) { return; }

        var cx0 = u32(cpx0) >> 2u;
        var cx1 = u32(cpx1) >> 2u;
        var cy0 = u32(cpy0) >> 2u;
        var cy1 = u32(cpy1) >> 2u;
        let box_key = depth_key(max(0.01, zmin - r - 0.01));

        let sx0 = cx0 >> 2u;
        let sx1 = cx1 >> 2u;
        let sy0 = cy0 >> 2u;
        let sy1 = cy1 >> 2u;
        let sw = sx1 - sx0 + 1u;
        let sh = sy1 - sy0 + 1u;
        let scnt = sw * sh;
        let max_tiles = (cx1 - cx0 + 1u) * (cy1 - cy0 + 1u);

        /*BC_HIZ_TEST*/
        if (sw >= 3u || sh >= 3u) {
            let mx0 = sx0 >> 2u;
            let mx1 = sx1 >> 2u;
            let my0 = sy0 >> 2u;
            let my1 = sy1 >> 2u;
            let mwn = mx1 - mx0 + 1u;
            let mcnt = mwn * (my1 - my0 + 1u);
            let inv_mwn = 1.0 / f32(mwn);
            var m_open = false;
            for (var i = lid; i < mcnt; i += 32u) {
                let dy = u32((f32(i) + 0.5) * inv_mwn);
                let dx = i - dy * mwn;
                if (hiz[hiz_params.off_mega + (my0 + dy) * hiz_params.mega_w + (mx0 + dx)] <= box_key) {
                    m_open = true;
                    break;
                }
            }
            if (lid == 0u) { atomicStore(&w_keep, 0u); }
            workgroupBarrier();
            if (m_open) { atomicStore(&w_keep, 1u); }
            workgroupBarrier();
            if (lid == 0u) { w_mode = atomicLoad(&w_keep); }
            if (workgroupUniformLoad(&w_mode) == 0u) { return; }
        }

        if (scnt <= 128u) {
            var osx0 = sx1 + 1u;
            var osx1 = 0u;
            var osy0 = sy1 + 1u;
            var osy1 = 0u;
            let inv_sw = 1.0 / f32(sw);
            for (var i = lid; i < scnt; i += 32u) {
                let dy = u32((f32(i) + 0.5) * inv_sw);
                let dx = i - dy * sw;
                let sx = sx0 + dx;
                let sy = sy0 + dy;
                if (hiz[hiz_params.off_super + sy * hiz_params.super_w + sx] <= box_key) {
                    osx0 = min(osx0, sx);
                    osx1 = max(osx1, sx);
                    osy0 = min(osy0, sy);
                    osy1 = max(osy1, sy);
                }
            }
            if (lid == 0u) {
                atomicStore(&w_smin_x, sx1 + 1u);
                atomicStore(&w_smax_x, 0u);
                atomicStore(&w_smin_y, sy1 + 1u);
                atomicStore(&w_smax_y, 0u);
            }
            workgroupBarrier();
            if (osx0 <= sx1) {
                atomicMin(&w_smin_x, osx0);
                atomicMax(&w_smax_x, osx1);
                atomicMin(&w_smin_y, osy0);
                atomicMax(&w_smax_y, osy1);
            }
            workgroupBarrier();
            if (lid == 0u) {
                w_sbox = vec4<u32>(atomicLoad(&w_smin_x), atomicLoad(&w_smax_x), atomicLoad(&w_smin_y), atomicLoad(&w_smax_y));
            }
            let sbox = workgroupUniformLoad(&w_sbox);
            if (sbox.x > sx1) { return; }
            cx0 = max(cx0, sbox.x << 2u);
            cx1 = min(cx1, (sbox.y << 2u) + 3u);
            cy0 = max(cy0, sbox.z << 2u);
            cy1 = min(cy1, (sbox.w << 2u) + 3u);
        }

        let nx = cx1 - cx0 + 1u;
        let ny = cy1 - cy0 + 1u;
        let n_tiles = nx * ny;
        if (n_tiles > 1024u) {
            keep = true;
        } else {
            let cone = make_cone(lo, hi, zmin, r, fx, fy, inv_w2, inv_h2);
            let inv_nx = 1.0 / f32(nx);
            if (lid == 0u) { atomicStore(&w_keep, 0u); }
            workgroupBarrier();
            for (var ti = lid; ti < n_tiles; ti += 32u) {
                if (atomicLoad(&w_keep) != 0u) { break; }
                let dy = u32((f32(ti) + 0.5) * inv_nx);
                let dx = ti - dy * nx;
                if (tile_open(cx0 + dx, cy0 + dy, box_key, cone)) {
                    atomicStore(&w_keep, 1u);
                    break;
                }
            }
            workgroupBarrier();
            keep = atomicLoad(&w_keep) != 0u;
        }
        /*END_BC_HIZ_TEST*/
    }

    let n_sub = min((ab.z - ab.y + 255u) >> 8u, MAX_SUB_CHUNKS);
    let is_elect = /*BC_ELECT*/lid == 0u/*END_BC_ELECT*/;
    var slot0 = 0u;
    if (keep && is_elect) {
        slot0 = atomicAdd(&survive_count[0], n_sub);
        if (depth_bucket_count > 1u) {
            if (count_bucket_chunks) {
                atomicAdd(&bucket_cnts[bucket], n_sub);
            }
            atomicAdd(&bucket_cnts[depth_bucket_count + bucket], min(ab.z - ab.y, n_sub << 8u));
        }
        /*BC_SLOT_STORE*/w_slot = slot0;/*END_BC_SLOT_STORE*/
    }
    /*BC_SLOT_SYNC*/workgroupBarrier(); slot0 = w_slot;/*END_BC_SLOT_SYNC*/
    if (keep) {
        let b_shift = select(0u, bucket << 27u, depth_bucket_count > 1u);
        for (var j = lid; j < n_sub; j += 32u) {
            let slot = 1u + slot0 + j;
            let s0 = ab.y + (j << 8u);
            if (slot < arrayLength(&surviving)) {
                surviving[slot] = vec2<u32>(s0, min(s0 + 256u, ab.z) | b_shift);
            }
        }
    }
}
