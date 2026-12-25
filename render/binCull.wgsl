// 32-wide 2D coarse-tile B6 bin cull (@workgroup_size(32), one workgroup per active bin, 2D indirect grid):
// - Bin box = floor-decoded integer AABB of the bin's final particle centers (g2p_sub1)
// - Whole-box near-plane / screen bounds check; near, oversized, non-finite or garbage bins are kept
// - Parallel mega + super Hi-Z scans with open-super bbox clamp, then 32-wide 2D coarse-tile cone test
// - A bin is culled only when every particle in it would fail prepare's fine-tile test, so the visible set is unchanged
// - Survivors are split into <= 256-particle sub-chunks appended to `surviving` for the indirect prepare dispatch
// bin_pre_cull (before mark, same grid): whole-bin frustum cull in both modes plus, in Fluid mode above water,
// a buried-interior cull when both 1-cell shells around the bin are dense water; writes bin_keep and the
// survivor sub-chunks that mark_bins walks. bin_cull skips the bins it rejected.

override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;
override shell_mass_thresh: u32 = 0x42CDu;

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
@group(0) @binding(10) var<storage, read> bin_keep_ro: array<u32>;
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

var<workgroup> wc: array<vec3f, 8>;
var<workgroup> w_mode: u32;
var<workgroup> w_keep: atomic<u32>;
var<workgroup> w_smin_x: atomic<u32>;
var<workgroup> w_smax_x: atomic<u32>;
var<workgroup> w_smin_y: atomic<u32>;
var<workgroup> w_smax_y: atomic<u32>;
var<workgroup> w_sbox: vec4<u32>;
var<workgroup> w_slot: u32;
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
    if (keep) {
        for (var j = lid; j < n_sub; j += 32u) {
            let slot = 1u + w_slot + j;
            let s0 = ab.y + (j << 8u);
            if (slot < arrayLength(&surviving)) {
                surviving[slot] = vec2<u32>(s0, min(s0 + 256u, ab.z));
            }
        }
    }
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

    let inv_fx = 1.0 / fx;
    let inv_fy = 1.0 / fy;
    let r_pad = 1.005 * r / zmin;
    let dx_tile = 4.0 * inv_w2 * inv_fx;
    let dy_tile = 4.0 * inv_h2 * inv_fy;
    let wx_span = 3.06 * inv_w2 * inv_fx + 2.0 * r_pad;
    let wy_span = 3.06 * inv_h2 * inv_fy + 2.0 * r_pad;
    let vx_base = (0.47 * inv_w2 - 1.0) * inv_fx - r_pad;
    let vy_base = (0.47 * inv_h2 - 1.0) * inv_fy - r_pad;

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
    let state = bin_keep_ro[e];
    if (state == 0u) { return; }
    let ab = active_bins[e];
    if (ab.z <= ab.y) { return; }
    let bb = bin_bounds[e];

    let fluid = uniforms.fluid_style != 0u;
    let r = splat_radius();
    let fx = uniforms.projection_matrix[0][0];
    let fy = uniforms.projection_matrix[1][1];
    let bad = state == 2u;

    let lo = vec3f(f32((bb.x >> 20u) & 1023u), f32((bb.x >> 10u) & 1023u), f32(bb.x & 1023u));
    let hi = vec3f(f32((bb.y >> 20u) & 1023u), f32((bb.y >> 10u) & 1023u), f32(bb.y & 1023u)) + 1.0;

    let v000 = (uniforms.view_matrix * vec4f(lo + vec3f(0.0, 0.0, uniforms.render_z_offset), 1.0)).xyz;
    let dvx = uniforms.view_matrix[0].xyz * (hi.x - lo.x);
    let dvy = uniforms.view_matrix[1].xyz * (hi.y - lo.y);
    let dvz = uniforms.view_matrix[2].xyz * (hi.z - lo.z);
    let zmin = -v000.z - max(dvx.z, 0.0) - max(dvy.z, 0.0) - max(dvz.z, 0.0);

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

    let submerge = select(0.0, smoothstep(0.26, 0.52, cam_water.x), fluid);
    let near_cull = mix(0.5, 2.8, submerge);
    let keep_near = bad || zmin <= max(near_cull, r + 0.2) + 1e-3;
    var keep = keep_near;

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

        let wf = f32(hiz_params.w);
        let hf = f32(hiz_params.h);
        let inv_w2 = 2.0 / wf;
        let inv_h2 = 2.0 / hf;
        let pad_x = abs(fx) * r / zmin + 0.025 * inv_w2 + 1e-4;
        let pad_y = abs(fy) * r / zmin + 0.025 * inv_h2 + 1e-4;
        let cpx0 = max(0, i32(ceil(((nx0 - pad_x) * 0.5 + 0.5) * wf - 0.52)));
        let cpx1 = min(i32(hiz_params.w) - 1, i32(floor(((nx1 + pad_x) * 0.5 + 0.5) * wf - 0.48)));
        let cpy0 = max(0, i32(ceil(((ny0 - pad_y) * 0.5 + 0.5) * hf - 0.52)));
        let cpy1 = min(i32(hiz_params.h) - 1, i32(floor(((ny1 + pad_y) * 0.5 + 0.5) * hf - 0.48)));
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

    /*BC_EMIT*/
    let n_sub = min((ab.z - ab.y + 255u) >> 8u, MAX_SUB_CHUNKS);
    if (keep && lid == 0u) {
        w_slot = atomicAdd(&survive_count[0], n_sub);
        if (depth_bucket_count > 1u) {
            if (count_bucket_chunks) {
                atomicAdd(&bucket_cnts[bucket], n_sub);
            }
            atomicAdd(&bucket_cnts[depth_bucket_count + bucket], min(ab.z - ab.y, n_sub << 8u));
        }
    }
    workgroupBarrier();
    if (keep) {
        let b_shift = select(0u, bucket << 27u, depth_bucket_count > 1u);
        for (var j = lid; j < n_sub; j += 32u) {
            let slot = 1u + w_slot + j;
            let s0 = ab.y + (j << 8u);
            if (slot < arrayLength(&surviving)) {
                surviving[slot] = vec2<u32>(s0, min(s0 + 256u, ab.z) | b_shift);
            }
        }
    }
    /*END_BC_EMIT*/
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
    for (var i = lid; i < nx; i += 32u) {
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
        for (var i = lid; i < ny; i += 32u) {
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
        for (var i = lid; i < nz; i += 32u) {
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

@compute @workgroup_size(32)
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

    var state = 1u;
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

        state = select(1u, 2u, bad);
        var mode = 1u;
        if (bad) {
            mode = 1u;
        } else if (out_l || out_r || out_b || out_t || zmax < near_cull - 1e-3) {
            mode = 0u;
        } else if (fluid && cam_water.x < 0.05 && r <= 2.0) {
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
        let thr = shell_mass_thresh;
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
        bin_keep[e] = select(0u, state, keep);
    }
    emit_survivors(keep, ab, lid);
}
