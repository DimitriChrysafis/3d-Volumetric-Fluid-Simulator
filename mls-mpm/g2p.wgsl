// B6 shared-memory tiled G2P gather with Two-Way Rigid-Body (Duck) Coupling:
// - SoA s_vx/s_vy/s_vz[600] (stride 9/75, 7.2 KB < 8 KB): eliminates Apple9 80B register spill & 128-bit bank conflicts
// - Workgroup 1-Lipschitz SDF + 8-bit plank-mask pruning + cooperative workgroup duck culling (97%+ bins skip ducks)
// - Split 40B particle state (16B pos + 8B pack2x16float vel_c8 + 16B packed c_mats)
// - Substep-0 branchless specialization via override in_tile_only
// Prepended with sceneSdf.wgsl at pipeline creation.

struct SimUniforms {
    real_box_size: vec3f,
    sim_time: f32,
    sim_dt: f32,
    boundary_width: f32,
    particle_count: u32,
    scene_id: u32,
}

struct Duck {
    pos: vec3f,
    yaw: f32,
    vel: vec3f,
    ang_vel: f32,
    pitch: f32,
    roll: f32,
    scale: f32,
    style: u32,
}

struct DuckSimParams {
    duck_count: u32,
    frame_seed: u32,
    dt: f32,
    mother_bounce: f32,
}

override fixed_point_multiplier: f32 = 1e7;
override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override b6_y: u32 = 41u;
override b6_z: u32 = 53u;
override in_tile_only: u32 = 0u;

@group(0) @binding(0) var<storage, read_write> pos_buf: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> vel_buf: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> c_mats: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> cells: array<vec4i>;
@group(0) @binding(4) var<uniform> sim_state: SimUniforms;
@group(0) @binding(5) var<uniform> blocks: BlockUniforms;
@group(0) @binding(6) var<storage, read> active_b6: array<u32>;
@group(0) @binding(7) var<storage, read> bin_ranges: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read> ducks: array<Duck>;
@group(0) @binding(9) var<uniform> dparams: DuckSimParams;

// 7,272 B <= 8,192 B (preserves 4 WGs/core occupancy on Apple9!)
var<workgroup> s_vx: array<f32, 600>;
var<workgroup> s_vy: array<f32, 600>;
var<workgroup> s_vz: array<f32, 600>;
var<workgroup> wg_sdf_flags: u32;
var<workgroup> wg_duck_cnt: atomic<u32>;
var<workgroup> wg_ducks: array<u32, 16>;

@compute @workgroup_size(128)
fn g2p(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let lid = lid_v.x;
    let b = active_b6[wg.x];
    let bz = b % b6_z;
    let rem = b / b6_z;
    let by = rem % b6_y;
    let bx = rem / b6_y;
    let ox = i32(bx * 6u);
    let oy = i32(by * 6u);
    let oz = i32(bz * 6u);
    let stride_y = box_z;
    let stride_x = box_y * box_z;

    // Cooperative SoA load of 8x8x8 cell halo into [600] padded tile (coalesced in z)
    let ty0 = (lid >> 3u) & 7u;
    let tz0 = lid & 7u;
    let tx_init = lid >> 6u;
    let gy0 = oy + i32(ty0) - 1;
    let gz0 = oz + i32(tz0) - 1;
    let yz_in = gy0 >= 0 && gy0 < box_y && gz0 >= 0 && gz0 < box_z;
    let yz_off = gy0 * stride_y + gz0;
    let base_si = ty0 * 9u + tz0;

    for (var k = 0u; k < 4u; k++) {
        let tx = tx_init + k * 2u;
        let si = tx * 75u + base_si;
        let gx = ox + i32(tx) - 1;
        if (yz_in && gx >= 0 && gx < box_x) {
            let c = cells[gx * stride_x + yz_off];
            s_vx[si] = f32(c.x);
            s_vy[si] = f32(c.y);
            s_vz[si] = f32(c.z);
        } else {
            s_vx[si] = 0.0;
            s_vy[si] = 0.0;
            s_vz[si] = 0.0;
        }
    }

    let wg_center = vec3f(f32(ox) + 3.0, f32(oy) + 3.0, f32(oz) + 3.0);
    if (lid == 0u) {
        wg_sdf_flags = computeWgSdfFlags(wg_center, 8.5);
        atomicStore(&wg_duck_cnt, 0u);
    }
    workgroupBarrier();

    // Cooperative spatial culling of live baby ducks overlapping this B6 bin (+2-frame drift slack)
    let dcount = dparams.duck_count;
    if (dcount > 1u) {
        for (var j = 1u + lid; j < dcount; j += 128u) {
            let dk = ducks[j];
            if (dk.scale > 0.0) {
                let diff = dk.pos - wg_center;
                let rad = 9.6 + dk.scale * 1.28;
                if (dot(diff, diff) < rad * rad) {
                    let slot = atomicAdd(&wg_duck_cnt, 1u);
                    if (slot < 16u) {
                        wg_ducks[slot] = j;
                    }
                }
            }
        }
    }
    workgroupBarrier();

    let nd = min(atomicLoad(&wg_duck_cnt), 16u);
    let wg_flags = wg_sdf_flags;
    let range = bin_ranges[b];
    let inv_fp = 1.0 / fixed_point_multiplier;
    let c_scale = 4.0 * inv_fp;
    let real_box_size = sim_state.real_box_size;
    let wall_min = vec3f(3.0);
    let wall_max = real_box_size - 4.0;
    let deck_t = vec3f(0.0, -blocks.flume_sin, blocks.flume_cos);
    let deck_n = vec3f(0.0, blocks.flume_cos, blocks.flume_sin);

    let sim_dt = sim_state.sim_dt;
    let ts = blocks.time_scale;
    let sdf_damp = 1.0 - 0.02 * ts;
    let duck_damp = 1.0 - 0.03 * ts;
    let wall_k = 0.3 * ts;

    for (var p = range.x + lid; p < range.y; p += 128u) {
        let orig_pos = pos_buf[p].xyz;
        let cell_idx = floor(orig_pos);
        let d = orig_pos - (cell_idx + 0.5);
        let w0 = 0.5 * (0.5 - d) * (0.5 - d);
        let w1 = 0.75 - d * d;
        let w2 = 0.5 * (0.5 + d) * (0.5 + d);

        let wx0 = w0.x; let wx1 = w1.x; let wx2 = w2.x;
        let wy0 = w0.y; let wy1 = w1.y; let wy2 = w2.y;
        let wz0 = w0.z; let wz1 = w1.z; let wz2 = w2.z;

        let cx = i32(cell_idx.x);
        let cy = i32(cell_idx.y);
        let cz = i32(cell_idx.z);
        let lx = cx - ox;
        let ly = cy - oy;
        let lz = cz - oz;
        let in_tile = (in_tile_only != 0u) || (u32(lx) < 6u && u32(ly) < 6u && u32(lz) < 6u);

        var raw_v = vec3f(0.0);
        var b0_diff = vec3f(0.0);
        var b1_diff = vec3f(0.0);
        var b2_diff = vec3f(0.0);

        if (in_tile) {
            let tbase = u32(lx) * 75u + u32(ly) * 9u + u32(lz);

            // gx = 0
            {
                let wxy0 = wx0 * wy0;
                let v00 = vec3f(s_vx[tbase], s_vy[tbase], s_vz[tbase]) * (wxy0 * wz0);
                let v01 = vec3f(s_vx[tbase + 1u], s_vy[tbase + 1u], s_vz[tbase + 1u]) * (wxy0 * wz1);
                let v02 = vec3f(s_vx[tbase + 2u], s_vy[tbase + 2u], s_vz[tbase + 2u]) * (wxy0 * wz2);
                let vxy0 = v00 + v01 + v02;
                b2_diff += v02 - v00;

                let r1 = tbase + 9u; let wxy1 = wx0 * wy1;
                let v10 = vec3f(s_vx[r1], s_vy[r1], s_vz[r1]) * (wxy1 * wz0);
                let v11 = vec3f(s_vx[r1 + 1u], s_vy[r1 + 1u], s_vz[r1 + 1u]) * (wxy1 * wz1);
                let v12 = vec3f(s_vx[r1 + 2u], s_vy[r1 + 2u], s_vz[r1 + 2u]) * (wxy1 * wz2);
                let vxy1 = v10 + v11 + v12;
                b2_diff += v12 - v10;

                let r2 = tbase + 18u; let wxy2 = wx0 * wy2;
                let v20 = vec3f(s_vx[r2], s_vy[r2], s_vz[r2]) * (wxy2 * wz0);
                let v21 = vec3f(s_vx[r2 + 1u], s_vy[r2 + 1u], s_vz[r2 + 1u]) * (wxy2 * wz1);
                let v22 = vec3f(s_vx[r2 + 2u], s_vy[r2 + 2u], s_vz[r2 + 2u]) * (wxy2 * wz2);
                let vxy2 = v20 + v21 + v22;
                b2_diff += v22 - v20;

                b1_diff += vxy2 - vxy0;
                let vx = vxy0 + vxy1 + vxy2;
                raw_v += vx;
                b0_diff -= vx;
            }
            // gx = 1
            {
                let bx0 = tbase + 75u;
                let wxy0 = wx1 * wy0;
                let v00 = vec3f(s_vx[bx0], s_vy[bx0], s_vz[bx0]) * (wxy0 * wz0);
                let v01 = vec3f(s_vx[bx0 + 1u], s_vy[bx0 + 1u], s_vz[bx0 + 1u]) * (wxy0 * wz1);
                let v02 = vec3f(s_vx[bx0 + 2u], s_vy[bx0 + 2u], s_vz[bx0 + 2u]) * (wxy0 * wz2);
                let vxy0 = v00 + v01 + v02;
                b2_diff += v02 - v00;

                let r1 = bx0 + 9u; let wxy1 = wx1 * wy1;
                let v10 = vec3f(s_vx[r1], s_vy[r1], s_vz[r1]) * (wxy1 * wz0);
                let v11 = vec3f(s_vx[r1 + 1u], s_vy[r1 + 1u], s_vz[r1 + 1u]) * (wxy1 * wz1);
                let v12 = vec3f(s_vx[r1 + 2u], s_vy[r1 + 2u], s_vz[r1 + 2u]) * (wxy1 * wz2);
                let vxy1 = v10 + v11 + v12;
                b2_diff += v12 - v10;

                let r2 = bx0 + 18u; let wxy2 = wx1 * wy2;
                let v20 = vec3f(s_vx[r2], s_vy[r2], s_vz[r2]) * (wxy2 * wz0);
                let v21 = vec3f(s_vx[r2 + 1u], s_vy[r2 + 1u], s_vz[r2 + 1u]) * (wxy2 * wz1);
                let v22 = vec3f(s_vx[r2 + 2u], s_vy[r2 + 2u], s_vz[r2 + 2u]) * (wxy2 * wz2);
                let vxy2 = v20 + v21 + v22;
                b2_diff += v22 - v20;

                b1_diff += vxy2 - vxy0;
                raw_v += vxy0 + vxy1 + vxy2;
            }
            // gx = 2
            {
                let bx0 = tbase + 150u;
                let wxy0 = wx2 * wy0;
                let v00 = vec3f(s_vx[bx0], s_vy[bx0], s_vz[bx0]) * (wxy0 * wz0);
                let v01 = vec3f(s_vx[bx0 + 1u], s_vy[bx0 + 1u], s_vz[bx0 + 1u]) * (wxy0 * wz1);
                let v02 = vec3f(s_vx[bx0 + 2u], s_vy[bx0 + 2u], s_vz[bx0 + 2u]) * (wxy0 * wz2);
                let vxy0 = v00 + v01 + v02;
                b2_diff += v02 - v00;

                let r1 = bx0 + 9u; let wxy1 = wx2 * wy1;
                let v10 = vec3f(s_vx[r1], s_vy[r1], s_vz[r1]) * (wxy1 * wz0);
                let v11 = vec3f(s_vx[r1 + 1u], s_vy[r1 + 1u], s_vz[r1 + 1u]) * (wxy1 * wz1);
                let v12 = vec3f(s_vx[r1 + 2u], s_vy[r1 + 2u], s_vz[r1 + 2u]) * (wxy1 * wz2);
                let vxy1 = v10 + v11 + v12;
                b2_diff += v12 - v10;

                let r2 = bx0 + 18u; let wxy2 = wx2 * wy2;
                let v20 = vec3f(s_vx[r2], s_vy[r2], s_vz[r2]) * (wxy2 * wz0);
                let v21 = vec3f(s_vx[r2 + 1u], s_vy[r2 + 1u], s_vz[r2 + 1u]) * (wxy2 * wz1);
                let v22 = vec3f(s_vx[r2 + 2u], s_vy[r2 + 2u], s_vz[r2 + 2u]) * (wxy2 * wz2);
                let vxy2 = v20 + v21 + v22;
                b2_diff += v22 - v20;

                b1_diff += vxy2 - vxy0;
                let vx = vxy0 + vxy1 + vxy2;
                raw_v += vx;
                b0_diff += vx;
            }
        } else {
            let base = (cx - 1) * stride_x + (cy - 1) * stride_y + (cz - 1);
            for (var gx = 0; gx < 3; gx++) {
                let wx = select(select(wx0, wx1, gx == 1), wx2, gx == 2);
                let bxg = base + gx * stride_x;
                var vx = vec3f(0.0);
                for (var gy = 0; gy < 3; gy++) {
                    let wy = select(select(wy0, wy1, gy == 1), wy2, gy == 2);
                    let r = bxg + gy * stride_y;
                    let wxy = wx * wy;
                    let c0 = cells[r];     let v0 = vec3f(f32(c0.x), f32(c0.y), f32(c0.z)) * (wxy * wz0);
                    let c1 = cells[r + 1]; let v1 = vec3f(f32(c1.x), f32(c1.y), f32(c1.z)) * (wxy * wz1);
                    let c2 = cells[r + 2]; let v2 = vec3f(f32(c2.x), f32(c2.y), f32(c2.z)) * (wxy * wz2);
                    let vxy = v0 + v1 + v2;
                    vx += vxy;
                    b2_diff += v2 - v0;
                    if (gy == 0) { b1_diff -= vxy; }
                    else if (gy == 2) { b1_diff += vxy; }
                }
                raw_v += vx;
                if (gx == 0) { b0_diff -= vx; }
                else if (gx == 2) { b0_diff += vx; }
            }
        }

        // Pack & store CMat immediately to free 8 live registers before SDF/collision
        let col0 = (b0_diff - d.x * raw_v) * c_scale;
        let col1 = (b1_diff - d.y * raw_v) * c_scale;
        let col2 = (b2_diff - d.z * raw_v) * c_scale;
        c_mats[p] = vec4<u32>(
            pack2x16float(col0.xy),
            pack2x16float(vec2f(col0.z, col1.x)),
            pack2x16float(col1.yz),
            pack2x16float(col2.xy),
        );
        let c8 = col2.z;

        var velocity = raw_v * inv_fp;
        let spd2 = dot(velocity, velocity);
        if (spd2 > 17.64) {
            velocity *= 4.2 * inverseSqrt(spd2);
        }

        var position = orig_pos + velocity * sim_dt;

        // Rigid-body duck hull displacement & wake parting (97%+ bins have nd == 0 -> skipped!)
        if (nd > 0u) {
            for (var di = 0u; di < nd; di++) {
                let dk = ducks[wg_ducks[di]];
                let s = dk.scale;
                let rel = position - dk.pos;
                let bound_r = s * 1.20 + 0.65;
                if (dot(rel, rel) > bound_r * bound_r) {
                    continue;
                }
                let cy = cos(dk.yaw);
                let sy = sin(dk.yaw);
                let q = vec3f(
                    rel.x * cy - rel.z * sy,
                    rel.y + 0.02 * s,
                    rel.x * sy + rel.z * cy + 0.05 * s,
                );
                let inv_r = vec3f(1.0 / (0.86 * s), 1.0 / (0.58 * s), 1.0 / (1.08 * s));
                let p1 = q * inv_r;
                let k0 = length(p1);
                let k1 = length(p1 * inv_r);
                let sd = k0 * (k0 - 1.0) / max(k1, 1e-4);
                if (sd < 0.45) {
                    let n_loc = select(vec3f(0.0, 1.0, 0.0), normalize(p1 * inv_r), k1 > 1e-5);
                    let n = vec3f(
                        n_loc.x * cy + n_loc.z * sy,
                        n_loc.y,
                        -n_loc.x * sy + n_loc.z * cy,
                    );
                    position += n * min(0.45 - sd, 0.90);
                    let v_hull = clamp(
                        dk.vel + vec3f(dk.ang_vel * rel.z, 0.0, -dk.ang_vel * rel.x),
                        vec3f(-3.6),
                        vec3f(3.6),
                    );
                    let v_rel = velocity - v_hull;
                    let vn = dot(v_rel, n);
                    if (vn < 0.0) {
                        velocity = (v_rel - 1.15 * vn * n) * duck_damp + v_hull;
                    }
                }
            }
            let spd2_post = dot(velocity, velocity);
            if (spd2_post > 17.64) {
                velocity *= 4.2 * inverseSqrt(spd2_post);
            }
        }

        // Provably exact workgroup-pruned SDF + guards (always full check for out-of-tile particles!)
        let p_flags = select(0x3FFu, wg_flags, in_tile);
        if (p_flags != 0u) {
            var ql = toFlumeLocal(position);
            if ((p_flags & 0x1FFu) != 0u) {
                let sdf_d = sceneSdfDistBoundMasked(position, ql, 0.65, p_flags);
                if (sdf_d < 0.65) {
                    let n = sceneSdfNormalAtMasked(position, ql, sdf_d, p_flags);
                    position += n * (0.65 - sdf_d);
                    let v_obs = sceneObstacleVelocity(position);
                    let v_rel = velocity - v_obs;
                    let vn = dot(v_rel, n);
                    if (vn < 0.0) {
                        velocity = (v_rel - vn * n) * sdf_damp + v_obs;
                    }
                    ql = toFlumeLocal(position);
                }
            }

            if (position.x < 18.8) {
                position.x = 18.8;
                velocity.x = abs(velocity.x) * 0.35;
            } else if (position.x > 209.2) {
                position.x = 209.2;
                velocity.x = -abs(velocity.x) * 0.35;
            }

            if (ql.z < -134.5) {
                position += deck_t * (-134.5 - ql.z);
                let vt = dot(velocity, deck_t);
                if (vt < 0.0) { velocity -= deck_t * (1.35 * vt); }
            }
            if (ql.z < 135.5 && ql.y < 0.55) {
                position += deck_n * (0.55 - ql.y);
                let vn = dot(velocity, deck_n);
                if (vn < 0.0) { velocity -= deck_n * (1.15 * vn); }
            }
        }

        position = clamp(position, vec3f(2.0), real_box_size - 2.5);

        let x_n = position + velocity * (sim_dt * 3.0);
        velocity += wall_k * (clamp(x_n, wall_min, wall_max) - x_n);

        pos_buf[p] = vec4f(position, length(velocity));
        vel_buf[p] = vec2<u32>(pack2x16float(velocity.xy), pack2x16float(vec2f(velocity.z, c8)));
    }
}
