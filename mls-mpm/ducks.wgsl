// Two-Way Fluid-Rigid Body Floating Rubber Duck Physics (GPU Compute)
// - Column-per-lane sampling with descending Y-brick caching & non-atomic s_col_top
// - Single-barrier fluid gather + lane-0 scalar duck-duck for <= 17 ducks
// Prepended with sceneSdf.wgsl at pipeline creation.

struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec2<u32>>,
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

override wet_mass_threshold_f16: u32 = 0x34CDu;
override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override blocks_y: u32 = 31u;
override blocks_z: u32 = 40u;

@group(0) @binding(0) var<storage, read_write> ducks: array<Duck>;
@group(0) @binding(1) var<storage, read> brick_vel_f16: BrickVelF16;
@group(0) @binding(2) var<storage, read> previous: array<Duck>;
@group(0) @binding(3) var<uniform> blocks: BlockUniforms;
@group(0) @binding(4) var<uniform> dparams: DuckSimParams;
@group(0) @binding(5) var<storage, read_write> duck_stats: array<atomic<u32>, 1>;

var<workgroup> s_mv: array<vec4f, 32>;
var<workgroup> s_curl: array<f32, 25>;
var<workgroup> s_col_top: array<u32, 25>;
var<workgroup> s_cur_pos: vec4f;
var<workgroup> s_cur_vel: vec3f;
var<workgroup> s_dv: array<vec3f, 32>;

fn resolveDuckBounds(d_in: Duck) -> Duck {
    var d = d_in;
    let duck_r = d.scale * 0.92;
    let flume_r = d.scale * 0.56;
    var ql = toFlumeLocal(d.pos);
    let cnt = min(blocks.count, 8u);
    let all_planks = select((1u << cnt) - 1u, 0u, cnt == 0u);
    let wf_bit = select(0u, 0x400u, d.pos.z < blocks.top_z + 3.5 + duck_r);
    let hit = evalSceneSdfHit(d.pos, ql, 0x100u | all_planks | wf_bit, duck_r);
    if (hit.x < duck_r) {
        let n = hit.yzw;
        d.pos += n * (duck_r - hit.x);
        let v_obs = sceneObstacleVelocity(d.pos);
        let v_rel = d.vel - v_obs;
        let vn = dot(v_rel, n);
        if (vn < 0.0) {
            d.vel = (v_rel - 1.32 * vn * n) * 0.92 + v_obs;
            d.ang_vel += (n.x * v_rel.z - n.z * v_rel.x) * 0.085;
        }
        ql = toFlumeLocal(d.pos);
    }

    let deck_n = vec3f(0.0, blocks.flume_cos, blocks.flume_sin);

    if (ql.z < 134.0 && ql.z > -135.0 && ql.y < flume_r) {
        d.pos += deck_n * (flume_r - ql.y);
        let vn = dot(d.vel, deck_n);
        if (vn < 0.0) {
            d.vel -= deck_n * (1.28 * vn);
        }
    }
    let duck_back = wfSpillBackZ() + duck_r * 0.65;
    if (d.pos.z < duck_back) {
        d.pos.z = duck_back;
        d.vel.z = abs(d.vel.z) * 0.45;
    }
    let min_x = 18.8 + duck_r * 0.75;
    let max_x_w = 209.2 - duck_r * 0.75;
    if (d.pos.x < min_x) {
        d.pos.x = min_x;
        d.vel.x = abs(d.vel.x) * 0.55;
        d.ang_vel += 0.14;
    } else if (d.pos.x > max_x_w) {
        d.pos.x = max_x_w;
        d.vel.x = -abs(d.vel.x) * 0.55;
        d.ang_vel -= 0.14;
    }
    let max_y = f32(box_y) - duck_r;
    if (d.pos.y > max_y) {
        d.pos.y = max_y;
        d.vel.y = min(d.vel.y, 0.0);
    }
    return d;
}

@compute @workgroup_size(32)
fn updateDucks(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let idx = wg.x;
    if (idx >= dparams.duck_count) { return; }

    let lid = lid_v.x;
    var d = previous[idx];

    if (idx == 0u) {
        if (lid == 0u) {
            let bounce = dparams.mother_bounce;
            let t = f32(dparams.frame_seed) * 0.045;
            let idle_bob = sin(t) * 0.42;
            d.pos = vec3f(FLUME_CX, wfLipY() + WF_BACK_H + 0.8 + d.scale * 0.56 + idle_bob + bounce * 6.8, blocks.top_z - 21.0);
            d.vel = vec3f(0.0);
            d.yaw = sin(t * 0.55) * 0.14;
            d.pitch = -0.14 * bounce + sin(t * 0.8) * 0.03;
            d.roll = sin(t * 1.1) * 0.045 + bounce * 0.12 * sin(t * 6.0);
            ducks[0] = d;
        }
        return;
    }

    let is_alive = d.scale > 0.0;

    let cx0 = i32(round(d.pos.x));
    let cy0 = i32(round(d.pos.y));
    let cz0 = i32(round(d.pos.z));
    let step_h = max(2, i32(round(d.scale * 0.54)));

    let cy_lo = clamp(cy0 - 5, 0, box_y - 1);
    let cy_hi = clamp(cy0 + 4, 0, box_y - 1);
    let max_x_i = box_x - 1;
    let max_z_i = box_z - 1;

    if (is_alive && lid < 25u) {
        let ox_u = lid / 5u;
        let oz_u = lid - ox_u * 5u;
        let ox = i32(ox_u) - 2;
        let oz = i32(oz_u) - 2;
        let cx = clamp(cx0 + ox * step_h, 0, max_x_i);
        let cz = clamp(cz0 + oz * step_h, 0, max_z_i);
        let dx_w = f32(cx - cx0);
        let dz_w = f32(cz - cz0);
        let w_col = 1.0 / (1.0 + 0.12 * f32(ox * ox + oz * oz));

        let bi_base = (u32(cx) >> 3u) * blocks_y * blocks_z + (u32(cz) >> 3u);
        let cell_xz = ((u32(cx) & 7u) << 6u) | (u32(cz) & 7u);

        var mass_col = 0.0;
        var vel_col = vec3f(0.0);
        var col_top1 = 0u;
        var cached_by = 0xFFFFFFFFu;
        var brick_base = 0u;

        for (var cy = cy_hi; cy >= cy_lo; cy--) {
            let by = u32(cy) >> 3u;
            if (by != cached_by) {
                cached_by = by;
                let s1 = brick_vel_f16.map[bi_base + by * blocks_z];
                if (s1 == 0u) {
                    cy = i32(by << 3u);
                    continue;
                }
                brick_base = ((s1 - 1u) << 9u) | cell_xz;
            }
            let gi = brick_base | ((u32(cy) & 7u) << 3u);
            let cv = brick_vel_f16.cells[gi];
            let m_bits = cv.y >> 16u;
            if (m_bits > wet_mass_threshold_f16 && m_bits < 0x7C00u) {
                if (col_top1 == 0u) {
                    col_top1 = u32(cy + 1);
                }
                let vy_m = unpack2x16float(cv.y);
                let m = vy_m.y;
                let cvel = vec3f(unpack2x16float(cv.x), vy_m.x);
                mass_col += m;
                vel_col += cvel * m;
            }
        }

        let vel_w = vel_col * w_col;
        s_mv[lid] = vec4f(vel_w, mass_col * w_col);
        s_curl[lid] = dx_w * vel_w.z - dz_w * vel_w.x;
        s_col_top[lid] = col_top1;
    }

    workgroupBarrier();

    var target_pitch = 0.0;
    var target_roll = 0.0;
    let ts = blocks.time_scale;
    let dcount = dparams.duck_count;

    if (is_alive && lid == 0u) {
        var mass_sum = 0.0;
        var vel_sum = vec3f(0.0);
        var curl_sum = 0.0;

        let dt = dparams.dt;
        let fwd_x = sin(d.yaw);
        let fwd_z = cos(d.yaw);
        let right_x = cos(d.yaw);
        let right_z = -sin(d.yaw);

        var h_sum = 0.0;
        var h_w_sum = 0.0;
        var h_bow = 0.0;   var w_bow = 0.0;
        var h_stern = 0.0; var w_stern = 0.0;
        var h_right = 0.0; var w_right = 0.0;
        var h_left = 0.0;  var w_left = 0.0;

        for (var ox = -2; ox <= 2; ox++) {
            let cx = clamp(cx0 + ox * step_h, 0, max_x_i);
            let dx_w = f32(cx - cx0);
            let ox2 = f32(ox * ox);
            let row_base = u32((ox + 2) * 5);
            for (var oz = -2; oz <= 2; oz++) {
                let col = row_base + u32(oz + 2);
                let top1 = s_col_top[col];
                if (top1 > 0u) {
                    let mv = s_mv[col];
                    vel_sum += mv.xyz;
                    mass_sum += mv.w;
                    curl_sum += s_curl[col];

                    let cz = clamp(cz0 + oz * step_h, 0, max_z_i);
                    let dz_w = f32(cz - cz0);
                    let w_col = 1.0 / (1.0 + 0.12 * (ox2 + f32(oz * oz)));
                    let col_top = f32(top1 - 1u) + 0.65;
                    h_sum += col_top * w_col;
                    h_w_sum += w_col;

                    let along = dx_w * fwd_x + dz_w * fwd_z;
                    let across = dx_w * right_x + dz_w * right_z;
                    if (along > 0.4) {
                        h_bow += col_top * w_col;
                        w_bow += w_col;
                    } else if (along < -0.4) {
                        h_stern += col_top * w_col;
                        w_stern += w_col;
                    }
                    if (across > 0.4) {
                        h_right += col_top * w_col;
                        w_right += w_col;
                    } else if (across < -0.4) {
                        h_left += col_top * w_col;
                        w_left += w_col;
                    }
                }
            }
        }

        d.vel.y -= 0.30 * dt;

        let in_water = mass_sum > 0.22 && h_w_sum > 0.0;

        if (in_water) {
            let water_v = vel_sum / mass_sum;
            let mean_surface_y = h_sum / h_w_sum;

            let target_y = mean_surface_y + d.scale * 0.16;
            let sub = target_y - d.pos.y;
            if (sub > -d.scale * 1.15) {
                let buoy = clamp(sub * 0.48, -0.35, 0.85);
                d.vel.y += buoy * dt;
                d.vel.y *= (1.0 - 0.24 * ts);
                d.vel.y = min(d.vel.y, 1.25);
            }

            let drag = clamp(0.14 * dt * 2.2, 0.0, 0.28);
            d.vel.x += (water_v.x - d.vel.x) * drag;
            d.vel.z += (water_v.z - d.vel.z) * drag;

            let curl = clamp(curl_sum / max(mass_sum * 14.0, 1.0), -2.8, 2.8);
            d.ang_vel += curl * 0.16 * dt;

            let mean_bow = select(mean_surface_y, h_bow / max(w_bow, 1e-6), w_bow > 0.05);
            let mean_stern = select(mean_surface_y, h_stern / max(w_stern, 1e-6), w_stern > 0.05);
            let mean_right = select(mean_surface_y, h_right / max(w_right, 1e-6), w_right > 0.05);
            let mean_left = select(mean_surface_y, h_left / max(w_left, 1e-6), w_left > 0.05);

            let hull_len = max(d.scale * 1.9, 4.0);
            let hull_wid = max(d.scale * 1.5, 3.2);
            let wave_pitch = clamp(atan2(mean_stern - mean_bow, hull_len) * 1.35, -0.58, 0.58);
            let wave_roll = clamp(atan2(mean_left - mean_right, hull_wid) * 1.35, -0.55, 0.55);

            let lateral_slip = (water_v.x - d.vel.x) * right_x + (water_v.z - d.vel.z) * right_z;
            target_pitch = clamp(wave_pitch - d.vel.y * 0.12, -0.62, 0.62);
            target_roll = clamp(wave_roll + lateral_slip * 0.18, -0.60, 0.60);
        } else {
            target_pitch = clamp(-d.vel.y * 0.18, -0.65, 0.65);
            target_roll = clamp(d.ang_vel * 0.35, -0.45, 0.45);
        }

        let spd2 = dot(d.vel, d.vel);
        if (spd2 > 14.44) {
            d.vel *= 3.8 * inverseSqrt(spd2);
        }

        d.pos += d.vel * dt;
        d = resolveDuckBounds(d);

        if (dcount > 2u) {
            if (dcount <= 17u) {
                var dp_acc = vec3f(0.0);
                var dv_acc = vec3f(0.0);
                var da_acc = 0.0;
                for (var j = 1u; j < dcount; j++) {
                    if (j == idx) { continue; }
                    let other = previous[j];
                    if (other.scale <= 0.0) { continue; }
                    let diff = d.pos - other.pos;
                    let min_dist = (d.scale + other.scale) * 0.96;
                    let dist2 = dot(diff, diff);
                    if (dist2 < min_dist * min_dist && dist2 > 1e-4) {
                        let inv_dist = inverseSqrt(dist2);
                        let dist = dist2 * inv_dist;
                        let n = diff * inv_dist;
                        dp_acc += n * ((min_dist - dist) * 0.42);
                        let rel_v = d.vel - other.vel;
                        let vn = dot(rel_v, n);
                        if (vn < 0.0) {
                            dv_acc -= n * (vn * 0.65);
                            da_acc += (n.x * rel_v.z - n.z * rel_v.x) * 0.06;
                        }
                    }
                }
                let dp_acc2 = dot(dp_acc, dp_acc);
                if (dp_acc2 > 6.25) {
                    dp_acc *= 2.5 * inverseSqrt(dp_acc2);
                }
                d.pos += dp_acc;
                d.vel += dv_acc;
                d.ang_vel += da_acc;
                let spd2_acc = dot(d.vel, d.vel);
                if (spd2_acc > 14.44) {
                    d.vel *= 3.8 * inverseSqrt(spd2_acc);
                }
                if (dp_acc2 > 0.0) {
                    d = resolveDuckBounds(d);
                }
            } else {
                s_cur_pos = vec4f(d.pos, d.scale);
                s_cur_vel = d.vel;
            }
        }
    }

    if (dcount > 17u) {
        workgroupBarrier();
        if (is_alive) {
            let my_ps = s_cur_pos;
            let my_v = s_cur_vel;
            var dp_acc = vec3f(0.0);
            var dv_acc = vec3f(0.0);
            var da_acc = 0.0;
            for (var j = 1u + lid; j < dcount; j += 32u) {
                if (j == idx) { continue; }
                let other = previous[j];
                if (other.scale <= 0.0) { continue; }
                let diff = my_ps.xyz - other.pos;
                let min_dist = (my_ps.w + other.scale) * 0.96;
                let dist2 = dot(diff, diff);
                if (dist2 < min_dist * min_dist && dist2 > 1e-4) {
                    let inv_dist = inverseSqrt(dist2);
                    let dist = dist2 * inv_dist;
                    let n = diff * inv_dist;
                    dp_acc += n * ((min_dist - dist) * 0.42);
                    let rel_v = my_v - other.vel;
                    let vn = dot(rel_v, n);
                    if (vn < 0.0) {
                        dv_acc -= n * (vn * 0.65);
                        da_acc += (n.x * rel_v.z - n.z * rel_v.x) * 0.06;
                    }
                }
            }
            s_mv[lid] = vec4f(dp_acc, da_acc);
            s_dv[lid] = dv_acc;
        }
        workgroupBarrier();
        if (lid != 0u || !is_alive) { return; }
        var mp_tot = s_mv[0];
        var mv_tot = s_dv[0];
        for (var k = 1u; k < 32u; k++) {
            mp_tot += s_mv[k];
            mv_tot += s_dv[k];
        }
        var dp = mp_tot.xyz;
        let dp2 = dot(dp, dp);
        if (dp2 > 6.25) {
            dp *= 2.5 * inverseSqrt(dp2);
        }
        d.pos += dp;
        d.vel += mv_tot;
        d.ang_vel += mp_tot.w;
        let spd2 = dot(d.vel, d.vel);
        if (spd2 > 14.44) {
            d.vel *= 3.8 * inverseSqrt(spd2);
        }
        if (dp2 > 0.0) {
            d = resolveDuckBounds(d);
        }
    } else if (lid != 0u || !is_alive) {
        return;
    }

    let dt = dparams.dt;
    d.ang_vel = clamp(d.ang_vel * (1.0 - 0.10 * ts), -0.95, 0.95);
    d.yaw += d.ang_vel * dt;
    if (d.yaw > 3.14159265) { d.yaw -= 6.2831853; }
    if (d.yaw < -3.14159265) { d.yaw += 6.2831853; }

    let rot_alpha = clamp(0.18 * ts, 0.02, 0.35);
    d.pitch = mix(d.pitch, target_pitch, rot_alpha);
    d.roll = mix(d.roll, target_roll, rot_alpha);

    let ql = toFlumeLocal(d.pos);
    if (d.pos.y < 8.0 || ql.z > 158.0 || d.pos.z > f32(box_z) - 3.0) {
        d.scale = 0.0;
        d.vel = vec3f(0.0);
        d.pos = vec3f(-1000.0, -1000.0, -1000.0);
        ducks[idx] = d;
        return;
    }

    atomicAdd(&duck_stats[0], 1u);
    ducks[idx] = d;
}
