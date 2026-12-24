// Two-Way Fluid-Rigid Body Floating Rubber Duck Physics (GPU Compute)
// - Split cell_mass (4B) + cell_vel (12B): checks cell_mass > 3000000 before loading cell_vel!
// - Hoisted stencil row/col indexing + last_wet_cy + single reused toFlumeLocal(d.pos)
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

var<workgroup> s_mv: array<vec4f, 64>;
var<workgroup> s_curl: array<f32, 64>;
var<workgroup> s_col_top: array<atomic<u32>, 25>;
var<workgroup> s_cur_pos: vec4f;
var<workgroup> s_cur_vel: vec3f;
var<workgroup> s_dv: array<vec3f, 64>;

@compute @workgroup_size(64)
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

    var mass_sum = 0.0;
    var vel_sum = vec3f(0.0);
    var curl_sum = 0.0;

    if (is_alive) {
        let ny = u32(cy_hi - cy_lo + 1);
        let total_cells = 25u * ny;
        for (var s = lid; s < total_cells; s += 64u) {
            let ky = s / 25u;
            let col = s - ky * 25u;
            let ox_u = col / 5u;
            let oz_u = col - ox_u * 5u;
            let ox = i32(ox_u) - 2;
            let oz = i32(oz_u) - 2;
            let cx = clamp(cx0 + ox * step_h, 0, max_x_i);
            let cz = clamp(cz0 + oz * step_h, 0, max_z_i);
            let cy = cy_lo + i32(ky);
            let bi = ((u32(cx) >> 3u) * blocks_y + (u32(cy) >> 3u)) * blocks_z + (u32(cz) >> 3u);
            let s1 = brick_vel_f16.map[bi];
            if (s1 > 0u) {
                let gi = ((s1 - 1u) << 9u) | ((u32(cx) & 7u) << 6u) | ((u32(cy) & 7u) << 3u) | (u32(cz) & 7u);
                let cv = brick_vel_f16.cells[gi];
                if ((cv.y >> 16u) > wet_mass_threshold_f16) {
                    let vy_m = unpack2x16float(cv.y);
                    let m = vy_m.y;
                    let cvel = vec3f(unpack2x16float(cv.x), vy_m.x);
                    let w_col = 1.0 / (1.0 + 0.12 * f32(ox * ox + oz * oz));
                    let w = m * w_col;
                    let dx_w = f32(cx - cx0);
                    let dz_w = f32(cz - cz0);
                    mass_sum += w;
                    vel_sum += cvel * w;
                    curl_sum += (dx_w * cvel.z - dz_w * cvel.x) * w;
                    atomicMax(&s_col_top[col], u32(cy + 1));
                }
            }
        }
    }

    s_mv[lid] = vec4f(vel_sum, mass_sum);
    s_curl[lid] = curl_sum;
    workgroupBarrier();

    if (lid < 8u) {
        var mv = s_mv[lid];
        var cu = s_curl[lid];
        for (var k = 1u; k < 8u; k++) {
            mv += s_mv[lid + k * 8u];
            cu += s_curl[lid + k * 8u];
        }
        s_mv[lid] = mv;
        s_curl[lid] = cu;
    }
    workgroupBarrier();

    var ql = vec3f(0.0);
    var target_pitch = 0.0;
    var target_roll = 0.0;
    let ts = blocks.time_scale;
    let dcount = dparams.duck_count;

    if (is_alive && lid == 0u) {
        var mv_tot = s_mv[0];
        curl_sum = s_curl[0];
        for (var k = 1u; k < 8u; k++) {
            mv_tot += s_mv[k];
            curl_sum += s_curl[k];
        }
        vel_sum = mv_tot.xyz;
        mass_sum = mv_tot.w;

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
                let top1 = atomicLoad(&s_col_top[row_base + u32(oz + 2)]);
                if (top1 > 0u) {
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

            let mean_bow = select(mean_surface_y, h_bow / w_bow, w_bow > 0.05);
            let mean_stern = select(mean_surface_y, h_stern / w_stern, w_stern > 0.05);
            let mean_right = select(mean_surface_y, h_right / w_right, w_right > 0.05);
            let mean_left = select(mean_surface_y, h_left / w_left, w_left > 0.05);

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

        let duck_r = d.scale * 0.92;
        let flume_r = d.scale * 0.56;
        ql = toFlumeLocal(d.pos);
        let cnt = min(blocks.count, 8u);
        let all_planks = select((1u << cnt) - 1u, 0u, cnt == 0u);
        let hit = evalSceneSdfHit(d.pos, ql, 0x500u | all_planks, duck_r);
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

        if (dcount > 2u) {
            s_cur_pos = vec4f(d.pos, d.scale);
            s_cur_vel = d.vel;
        }
    }

    if (dcount > 2u) {
        workgroupBarrier();
        let my_ps = s_cur_pos;
        let my_v = s_cur_vel;
        var dp_acc = vec3f(0.0);
        var dv_acc = vec3f(0.0);
        var da_acc = 0.0;
        if (is_alive) {
            for (var j = 1u + lid; j < dcount; j += 64u) {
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
        }
        s_mv[lid] = vec4f(dp_acc, da_acc);
        s_dv[lid] = dv_acc;
        workgroupBarrier();
        if (lid < 8u) {
            var mp = s_mv[lid];
            var mv = s_dv[lid];
            for (var k = 1u; k < 8u; k++) {
                mp += s_mv[lid + k * 8u];
                mv += s_dv[lid + k * 8u];
            }
            s_mv[lid] = mp;
            s_dv[lid] = mv;
        }
        workgroupBarrier();
        if (lid != 0u || !is_alive) { return; }
        var mp_tot = s_mv[0];
        var mv_tot = s_dv[0];
        for (var k = 1u; k < 8u; k++) {
            mp_tot += s_mv[k];
            mv_tot += s_dv[k];
        }
        d.pos += mp_tot.xyz;
        d.vel += mv_tot;
        d.ang_vel += mp_tot.w;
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

    if (d.pos.y < 2.2) {
        d.pos.y = 2.2;
        d.vel.y = max(d.vel.y, 0.0);
    }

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
