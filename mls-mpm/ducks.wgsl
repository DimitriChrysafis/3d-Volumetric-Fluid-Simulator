// Two-way hydrodynamic rigid-body buoyancy, wave-slope pitch/roll rocking, current drag,
// and wood-block collision for floating rubber ducks (boat-ready multi-point hull stencil).
// Slot 0 = Giant Mother Duck perched upright on the level top plinth.
// Slots 1..N = Baby rubber ducks that displace fluid underneath & around them, carve wakes,
// rock with local waves, and wash off the end of the river without respawning.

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

@group(0) @binding(0) var<storage, read_write> ducks: array<Duck>;
@group(0) @binding(1) var<storage, read> cells: array<vec4i>;
@group(0) @binding(2) var<uniform> blocks: BlockUniforms;
@group(0) @binding(3) var<uniform> dparams: DuckSimParams;
@group(0) @binding(4) var<storage, read_write> duck_stats: array<atomic<u32>, 1>;

@compute @workgroup_size(64)
fn updateDucks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= dparams.duck_count) { return; }

    var d = ducks[idx];

    // Slot 0: Giant Mother Duck perched upright on the top plinth (hops when clicked!)
    if (idx == 0u) {
        let t = f32(dparams.frame_seed) * 0.032;
        let b = dparams.mother_bounce;
        let hop = sin(b * 3.14159265) * 8.5;
        d.pos = vec3f(FLUME_CX, blocks.top_y + 9.0 + sin(t) * 0.42 + hop, blocks.top_z - 8.5);
        d.yaw = sin(t * 0.55) * 0.14;
        d.pitch = 0.05 + sin(t * 0.9) * 0.03 + sin(b * 6.2831853) * 0.22;
        d.roll = cos(t * 0.7) * 0.03;
        ducks[0] = d;
        return;
    }

    // Dead duck slot (already washed off the end of the river)
    if (d.scale <= 0.0) { return; }

    let ts = blocks.time_scale;
    let dt = dparams.dt;
    let r = d.scale * 0.86;

    // Duck local horizontal axes (bow = +fwd, starboard = +right)
    let cy_yaw = cos(d.yaw);
    let sy_yaw = sin(d.yaw);
    let fwd = vec2f(sy_yaw, cy_yaw);
    let right = vec2f(cy_yaw, -sy_yaw);

    // Multi-point perimeter + under-keel stencil (samples displaced water collar around & beneath hull)
    let gx0 = i32(floor(d.pos.x));
    let gy0 = i32(floor(d.pos.y));
    let gz0 = i32(floor(d.pos.z));
    let step_h = max(2, i32(round(d.scale * 0.54)));

    let inv_fp = 1.0 / fixed_point_multiplier;
    var mass_sum = 0.0;
    var vel_sum = vec3f(0.0);
    var curl_sum = 0.0;

    // Quadrant surface height accumulators for physical wave-slope pitch & roll rocking
    var h_sum = 0.0;
    var h_w_sum = 0.0;
    var h_bow_sum = 0.0;   var h_bow_w = 0.0;
    var h_stern_sum = 0.0; var h_stern_w = 0.0;
    var h_right_sum = 0.0; var h_right_w = 0.0;
    var h_left_sum = 0.0;  var h_left_w = 0.0;

    for (var ox = -2; ox <= 2; ox++) {
        let dx_w = f32(ox * step_h);
        let cx = clamp(gx0 + ox * step_h, 1, box_x - 2);
        for (var oz = -2; oz <= 2; oz++) {
            let dz_w = f32(oz * step_h);
            let cz = clamp(gz0 + oz * step_h, 1, box_z - 2);
            let col_w = 1.0 / (1.0 + 0.12 * f32(ox * ox + oz * oz));
            var col_top = -1.0;
            var col_mass = 0.0;
            for (var oy = -5; oy <= 4; oy++) {
                let cy = clamp(gy0 + oy, 1, box_y - 2);
                let cell = cells[(cx * box_y + cy) * box_z + cz];
                if (cell.w > 3000000) {
                    let m = f32(cell.w) * inv_fp;
                    let cv = vec3f(f32(cell.x), f32(cell.y), f32(cell.z)) * inv_fp;
                    let w = m * col_w;
                    mass_sum += w;
                    vel_sum += cv * w;
                    curl_sum += (dx_w * cv.z - dz_w * cv.x) * w;
                    col_top = max(col_top, f32(cy) + 0.65);
                    col_mass += m;
                }
            }
            if (col_top > 0.0) {
                let hw = col_w * clamp(col_mass, 0.25, 4.0);
                h_sum += col_top * hw;
                h_w_sum += hw;
                let loc_f = dx_w * fwd.x + dz_w * fwd.y;
                let loc_r = dx_w * right.x + dz_w * right.y;
                if (loc_f > 0.5) {
                    h_bow_sum += col_top * hw * loc_f;
                    h_bow_w += hw * loc_f;
                } else if (loc_f < -0.5) {
                    h_stern_sum += col_top * hw * (-loc_f);
                    h_stern_w += hw * (-loc_f);
                }
                if (loc_r > 0.5) {
                    h_right_sum += col_top * hw * loc_r;
                    h_right_w += hw * loc_r;
                } else if (loc_r < -0.5) {
                    h_left_sum += col_top * hw * (-loc_r);
                    h_left_w += hw * (-loc_r);
                }
            }
        }
    }

    d.vel.y -= 0.30 * dt;

    var in_water = false;
    var wave_pitch = 0.0;
    var wave_roll = 0.0;
    var surge_pitch = 0.0;
    var surge_roll = 0.0;

    if (mass_sum > 0.22 && h_w_sum > 0.0) {
        in_water = true;
        let mean_surface_y = h_sum / h_w_sum;
        let water_v = vel_sum / mass_sum;

        // Genuine draft: duck belly sits submerged IN the water (~0.40 * scale deep) so it displaces fluid & carves wakes
        let target_y = mean_surface_y + d.scale * 0.16;
        let sub = target_y - d.pos.y;
        if (sub > -d.scale * 1.15) {
            let buoy = clamp(sub * 0.48, -0.35, 0.85);
            d.vel.y += buoy * dt;
            d.vel.y *= 1.0 - 0.24 * ts;
            d.vel.y = min(d.vel.y, 1.25);

            // Physical fluid drag with inertia (keeps real relative velocity during surges/splashes so wakes stay crisp!)
            let drag = clamp(0.14 * dt * 2.2, 0.0, 0.28);
            let v_rel = water_v - d.vel;
            d.vel.x += v_rel.x * drag;
            d.vel.z += v_rel.z * drag;

            // Hydrodynamic eddy yaw torque from water vorticity around the hull
            let curl = clamp(curl_sum / (mass_sum * max(f32(step_h) * 3.2, 1.0)), -2.8, 2.8);
            d.ang_vel += curl * 0.16 * dt;

            // Wave-slope pitch & roll from actual bow/stern and port/starboard water heights
            let h_bow = select(mean_surface_y, h_bow_sum / h_bow_w, h_bow_w > 0.05);
            let h_stern = select(mean_surface_y, h_stern_sum / h_stern_w, h_stern_w > 0.05);
            let h_right = select(mean_surface_y, h_right_sum / h_right_w, h_right_w > 0.05);
            let h_left = select(mean_surface_y, h_left_sum / h_left_w, h_left_w > 0.05);

            let hull_len = max(d.scale * 1.9, 4.0);
            let hull_wid = max(d.scale * 1.5, 3.5);
            wave_pitch = clamp(atan2(h_stern - h_bow, hull_len) * 1.35, -0.58, 0.58);
            wave_roll = clamp(atan2(h_right - h_left, hull_wid) * 1.35, -0.55, 0.55);

            // Dynamic surge/heeling torque when fast waves hit the bow or flanks
            let v_rel_fwd = v_rel.x * fwd.x + v_rel.z * fwd.y;
            let v_rel_right = v_rel.x * right.x + v_rel.z * right.y;
            surge_pitch = clamp(-v_rel_fwd * 0.16, -0.25, 0.25);
            surge_roll = clamp(v_rel_right * 0.20, -0.28, 0.28);
        }
    } else {
        d.vel *= 1.0 - 0.004 * ts;
    }

    let spd = length(d.vel);
    if (spd > 4.2) {
        d.vel *= 4.2 / spd;
    }

    d.pos += d.vel * dt;

    // Collide with slanted deck and all modular wooden blocks (including drag impulse!)
    let sd = sceneSdfDist(d.pos);
    if (sd < r) {
        let n = sceneSdfNormalAt(d.pos, sd);
        d.pos += n * (r - sd);
        let v_obs = sceneObstacleVelocity(d.pos);
        let v_rel = d.vel - v_obs;
        let vn = dot(v_rel, n);
        if (vn < 0.0) {
            d.vel = v_rel - 1.35 * vn * n + v_obs;
            d.vel *= 0.88;
            d.ang_vel += (n.x * v_rel.z - n.z * v_rel.x) * 0.10;
        }
    }

    // Invisible boundary containment along the minimalist wall-free deck edges
    if (d.pos.x < 19.0 + r) {
        d.pos.x = 19.0 + r;
        d.vel.x = abs(d.vel.x) * 0.55;
    } else if (d.pos.x > 209.0 - r) {
        d.pos.x = 209.0 - r;
        d.vel.x = -abs(d.vel.x) * 0.55;
    }

    let ql = toFlumeLocal(d.pos);
    let deck_t = vec3f(0.0, -blocks.flume_sin, blocks.flume_cos);
    let deck_n = vec3f(0.0, blocks.flume_cos, blocks.flume_sin);
    if (ql.z < -133.5) {
        d.pos += deck_t * (-133.5 - ql.z);
        let vt = dot(d.vel, deck_t);
        if (vt < 0.0) { d.vel -= deck_t * (1.5 * vt); }
    }
    if (ql.z < 136.0 && ql.y < r) {
        d.pos += deck_n * (r - ql.y);
        let vn = dot(d.vel, deck_n);
        if (vn < 0.0) { d.vel -= deck_n * (1.25 * vn); }
    }

    // Duck-to-duck elastic separation (skip slot 0 mother duck & dead ducks)
    let j_step = max(1u, dparams.duck_count / 160u);
    let j_start = 1u + ((idx + dparams.frame_seed) % j_step);
    for (var j = j_start; j < dparams.duck_count; j += j_step) {
        if (j == idx) { continue; }
        let other = ducks[j];
        if (other.scale <= 0.0) { continue; }
        let diff = d.pos - other.pos;
        let min_d = (d.scale + other.scale) * 0.90;
        let dist2 = dot(diff, diff);
        if (dist2 > 1e-8 && dist2 < min_d * min_d) {
            let dist = sqrt(dist2);
            let dir = diff / dist;
            let push = (min_d - dist) * 0.38;
            d.pos += dir * push;
            d.vel += dir * push * 0.35;
        }
    }

    let h_spd = length(d.vel.xz);
    if (h_spd > 0.25 && in_water) {
        let target_yaw = atan2(d.vel.x, d.vel.z);
        var diff_yaw = target_yaw - d.yaw;
        diff_yaw = atan2(sin(diff_yaw), cos(diff_yaw));
        d.ang_vel += diff_yaw * 0.08 * dt;
    }
    d.ang_vel *= 1.0 - 0.07 * ts;
    d.yaw += d.ang_vel * dt;

    // Physically driven wave pitch & roll + vertical heave tilt + gentle righting stability
    let target_pitch = clamp(wave_pitch + surge_pitch - d.vel.y * 0.18 + 0.05, -0.62, 0.62);
    let target_roll = clamp(wave_roll + surge_roll - d.ang_vel * 0.22, -0.58, 0.58);
    let att_rate = select(0.08, 0.20, in_water) * ts;
    d.pitch = mix(d.pitch, target_pitch, clamp(att_rate, 0.0, 0.45));
    d.roll = mix(d.roll, target_roll, clamp(att_rate, 0.0, 0.45));

    // Wash off the end of the river and vanish cleanly (NO respawn!)
    if (ql.z > 136.5 || d.pos.y < 3.0) {
        d.scale = 0.0;
        d.pos = vec3f(0.0, -500.0, 0.0);
        d.vel = vec3f(0.0);
        ducks[idx] = d;
        return;
    }

    atomicAdd(&duck_stats[0], 1u);
    ducks[idx] = d;
}
