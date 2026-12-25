// Sparse 8x8x8 brick-pool updateGrid:
// - Streams contiguous 2 KiB mass + 6 KiB vel bricks directly by pool slot (wg_id.x)
// - Reads 4B mass first; skips 12B vel completely on empty cells
// - 1 KB WG duck cache + 6.96 cull radius
// Prepended with sceneSdf.wgsl at pipeline creation.

struct BrickVelBlock {
    vx: array<i32, 512>,
    vy: array<i32, 512>,
    vz: array<i32, 512>,
}

struct BrickVel {
    bricks: array<BrickVelBlock>,
}

struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec2<u32>>,
}

struct BrickMass {
    map: array<i32, 35964>,
    bricks: array<u32, 24576>,
    hdr: array<u32, 4>,
    cells: array<i32>,
}

override dt: f32 = 0.20;
override inv_fixed_point_multiplier: f32 = 9.5367431640625e-7;
override box_x: i32 = 228;
override box_y: i32 = 246;
override box_z: i32 = 318;
override max_x: i32 = 225;
override max_y: i32 = 243;
override max_z: i32 = 315;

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

@group(0) @binding(0) var<storage, read_write> brick_vel: BrickVel;
@group(0) @binding(1) var<storage, read_write> brick_mass: BrickMass;
@group(0) @binding(2) var<storage, read_write> brick_vel_f16: BrickVelF16;
@group(0) @binding(3) var<uniform> blocks: BlockUniforms;
@group(0) @binding(4) var<storage, read> ducks: array<Duck>;
@group(0) @binding(5) var<uniform> dparams: DuckSimParams;

var<workgroup> wg_sdf_flags: u32;
var<workgroup> wg_duck_cnt: atomic<u32>;
var<workgroup> wg_has_mass: atomic<u32>;
struct Hull { pos: vec4f, vel: vec4f, rot: vec4f, inv: vec2f }
var<workgroup> wg_dc: array<Hull, 16>;

fn duckHull(dk: Duck) -> Hull {
    let s = dk.scale;
    let br = s * 1.20 + 0.90;
    return Hull(vec4f(dk.pos, br * br), vec4f(dk.vel, dk.ang_vel),
                vec4f(cos(dk.yaw), sin(dk.yaw), s, 1.0 / (0.86 * s)),
                vec2f(1.0 / (0.58 * s), 1.0 / (1.08 * s)));
}

fn applyDuckFluidCoupling(p: vec3f, v_in: vec3f, nd: u32, ts: f32) -> vec3f {
    var v = v_in;
    for (var di = 0u; di < nd; di++) {
        var hull: Hull;
        var rel: vec3f;
        if (nd > 16u) {
            let dk = ducks[di + 1u];
            if (dk.scale <= 0.0) { continue; }
            rel = p - dk.pos;
            let br = dk.scale * 1.20 + 0.90;
            if (dot(rel, rel) > br * br) { continue; }
            hull = duckHull(dk);
        } else {
            hull = wg_dc[di];
            rel = p - hull.pos.xyz;
            if (dot(rel, rel) > hull.pos.w) { continue; }
        }
        let d2 = hull.rot;
        let d3 = hull.inv;
        let cy = d2.x;
        let sy = d2.y;
        let s = d2.z;
        let q = vec3f(
            rel.x * cy - rel.z * sy,
            rel.y + 0.02 * s,
            rel.x * sy + rel.z * cy + 0.05 * s,
        );
        let inv_r = vec3f(d2.w, d3.x, d3.y);
        let p1 = q * inv_r;
        let k0 = length(p1);
        let g = p1 * inv_r;
        let k1 = length(g);
        let sd = k0 * (k0 - 1.0) / max(k1, 1e-4);
        if (sd < 0.72) {
            let n_loc = select(vec3f(0.0, 1.0, 0.0), g * (1.0 / k1), k1 > 1e-5);
            let n = vec3f(
                n_loc.x * cy + n_loc.z * sy,
                n_loc.y,
                -n_loc.x * sy + n_loc.z * cy,
            );
            let d1 = hull.vel;
            let v_hull = clamp(
                d1.xyz + vec3f(d1.w * rel.z, 0.0, -d1.w * rel.x),
                vec3f(-3.6),
                vec3f(3.6),
            );
            let v_rel = v - v_hull;
            let vn = dot(v_rel, n);
            if (vn < 0.0) {
                let blend = clamp((0.72 - sd) / 0.72, 0.0, 1.0);
                let v_t = v_rel - vn * n;
                let v_reflected = v_t * (1.0 - 0.05 * ts) + v_hull;
                v = mix(v, v_reflected, blend);
            }
        }
    }
    return v;
}

fn processCellCore(ci: u32, mass: i32, grav: f32) -> vec3f {
    let inv_mass = 1.0 / f32(mass);
    let bslot = ci >> 9u;
    let bloc = ci & 511u;
    let vx = f32(brick_vel.bricks[bslot].vx[bloc]) * inv_mass;
    let vy = f32(brick_vel.bricks[bslot].vy[bloc]) * inv_mass - grav;
    let vz = f32(brick_vel.bricks[bslot].vz[bloc]) * inv_mass;
    return vec3f(vx, vy, vz);
}

fn clampAndPack(v_in: vec3f, mass: i32) -> vec2<u32> {
    var v = v_in;
    let v2 = dot(v, v);
    if (v2 > 36.0) {
        v *= 6.0 * inverseSqrt(v2);
    }
    if (any(v != v)) {
        v = vec3f(0.0);
    }
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(vec2f(v.z, min(f32(mass) * inv_fixed_point_multiplier, 65504.0))));
}

fn processCell(ci: u32, mass: i32, ix: i32, iy: i32, iz: i32, sdf_flags: u32, nd: u32, ts: f32, grav: f32) -> vec2<u32> {
    var v = processCellCore(ci, mass, grav);

    if ((sdf_flags & 0x5FFu) != 0u || nd > 0u) {
        let p = vec3f(f32(ix), f32(iy), f32(iz));
        if ((sdf_flags & 0x5FFu) != 0u) {
            let q = toFlumeLocal(p);
            let hit = evalSceneSdfHit(p, q, sdf_flags, 0.75);
            if (hit.x < 0.75) {
                let n = hit.yzw;
                let v_obs = sceneObstacleVelocity(p);
                let v_rel = v - v_obs;
                let vn = dot(v_rel, n);
                if (vn < 0.0) {
                    let v_t = v_rel - vn * n;
                    let fric = 1.0 - 0.014 * ts;
                    v = v_t * fric + v_obs;
                }
            }
        }
        if (nd > 0u) {
            v = applyDuckFluidCoupling(p, v, nd, ts);
        }
    }

    if (ix < 2 || ix > max_x) { v.x = 0.0; }
    if (iy < 2 || iy > max_y) { v.y = 0.0; }
    if (iz < 2 || iz > max_z) { v.z = 0.0; }

    return clampAndPack(v, mass);
}

@compute @workgroup_size(8, 4, 8)
fn updateGrid(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let slot = wg_id.x;
    let packed = brick_mass.bricks[slot];
    let base = slot << 9u;
    let loc0 = (local_id.z << 6u) | (local_id.y << 3u) | local_id.x;
    let i0 = base | loc0;
    let loc1 = loc0 + 32u;
    let i1 = i0 + 32u;
    let m0 = brick_mass.cells[i0];
    let m1 = brick_mass.cells[i1];
    let bx = packed >> 16u;
    let by = (packed >> 8u) & 255u;
    let bz = packed & 255u;

    let lid = (local_id.z << 5u) | (local_id.y << 3u) | local_id.x;
    let block_lo = vec3f(f32(bx * 8u), f32(by * 8u), f32(bz * 8u));
    let block_center = block_lo + vec3f(3.5);

    if (lid == 0u) {
        wg_sdf_flags = computeWgSdfFlagsAabb(block_lo, block_lo + vec3f(7.0), 0.0, 0.75);
    }

    let dcount = dparams.duck_count;
    if (dcount > 1u) {
        for (var j = 1u + lid; j < dcount; j += 256u) {
            let dk = ducks[j];
            if (dk.scale > 0.0) {
                let diff = dk.pos - block_center;
                let rad = 6.963 + dk.scale * 1.20;
                if (dot(diff, diff) < rad * rad) {
                    let slot = atomicAdd(&wg_duck_cnt, 1u);
                    if (slot < 16u) {
                        wg_dc[slot] = duckHull(dk);
                    }
                }
            }
        }
    }
    if ((m0 | m1) != 0 && atomicLoad(&wg_has_mass) == 0u) {
        atomicStore(&wg_has_mass, 1u);
    }
    workgroupBarrier();

    if (atomicLoad(&wg_has_mass) == 0u) {
        if (lid == 0u) {
            let blocks_y = u32(box_y + 7) >> 3u;
            let blocks_z = u32(box_z + 7) >> 3u;
            brick_vel_f16.map[(bx * blocks_y + by) * blocks_z + bz] = 0u;
        }
        return;
    }

    let sdf_flags = wg_sdf_flags;
    let n = atomicLoad(&wg_duck_cnt);
    let nd = select(n, dcount - 1u, n > 16u);
    let ts = blocks.time_scale;
    let grav = 0.34 * dt * ts;

    let bx_i = i32(bx * 8u);
    let by_i = i32(by * 8u);
    let bz_i = i32(bz * 8u);
    let interior = (sdf_flags & 0x5FFu) == 0u && nd == 0u
        && bx_i >= 2 && bx_i + 7 <= max_x
        && by_i >= 2 && by_i + 7 <= max_y
        && bz_i >= 2 && bz_i + 7 <= max_z;

    if (interior) {
        if (m0 > 0) {
            brick_vel_f16.cells[i0] = clampAndPack(processCellCore(i0, m0, grav), m0);
            brick_vel.bricks[slot].vx[loc0] = 0;
            brick_vel.bricks[slot].vy[loc0] = 0;
            brick_vel.bricks[slot].vz[loc0] = 0;
            brick_mass.cells[i0] = 0;
        } else {
            if (m0 != 0) {
                brick_vel.bricks[slot].vx[loc0] = 0;
                brick_vel.bricks[slot].vy[loc0] = 0;
                brick_vel.bricks[slot].vz[loc0] = 0;
                brick_mass.cells[i0] = 0;
            }
            brick_vel_f16.cells[i0] = vec2<u32>(0u);
        }
        if (m1 > 0) {
            brick_vel_f16.cells[i1] = clampAndPack(processCellCore(i1, m1, grav), m1);
            brick_vel.bricks[slot].vx[loc1] = 0;
            brick_vel.bricks[slot].vy[loc1] = 0;
            brick_vel.bricks[slot].vz[loc1] = 0;
            brick_mass.cells[i1] = 0;
        } else {
            if (m1 != 0) {
                brick_vel.bricks[slot].vx[loc1] = 0;
                brick_vel.bricks[slot].vy[loc1] = 0;
                brick_vel.bricks[slot].vz[loc1] = 0;
                brick_mass.cells[i1] = 0;
            }
            brick_vel_f16.cells[i1] = vec2<u32>(0u);
        }
        return;
    }

    let z = bz_i + i32(local_id.x);
    let x = bx_i + i32(local_id.z);
    let xz_in = x < box_x && z < box_z;

    let y0 = by_i + i32(local_id.y);
    if (xz_in && y0 < box_y) {
        if (m0 > 0) {
            brick_vel_f16.cells[i0] = processCell(i0, m0, x, y0, z, sdf_flags, nd, ts, grav);
            brick_vel.bricks[slot].vx[loc0] = 0;
            brick_vel.bricks[slot].vy[loc0] = 0;
            brick_vel.bricks[slot].vz[loc0] = 0;
            brick_mass.cells[i0] = 0;
        } else {
            if (m0 != 0) {
                brick_vel.bricks[slot].vx[loc0] = 0;
                brick_vel.bricks[slot].vy[loc0] = 0;
                brick_vel.bricks[slot].vz[loc0] = 0;
                brick_mass.cells[i0] = 0;
            }
            brick_vel_f16.cells[i0] = vec2<u32>(0u);
        }
    }
    let y1 = y0 + 4;
    if (xz_in && y1 < box_y) {
        if (m1 > 0) {
            brick_vel_f16.cells[i1] = processCell(i1, m1, x, y1, z, sdf_flags, nd, ts, grav);
            brick_vel.bricks[slot].vx[loc1] = 0;
            brick_vel.bricks[slot].vy[loc1] = 0;
            brick_vel.bricks[slot].vz[loc1] = 0;
            brick_mass.cells[i1] = 0;
        } else {
            if (m1 != 0) {
                brick_vel.bricks[slot].vx[loc1] = 0;
                brick_vel.bricks[slot].vy[loc1] = 0;
                brick_vel.bricks[slot].vz[loc1] = 0;
                brick_mass.cells[i1] = 0;
            }
            brick_vel_f16.cells[i1] = vec2<u32>(0u);
        }
    }
}
