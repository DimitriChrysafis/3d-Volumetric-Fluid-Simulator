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
// 1 KB workgroup duck cache (4 vec4f per duck x 16)
var<workgroup> wg_dc: array<vec4f, 64>;

fn applyDuckFluidCoupling(p: vec3f, v_in: vec3f, nd: u32, ts: f32) -> vec3f {
    var v = v_in;
    for (var di = 0u; di < nd; di++) {
        let base = di * 4u;
        let d0 = wg_dc[base];
        let rel = p - d0.xyz;
        if (dot(rel, rel) > d0.w) {
            continue;
        }
        let d2 = wg_dc[base + 2u];
        let d3 = wg_dc[base + 3u];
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
            let d1 = wg_dc[base + 1u];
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
    return vec2<u32>(pack2x16float(v.xy), pack2x16float(vec2f(v.z, f32(mass) * inv_fixed_point_multiplier)));
}

fn processCell(ci: u32, mass: i32, ix: i32, iy: i32, iz: i32, sdf_flags: u32, nd: u32, ts: f32, grav: f32) -> vec2<u32> {
    var v = processCellCore(ci, mass, grav);

    if (ALPINE && blocks.top_y < 174.0 && blocks.top_y > 71.0 && iz >= 103 && iz <= 114) {
        let p = vec3f(f32(ix), f32(iy), f32(iz));
        let level = panelHeight(blocks.top_y, clamp(round((p.x-114.0)/29.0),-2.0,2.0));
        let offset = p.y - level;
        let shear = (1.0 - smoothstep(2.0,7.0,abs(p.z-108.0))) * (1.0 - smoothstep(3.0,15.0,abs(offset-4.0)));
        let eddy = sin(p.yzx*vec3f(0.74,0.48,0.63) + sin(p.zxy*0.45) + vec3f(0.1,0.03,0.08)*level);
        let jet = smoothstep(0.08,0.93,cos(p.x*0.22 + p.y*0.079));
        v += ts*shear*vec3f(eddy.x*0.42, eddy.y*0.31-0.19+0.26*jet, 0.25+eddy.z*0.31);
    }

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
                        let base = slot * 4u;
                        let s = dk.scale;
                        let br = s * 1.20 + 0.90;
                        wg_dc[base] = vec4f(dk.pos, br * br);
                        wg_dc[base + 1u] = vec4f(dk.vel, dk.ang_vel);
                        wg_dc[base + 2u] = vec4f(cos(dk.yaw), sin(dk.yaw), s, 1.0 / (0.86 * s));
                        wg_dc[base + 3u] = vec4f(1.0 / (0.58 * s), 1.0 / (1.08 * s), 0.0, 0.0);
                    }
                }
            }
        }
    }
    workgroupBarrier();

    let sdf_flags = wg_sdf_flags;
    let nd = select(0u, min(atomicLoad(&wg_duck_cnt), 16u), dcount > 1u);
    let ts = blocks.time_scale;
    let grav = select(0.34, 0.11, ALPINE) * dt * ts;

    let bx_i = i32(bx * 8u);
    let by_i = i32(by * 8u);
    let bz_i = i32(bz * 8u);
    let interior = (sdf_flags & 0x5FFu) == 0u && nd == 0u
        && bx_i >= 2 && bx_i + 7 <= max_x
        && by_i >= 2 && by_i + 7 <= max_y
        && bz_i >= 2 && bz_i + 7 <= max_z;

    let base = slot << 9u;
    let loc0 = (local_id.z << 6u) | (local_id.y << 3u) | local_id.x;
    let i0 = base | loc0;
    let loc1 = loc0 + 32u;
    let i1 = i0 + 32u;

    if (interior) {
        let m0 = brick_mass.cells[i0];
        let m1 = brick_mass.cells[i1];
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
        let m0 = brick_mass.cells[i0];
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
        let m1 = brick_mass.cells[i1];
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
