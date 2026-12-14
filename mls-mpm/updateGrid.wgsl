override fixed_point_multiplier: f32 = 1e7;
override dt: f32 = 0.20;
override box_x: u32 = 228u;
override box_y: u32 = 246u;
override box_z: u32 = 318u;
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

@group(0) @binding(0) var<storage, read_write> cells: array<vec4i>;
@group(0) @binding(2) var<storage, read> active_blocks: array<u32>;
@group(0) @binding(3) var<uniform> blocks: BlockUniforms;
@group(0) @binding(4) var<storage, read> ducks: array<Duck>;
@group(0) @binding(5) var<uniform> dparams: DuckSimParams;

var<workgroup> wg_sdf_flags: u32;
var<workgroup> wg_duck_cnt: atomic<u32>;
var<workgroup> wg_ducks: array<u32, 16>;

fn applyDuckGridCoupling(v_in: vec3f, p: vec3f, nd: u32, ts: f32) -> vec3f {
    var v = v_in;
    for (var di = 0u; di < nd; di++) {
        let dk = ducks[wg_ducks[di]];
        let s = dk.scale;
        let rel = p - dk.pos;
        let bound_r = s * 1.25 + 1.4;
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

        if (sd < 1.25) {
            let n_loc = select(vec3f(0.0, 1.0, 0.0), normalize(p1 * inv_r), k1 > 1e-5);
            let n = vec3f(
                n_loc.x * cy + n_loc.z * sy,
                n_loc.y,
                -n_loc.x * sy + n_loc.z * cy,
            );
            let v_hull = clamp(
                dk.vel + vec3f(dk.ang_vel * rel.z, 0.0, -dk.ang_vel * rel.x),
                vec3f(-3.6),
                vec3f(3.6),
            );
            var v_rel = v - v_hull;

            if (sd < 0.72) {
                let vn = dot(v_rel, n);
                if (vn < 0.0) {
                    v_rel -= vn * n;
                }
                // Displace fluid cleanly outward/underneath the submerged hull to form V-wakes & bow ripples (no vertical geysers)
                let pen = clamp(0.72 - sd, 0.0, 0.85);
                let n_wake = normalize(vec3f(n.x, min(n.y, 0.25), n.z));
                v_rel += n_wake * (pen * 0.46 * ts);
                v_rel *= 1.0 - 0.07 * ts;
                v = v_rel + v_hull;
            } else {
                // Soft viscous hull boundary layer outside the solid surface
                let w_bl = (1.25 - sd) * (0.10 * ts);
                v = mix(v, v_hull, w_bl);
            }
        }
    }
    return v;
}

fn processCell(
    cell: vec4i,
    zero_x: bool,
    zero_y: bool,
    zero_z: bool,
    ix: i32,
    iy: i32,
    iz: i32,
    sdf_flags: u32,
    nd: u32,
) -> vec4i {
    let ts = blocks.time_scale;
    let sim_dt = dt * ts;
    let inv_mass = 1.0 / f32(cell.w);
    var v = vec3f(
        f32(cell.x) * inv_mass,
        f32(cell.y) * inv_mass + -0.34 * sim_dt,
        f32(cell.z) * inv_mass,
    );

    if ((sdf_flags & 0x1FFu) != 0u || nd > 0u) {
        let p = vec3f(f32(ix), f32(iy), f32(iz));
        if ((sdf_flags & 0x1FFu) != 0u) {
            let q = toFlumeLocal(p);
            let d = sceneSdfDistBoundMasked(p, q, 0.85, sdf_flags);
            if (d < 0.85) {
                let n = sceneSdfNormalAtMasked(p, q, d, sdf_flags);
                let v_obs = sceneObstacleVelocity(p);
                var v_rel = v - v_obs;
                let vn = dot(v_rel, n);
                if (vn < 0.0) {
                    v_rel -= vn * n;
                    v_rel *= 1.0 - 0.008 * ts;
                }
                v = v_rel + v_obs;
            }
        }
        if (nd > 0u) {
            v = applyDuckGridCoupling(v, p, nd, ts);
        }
    }

    let out_vx = select(i32(v.x * fixed_point_multiplier), 0, zero_x);
    let out_vy = select(i32(v.y * fixed_point_multiplier), 0, zero_y);
    let out_vz = select(i32(v.z * fixed_point_multiplier), 0, zero_z);

    return vec4i(out_vx, out_vy, out_vz, cell.w);
}

@compute @workgroup_size(8, 8, 4)
fn updateGrid(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let packed = active_blocks[wg_id.x];
    let bx = packed >> 16u;
    let by = (packed >> 8u) & 255u;
    let bz = packed & 255u;

    let lid = local_id.z * 64u + local_id.y * 8u + local_id.x;
    let wg_center = vec3f(f32(bx * 8u) + 3.5, f32(by * 8u) + 3.5, f32(bz * 8u) + 3.5);

    if (lid == 0u) {
        wg_sdf_flags = computeWgSdfFlags(wg_center, 6.96);
        atomicStore(&wg_duck_cnt, 0u);
    }
    workgroupBarrier();

    // Cooperative spatial culling of live baby ducks against this 8x8x8 block (97%+ blocks have 0 ducks!)
    let dcount = dparams.duck_count;
    if (dcount > 1u) {
        for (var j = 1u + lid; j < dcount; j += 256u) {
            let dk = ducks[j];
            if (dk.scale > 0.0) {
                let diff = dk.pos - wg_center;
                let rad = 6.96 + dk.scale * 1.28 + 1.35;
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

    // Coalesced mapping: warp-contiguous local_id.x -> contiguous z axis
    let z = bz * 8u + local_id.x;
    let y = by * 8u + local_id.y;
    if (y >= box_y || z >= box_z) { return; }

    let sdf_flags = wg_sdf_flags;
    let yz = y * box_z + z;
    let stride_x = box_y * box_z;
    let iy = i32(y);
    let iz = i32(z);
    let zero_y = iy < 2 || iy > max_y;
    let zero_z = iz < 4 || iz > max_z;

    for (var k = 0u; k < 2u; k++) {
        let x = bx * 8u + local_id.z + k * 4u;
        if (x < box_x) {
            let idx = x * stride_x + yz;
            let cell = cells[idx];
            if (cell.w > 0) {
                let ix = i32(x);
                let zero_x = ix < 19 || ix > 209 || ix > max_x;
                cells[idx] = processCell(cell, zero_x, zero_y, zero_z, ix, iy, iz, sdf_flags, nd);
            }
        }
    }
}
