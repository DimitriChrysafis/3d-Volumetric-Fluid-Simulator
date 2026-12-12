struct SimUniforms {
    real_box_size: vec3f,
    _pad0: u32,
    wall_velocity_z: f32,
    boundary_width: f32,
    particle_count: u32,
    _pad1: u32,
}

override fixed_point_multiplier: f32 = 1e7;
override dt: f32 = 0.20;
override box_x: u32 = 100u;
override box_y: u32 = 190u;
override box_z: u32 = 220u;
override max_x: i32 = 97;
override max_y: i32 = 187;

@group(0) @binding(0) var<storage, read_write> cells: array<vec4i>;
@group(0) @binding(1) var<uniform> sim_state: SimUniforms;
@group(0) @binding(2) var<storage, read> active_blocks: array<u32>;

fn processCell(
    cell: vec4i,
    zero_x: bool,
    zero_y: bool,
    z: i32,
    max_z: i32,
    piston_active: bool,
    piston_wall_z: f32,
    wall_vel_z: f32,
    bw: f32,
    inv_bw: f32,
) -> vec4i {
    let inv_mass = 1.0 / f32(cell.w);
    let vx = f32(cell.x) * inv_mass;
    let vy = f32(cell.y) * inv_mass;
    let vz = f32(cell.z) * inv_mass;

    var out_vx = select(i32(vx * fixed_point_multiplier), 0, zero_x);
    var out_vy = select(i32((vy + -0.3 * dt) * fixed_point_multiplier), 0, zero_y);
    var out_vz = select(i32(vz * fixed_point_multiplier), 0, z < 2 || z > max_z);

    if (piston_active) {
        let wall_distance = max(piston_wall_z - f32(z), 0.0);
        if (wall_distance < bw) {
            let influence = clamp((bw - wall_distance) * inv_bw, 0.0, 1.0);
            let wall_vz = mix(vz, wall_vel_z, influence);
            let target_vz = min(vz, wall_vz);
            out_vz = i32(target_vz * fixed_point_multiplier);
        }
    }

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

    let x = bx * 8u + local_id.x;
    let y = by * 8u + local_id.y;
    if (x >= box_x || y >= box_y) { return; }

    let z0 = bz * 8u + local_id.z;
    let z1 = z0 + 4u;
    let row = (x * box_y + y) * box_z;

    let has0 = z0 < box_z;
    let has1 = z1 < box_z;
    let c0 = select(vec4i(0), cells[row + z0], has0);
    let c1 = select(vec4i(0), cells[row + z1], has1);
    let live0 = has0 && c0.w > 0;
    let live1 = has1 && c1.w > 0;
    if (!live0 && !live1) { return; }

    let ix = i32(x);
    let iy = i32(y);
    let zero_x = ix < 2 || ix > max_x;
    let zero_y = iy < 2 || iy > max_y;

    let real_z = sim_state.real_box_size.z;
    let max_z = i32(ceil(real_z) - 3.0);
    let piston_wall_z = real_z - 4.0;
    let wall_vel_z = sim_state.wall_velocity_z;
    let piston_active = wall_vel_z < 0.0;
    let bw = sim_state.boundary_width;
    let inv_bw = 1.0 / bw;

    if (live0) {
        cells[row + z0] = processCell(c0, zero_x, zero_y, i32(z0), max_z, piston_active, piston_wall_z, wall_vel_z, bw, inv_bw);
    }
    if (live1) {
        cells[row + z1] = processCell(c1, zero_x, zero_y, i32(z1), max_z, piston_active, piston_wall_z, wall_vel_z, bw, inv_bw);
    }
}
