struct Cell {
    vx: i32, 
    vy: i32, 
    vz: i32, 
    mass: i32, 
}

struct PistonState {
    wall_velocity_z: f32,
    boundary_width: f32,
    particle_count: u32,
    power: f32,
}

override fixed_point_multiplier: f32; 
override dt: f32;
override max_speed: f32;

@group(0) @binding(0) var<storage, read_write> cells: array<Cell>;
@group(0) @binding(1) var<uniform> real_box_size: vec3f;
@group(0) @binding(2) var<uniform> init_box_size: vec3f;
@group(0) @binding(3) var<uniform> piston_state: PistonState;

fn encodeFixedPoint(floating_point: f32) -> i32 {
	return i32(floating_point * fixed_point_multiplier);
}
fn decodeFixedPoint(fixed_point: i32) -> f32 {
	return f32(fixed_point) / fixed_point_multiplier;
}


@compute @workgroup_size(64)
fn updateGrid(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&cells)) {
        let z: i32 = i32(id.x) % i32(init_box_size.z);
        if (f32(z) >= real_box_size.z) { return; }
        if (cells[id.x].mass > 0) {
            var float_v: vec3f = vec3f(
                decodeFixedPoint(cells[id.x].vx), 
                decodeFixedPoint(cells[id.x].vy), 
                decodeFixedPoint(cells[id.x].vz)
            );
            float_v /= decodeFixedPoint(cells[id.x].mass);
            cells[id.x].vx = encodeFixedPoint(float_v.x);
            cells[id.x].vy = encodeFixedPoint(float_v.y + -0.3 * dt);
            cells[id.x].vz = encodeFixedPoint(float_v.z);

            var x: i32 = i32(id.x) / i32(init_box_size.z) / i32(init_box_size.y);
            var y: i32 = (i32(id.x) / i32(init_box_size.z)) % i32(init_box_size.y);
            if (x < 2 || x > i32(ceil(real_box_size.x) - 3)) { cells[id.x].vx = 0; } 
            if (y < 2 || y > i32(ceil(real_box_size.y) - 3)) { cells[id.x].vy = 0; }
            if (z < 2 || z > i32(ceil(real_box_size.z) - 3)) { cells[id.x].vz = 0; }

            let piston_wall_z = real_box_size.z - 4.0;
            let wall_distance = max(piston_wall_z - f32(z), 0.0);
            if (piston_state.wall_velocity_z < 0.0 && wall_distance < piston_state.boundary_width) {
                let influence = clamp((piston_state.boundary_width - wall_distance) / piston_state.boundary_width, 0.0, 1.0);
                let wall_vz = mix(float_v.z, piston_state.wall_velocity_z, min(1.0, influence * piston_state.power));
                let target_vz = min(float_v.z, wall_vz);
                cells[id.x].vz = encodeFixedPoint(target_vz);
            }
            var velocity = vec3f(decodeFixedPoint(cells[id.x].vx), decodeFixedPoint(cells[id.x].vy), decodeFixedPoint(cells[id.x].vz));
            velocity *= min(1.0, max_speed / max(length(velocity), 1e-6));
            cells[id.x].vx = encodeFixedPoint(velocity.x);
            cells[id.x].vy = encodeFixedPoint(velocity.y);
            cells[id.x].vz = encodeFixedPoint(velocity.z);
        }
    }
}
