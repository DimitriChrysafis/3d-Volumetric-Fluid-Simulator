struct Particle {
    position: vec3f,
    mass: f32,
    v: vec3f, 
    C: mat3x3f, 
}
struct Cell {
    vx: i32, 
    vy: i32, 
    vz: i32, 
    mass: i32, 
}

struct PosVel {
    position: vec3f,
    v: vec3f,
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
override write_positions: bool = true;

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<uniform> real_box_size: vec3f;
@group(0) @binding(3) var<uniform> init_box_size: vec3f;
@group(0) @binding(4) var<uniform> piston_state: PistonState;
@group(0) @binding(5) var<storage, read_write> posvel: array<PosVel>;

fn decodeFixedPoint(fixed_point: i32) -> f32 {
	return f32(fixed_point) / fixed_point_multiplier;
}


@compute @workgroup_size(64)
fn g2p(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < piston_state.particle_count) {
        var velocity = vec3f(0.);
        var weights: array<vec3f, 3>;

        let particle = particles[id.x];
        let cell_idx: vec3f = floor(particle.position);
        let cell_diff: vec3f = particle.position - (cell_idx + 0.5f);
        weights[0] = 0.5f * (0.5f - cell_diff) * (0.5f - cell_diff);
        weights[1] = 0.75f - cell_diff * cell_diff;
        weights[2] = 0.5f * (0.5f + cell_diff) * (0.5f + cell_diff);

        var B: mat3x3f = mat3x3f(vec3f(0.), vec3f(0.), vec3f(0.));
        for (var gx = 0; gx < 3; gx++) {
            for (var gy = 0; gy < 3; gy++) {
                for (var gz = 0; gz < 3; gz++) {
                    let weight: f32 = weights[gx].x * weights[gy].y * weights[gz].z;
                    let cell_x: vec3f = vec3f(
                        cell_idx.x + f32(gx) - 1., 
                        cell_idx.y + f32(gy) - 1.,
                        cell_idx.z + f32(gz) - 1.  
                    );
                    let cell_dist: vec3f = (cell_x + 0.5f) - particle.position;
                    let cell_index: i32 = 
                        i32(cell_x.x) * i32(init_box_size.y) * i32(init_box_size.z) + 
                        i32(cell_x.y) * i32(init_box_size.z) + 
                        i32(cell_x.z);
                    let weighted_velocity: vec3f = vec3f(
                        decodeFixedPoint(cells[cell_index].vx), 
                        decodeFixedPoint(cells[cell_index].vy), 
                        decodeFixedPoint(cells[cell_index].vz)
                    ) * weight;
                    let term: mat3x3f = mat3x3f(
                        weighted_velocity * cell_dist.x, 
                        weighted_velocity * cell_dist.y, 
                        weighted_velocity * cell_dist.z
                    );

                    B += term;

                    velocity += weighted_velocity;
                }
            }
        }

        velocity *= min(1.0, max_speed / max(length(velocity), 1e-6));
        var affine = B * 4.0;
        let affine_norm = sqrt(dot(affine[0], affine[0]) + dot(affine[1], affine[1]) + dot(affine[2], affine[2]));
        affine *= min(1.0, max_speed / max(affine_norm, 1e-6));
        var position = particle.position + velocity * dt;
        let lower = vec3f(1.5);
        let upper = real_box_size - vec3f(2.0);
        // Inelastic normal contact. Projection must remove the outward velocity
        // and affine normal component; an uncapped spring adds energy instead.
        for (var axis = 0u; axis < 3u; axis++) {
            if (position[axis] < lower[axis]) {
                position[axis] = lower[axis];
                velocity[axis] = max(velocity[axis], 0.0);
                affine[0][axis] = 0.0;
                affine[1][axis] = 0.0;
                affine[2][axis] = 0.0;
            }
            if (position[axis] > upper[axis]) {
                position[axis] = upper[axis];
                let wall_velocity = select(0.0, min(0.0, piston_state.wall_velocity_z), axis == 2u);
                velocity[axis] = min(velocity[axis], wall_velocity);
                affine[0][axis] = 0.0;
                affine[1][axis] = 0.0;
                affine[2][axis] = 0.0;
            }
        }
        velocity *= min(1.0, max_speed / max(length(velocity), 1e-6));
        particles[id.x].position = position;
        particles[id.x].v = velocity;
        particles[id.x].C = affine;
        // The final contact-resolved state is already in registers. Publishing
        // it here avoids a separate full scan of the 80-byte particle records.
        if (write_positions) {
            posvel[id.x].position = position;
            posvel[id.x].v = velocity;
        }
    }
}
