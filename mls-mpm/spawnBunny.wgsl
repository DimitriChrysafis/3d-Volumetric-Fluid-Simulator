struct Particle {
    position: vec3f,
    mass: f32,
    v: vec3f,
    C: mat3x3f,
}

struct PosVel {
    position: vec3f,
    v: vec3f,
}

struct Spawn {
    origin: vec3f,
    first: u32,
    count: u32,
}

@group(0) @binding(0) var<storage, read> seed: array<Particle>;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(2) var<storage, read_write> posvel: array<PosVel>;
@group(0) @binding(3) var<uniform> spawn: Spawn;

@compute @workgroup_size(64)
fn spawnBunny(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= spawn.count) { return; }
    let particle_index = spawn.first + id.x;
    var particle = seed[id.x];
    particle.position += spawn.origin;
    particles[particle_index] = particle;
    posvel[particle_index].position = particle.position;
    posvel[particle_index].v = particle.v;
}
