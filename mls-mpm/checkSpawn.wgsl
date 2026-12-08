struct Particle {
    position: vec3f,
    mass: f32,
    v: vec3f,
    C: mat3x3f,
}

struct SpawnParams {
    num_particles: u32,
    num_candidates: u32,
    pad0: u32,
    pad1: u32,
}

struct Candidate {
    minimum: vec4f,
    maximum: vec4f,
}

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<uniform> params: SpawnParams;
@group(0) @binding(2) var<uniform> candidates: array<Candidate, 5>;
@group(0) @binding(3) var<storage, read_write> occupied: atomic<u32>;

var<workgroup> group_occupied: atomic<u32>;

@compute @workgroup_size(64)
fn checkSpawn(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(local_invocation_index) local_index: u32,
) {
    if (local_index == 0u) {
        atomicStore(&group_occupied, 0u);
    }
    workgroupBarrier();

    var mask = 0u;
    if (id.x < params.num_particles && id.x < arrayLength(&particles)) {
        let position = particles[id.x].position;
        for (var candidate = 0u; candidate < params.num_candidates; candidate++) {
            let bounds = candidates[candidate];
            if (all(position >= bounds.minimum.xyz) && all(position <= bounds.maximum.xyz)) {
                mask |= 1u << candidate;
            }
        }
    }
    if (mask != 0u) {
        atomicOr(&group_occupied, mask);
    }
    workgroupBarrier();

    // At most one global atomic operation per workgroup, even when the tank
    // is full and many particles occupy every candidate region.
    if (local_index == 0u) {
        let group_mask = atomicLoad(&group_occupied);
        if (group_mask != 0u) {
            atomicOr(&occupied, group_mask);
        }
    }
}
