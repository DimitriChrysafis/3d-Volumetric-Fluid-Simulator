@group(0) @binding(0) var<storage, read_write> particles: array<vec2u>;

fn hash(seed: u32) -> u32 {
    let v = seed * 747796405u + 2891336453u;
    let x = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (x >> 22u) ^ x;
}

@compute @workgroup_size(256)
fn fill(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + 160000u * id.y;
    let j = hash(i);
    let jitter = vec3f(vec3u(j, j >> 10u, j >> 20u) & vec3u(1023)) / 1024.0 - 0.5;
    let s = (vec3f(f32(i % 320u), f32(i / 64000u), f32((i / 320u) % 200u)) + 0.5 + 0.95 * jitter) / vec3f(320, 250, 200);
    let k = 4.5;
    let gravity = 0.11;
    let head = gravity * 526.0 / k;
    let height = 1.25 * k / (4.0 * gravity) * (pow(1.0 + head, 0.8) - pow(1.0 + head * (1.0 - s.y), 0.8));
    let angle = 6.2831853 * s.x;
    let x = 34.7 + 158.6*s.x + 1.31*sin(angle) + 0.24*sin(2.0*angle);
    var p = vec3f(x, 76.85 + height, 10.0 + 97.5*s.z);
    p.z += 10.5 * smoothstep(30.0, 80.0, abs(p.x - 114.0)) * (1.0 - s.z);
    let curl = sin(p.yzx*0.51 + cos(p.zxy*0.24)) + 0.43*sin(p.zxy*1.15);
    p += 0.085 * curl * smoothstep(vec3f(0.0), vec3f(0.04), min(s,1.0-s));
    let q = vec3u(round(p * 1024.0));
    particles[i] = vec2u(q.x | (q.y << 18u), (q.y >> 14u) | (q.z << 4u));
}
