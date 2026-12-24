// 64-bit positions: 1/1024 fixed-point xyz in 18/18/19 bits + 9 speed bits
fn packQ(q: vec3<u32>, speed9: u32) -> vec2<u32> {
    return vec2<u32>(
        (q.x & 0x3FFFFu) | ((q.y & 0x3FFFu) << 18u),
        ((q.y >> 14u) & 15u) | ((q.z & 0x7FFFFu) << 4u) | ((speed9 & 511u) << 23u)
    );
}
fn unpackQ(p: vec2<u32>) -> vec3<u32> {
    return vec3<u32>(
        p.x & 0x3FFFFu,
        (p.x >> 18u) | ((p.y & 15u) << 14u),
        (p.y >> 4u) & 0x7FFFFu
    );
}
fn unpackPos(p: vec2<u32>) -> vec3f {
    return vec3f(unpackQ(p)) * (1.0 / 1024.0);
}
fn unpackSpeed9(p: vec2<u32>) -> u32 {
    return p.y >> 23u;
}
fn encodeSpeed9(speed: f32) -> u32 {
    return u32(clamp(round(speed * 89.25), 0.0, 511.0));
}
fn posHash(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
fn quantizePos(position: vec3f, pid: u32, seed: u32) -> vec3<u32> {
    let t = clamp(position * 1024.0, vec3f(0.0), vec3f(262143.0, 262143.0, 524287.0));
    let lo = floor(t);
    let frac = t - lo;
    let r = posHash((pid * 0x9e3779b9u) ^ seed);
    let u = vec3f(f32(r & 0x3FFu), f32((r >> 10u) & 0x3FFu), f32((r >> 20u) & 0x3FFu)) * (1.0 / 1024.0);
    return min(vec3<u32>(lo) + select(vec3<u32>(0u), vec3<u32>(1u), u < frac), vec3<u32>(262143u, 262143u, 524287u));
}
