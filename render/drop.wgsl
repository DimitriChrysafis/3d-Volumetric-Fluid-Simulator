
fn gridMass(p: vec3f) -> f32 {
    let g = vec3u(p);
    let bi = ((g.x >> 3u) * 31u + (g.y >> 3u)) * 40u + (g.z >> 3u);
    let s = brick_vel_f16.map[bi];
    if (s == 0u) { return 0.0; }
    let ci = ((s-1u) << 9u) | ((g.x & 7u) << 6u) | ((g.y & 7u) << 3u) | (g.z & 7u);
    return unpack2x16float(brick_vel_f16.cells[ci].y).y;
}

fn nearbyWater(p: vec3f) -> f32 {
    let e = vec2f(4.0, 0);
    let left = vec3f(gridMass(p-e.xyy),gridMass(p-e.yxy),gridMass(p-e.yyx));
    let right = vec3f(gridMass(p+e.xyy),gridMass(p+e.yxy),gridMass(p+e.yyx));
    let support = min(left,vec3f(1)) + min(right,vec3f(1));
    let column = left.y + gridMass(p-vec3f(0,8,0));
    let sheet = smoothstep(1.1,3.1,support.x+support.y+support.z);
    return sheet * mix(0.03,1.0,smoothstep(0.1,1.4,column));
}

fn dropRadius(p: vec3f, radius: f32) -> f32 {
    let density = smoothstep(0.49, 2.65, gridMass(p));
    let support = smoothstep(1.7, 3.6, gridMass(p-vec3f(0,1.25,0)));
    var coverage = max(support, density*density);
    if (p.z > 111.0 && p.y > 45.0 && coverage > 0.05) {
        coverage *= nearbyWater(p);
    }
    return mix(0.032, radius, coverage);
}
