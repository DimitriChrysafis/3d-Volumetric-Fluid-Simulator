
@group(0) @binding(15) var panorama: texture_2d<f32>;
@group(0) @binding(16) var skySampler: sampler;

const SUN = vec3f(-0.5741, 0.4195, -0.7031);
const SUNLIGHT = vec3f(1.0, 0.616, 0.302);
const HAZE = vec3f(0.27, 0.39, 0.57);

fn radiance(d: vec3f) -> vec3f {
    let elevation = asin(clamp(d.y, -1.0, 1.0));
    let uv = vec2f(0.709 + atan2(d.x, -d.z)*0.15915494, 0.5 - elevation * select(0.31831,0.68,elevation>0.0));
    let sky = textureSampleLevel(panorama, skySampler, vec2f(uv.x,max(0.0,uv.y)), 0.0).rgb;
    let sun = clamp(dot(d, SUN),0.0,1.0);
    let horizon = exp(-6.5 * abs(d.y));
    let color = mix(vec3f(0.66,1.04,1.56),vec3f(1.8,1.14,0.67),smoothstep(0.43,0.99,sun));
    return sky * color + vec3f(0.34,0.15,0.062)*horizon
        + SUNLIGHT * (30.0*pow(sun,9800.0) + 2.8*pow(sun,390.0) + 0.84*pow(sun,18.0));
}

fn air(c: vec3f, rd: vec3f, p: vec3f, t: f32) -> vec3f {
    let sun = max(0.0,dot(SUN,rd));
    let shafts = 0.46 + 0.54*noise((p-SUN*dot(p,SUN))*0.034);
    let fog = exp(-max(0.0,p.y-83.0)*0.017);
    let density = 0.00014 + (0.00056+0.00034*shafts)*fog;
    let inscatter = HAZE*0.57 + (0.05+0.65*pow(sun,4.0)+1.5*pow(sun,28.0))*SUNLIGHT*shafts;
    return mix(c,inscatter,1.0-exp(-density*t));
}

const inset = mat3x3f(vec3f(0.5448121, 0.1404193, 0.0888171), vec3f(0.3737974, 0.7541078, 0.1788598), vec3f(0.0813810, 0.1053967, 0.7323154));
const outset = mat3x3f(vec3f(1.9648847, -0.2993762, -0.1644011), vec3f(-0.8559474, 1.3263981, -0.2381997), vec3f(-0.1088373, -0.0270219, 1.4025007));

fn film(t: vec3f) -> vec3f {
    return (((((15.5 * t + 6.36) * t - 10.265) * t - 4.548) * t + 2.42405) * t + 1.7404) * t + 0.291492;
}

fn agx(col: vec3f) -> vec3f {
    let t = clamp((log2(max(inset * col, vec3f(1.7574e-4))) + 12.47393) / 16.5, vec3f(0), vec3f(1)) - 0.5;
    let curve = film(t);
    let rgb = outset * curve;
    let luma = dot(rgb, vec3f(0.2126, 0.7152, 0.0722));
    return clamp((mix(vec3f(luma), rgb, 1.17) - 0.45) * 1.12 + 0.45, vec3f(0), vec3f(1));
}

fn linearColor(c: vec3f) -> vec3f {
    let rgb = (c-0.45)/1.12+0.45;
    let luma = dot(rgb,vec3f(0.2126,0.7152,0.0722));
    let v = inset * mix(vec3f(luma),rgb,1.0/1.17);
    var t = vec3f(0.0);
    var step = 0.25;
    for (var i=0; i<9; i++) {
        t += select(vec3f(-step),vec3f(step),film(t)<v);
        step *= 0.5;
    }
    return max(vec3f(0),outset*exp2((t+0.5)*16.5-12.47393));
}

fn hash3(q: vec3f) -> f32 {
    var a = fract(q * vec3f(0.1031, 0.1030, 0.0973));
    a += dot(a, a.yxz + 33.33);
    return fract((a.x + a.y) * a.z);
}

fn noise(p: vec3f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = vec3f(1, 0, 0);
    let b = vec3f(0, 1, 0);
    let c = vec3f(0, 0, 1);
    let v = mix(vec4f(hash3(i), hash3(i+b), hash3(i+c), hash3(i+b+c)),
                vec4f(hash3(i+a), hash3(i+a+b), hash3(i+a+c), hash3(i+a+b+c)), u.x);
    return mix(mix(v.x, v.y, u.y), mix(v.z, v.w, u.y), u.z);
}

fn fbm(p: vec3f) -> f32 {
    return noise(p) * 0.52 + noise(p * 2.07) * 0.27 + noise(p * 4.31) * 0.14 + noise(p * 8.7) * 0.07;
}
