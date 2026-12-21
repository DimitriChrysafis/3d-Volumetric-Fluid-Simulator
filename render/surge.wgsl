
struct BrickVelF16 {
    map: array<u32, 35964>,
    cells: array<vec2u>,
}
@group(0) @binding(17) var<storage, read> brick_vel_f16: BrickVelF16;

struct SphereIn {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) speed_norm: f32,
    @location(2) @interpolate(flat) radius: f32,
}

@vertex
fn vs_sphere(@builtin(vertex_index) vertex: u32, @location(0) pid: u32, @location(1) packed: u32) -> SphereIn {
    let pos = unpackPos(splat_particles[pid]);
    let r = dropRadius(pos, uniforms.sphere_size);
    let v = uniforms.view_matrix * vec4f(pos, 1);
    let c = QUAD_CORNERS[vertex];
    let clip = uniforms.projection_matrix * (v + vec4f(c*r,0,0));
    return SphereIn(clip, c, f32(packed >> 24u)/255.0, r);
}

@vertex
fn vs_volume(@builtin(vertex_index) vertex: u32, @location(0) pid: u32) -> ThickVsOut {
    let pos = unpackPos(splat_particles[pid]);
    let r = dropRadius(pos, uniforms.sphere_size);
    let v = uniforms.view_matrix * vec4f(pos, 1);
    let c = QUAD_CORNERS[vertex];
    let clip = uniforms.projection_matrix * (v + vec4f(c*r*1.25,0,0));
    return ThickVsOut(clip,c,r * thick_stride_mult);
}

fn sunVisibility(p: vec3f) -> f32 {
    var optical = 0.0;
    for (var i=1; i<10; i++) {
        let q = p + SUN * (0.49*f32(i*i)+0.35);
        if (any(q < vec3f(0)) || any(q >= uniforms.box_size)) { break; }
        optical += smoothstep(0.24,2.2,gridMass(q));
    }
    return exp(-0.35*optical);
}

struct SphereOut {
    @builtin(frag_depth) depth: f32,
    @location(0) speed: f32,
}

@fragment
fn fs_sphere(input: SphereIn) -> SphereOut {
    let r2 = dot(input.uv, input.uv);
    if (r2 > 1.0) { discard; }
    let near = uniforms.projection_matrix[3][2];
    let z = near / input.position.z - input.radius * sqrt(1.0-r2);
    return SphereOut(near / z, input.speed_norm);
}

fn slope(a: f32, b: f32, d: f32, limit: f32) -> f32 {
    let x = d-a;
    let y = b-d;
    if (max(abs(x),abs(y)) < limit) { return 0.5 * (x+y); }
    return select(0.0, select(x,y,abs(x)>abs(y)), min(abs(x),abs(y)) < limit);
}

@fragment
fn fs_surge(input: CompositeVsOut) -> @location(0) vec4f {
    let pix = vec2i(input.pos.xy);
    let d = textureLoad(comp_depth_tex, pix, 0).r;
    if (d > 9e4) { discard; }
    let dim = vec2i(textureDimensions(comp_depth_tex));
    let l = load_fluid_depth(max(vec2i(0), pix-vec2i(1,0)));
    let r = load_fluid_depth(min(dim-1, pix+vec2i(1,0)));
    let b = load_fluid_depth(min(dim-1, pix+vec2i(0,1)));
    let u = load_fluid_depth(max(vec2i(0), pix-vec2i(0,1)));
    let step = 2.0 * uniforms.texel_size.y * uniforms.inv_projection_matrix[1][1] * d;
    let limit = 0.52 + 3.0*step;
    let dx = slope(l,r,d,limit);
    let dy = slope(b,u,d,limit);
    let v = -normalize(input.ray_world_raw);
    let p = input.cam_sim + d*input.ray_world_raw;
    let iv = uniforms.inv_view_matrix;
    let tx = iv[0].xyz*step + input.ray_world_raw*dx;
    let ty = iv[1].xyz*step + input.ray_world_raw*dy;
    let speed = load_fluid_speed(pix);
    let time = uniforms.sim_time;
    let drift = p - vec3f(0,-2.6,4.2)*time;
    let swirl = fbm(drift*0.32);
    let filament = fbm(drift*vec3f(1.49,0.55,0.67) + swirl*4.4);
    let detail = noise(drift*5.7);
    let breach = smoothstep(106.1,109.4,p.z)*(1.0-smoothstep(117.0,129.0,p.z))
               * smoothstep(1.49,1.88,time)*(1.0-smoothstep(2.75,3.6,time));
    var n = normalize(cross(tx,ty));
    n += breach * vec3f(filament-0.5,swirl-0.5,detail-0.5)*1.7;
    let wake = time-max(0.0,107.0-p.z)*0.029;
    let lake = (1.0-smoothstep(1.46,2.38,wake))*smoothstep(155.0,164.0,p.y)*(1.0-smoothstep(105.0,112.0,p.z));
    let calm = max(lake,(1.0 - smoothstep(0.07,0.42,speed)) * smoothstep(0.43,0.95,n.y));
    let wind = vec3f(p.xz*vec2f(0.39,0.75),time*0.69);
    let ripple = vec3f(fbm(wind)-0.5,0,fbm(wind+3.7)-0.5);
    n = normalize(mix(n,vec3f(0,1,0),0.97*calm) + (0.067+0.08*speed)*capillary_ripple_grad(p+swirl*1.32,time) + ripple*(0.08+0.42*lake));
    let nv = clamp(dot(n,v),0.0,1.0);
    let sun = sunVisibility(p);
    let nl = max(dot(n,SUN),0.0)*sun;
    let facing = max(dot(-v,SUN),0.0);
    let refl = reflect(-v,n);
    let sky = radiance(refl);
    var env = mix(vec3f(0.012,0.024,0.044), sky, smoothstep(-0.14,0.26,refl.y));
    if (refl.y > 0.0 && refl.y < 0.75) {
        let ray = uniforms.view_matrix * vec4f(refl,0);
        let start = vec3f((input.uv*2.0-1.0)*vec2f(1,-1)*vec2f(uniforms.inv_projection_matrix[0][0], uniforms.inv_projection_matrix[1][1]),-1)*d;
        for (var i=1; i<=26; i++) {
            let dist = f32(i)*(2.5+0.2*f32(i));
            let test = start + ray.xyz*dist;
            let sampleUV = 0.5 + test.xy*vec2f(-0.5,0.5)*vec2f(uniforms.projection_matrix[0][0], uniforms.projection_matrix[1][1])/test.z;
            if (test.z > -1.0 || any(sampleUV < vec2f(0)) || any(sampleUV >= vec2f(1))) { break; }
            let hw = textureLoad(comp_bg_depth_tex,vec2i(sampleUV*vec2f(dim)),0);
            if (hw > 0.0 && linearize_depth(hw) < -test.z) {
                let reflected = textureSampleLevel(comp_bg_color_tex,linear_samp,sampleUV,0.0).rgb;
                let edge = min(sampleUV,1.0-sampleUV);
                let fade = smoothstep(0.0,0.058,min(edge.x,edge.y))*(1.0-smoothstep(147.0,199.0,dist));
                env = mix(env,linearColor(reflected),fade*mix(0.69,0.53,lake));
                break;
            }
        }
    }
    let f = 0.032 + 0.968 * pow(1.0-nv, 4.1) + 0.24*lake;
    let bulk = smoothstep(0.65,4.5,gridMass(p-v*1.35)+gridMass(p-v*2.3));
    let thick = textureLoad(comp_thick_tex, pix, 0).r;
    let baseDepth = linearize_depth(textureLoad(comp_bg_depth_tex,pix,0));
    let depth = min(max(0.0,baseDepth-d), 4.2*thick + 6.5*bulk + 5.0*lake);
    let off = vec2f(-dot(n,iv[0].xyz),dot(n,iv[1].xyz))*min(0.024,depth*0.0038);
    var uv = clamp(input.uv+off,vec2f(0),vec2f(0.9999));
    let backgroundDepth = linearize_depth(textureLoad(comp_bg_depth_tex,vec2i(uv*vec2f(dim)),0));
    if (backgroundDepth < d) { uv = input.uv; }
    let bg = linearColor(textureSampleLevel(comp_bg_color_tex,linear_samp,uv,0.0).rgb);
    let tr = exp(-depth * vec3f(0.51,0.205,0.153));
    let transmit = smoothstep(0.0,1.5,depth)*exp(-depth*0.19);
    let rim = pow(facing,4.0)*sun;
    let tint = mix(vec3f(0.002,0.011,0.026),vec3f(0.012,0.061,0.087),0.11+0.89*nl);
    let glow = (vec3f(0.002,0.012,0.022)*sun + vec3f(0.012,0.47,0.296)*rim)*transmit;
    let caustic = water_caustics(p + input.ray_world_raw*(baseDepth-d),time)*exp(-depth*0.19);
    let body = mix(tint,bg*(1.0+caustic*0.38),tr)+glow;
    let spec = pow(clamp(dot(refl,SUN),0.0,1.0),330.0);
    var col = mix(body,env,min(0.94,0.025+f)) + SUNLIGHT*sun*(1.8*spec+23.0*spec*spec*spec);
    let delta = vec4f(l,r,b,u)-d;
    let crest = clamp(dot(select(delta,vec4f(0),abs(delta)>vec4f(limit)),vec4f(0.77))/step,0.0,1.0);
    let lace = 1.0-smoothstep(0.014,0.23,abs(filament-0.5));
    let spray = 1.0-smoothstep(0.12,1.65,thick+1.35*bulk);
    let energy = smoothstep(0.30,0.97,speed)*(0.30+0.13*spray+0.11*crest+0.18*(1.0-n.y));
    let churn = breach * (0.15 + 0.19*crest + 0.23*swirl);
    let airborne = smoothstep(116.0,148.0,p.z)*smoothstep(47.0,114.0,p.y)*spray;
    let foam = smoothstep(0.47,0.99,energy+churn+0.088*airborne+0.28*lace+0.79*(swirl-0.5)+0.20*(detail-0.5));
    let frost = vec3f(0.43,0.59,0.81) * (0.31+0.29*max(0.0,n.y))*(0.71+sun);
    let froth = frost + vec3f(1.0,0.814,0.582)*(2.17*nl + 1.4*rim + 0.42*sun);
    col = mix(col,froth,0.966*foam + (1.0-foam)*0.19*airborne);
    col = air(col,-v,p,0.72*d);
    let breakup = smoothstep(0.10,0.76,detail + 0.62*(filament-0.5));
    let opacity = smoothstep(0.021,0.76,thick*(0.28+1.19*breakup));
    let glimmer = max(bulk,(0.11*breakup + (1.0-0.11*breakup)*opacity)*smoothstep(0.002,0.029,thick));
    let light = (0.095+1.6*rim)*sun*detail*breakup;
    col = mix(bg,col,glimmer)+SUNLIGHT*light*glimmer*(1.0-max(opacity,bulk));
    return vec4f(agx(col),1);
}

@group(1) @binding(0) var mist_rock: texture_depth_2d;
@group(1) @binding(1) var mist_water: texture_depth_2d;
@group(1) @binding(2) var mist_thick: texture_2d<f32>;

struct Mist {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) light: vec4f,
}

@vertex
fn vs_mist(@builtin(vertex_index) vertex: u32, @location(0) pid: u32, @location(1) packed: u32) -> Mist {
    let p = unpackPos(splat_particles[pid]);
    let v = uniforms.view_matrix*vec4f(p,1);
    let speed = f32(packed>>24u)/255.0;
    let loft = smoothstep(121.0,157.0,p.z)*smoothstep(80.0,146.0,p.y);
    let debris = 1.0 - nearbyWater(p);
    let spray = max(0.28*loft,smoothstep(0.32,0.87,speed))*max(0.62*debris,1.0-smoothstep(0.25,2.13,gridMass(p)));
    if (spray < 0.01 || v.z > -5.0) { return Mist(vec4f(2,2,2,1),vec2f(0),vec4f(0)); }
    let c = QUAD_CORNERS[vertex];
    let facing = max(dot(normalize(p-uniforms.inv_view_matrix[3].xyz),SUN),0.0);
    let mist = mix(vec3f(0.36,0.54,0.68),SUNLIGHT*1.94,pow(facing,3.0));
    let size = 0.49 + 1.98*noise(p*0.76);
    let clip = uniforms.projection_matrix*(v+vec4f(c*size,0,0));
    return Mist(clip,c,vec4f(agx(mist),0.017*spray));
}

@fragment
fn fs_mist(f: Mist) -> @location(0) vec4f {
    let pix = vec2i(f.pos.xy);
    let depth = linearize_depth(f.pos.z);
    let rock = smoothstep(-1.5,0.52,linearize_depth(textureLoad(mist_rock,pix,0))-depth);
    let water = smoothstep(-2.0,0.52,linearize_depth(textureLoad(mist_water,pix,0))-depth);
    let fade = rock * mix(1.0,water,smoothstep(0.14,1.23,textureLoad(mist_thick,pix,0).r));
    let k = max(0.0,1.0-dot(f.uv,f.uv));
    let scatter = 0.63 + 0.74*hash3(vec3f(f.pos.xy,3));
    return vec4f(f.light.rgb,f.light.a*k*k*fade*scatter);
}
