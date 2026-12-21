
fn rim(xz: vec2f) -> f32 {
    return max(abs(xz.x-114.0)-80.0,max(8.0-xz.y,xz.y-310.0));
}

fn hillside(xz: vec2f, edge: f32) -> f32 {
    let hills = noise(vec3f(xz*0.013,0.6)) * 44.0 + noise(vec3f(xz*0.037,0.24))*12.0;
    let river = smoothstep(96.0,240.0,xz.y);
    let end = smoothstep(269.0,330.0,xz.y)*(1.0-smoothstep(110.0,250.0,edge));
    let h = 180.0 + 25.0*(1.0-smoothstep(-5.0,40.0,xz.y)) + 17.0*river - 59.0*end + 0.069 * edge;
    return h + (hills - 19.0) * smoothstep(-13.0, 44.0, edge) - 0.12*max(0.0,edge - 240.0);
}

fn terrain(p: vec3f) -> vec2f {
    let x = abs(p.x - 114.0);
    var hit = gorge(p, blocks.top_y);
    let outcrop = rim(p.xz);
    if (outcrop > -24.0) {
        let h = hillside(p.xz, outcrop);
        let slope = 0.06 * max(0.0, p.y - 163.0);
        let stone = max(-outcrop * 0.59 + 1.8 + slope, (p.y - h) * 0.46);
        if (hit.y == 1.0) {
            let fade = max(0.0, 1.0 - abs(stone - hit.x) / 5.0);
            hit.x = min(hit.x, stone) - 1.25 * fade * fade;
        } else if (stone < hit.x) {
            hit = vec2f(stone, 1);
        }
        hit.x = mix(hit.x, stone, smoothstep(5.0,32.0,outcrop));
    } else {
        hit.x = min(hit.x, -outcrop * 0.59 + 1.8);
    }
    if (hit.y == 1.0) {
        let q = vec3f(p.x + 0.15*p.y, p.y + 0.28*p.z - 0.18*p.x, p.z);
        let scale = 0.56 + 1.42 * smoothstep(2.0, 28.0, outcrop + 4.0);
        if (p.z < 32.0) {
            let ribs = fbm(q*vec3f(0.12,0.054,0.096)) - 0.5;
            hit.x += 9.7*ribs*(1.0-smoothstep(6.0,32.0,p.z))*smoothstep(113.0,164.0,p.y);
        }
        hit.x += scale * (noise(q * vec3f(0.18,0.27,0.16)) - 0.5);
    }
    {
        let room = sdBox(vec3f(x - 69.0, p.y - 187.0, p.z - 116.0), vec3f(8, 5, 6));
        let roof = sdBox(vec3f(x - 69.0, p.y - 192.0, p.z - 116.0), vec3f(9.6, 0.65, 7.5));
        let slab = sdBox(vec3f(x-69.0,p.y-182.4,p.z-117.0),vec3f(11.6,0.85,9.15));
        let rail = sdBox(vec3f(x-69.0,p.y-185.1,p.z-125.6),vec3f(11.5,0.13,0.13));
        let mast = sdBox(vec3f(x-73.0,p.y-195.0,p.z-115.0),vec3f(0.16,5.5,0.16));
        let post = sdBox(vec3f(x - 69.0 - 5.5 * clamp(round((x-69.0)/5.5),-2.0,2.0), p.y-184.0, p.z-125.6), vec3f(0.12,1.1,0.12));
        let sill = min(min(slab,post),min(mast,rail));
        if (sill < hit.x) { hit = vec2f(sill, 5); }
        if (room < hit.x) { hit = vec2f(room, 4); }
        if (roof < hit.x) { hit = vec2f(roof, 5); }
    }
    return hit;
}

fn rockGrain(p: vec3f) -> f32 {
    let q = vec3f(p.x + 0.2 * p.y, p.y + p.z * 0.29 - p.x * 0.19, p.z);
    let d = noise(q * 0.34);
    let f = abs(fbm(q * vec3f(0.11, 0.24, 0.15) + 0.10*d) - 0.49);
    let beds = abs(fract(0.41*q.y + 1.4*d + noise(q*0.087)) - 0.5);
    let veins = abs(fbm(q*vec3f(0.33,0.77,0.41)) - 0.52);
    return 0.39*sqrt(f) + 0.17*d + 0.14*noise(q*1.62) + 0.092*noise(q*5.5)
         + 0.095*smoothstep(0.0,0.072,beds) + 0.116*smoothstep(0.0,0.075,veins);
}

fn terrainNormal(p: vec3f, eps: f32) -> vec3f {
    let e = vec2f(eps, -eps);
    return normalize(e.xyy * terrain(p + e.xyy).x + e.yyx * terrain(p + e.yyx).x
                   + e.yxy * terrain(p + e.yxy).x + e.xxx * terrain(p + e.xxx).x);
}

fn terrainShade(p: vec3f, rd: vec3f, mat: f32, t: f32) -> vec3f {
    let eps = max(0.055, t * 0.00092);
    let n0 = terrainNormal(p, eps);
    var n = n0;
    let grain = rockGrain(p);
    let flood = smoothstep(0.0,1.3,uniforms.sim_time-2.5-max(p.z-120.0,0.0)*0.032);
    let head = mix(9.0,84.0,flood) + 18.0*grain + 9.0*sin(p.z*0.08+p.x*0.13);
    let wet = 1.0 - smoothstep(head-17.0,head+6.0,p.y-gorgeBed(p.z));
    var base = vec3f(0.29, 0.28, 0.25);
    var spec = 0.035;
    var bounce = vec3f(0.0);
    if (mat == 1.0) {
        let e = vec2f(max(eps, 0.057), 0.0);
        let g = (vec3f(rockGrain(p+e.xyy), rockGrain(p+e.yxy), rockGrain(p+e.yyx)) - grain) / e.x;
        n = normalize(n0 - (g - n0 * dot(n0,g)) * 0.73);
        let iron = smoothstep(0.32, 0.76, fbm(p * 0.068));
        base = mix(vec3f(0.057,0.073,0.088), vec3f(0.249,0.217,0.172), iron);
        base *= (0.04 + 3.1 * grain * grain * grain) * (1.0 - 0.63 * wet);
        let moss = smoothstep(0.5, 0.72, fbm(p * 0.16)) * smoothstep(0.15, 0.91, n.y);
        base = mix(base, vec3f(0.037,0.068,0.026), moss * (1.0 - wet));
        let grove = smoothstep(6.0,24.0,rim(p.xz)) * smoothstep(0.18,0.58,noise(vec3f(p.xz*0.034,3.7)));
        base *= mix(vec3f(1),vec3f(0.21,0.32,0.21),grove);
        spec += 0.25 * wet;
        let glint = reflect(rd,n);
        bounce = wet * (0.004 + 0.024*pow(1.0-clamp(dot(n,-rd),0.0,1.0),3.0)) * min(radiance(glint),vec3f(1.65)) * smoothstep(0.0,0.35,glint.y);
    } else if (mat == 2.0) {
        let seams = abs(fract(p.y / 5.5) - 0.5);
        let streak = fbm(p * vec3f(0.82,0.045,0.82));
        base = vec3f(0.315,0.285,0.235) * (0.05 + 1.28*streak) * (0.34 + grain*1.20);
        base *= 0.5 + 0.5 * smoothstep(0.0,0.026,seams);
        base *= mix(0.46,1.0,smoothstep(93.0, 144.0, p.y + 18.0*streak));
        let joints = abs(fract((p.x + p.z) / 4.5) - 0.5);
        base *= 0.74 + 0.26 * smoothstep(0.0, 0.018, joints);
        let tie = length(vec2f(joints * 4.5 - 0.6, seams * 5.5 - 0.7));
        base *= 0.39 + 0.61 * smoothstep(0.08, 0.18, tie);
        let patina = fbm(p*vec3f(0.18,0.025,0.18)) + streak*0.33;
        base *= mix(vec3f(1),vec3f(0.29,0.37,0.26),smoothstep(0.68,0.91,patina));
        let flute = abs(abs(p.x-114.0)-69.0);
        if (flute > 6.3 && flute < 7.7) { base *= 0.44; }
        base *= 0.65+0.35*smoothstep(0.0,0.14,abs(fract(p.y/16.5)-0.5));
        spec += wet*0.13;
    } else if (mat == 3.0) {
        let top = panelHeight(blocks.top_y, clamp(round((p.x - 114.0)/29.0),-2.0,2.0));
        let panel = fract(vec2f(p.x-114.0,p.y-top)/vec2f(14.5,6.5));
        let d = min(panel,1.0-panel);
        let edge = smoothstep(0.01,0.035,min(d.x,d.y));
        let rust = smoothstep(0.56,0.76,fbm(p * vec3f(0.34,0.07,0.34)));
        base = mix(vec3f(0.055,0.074,0.082),vec3f(0.174,0.077,0.034),rust*0.75) * (0.27+0.73*edge);
        if (panel.y > 0.89 || d.x < 0.014) { base = vec3f(0.14,0.16,0.164) * (0.35+smoothstep(0.89,0.995,panel.y)); }
        if (p.y > top-2.5) { base = vec3f(0.085,0.097,0.103); }
        let rib = abs(fract((p.x-114.0)/29.0)-0.5);
        if (rib < 0.03) { base = vec3f(0.068,0.083,0.095) * select(0.4,1.8,rib < 0.008); }
        let bolt = length(vec2f(d.x*14.5-0.8,d.y*6.5-0.65));
        if (bolt<0.19) { base = vec3f(0.21); }
        base *= (0.20 + 1.31*grain) * (0.39 + fbm(p * vec3f(1.8,0.04,0.36)));
        bounce = vec3f(0.011,0.018,0.023) * (0.43+0.75*panel.y)*edge;
        spec = 0.36;
    } else {
        base = vec3f(0.043,0.051,0.057);
        if (mat == 5.0) { base = vec3f(0.04,0.05,0.066); }
        if (mat == 4.0 && p.y > 185.3 && p.y < 190.8 && fract((p.x+p.z)*0.34)>0.065) {
            base = vec3f(0.009,0.026,0.039);
            let pane = hash3(vec3f(floor((p.x+p.z)*0.34),1,8));
            bounce = radiance(reflect(rd,n))*vec3f(0.06,0.09,0.13) + SUNLIGHT*0.24*pow(pane,7.0);
            spec = 0.8;
        }
    }
    var ao = 0.0;
    var shadow = 1.0;
    for (var i=1; i<=4; i++) {
        let h = f32(i*i)*0.67;
        ao += max(0.0, 0.6 - terrain(p + n0*h).x / h);
    }
    var l = 0.34;
    for (var i=0; i<30 && l<260.0; i++) {
        let h = terrain(p + n0*0.38 + SUN*l).x;
        shadow = min(shadow, clamp(18.0*h/l, 0.0, 1.0));
        if (shadow < 0.01) { break; }
        l += max(0.34, h);
    }
    let sky = vec3f(0.22,0.33,0.51) * (0.56+0.44*n.y) * exp(-ao*0.83);
    let lit = max(dot(n, SUN), 0.0) * shadow;
    let shine = pow(max(dot(reflect(rd,n), SUN),0.0), 60.0) * spec;
    return bounce + base * sky + SUNLIGHT * (base * 3.6 * lit + 6.0 * shine * shadow);
}

fn ridge(q: vec2f) -> f32 {
    var p = vec3f(q * 0.0016, 2.14);
    var h = 0.0;
    var a = 0.52;
    for (var j=0; j<9; j++) {
        h += a * (1.0 - abs(2.0 * noise(p) - 1.0));
        a *= 0.51;
        p = vec3f(p.x*1.8+p.y*0.97, p.y*1.8-p.x*0.97, p.z+0.72);
    }
    let range = length(q);
    let foothills = smoothstep(380.0,780.0,range)*(1.0-smoothstep(790.0,1370.0,range));
    let height = 108.0 + foothills*(h*250.0-59.0) + smoothstep(765.0, 1540.0, range)*(h*653.0-214.0);
    return height + max(height-274.0,0.0)*0.32;
}

fn peaks(ro: vec3f, rd: vec3f) -> vec3f {
    var t = 400.0;
    var last = t;
    let sky = radiance(rd);
    for (var i=0; i<1100; i++) {
        let p = ro+rd*t;
        if (p.y > 810.0 || t>2700.0) { break; }
        let gap = p.y - ridge(p.xz - vec2f(114,159));
        if (gap < 0.85) {
            for (var k=0; k<4; k++) {
                let mid = 0.5*(last+t);
                let a = ro+rd*mid;
                if (a.y-ridge(a.xz-vec2f(114,159)) < 0.85) { t = mid; }
                else { last = mid; }
            }
            let q = (ro+rd*t).xz - vec2f(114,159);
            let e = vec2f(0.79, 0);
            let n = normalize(vec3f(ridge(q-e.xy)-ridge(q+e.xy), 1.58, ridge(q-e.yx)-ridge(q+e.yx)));
            let ice = fbm(p*vec3f(0.15,0.48,0.19));
            let snow = smoothstep(292.0,411.0,p.y+noise(p*0.12)*69.0)*smoothstep(0.10,0.66,n.y+(ice-0.52)*1.65);
            let granite = 0.27 + 1.64*noise(p*vec3f(0.18,0.097,0.163));
            let base = mix(vec3f(0.074,0.069,0.064)*granite,vec3f(0.78,0.83,0.92),snow);
            let sun = max(0.0,dot(n,SUN));
            let ravines = smoothstep(-0.12,0.65,-n.x+0.45*n.y) * (0.55+0.45*noise(p*0.037));
            let c = base * (vec3f(0.17,0.29,0.49)*(0.23+0.77*max(0.0,n.y)) + SUNLIGHT*sun*ravines*4.7);
            let fog = (0.085 + 0.29*exp(-max(0.0,p.y-173.0)*0.012))*smoothstep(0.0,2100.0,t);
            return mix(c,HAZE + SUNLIGHT*0.61*pow(max(dot(SUN,rd),0.0),8.0),fog);
        }
        last = t;
        t += max(2.2, gap * 0.15);
    }
    return sky;
}

@fragment
fn fs_alpine(input: SceneVsOut) -> SceneOut {
    let rd = normalize(input.rd_unnorm);
    let ro = input.ro;
    var t = 0.5;
    for (var i=0; i<300; i++) {
        let p = ro + rd*t;
        let range = length(p.xz-vec2f(114,159));
        if (range>568.0 || (p.y>300.0 && rd.y>0.0)) { break; }
        let hit = terrain(p);
        if (hit.x < max(0.014, t*0.00021)) {
            var col = terrainShade(p,rd,hit.y,t);
            col = air(col,rd,p,t);
            if (range>402.0) {
                col = mix(col,peaks(ro,rd),smoothstep(402.0,568.0,range));
            }
            let z = uniforms.projection_matrix[3][2] * length(input.rd_unnorm) / t;
            return SceneOut(vec4f(agx(col),1.0),z);
        }
        t += max(0.014,hit.x*0.79);
    }
    return SceneOut(vec4f(agx(peaks(ro,rd)),1.0),0.0);
}

struct Fir {
    @builtin(position) pos: vec4f,
    @location(0) color: vec3f,
    @location(1) branch: vec2f,
}

@vertex
fn vs_fir(@builtin(vertex_index) vertex: u32, @builtin(instance_index) tree: u32) -> Fir {
    let key = vec3f(f32(tree%200u),f32(tree/200u),2.7);
    let rand = vec3f(hash3(key),hash3(key+1.3),hash3(key+2.8));
    let seed = vec3f(hash3(key+7.9),hash3(key+5.6),hash3(key+12.1));
    let xz = (key.xy + 1.7*rand.xy - vec2f(100,60))*vec2f(4.1,6.4)+vec2f(114,159);
    let edge = rim(xz);
    let cover = noise(vec3f(xz*0.034,3.7));
    let slope = abs(hillside(xz+vec2f(2,-2),edge)-hillside(xz-vec2f(2,-2),edge));
    if (edge < mix(9.0,21.0,smoothstep(-5.0,25.0,xz.y)) || cover < 0.23+seed.z*0.31 || slope>5.3 || length(xz-vec2f(114,159)) > 429.0) {
        return Fir(vec4f(2,2,2,1),vec3f(0),vec2f(0));
    }
    let h = (6.3 + 18.7*rand.z*rand.z)*(0.68+0.49*cover);
    let layer = f32(vertex / 27u) / 8.0;
    let angle = f32((vertex/3u)%9u)*0.698132 + seed.x*6.28 + layer*5.2;
    let a = select(angle,angle+0.698132,vertex%3u==1u);
    let bough = vec2f(cos(a),sin(a));
    let tip = vertex%3u==2u;
    let rag = hash3(vec3f(key.xy,a));
    let spread = (0.119+0.161*seed.y)*(1.0-layer*0.85)*(0.53+rag*0.96);
    let y = 0.93*layer + select((rag-0.5)*0.09,0.32-0.13*layer,tip);
    let lean = (seed.xz-0.5)*0.18;
    let xy = xz + h*(lean*y + bough*select(spread,0.0,tip));
    let pos = vec3f(xy.x,hillside(xz,edge)-1.4+h*y,xy.y);
    let lit = max(0.0,dot(bough,SUN.xz));
    var color = mix(vec3f(0.011,0.027,0.022),vec3f(0.071,0.114,0.044),rand.x);
    color = mix(color,vec3f(0.29,0.157,0.034),smoothstep(0.84,0.996,seed.x));
    let canopy = (0.14+1.18*y*y) * (0.39+0.98*rag);
    color *= (vec3f(0.20,0.36,0.49) + SUNLIGHT*(0.26 + 3.24*lit)) * canopy;
    let v = uniforms.view_matrix*vec4f(pos,1);
    let fog = 1.0-exp(-0.00016*length(v.xyz));
    let uv = vec2f(select(-1.0,1.0,vertex%3u==1u),select(0.0,1.0,tip));
    return Fir(uniforms.projection_matrix*v, mix(color,HAZE*0.72,fog), uv);
}

@fragment
fn fs_fir(f: Fir) -> @location(0) vec4f {
    let needles = hash3(vec3f(floor(f.branch*vec2f(19,14)),3.7));
    let ragged = abs(sin(23.0*f.branch.x+5.0*f.branch.y));
    if (f.branch.y < needles*0.32+0.15*ragged || abs(f.branch.x)+0.78*f.branch.y > 0.49+0.42*needles) { discard; }
    return vec4f(agx(f.color*(0.62+needles*0.78)),1.0);
}
