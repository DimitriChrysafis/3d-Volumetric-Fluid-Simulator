export const shared=meta=>{
const f=v=>{const s=String(v);return /[eE.]/.test(s)?s:s+'.0';};
return `
const BODIES=${meta.bodies.length}u;
const GATES=${meta.gates.length}u;
const PADDLE=${meta.plate.toFixed(3)};
const GLASS=${(meta.glass??meta.tank[1]).toFixed(3)};
const G=${(meta.gravity??9.81).toFixed(3)};
const STEP=${(1/meta.fps).toFixed(6)};
const BEND_N=${f(meta.bend)};
const INV_BEND=${f(1/meta.bend)};
const INV_BEND_Z=${f(1/(meta.bend*meta.bodies.length))};
const INV_2HALF=${f(0.5/meta.half)};
const TWO_HALF=${f(2*meta.half)};
struct Body {m0:vec4f,m1:vec4f,m2:vec4f,center:vec4f,rest:vec4f,color:vec4f}
struct Drop {pos:vec3f,life:f32,vel:vec3f,kind:f32}
struct Step {dt:f32,births:u32,copies:u32,head:u32,capacity:u32,seed:u32,count:u32}
struct Scene {
  eye:vec4f, right:vec4f, up:vec4f, front:vec4f,
  proj:mat4x4f, last:mat4x4f,
  size:vec4f,
  tank:vec4f,
  field:vec4f,
  sun:vec4f,
  power:vec4f,
  ambient:vec4f,
  wall:vec4f,
  region:vec4f,
  radius:f32,frame:f32,shutter:f32,dx:f32,
  misc:vec4f,
  gates:array<vec4f,3>,
  bodies:array<Body,BODIES>,
}
@group(0) @binding(0) var<uniform> S:Scene;
@group(0) @binding(1) var smooth3:sampler;
@group(0) @binding(2) var phiT:texture_3d<f32>;
@group(0) @binding(3) var farT:texture_3d<u32>;
@group(0) @binding(4) var flowT:texture_3d<f32>;
@group(0) @binding(5) var shapeT:texture_3d<f32>;
@group(0) @binding(6) var bendT:texture_3d<f32>;
const PI=3.14159265;
const FLOW=25.4;
override WATER=true;
fn hash4(p:vec4u)->vec4f {
  var v=p*1664525u+1013904223u;
  v.x+=v.y*v.w; v.y+=v.z*v.x; v.z+=v.x*v.y; v.w+=v.y*v.z;
  v^=v>>vec4u(16u);
  v.x+=v.y*v.w; v.y+=v.z*v.x; v.z+=v.x*v.y; v.w+=v.y*v.z;
  return vec4f(v>>vec4u(8u))/16777216.0;
}
fn grid(x:vec3f)->vec3f {return (x+S.tank.w)/S.field.w;}
fn uvw(x:vec3f)->vec3f {return (grid(x)+0.5)/S.field.xyz;}
fn sd(x:vec3f)->f32 {return textureSampleLevel(phiT,smooth3,uvw(x),0.0).r*S.field.w;}
fn normal(x:vec3f)->vec3f {
  let p=uvw(x);
  let e=1.15/S.field.xyz;
  let g=vec3f(
    textureSampleLevel(phiT,smooth3,p+vec3f(e.x,0,0),0.0).r-textureSampleLevel(phiT,smooth3,p-vec3f(e.x,0,0),0.0).r,
    textureSampleLevel(phiT,smooth3,p+vec3f(0,e.y,0),0.0).r-textureSampleLevel(phiT,smooth3,p-vec3f(0,e.y,0),0.0).r,
    textureSampleLevel(phiT,smooth3,p+vec3f(0,0,e.z),0.0).r-textureSampleLevel(phiT,smooth3,p-vec3f(0,0,e.z),0.0).r);
  return normalize(g+vec3f(0,1e-6,0));
}
fn flow(x:vec3f)->vec3f {return textureSampleLevel(flowT,smooth3,grid(x)/S.field.xyz,0.0).xyz*FLOW;}
const H=${f(meta.voxel)};
const INV_BRICK=${f(1/(8*meta.voxel))};
const BRICK_OFF=${f(meta.lo/(8*meta.voxel)+0.0625)};
const INV_BLOCKS=vec3f(${meta.field.map(n=>f(8/n)).join(',')});
const FAR_TOP=vec3i(${meta.field.map(n=>n/8-1).join(',')});
fn crossing(o:vec3f,d:vec3f,end:f32,side:f32)->vec2f {
  if(!WATER) {return vec2f(-1.0,end);}
  let g=o*INV_BRICK+BRICK_OFF;
  let q=d*INV_BRICK;
  let inv=1.0/max(abs(q),vec3f(1e-9));
  let hs=H*side;
  var t=0.0;
  for(var i=0;i<150;i++) {
    if(t>=end) {return vec2f(-1.0,end);}
    let p=g+q*t;
    let c=floor(p);
    let f2=textureLoad(farT,clamp(vec3i(c),vec3i(0),FAR_TOP),0).rg;
    let k=f32(select(f2.x,f2.y,q.y>=0.0));
    let s=textureSampleLevel(phiT,smooth3,p*INV_BLOCKS,0.0).r*hs;
    if(k==0.0&&s<0.0) {return vec2f(max(0.0,t+s),t);}
    let f=p-c;
    let e=max(select(f,1.0-f,q>=vec3f(0.0))+(k-1.0),vec3f(1e-5))*inv;
    t=select(t+max(s*0.92,0.12*H),t+0.02*H+min(e.x,min(e.y,e.z)),k>0.0);
  }
  return vec2f(-1.0,end);
}
fn march(o:vec3f,d:vec3f,end:f32,side:f32)->f32 {
  return crossing(o,d,end,side).x;
}
var<private> hit:u32;
const GRIPS=array<vec3f,3>(vec3f(0.1140047,0.8000332,0.5890244),vec3f(-0.1689715,0.7998652,0.5759030),vec3f(-0.0459880,0.2229419,0.9737464));
fn bowling(p:vec3f)->f32 {
  let r=length(p);
  if(r>0.56) {return r-0.5;}
  var hole=1.0;
  for(var k=0;k<3;k++) {
    let a=GRIPS[k];
    hole=min(hole,length(p-a*clamp(dot(p,a),0.26,0.7))-select(0.060,0.072,k==2));
  }
  let h=max(0.0,0.022-abs(r-0.5+hole))/0.022;
  return max(r-0.5,-hole)+h*h*0.0055;
}
fn bodySD(i:u32,x:vec3f)->f32 {
  let b=S.bodies[i];
  let p=bodyRest(i,x);
  if(b.color.w==3.0) {return bowling(p)*b.center.w;}
  let u=clamp(p*INV_2HALF+0.5,vec3f(0),vec3f(1))*(BEND_N-1.0)+0.5;
  let r=p+textureSampleLevel(bendT,smooth3,vec3f(u.xy*INV_BEND,(u.z+f32(i)*BEND_N)*INV_BEND_Z),0.0).xyz;
  let n=vec3f(textureDimensions(shapeT));
  let w=r*INV_2HALF+0.5;
  let c=clamp(w,vec3f(0.01),vec3f(0.99));
  return (textureSampleLevel(shapeT,smooth3,vec3f(c.xy,(c.z+b.color.w)*n.x/n.z),0.0).r+length(w-c)*TWO_HALF)*b.center.w;
}
fn bodyRest(i:u32,x:vec3f)->vec3f {
  let b=S.bodies[i];
  let v=x-b.center.xyz;
  return vec3f(dot(b.m0.xyz,v),dot(b.m1.xyz,v),dot(b.m2.xyz,v))+b.rest.xyz;
}
fn bodyMarch(o:vec3f,d:vec3f,end:f32)->f32 {
  var best=end;
  var found=-1.0;
  for(var k=0u;k<BODIES;k++) {
    let b=S.bodies[k];
    let v=b.center.xyz-o;
    let c=dot(v,d);
    if(b.rest.w<=0.0||c+b.rest.w<0.0||c-b.rest.w>best) {continue;}
    let q=c*c-dot(v,v)+b.rest.w*b.rest.w;
    if(q<=0.0) {continue;}
    let e=sqrt(q);
    var t=max(0.0,c-e);
    var stop=min(best,c+e);
    let p0=vec3f(dot(b.m0.xyz,-v),dot(b.m1.xyz,-v),dot(b.m2.xyz,-v))+b.rest.xyz;
    let dr=vec3f(dot(b.m0.xyz,d),dot(b.m1.xyz,d),dot(b.m2.xyz,d));
    let inv=1.0/select(dr,vec3f(1e-9),abs(dr)<vec3f(1e-9));
    let ext=vec3f(b.m0.w,b.m1.w,b.m2.w);
    let a=(-ext-p0)*inv;
    let h=(ext-p0)*inv;
    let lo=min(a,h);
    let hi=max(a,h);
    t=max(t,max(lo.x,max(lo.y,lo.z)));
    stop=min(stop,min(hi.x,min(hi.y,hi.z)));
    if(t>stop) {continue;}
    for(var i=0;i<70;i++) {
      if(t>stop) {break;}
      let s=bodySD(k,o+d*t);
      if(s<0.0015) {found=t;best=t;hit=k;break;}
      t+=s*0.8;
    }
  }
  return found;
}
fn bodyNormal(i:u32,x:vec3f)->vec3f {
  let e=vec2f(1,-1)*0.005;
  return normalize(e.xyy*bodySD(i,x+e.xyy)+e.yyx*bodySD(i,x+e.yyx)+e.yxy*bodySD(i,x+e.yxy)+e.xxx*bodySD(i,x+e.xxx)+vec3f(0,1e-6,0));
}
fn face(a:bool,b:bool,c:bool)->vec3f {return vec3f(vec3<bool>(a,b&&!a,c&&!a&&!b));}
fn slab(o:vec3f,d:vec3f,low:vec3f,high:vec3f)->vec4f {
  let inv=1.0/select(d,vec3f(1e-9),abs(d)<vec3f(1e-9));
  let a=(low-o)*inv;
  let b=(high-o)*inv;
  let lo=min(a,b);
  let hi=max(a,b);
  let t=max(lo.x,max(lo.y,lo.z));
  if(t<=0.0||t>min(hi.x,min(hi.y,hi.z))) {return vec4f(0,0,0,-1);}
  return vec4f(-sign(d)*face(lo.x>=t,lo.y>=t,lo.z>=t),t);
}
fn boxIn(o:vec3f,d:vec3f)->vec4f {return slab(o,d,vec3f(S.wall.x,0,0),S.tank.xyz);}
fn gateIn(x:vec3f)->bool {
  for(var i=0u;i<GATES;i++) {
    let g=S.gates[i];
    if(x.x>g.x&&x.x<g.y&&x.y<g.z) {return true;}
  }
  return false;
}
fn gateOut(p:vec3f,gap:f32)->vec3f {
  var x=p;
  for(var i=0u;i<GATES;i++) {
    let g=S.gates[i];
    let e=vec3f(x.x-g.x,g.y-x.x,g.z-x.y)+gap;
    if(g.z<=0.0||any(e<=vec3f(0))) {continue;}
    if(e.z<min(e.x,e.y)) {x.y+=e.z;} else {x.x+=select(e.y,-e.x,e.x<e.y);}
  }
  return x;
}
fn solid(o:vec3f,d:vec3f,end:f32)->f32 {
  return panels(o,d,end,bodyMarch(o,d,end));
}
fn panels(o:vec3f,d:vec3f,end:f32,body:f32)->f32 {
  if(GATES==0u||max(S.gates[0].z,max(S.gates[1].z,S.gates[2].z))<=0.0) {return body;}
  var found=body;
  let inv=1.0/select(d,vec3f(1e-9),abs(d)<vec3f(1e-9));
  for(var i=0u;i<GATES;i++) {
    let g=S.gates[i];
    if(g.z<=0.0) {continue;}
    let a=(vec3f(g.x,-1.0,0.004)-o)*inv;
    let b=(vec3f(g.yz,S.tank.z-0.004)-o)*inv;
    let lo=min(a,b);
    let hi=max(a,b);
    let t=max(lo.x,max(lo.y,lo.z));
    let start=max(0.0,t);
    if(start>min(hi.x,min(hi.y,hi.z))||start>select(end,found,found>=0.0)) {continue;}
    found=start;
    hit=BODIES+i;
  }
  return found;
}
fn gateFace(o:vec3f,d:vec3f,g:vec4f)->vec3f {
  let inv=1.0/select(d,vec3f(1e-9),abs(d)<vec3f(1e-9));
  let lo=min((vec3f(g.x,-1.0,0.004)-o)*inv,(vec3f(g.yz,S.tank.z-0.004)-o)*inv);
  let t=max(lo.x,max(lo.y,lo.z));
  return -sign(d)*face(lo.x>=t,lo.y>=t,lo.z>=t);
}
fn slope(x:vec3f)->f32 {return x.y-S.wall.z*max(0.0,x.x-S.wall.y);}
fn boxOut(o:vec3f,d:vec3f)->vec4f {
  let inv=1.0/select(d,vec3f(1e-9),abs(d)<vec3f(1e-9));
  let hi=max((vec3f(S.wall.x,0,0)-o)*inv,(S.tank.xyz-o)*inv);
  let t=max(0.0,min(hi.x,min(hi.y,hi.z)));
  let n=normalize(vec3f(-S.wall.z,1,0));
  let f=dot(n,d);
  let r=max(0.0,-dot(n,o-vec3f(S.wall.y,0,0))/min(f,-1e-9));
  if(f<0.0&&r<=t) {return vec4f(-n,r);}
  return vec4f(sign(d)*face(hi.x<=t,hi.y<=t,hi.z<=t),t);
}
fn paddle(o:vec3f,d:vec3f)->vec4f {
  if(PADDLE<=0.0) {return vec4f(0,0,0,-1);}
  return slab(o,d,vec3f(S.wall.x-0.12,0,0),vec3f(S.wall.x,PADDLE,S.tank.z));
}
fn fresnel(c:f32,eta:f32)->f32 {
  let g2=eta*eta-1.0+c*c;
  if(g2<=0.0) {return 1.0;}
  let g=sqrt(g2);
  let a=(g-c)/(g+c);
  let b=(c*(g+c)-1.0)/(c*(g-c)+1.0);
  return min(1.0,0.5*a*a*(1.0+b*b));
}
`;};

export const decode=(meta,half,stride)=>`
@group(0) @binding(0) var<storage,read> wet:array<u32>;
@group(0) @binding(1) var<storage,read> table:array<i32>;
@group(0) @binding(2) var<storage,read> data:array<u32>;
@group(0) @binding(3) var<storage,read> rank:array<u32>;
@group(0) @binding(4) ${half?`var out:texture_storage_3d<${half},write>`:`var<storage,read_write> out:array<u32>`};
var<workgroup> a:array<f32,512>;
const basis=array<f32,64>(${Array.from({length:64},(_,i)=>{
  const u=i&7,x=i>>3;
  return ((u?.5:Math.SQRT1_2/2)*Math.cos(Math.PI/8*(x+.5)*u)).toFixed(8);
}).join(',')});
const ramp=array<f32,8>(${Array.from({length:8},(_,k)=>{
  const f=k=>Math.cos(Math.PI/16*k)/Math.sin(Math.PI/16*k)**2;
  return (k&1?f(k)/f(1):0).toFixed(8);
}).join(',')});
fn byte(i:u32)->u32 {return (data[i>>2u]>>((i&3u)*8u))&255u;}
fn coefficient(k:u32,i:u32)->f32 {
  if(k>=${meta.total}u) {return 0.0;}
  let n=wet[0];
  if(k<${meta.wide}u) {
    let v=byte(k*n+i)|(byte((${meta.wide}u+k)*n+i)<<8u);
    return f32(bitcast<i32>((v>>1u)^(0u-(v&1u))))*${meta.step};
  }
  return f32(bitcast<i32>(byte((${meta.wide}u+k)*n+i)<<24u)>>24u)*${meta.step};
}
fn idct(v:array<f32,8>,x:u32)->f32 {
  var s=0.0;
  for(var u=0u;u<8u;u++) {s=fma(v[u],basis[x*8u+u],s);}
  return s;
}
@compute @workgroup_size(8,8) fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_id) l:vec3u) {
  let i=table[g.x+${meta.field[0]/8}u*(g.y+${meta.field[1]/8}u*g.z)];
  var v:array<f32,8>;
  if(i>=0) {
    for(var z=0u;z<8u;z++) {
      let j=l.x+l.y*8u+z*64u;
      let m=l.x+l.y+z;
      v[z]=coefficient(rank[j],u32(i))*select(1.0+${meta.tilt}*f32(m),${meta.calm},m<3u);
      if(m==max(l.x,max(l.y,z))&&m>2u) {v[z]+=ramp[m]*coefficient(rank[j/m],u32(i))*${meta.calm};}
    }
    for(var z=0u;z<8u;z++) {a[l.x+l.y*8u+z*64u]=idct(v,z);}
  }
  workgroupBarrier();
  if(i>=0) {
    for(var y=0u;y<8u;y++) {v[y]=a[l.x+y*8u+l.y*64u];}
    for(var y=0u;y<8u;y++) {a[l.x+y*8u+l.y*64u]=idct(v,y);}
  }
  workgroupBarrier();
  ${half?`if(i>=0) {
    for(var x=0u;x<8u;x++) {v[x]=a[x+l.x*8u+l.y*64u];}
    for(var x=0u;x<8u;x++) {textureStore(out,g*8u+vec3u(x,l.xy),vec4f(idct(v,x),0,0,0));}
  } else {
    let fill=vec4f(select(8.0,-8.0,i==-1),0,0,0);
    for(var z=0u;z<8u;z++) {textureStore(out,g*8u+vec3u(l.xy,z),fill);}
  }`:`if(i>=0) {
    for(var x=0u;x<8u;x++) {v[x]=a[x+l.x*8u+l.y*64u];}
    let row=g.x*4u+(g.y*8u+l.x+(g.z*8u+l.y)*${meta.field[1]}u)*${stride}u;
    for(var x=0u;x<4u;x++) {out[row+x]=pack2x16float(vec2f(idct(v,x*2u),idct(v,x*2u+1u)));}
  } else if(l.x<4u) {
    let fill=pack2x16float(vec2f(select(8.0,-8.0,i==-1)));
    let base=g.x*4u+l.x+(g.y*8u+l.y+g.z*8u*${meta.field[1]}u)*${stride}u;
    for(var z=0u;z<8u;z++) {out[base+z*${meta.field[1]*stride}u]=fill;}
  }`}
}`;

export const blend=(half,stride)=>`
struct Mix {f:f32,dt:f32,voxel:f32,nActive:u32,nFill:u32}
@group(0) @binding(0) var<uniform> m:Mix;
@group(0) @binding(1) var samp:sampler;
@group(0) @binding(2) var A:texture_3d<f32>;
@group(0) @binding(3) var B:texture_3d<f32>;
@group(0) @binding(4) var va:texture_3d<f32>;
@group(0) @binding(5) var vb:texture_3d<f32>;
@group(0) @binding(6) var<storage,read> activeList:array<u32>;
@group(0) @binding(7) var<storage,read> fillList:array<u32>;
@group(0) @binding(8) ${half?`var out:texture_storage_3d<${half},write>`:`var<storage,read_write> out:array<u32>`};
@group(0) @binding(9) var flowOut:texture_storage_3d<rgba8snorm,write>;
var<workgroup> vf:array<vec3f,27>;
@compute @workgroup_size(4,4,4) fn flow(@builtin(global_invocation_id) g:vec3u) {
  if(any(g>=textureDimensions(va))) {return;}
  textureStore(flowOut,g,mix(textureLoad(va,g,0),textureLoad(vb,g,0),m.f));
}
${half?`@compute @workgroup_size(8,8,1) fn fill(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_id) l:vec3u) {
  let w=wg.x+wg.y*256u;
  if(w>=m.nFill) {return;}
  let packed=fillList[w];
  let idx=packed>>1u;
  let b=textureDimensions(va);
  let t=idx/b.x;
  let base=vec3u(idx%b.x,t%b.y,t/b.y)*8u+l;
  let val=vec4f(select(-8.0,8.0,(packed&1u)!=0u),0.0,0.0,0.0);
  for(var z=0u;z<8u;z++) {textureStore(out,base+vec3u(0u,0u,z),val);}
}
@compute @workgroup_size(8,8,1) fn main(@builtin(workgroup_id) wg:vec3u,
    @builtin(local_invocation_id) l:vec3u,@builtin(local_invocation_index) j:u32) {
  let w=wg.x+wg.y*256u;
  if(w>=m.nActive) {return;}
  let idx=activeList[w];
  let b=textureDimensions(va);
  let t=idx/b.x;
  let g=vec3u(idx%b.x,t%b.y,t/b.y);
  let n=vec3f(textureDimensions(A));
  let invN=1.0/n;
  if(j<27u) {
    let scale=25.4*m.dt/m.voxel*invN;
    let c=clamp(vec3i(g)+vec3i(i32(j%3u)-1,i32((j/3u)%3u)-1,i32(j/9u)-1),vec3i(0),vec3i(b)-1);
    vf[j]=mix(textureLoad(va,c,0).xyz,textureLoad(vb,c,0).xyz,m.f)*scale;
  }
  workgroupBarrier();
  let ix=l.x>>2u;
  let iy=l.y>>2u;
  let wx=(f32(l.x)-3.5)*0.125+f32(1u-ix);
  let wy=(f32(l.y)-3.5)*0.125+f32(1u-iy);
  let bxy=ix+3u*iy;
  let vPrev=mix(mix(vf[bxy],vf[bxy+1u],wx),mix(vf[bxy+3u],vf[bxy+4u],wx),wy);
  let vCurr=mix(mix(vf[bxy+9u],vf[bxy+10u],wx),mix(vf[bxy+12u],vf[bxy+13u],wx),wy);
  let vNext=mix(mix(vf[bxy+18u],vf[bxy+19u],wx),mix(vf[bxy+21u],vf[bxy+22u],wx),wy);
  let base=g*8u+l;
  let mf=m.f;
  if(all(vPrev==vec3f(0.0))&&all(vCurr==vec3f(0.0))&&all(vNext==vec3f(0.0))) {
    for(var z=0u;z<8u;z++) {
      let p=base+vec3u(0u,0u,z);
      textureStore(out,p,vec4f(mix(textureLoad(A,p,0).r,textureLoad(B,p,0).r,mf),0.0,0.0,0.0));
    }
    return;
  }
  let omf=1.0-mf;
  let d0=(vCurr-vPrev)*0.125;
  var v=vPrev+d0*4.5;
  for(var z=0u;z<4u;z++) {
    let p=base+vec3u(0u,0u,z);
    let x=(vec3f(p)+0.5)*invN;
    let a=textureSampleLevel(A,samp,x-v*mf,0.0).r;
    let bval=textureSampleLevel(B,samp,x+v*omf,0.0).r;
    textureStore(out,p,vec4f(mix(a,bval,mf),0.0,0.0,0.0));
    v+=d0;
  }
  let d1=(vNext-vCurr)*0.125;
  v=vCurr+d1*0.5;
  for(var z=4u;z<8u;z++) {
    let p=base+vec3u(0u,0u,z);
    let x=(vec3f(p)+0.5)*invN;
    let a=textureSampleLevel(A,samp,x-v*mf,0.0).r;
    let bval=textureSampleLevel(B,samp,x+v*omf,0.0).r;
    textureStore(out,p,vec4f(mix(a,bval,mf),0.0,0.0,0.0));
    v+=d1;
  }
}`:`@compute @workgroup_size(4,8,1) fn fill(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_id) l:vec3u) {
  let w=wg.x+wg.y*256u;
  if(w>=m.nFill) {return;}
  let packed=fillList[w];
  let idx=packed>>1u;
  let b=textureDimensions(va);
  let t=idx/b.x;
  let g=vec3u(idx%b.x,t%b.y,t/b.y);
  let fy=b.y*8u;
  let val=pack2x16float(vec2f(select(-8.0,8.0,(packed&1u)!=0u)));
  let base=g.x*4u+l.x+(g.y*8u+l.y+g.z*8u*fy)*${stride}u;
  for(var z=0u;z<8u;z++) {out[base+z*fy*${stride}u]=val;}
}
fn col(g:vec3u,lx:u32,ly:u32,invN:vec3f)->array<f32,8> {
  var r:array<f32,8>;
  let ix=lx>>2u;
  let iy=ly>>2u;
  let wx=(f32(lx)-3.5)*0.125+f32(1u-ix);
  let wy=(f32(ly)-3.5)*0.125+f32(1u-iy);
  let bxy=ix+3u*iy;
  let vPrev=mix(mix(vf[bxy],vf[bxy+1u],wx),mix(vf[bxy+3u],vf[bxy+4u],wx),wy);
  let vCurr=mix(mix(vf[bxy+9u],vf[bxy+10u],wx),mix(vf[bxy+12u],vf[bxy+13u],wx),wy);
  let vNext=mix(mix(vf[bxy+18u],vf[bxy+19u],wx),mix(vf[bxy+21u],vf[bxy+22u],wx),wy);
  let base=g*8u+vec3u(lx,ly,0u);
  let mf=m.f;
  if(all(vPrev==vec3f(0.0))&&all(vCurr==vec3f(0.0))&&all(vNext==vec3f(0.0))) {
    for(var z=0u;z<8u;z++) {
      let p=base+vec3u(0u,0u,z);
      r[z]=mix(textureLoad(A,p,0).r,textureLoad(B,p,0).r,mf);
    }
    return r;
  }
  let omf=1.0-mf;
  let d0=(vCurr-vPrev)*0.125;
  var v=vPrev+d0*4.5;
  for(var z=0u;z<4u;z++) {
    let p=base+vec3u(0u,0u,z);
    let x=(vec3f(p)+0.5)*invN;
    r[z]=mix(textureSampleLevel(A,samp,x-v*mf,0.0).r,textureSampleLevel(B,samp,x+v*omf,0.0).r,mf);
    v+=d0;
  }
  let d1=(vNext-vCurr)*0.125;
  v=vCurr+d1*0.5;
  for(var z=4u;z<8u;z++) {
    let p=base+vec3u(0u,0u,z);
    let x=(vec3f(p)+0.5)*invN;
    r[z]=mix(textureSampleLevel(A,samp,x-v*mf,0.0).r,textureSampleLevel(B,samp,x+v*omf,0.0).r,mf);
    v+=d1;
  }
  return r;
}
@compute @workgroup_size(4,8,1) fn main(@builtin(workgroup_id) wg:vec3u,
    @builtin(local_invocation_id) l:vec3u,@builtin(local_invocation_index) j:u32) {
  let w=wg.x+wg.y*256u;
  if(w>=m.nActive) {return;}
  let idx=activeList[w];
  let b=textureDimensions(va);
  let t=idx/b.x;
  let g=vec3u(idx%b.x,t%b.y,t/b.y);
  let invN=1.0/vec3f(textureDimensions(A));
  if(j<27u) {
    let scale=25.4*m.dt/m.voxel*invN;
    let c=clamp(vec3i(g)+vec3i(i32(j%3u)-1,i32((j/3u)%3u)-1,i32(j/9u)-1),vec3i(0),vec3i(b)-1);
    vf[j]=mix(textureLoad(va,c,0).xyz,textureLoad(vb,c,0).xyz,m.f)*scale;
  }
  workgroupBarrier();
  let r0=col(g,l.x*2u,l.y,invN);
  let r1=col(g,l.x*2u+1u,l.y,invN);
  let fy=b.y*8u;
  let base=g.x*4u+l.x+(g.y*8u+l.y+g.z*8u*fy)*${stride}u;
  for(var z=0u;z<8u;z++) {out[base+z*fy*${stride}u]=pack2x16float(vec2f(r0[z],r1[z]));}
}`}`;

export const foam=`
@group(1) @binding(0) var<uniform> T:Step;
@group(1) @binding(1) var<storage,read_write> drops:array<Drop>;
@group(1) @binding(2) var<storage,read> births:array<Drop>;
@group(1) @binding(3) var<storage,read_write> cells:array<atomic<u32>>;
struct Visible {vertices:atomic<u32>,count:u32,first:u32,base:u32,ids:array<u32>}
@group(1) @binding(4) var<storage,read_write> seen:Visible;
@group(1) @binding(5) var<storage,read_write> aliveBits:array<atomic<u32>>;
@compute @workgroup_size(64) fn spawn(@builtin(global_invocation_id) g:vec3u) {
  let n=T.births*T.copies;
  let i=g.x+g.y*4096u;
  if(i>=n) {return;}
  let b=births[i/T.copies];
  let r=hash4(vec4u(i,T.seed,7u,3u))-0.5;
  let q=hash4(vec4u(T.seed,i,11u,5u));
  let j=hash4(vec4u(i,T.seed,19u,23u));
  var d:Drop;
  let wide=select(1.7,2.4,b.kind>0.5)*S.dx;
  d.pos=clamp(b.pos+r.xyz*wide+b.vel*(q.y-0.5)*max(T.dt,STEP),vec3f(S.wall.x,0,0)+0.004,S.tank.xyz-0.004);
  d.pos.y+=max(0.0,0.004-slope(d.pos));
  d.pos=gateOut(d.pos,0.004);
  d.vel=b.vel*(1.0+0.16*r.w)+(j.xyz-0.5)*(0.25+0.14*length(b.vel));
  d.life=0.35+0.65*j.w;
  let k=0.001+0.999*q.w;
  d.kind=select(k,-k,b.kind>0.5);
  let dst=(T.head+i)%T.capacity;
  drops[dst]=d;
  atomicOr(&aliveBits[dst>>5u],1u<<(dst&31u));
}
@compute @workgroup_size(256) fn advance(@builtin(global_invocation_id) g:vec3u) {
  let i=g.x+g.y*65536u;
  if(i>=T.capacity) {return;}
  if((atomicLoad(&aliveBits[i>>5u])&(1u<<(i&31u)))==0u) {return;}
  var d=drops[i];
  let h=S.field.w;
  let s=sd(d.pos);
  let dt=T.dt;
  let r=abs(d.kind);
  var air=d.kind<0.0&&s>=-0.5*h&&(s>=0.0||d.vel.y>0.0);
  var fade=0.0;
  if(s<-1.8*h) {
    let u=flow(d.pos);
    let rise=vec3f(0,0.08+0.26*r,0);
    d.vel=mix(u+rise,d.vel,exp(-14.0*dt));
    fade=0.32-0.08*r;
  } else if(!air) {
    if(s>clamp(2.4*h,0.06,0.14)) {
      air=true;
    } else {
      let u=flow(d.pos);
      let n=normal(d.pos);
      air=s>0.25*h&&dot(d.vel-u,n)>0.65&&length(d.vel)>2.2;
      if(!air) {
        d.vel=mix(u,d.vel,exp(-12.0*dt));
        d.pos-=n*(s-0.002)*(1.0-exp(-50.0*dt));
        fade=0.17+0.84*r*r;
      }
    }
  }
  if(air) {
    d.vel.y-=G*dt;
    let m=1.0-r;
    d.vel/=1.0+dt*(0.08+0.72*m*m+(0.10+0.55*m*m)*length(d.vel));
    fade=0.25+0.30*m*m;
  }
  d.kind=select(r,-r,air);
  d.pos+=d.vel*dt;
  let low=vec3f(S.wall.x+0.003,0.003,0.003);
  let high=S.tank.xyz-0.003;
  let wall=(d.pos<low)|((d.pos>high)&vec3<bool>(true,false,true));
  d.vel=select(d.vel,vec3f(0),wall);
  d.pos=clamp(d.pos,low,high+vec3f(0,9,0));
  let sunk=0.003-slope(d.pos);
  if(sunk>0.0) {d.pos.y+=sunk;d.vel.y=max(d.vel.y,S.wall.z*d.vel.x);}
  let free=gateOut(d.pos,0.003);
  d.vel=select(d.vel,vec3f(0),free!=d.pos);
  if(air&&(any(wall)||sunk>0.0||any(free!=d.pos))) {d.vel*=0.25;fade+=0.9;}
  d.pos=free;
  d.life-=dt*fade;
  if(d.life<=0.0) {atomicAnd(&aliveBits[i>>5u],~(1u<<(i&31u)));return;}
  drops[i]=d;
  if(air||s>-2.2*h) {seen.ids[atomicAdd(&seen.vertices,3u)/3u]=i;}
  let n=vec3i(vec3u(S.field.xyz)/2u);
  let p=grid(d.pos)/2.0-0.25;
  let b=vec3i(floor(p));
  let f=p-vec3f(b);
  let w=min(1.0,d.life*3.0)*256.0;
  for(var k=0;k<8;k++) {
    let o=vec3i(k&1,(k>>1)&1,k>>2);
    let c=b+o;
    if(any(c<vec3i(0))||any(c>=n)) {continue;}
    let a=mix(1.0-f,f,vec3f(o));
    let val=u32(a.x*a.y*a.z*w);
    if(val>0u) {atomicAdd(&cells[c.x+n.x*(c.y+n.y*c.z)],val);}
  }
}`;
export const gather=(half,fine,stride)=>half?`
@group(0) @binding(0) var<storage,read_write> cells:array<u32>;
@group(0) @binding(1) var out:texture_storage_3d<${half},write>;
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id) g:vec3u) {
  let n=textureDimensions(out);
  if(any(g>=n)) {return;}
  let i=g.x+n.x*(g.y+n.y*g.z);
  textureStore(out,g,vec4f(f32(cells[i])/256.0,0,0,0));
}`:`
@group(0) @binding(0) var<storage,read_write> cells:array<u32>;
@group(0) @binding(1) var<storage,read_write> out:array<u32>;
@compute @workgroup_size(4,4,4) fn main(@builtin(global_invocation_id) g:vec3u) {
  let n=vec3u(${fine[0]}u,${fine[1]}u,${fine[2]}u);
  if(g.x>=${fine[0]>>1}u||g.y>=n.y||g.z>=n.z) {return;}
  let i=g.x*2u+n.x*(g.y+n.y*g.z);
  out[g.x+(g.y+n.y*g.z)*${stride}u]=pack2x16float(min(vec2f(f32(cells[i]),f32(cells[i+1u]))*(1.0/256.0),vec2f(65504.0)));
}`;

export const photons=`
@group(1) @binding(0) var<storage,read_write> land:array<atomic<u32>>;
@group(1) @binding(1) var<storage,read_write> glow:array<atomic<u32>>;
@group(1) @binding(2) var<uniform> slice:vec4f;
override LX:u32; override LZ:u32; override MULT:u32; override GX:u32; override GY:u32; override GZ:u32;
fn deposit(o:vec3f,d:vec3f,len:f32,power:f32,r:f32,offset:u32) {
  let n=vec3f(f32(GX),f32(GY),f32(GZ));
  let w=u32(power*len*4096.0);
  for(var k=0;k<2;k++) {
    let p=(o+d*len*((r+f32(k))*0.5))/S.tank.xyz*n;
    let c=vec3i(floor(p));
    if(all(c>=vec3i(0))&&all(c<vec3i(n))) {atomicAdd(&glow[offset+u32(c.x)+GX*(u32(c.y)+GY*u32(c.z))],w);}
  }
}
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) g:vec3u) {
  let size=vec2f(f32(LX),f32(LZ));
  let slot=u32(slice.w)+g.z;
  let q=vec2u(g.x*2u+((g.y+slot)&1u),g.y);
  let j=vec2f((u32(S.frame)*vec2u(3242174889u,2447445414u))>>vec2u(8u))/16777216.0;
  let uv=(vec2f(q)+select(vec2f(0.5),j,S.size.w==0.0))/(size*f32(MULT));
  let start=S.region.xy+uv*S.region.zw;
  let r=hash4(vec4u(q,u32(S.frame),17u));
  var o=vec3f(start.x,0,start.y)+S.sun.xyz*((S.tank.y+0.05)/S.sun.y);
  var d=-S.sun.xyz;
  var power=1.0;
  var hit=vec3f(start.x,0,start.y);
  let entry=boxIn(o,d);
  let plate=paddle(o,d);
  if(plate.w>0.0&&(entry.w<0.0||plate.w<=entry.w)) {return;}
  if(entry.w>0.0) {
    o+=d*entry.w;
    if(slope(o)<0.0||gateIn(o)) {return;}
    var inside=sd(o+d*0.002)<0.0;
    if(entry.y==0.0) {power*=0.92;}
    if(inside) {d=refract(d,entry.xyz,0.75);}
    o+=d*0.001;
    for(var i=0;i<7;i++) {
      let out=boxOut(o,d);
      let gate=panels(o,d,out.w,-1.0);
      let water=crossing(o,d,select(out.w,gate,gate>=0.0),select(1.0,-1.0,inside));
      let wEnd=select(water.y,water.x,water.x>=0.0);
      var tb=bodyMarch(o,d,wEnd);
      if(tb<0.0&&gate>=0.0&&gate<=wEnd) {tb=gate;}
      let t=select(water.x,-1.0,tb>=0.0);
      let len=select(select(out.w,tb,tb>=0.0),t,t>=0.0);
      if(inside) {
        deposit(o,d,len,power,r[i%4],slot*GX*GY*GZ);
        power*=exp(-0.11*len);
      }
      if(t<0.0 && tb>=0.0) {return;}
      if(t<0.0) {
        o+=d*out.w;
        if(out.y<0.0) {hit=o;break;}
        if(out.y>0.0||(out.x<0.0&&o.y<PADDLE)) {return;}
        if(inside) {
          let e=refract(d,-out.xyz,1.333);
          if(dot(e,e)<0.1) {if(i==6) {return;} d=reflect(d,out.xyz);o+=d*0.002;continue;}
          d=e;
        }
        power*=0.92;
        if(d.y>=-0.01) {return;}
        hit=o-d*(o.y/d.y);
        break;
      }
      if(i==6) {return;}
      o+=d*t;
      var n=normal(o);
      if(n.y>0.85) {
        let u=vec3f(1,-n.x/n.y,0)*4.0*S.field.w;
        let v=vec3f(0,-n.z/n.y,1)*4.0*S.field.w;
        let a=vec4f(sd(o+u),sd(o-u),sd(o+v),sd(o-v))/S.field.w;
        let b=abs(a);
        let vel=flow(o).xz;
        let speed=length(vel);
        let side=abs(n.x*vel.y-n.z*vel.x)/max(0.1,speed);
        let along=smoothstep(2.2,3.6,speed)*(1.0-smoothstep(0.035,0.11,side));
        let k=mix(max(max(b.x,b.y),max(b.z,b.w)),max(abs(a.x-a.y),abs(a.z-a.w))*0.18,along);
        let w=smoothstep(0.85,0.95,n.y)*(1.0-smoothstep(0.07,0.18,k));
        n=normalize(n+vec3f(a.x-a.y,0,a.z-a.w)*(w/8.0));
      }
      if(inside) {n=-n;}
      if(dot(n,d)>0.0) {n=normalize(n-d*dot(n,d)*1.02);}
      let eta=select(1.0/1.333,1.333,inside);
      let e=refract(d,n,eta);
      if(dot(e,e)<0.1) {d=reflect(d,n);o+=n*S.field.w*0.5;continue;}
      power*=1.0-fresnel(-dot(d,n),1.0/eta);
      o-=n*S.field.w*0.5;
      d=normalize(e);
      inside=!inside;
    }
  }
  let p=(hit.xz-S.region.xy)/S.region.zw*size-0.5;
  let b=vec2i(floor(p));
  let f=p-vec2f(b);
  for(var k=0;k<4;k++) {
    let c=b+vec2i(k&1,k>>1);
    if(any(c<vec2i(0))||any(c>=vec2i(size))) {continue;}
    let w=mix(1.0-f,f,vec2f(vec2i(k&1,k>>1)));
    atomicAdd(&land[slot*LX*LZ+u32(c.x)+LX*u32(c.y)],u32(w.x*w.y*power*1024.0));
  }
}`;
export const settle=p=>!p?`
@group(0) @binding(0) var<storage,read_write> land:array<u32>;
@group(0) @binding(1) var<storage,read_write> glow:array<u32>;
@group(0) @binding(2) var landOut:texture_storage_2d<r32float,read_write>;
@group(0) @binding(3) var glowOut:texture_storage_3d<r32float,read_write>;
struct Settle {land:f32,glow:f32,keep:f32,pad:f32}
@group(0) @binding(4) var<uniform> U:Settle;
@compute @workgroup_size(8,8) fn ground(@builtin(global_invocation_id) g:vec3u) {
  let n=textureDimensions(landOut);
  if(any(g.xy>=n)) {return;}
  var s=0.0;
  var total=0.0;
  for(var y=-1;y<=1;y++) {for(var x=-1;x<=1;x++) {
    let c=vec2i(g.xy)+vec2i(x,y);
    if(any(c<vec2i(1))||any(c>=vec2i(n)-1)) {continue;}
    let w=f32((2-abs(x))*(2-abs(y)));
    let i=u32(c.x)+n.x*u32(c.y);
    s+=w*f32(land[i]+land[i+n.x*n.y]);
    total+=w;
  }}
  let v=select(1.0,s/total*U.land,total>0.0);
  textureStore(landOut,g.xy,vec4f(mix(v,textureLoad(landOut,g.xy).r,U.keep),0,0,0));
}
@compute @workgroup_size(4,4,4) fn volume(@builtin(global_invocation_id) g:vec3u) {
  let n=textureDimensions(glowOut);
  if(any(g>=n)) {return;}
  let i=g.x+n.x*(g.y+n.y*g.z);
  let v=f32(glow[i]+glow[i+n.x*n.y*n.z])*U.glow;
  textureStore(glowOut,g,vec4f(mix(v,textureLoad(glowOut,g).r,U.keep),0,0,0));
}`:`
@group(0) @binding(0) var<storage,read_write> land:array<u32>;
@group(0) @binding(1) var<storage,read_write> glow:array<u32>;
@group(0) @binding(2) var<storage,read_write> landOut:array<u32>;
@group(0) @binding(3) var<storage,read_write> glowOut:array<u32>;
struct Settle {land:f32,glow:f32,keep:f32,pad:f32}
@group(0) @binding(4) var<uniform> U:Settle;
fn landAt(p:vec2u)->f32 {
  let n=vec2u(${p.LX}u,${p.LZ}u);
  var s=0.0;
  var total=0.0;
  for(var y=-1;y<=1;y++) {for(var x=-1;x<=1;x++) {
    let c=vec2i(p)+vec2i(x,y);
    if(any(c<vec2i(1))||any(c>=vec2i(n)-1)) {continue;}
    let w=f32((2-abs(x))*(2-abs(y)));
    let i=u32(c.x)+n.x*u32(c.y);
    s+=w*f32(land[i]+land[i+n.x*n.y]);
    total+=w;
  }}
  return select(1.0,s/total*U.land,total>0.0);
}
@compute @workgroup_size(8,8) fn ground(@builtin(global_invocation_id) g:vec3u) {
  if(g.x>=${p.LX>>1}u||g.y>=${p.LZ}u) {return;}
  let v=vec2f(landAt(vec2u(g.x*2u,g.y)),landAt(vec2u(g.x*2u+1u,g.y)));
  let dst=g.x+g.y*${p.landStride}u;
  let prev=select(vec2f(0.0),unpack2x16float(landOut[dst]),U.keep>0.0);
  landOut[dst]=pack2x16float(min(mix(v,prev,U.keep),vec2f(65504.0)));
}
@compute @workgroup_size(4,4,4) fn volume(@builtin(global_invocation_id) g:vec3u) {
  let n=vec3u(${p.G[0]}u,${p.G[1]}u,${p.G[2]}u);
  if(g.x>=${p.G[0]>>1}u||g.y>=n.y||g.z>=n.z) {return;}
  let i=g.x*2u+n.x*(g.y+n.y*g.z);
  let off=n.x*n.y*n.z;
  let v=vec2f(f32(glow[i]+glow[i+off]),f32(glow[i+1u]+glow[i+1u+off]))*U.glow;
  let dst=g.x+(g.y+n.y*g.z)*${p.glowStride}u;
  let prev=select(vec2f(0.0),unpack2x16float(glowOut[dst]),U.keep>0.0);
  glowOut[dst]=pack2x16float(min(mix(v,prev,U.keep),vec2f(65504.0)));
}`;

const shading=`
@group(1) @binding(0) var sky:texture_2d<f32>;
@group(1) @binding(1) var skySamp:sampler;
@group(1) @binding(2) var foamT:texture_3d<f32>;
@group(1) @binding(3) var landT:texture_2d<f32>;
@group(1) @binding(4) var glowT:texture_3d<f32>;
fn skyColor(d:vec3f,lod:f32)->h3 {
  let e=asin(clamp(d.y,-1.0,1.0))/(0.5*PI);
  let up=(sqrt(0.617796+0.856*max(e,0.0))-0.786)/0.428;
  let v=select(1888.0*(1.0-up),1888.0-2400.0*e,e<0.0)/2048.0;
  let c=textureSampleLevel(sky,skySamp,vec2f(atan2(d.x,select(-d.z,1.0,d.x==0.0&&d.z==0.0))/(2.0*PI)+0.5,v),lod*1.6).rgb;
  return h3(4.0*c/(1.004-c));
}
fn sunSpot(d:vec3f,sharp:f32)->h3 {
  let c=dot(d,S.sun.xyz);
  return h3(S.power.rgb*sharp*exp((c-1.0)*sharp*6.0));
}
fn noise2(p:vec2f)->f32 {
  let i=floor(p);
  let f=fract(p);
  let u=f*f*(3.0-2.0*f);
  let c=vec2u(vec2i(i)+100000);
  let a=hash4(vec4u(c,1u,2u)).x; let b=hash4(vec4u(c+vec2u(1,0),1u,2u)).x;
  let e=hash4(vec4u(c+vec2u(0,1),1u,2u)).x; let g=hash4(vec4u(c+vec2u(1,1),1u,2u)).x;
  return mix(mix(a,b,u.x),mix(e,g,u.x),u.y);
}
fn meadow(p:vec2f,far:f32)->h3 {
  let wide=0.6*noise2(p*0.031)+0.4*noise2(p*0.11);
  var c=mix(h3(0.085,0.150,0.032),h3(0.165,0.190,0.055),hf(smoothstep(0.30,0.80,wide)));
  let near=exp(-far*0.012);
  let fine=exp(-far*0.035);
  c*=hf(1.0+near*(0.30*(noise2(p*1.7)-0.5)+0.35*(noise2(p*9.0)-0.5))+fine*(0.9*(noise2(p*vec2f(31.0,17.0))-0.5)+1.1*(noise2(p*vec2f(67.0,43.0))-0.5)));
  let g=p*2.6;
  let h=hash4(vec4u(vec2u(vec2i(floor(g))+100000),3u,8u));
  let r=length(fract(g)-0.2-0.6*h.xy);
  let bloom=step(0.66,h.z)*smoothstep(0.42,0.60,noise2(p*0.17+40.0))*(1.0-smoothstep(0.03,0.075,r))*near*0.85;
  return mix(c,select(select(h3(0.75,0.74,0.68),h3(0.80,0.55,0.05),h.w>0.4),h3(0.30,0.16,0.62),h.w>0.7),hf(bloom));
}
fn ground(x:vec3f,far:f32)->h3 {
  let uv=(x.xz-S.region.xy)/S.region.zw;
  var sun=1.0;
  if(all(uv>vec2f(0))&&all(uv<vec2f(1))) {sun=textureSampleLevel(landT,skySamp,uv,0.0).r;}
  let q=abs(x.xz-clamp(x.xz,vec2f(S.wall.x,0),S.tank.xz));
  let away=length(q);
  let inside=away<=0.0;
  let ao=select(1.0-0.5*exp(-away*2.6),0.62,inside);
  let grain=1.0+0.05*(noise2(x.xz*7.0)-0.5)+0.05*(noise2(x.xz*41.0)-0.5)+0.09*(noise2(x.xz*1.3)-0.5);
  var albedo=h3(0.72,0.709,0.691)*hf(grain);
  if(!inside) {
    let edge=9.0-max(q.x,q.y);
    if(edge<0.0) {albedo=meadow(x.xz,far)*hf(1.0-0.45*exp(edge*3.0));}
    else {
      let j=abs(fract(x.xz/3.0+0.5)-0.5)*3.0;
      let w=0.02+far*0.0006;
      let line=(1.0-smoothstep(w*0.5,w,min(min(j.x,j.y),edge)))*0.02/w;
      albedo=h3(0.50,0.475,0.44)*hf(grain*(0.92+0.16*noise2(x.xz*0.4))*(1.0-0.65*line));
    }
  }
  return albedo/hf(PI)*(h3(S.power.rgb)*hf(S.sun.y*sun)+h3(S.ambient.rgb)*hf(ao));
}
fn world(o:vec3f,d:vec3f,lod:f32,sharp:f32)->h3 {
  if(d.y<-0.0005) {
    let t=-o.y/d.y;
    let x=o+d*t;
    let q=vec3f(x.x-S.eye.x,-6.0,x.z-S.eye.z);
    let k=smoothstep(60.0,85.0,distance(x.xz,S.tank.xz*0.5));
    if(k>=1.0) {return skyColor(normalize(q),lod);}
    let c=ground(x,t);
    if(k<=0.0) {return c;}
    return mix(c,skyColor(normalize(q),lod),hf(k));
  }
  return skyColor(d,lod)+sunSpot(d,sharp);
}
fn density(x:vec3f)->f32 {return textureSampleLevel(foamT,smooth3,uvw(x),0.0).r*S.misc.y;}
fn light(x:vec3f)->f32 {return textureSampleLevel(glowT,smooth3,x/S.tank.xyz,0.0).r;}
fn whiteness(n:vec3f,direct:f32)->h3 {
  let up=0.5+0.5*n.y;
  return hf(0.86/PI)*(h3(S.power.rgb)*hf(direct*(0.25+0.75*max(0.0,dot(n,S.sun.xyz))))+h3(S.ambient.rgb)*hf(0.35+0.65*up));
}
fn shadow(x:vec3f)->f32 {
  let t=solid(x,S.sun.xyz,4.0);
  if(t>=0.0) {return 0.0;}
  let end=boxOut(x,S.sun.xyz).w;
  return select(1.0,0.45,march(x,S.sun.xyz,end,1.0)>=0.0);
}
fn noise3(p:vec3f)->f32 {
  let i=vec3u(vec3i(floor(p))+1000);
  let f=fract(p);
  let u=f*f*(3.0-2.0*f);
  var v=0.0;
  for(var k=0u;k<8u;k++) {
    let o=vec3u(k&1u,(k>>1u)&1u,k>>2u);
    let w=mix(1.0-u,u,vec3f(o));
    v+=w.x*w.y*w.z*hash4(vec4u(i+o,5u)).x;
  }
  return v;
}
fn stroke(p:vec2f,a:vec2f,b:vec2f)->f32 {
  let d=b-a;
  return length(p-a-d*clamp(dot(p-a,d)/dot(d,d),0.0,1.0));
}
fn badge(p:vec2f)->f32 {
  var d=min(stroke(p,vec2f(-0.13,-0.17),vec2f(-0.13,0.09)),stroke(p,vec2f(-0.20,0.03),vec2f(-0.13,0.09)));
  d=min(d,abs(length(p-vec2f(0.08,-0.09))-0.08));
  d=min(d,stroke(p,vec2f(0.005,-0.06),vec2f(0.10,0.09)))-0.024;
  let q=p-vec2f(-0.01,0.235);
  let turn=(fract(atan2(q.x,select(q.y,1.0,q.x==0.0&&q.y==0.0))/(2.0*PI)*5.0+0.5)-0.5)*2.0*PI/5.0;
  let e=length(q)*vec2f(cos(turn),abs(sin(turn)));
  d=min(d,(e.x*0.62+e.y*0.95-0.052));
  return min(d,abs(length(p-vec2f(-0.01,0.02))-0.36)-0.014);
}
fn marble(p:vec3f)->h3 {
  let r=length(p);
  for(var k=0;k<3;k++) {
    let a=GRIPS[k];
    let e=length(p-a*dot(p,a))-select(0.060,0.072,k==2);
    if(dot(p,a)>0.0&&e<0.014) {return select(h3(0.62,0.64,0.68),h3(0.004),r<0.488||e<-0.002);}
  }
  if(distance(p,0.5*vec3f(-0.331,0.846,0.418))<0.022) {return h3(0.95,0.72,0.12);}
  let m=vec2f(dot(p,vec3f(0.821,0.000,-0.571)),dot(p,vec3f(0.024,0.999,0.035)))/r;
  if(dot(p,vec3f(0.571,-0.043,0.820))>0.0) {
    let k=badge(m);
    if(k<0.0) {return h3(0.80,0.82,0.86);}
    if(k<0.012) {return h3(0.010,0.012,0.05);}
  }
  let q=p*3.2;
  let w=vec3f(noise3(q),noise3(q+17.0),noise3(q+39.0))-0.5;
  let w2=vec3f(noise3(q*2.3+4.0*w),noise3(q*2.3+4.0*w+23.0),noise3(q*2.3+4.0*w+51.0))-0.5;
  let s=q+2.4*w+1.1*w2;
  let a=0.5*noise3(s*1.3+5.0)+0.27*noise3(s*2.9)+0.15*noise3(s*6.1)+0.08*noise3(s*13.0);
  var c=mix(h3(0.008,0.014,0.10),h3(0.012,0.11,0.55),hf(smoothstep(0.36,0.60,a)));
  c=mix(c,h3(0.26,0.02,0.42),hf(smoothstep(0.50,0.66,0.8*noise3(s*0.9+90.0)+0.2*noise3(s*5.0+7.0))));
  let vein=abs(2.0*(0.72*noise3(s*0.9+61.0)+0.20*noise3(s*3.4+11.0)+0.08*noise3(s*9.0))-1.0);
  let thick=0.02+0.16*pow(noise3(q*0.9+7.0),2.0);
  c=mix(c,mix(h3(0.10,0.55,0.85),h3(0.80,0.88,0.95),hf(smoothstep(0.55,0.75,noise3(s*2.0+31.0)))),hf(0.85*(1.0-smoothstep(0.0,thick,vein))));
  let g=p*85.0;
  let h=hash4(vec4u(vec3u(vec3i(floor(g))+1000),9u));
  let spark=(1.0-smoothstep(0.1,0.42,length(fract(g)-0.5)))*step(0.90,h.x);
  return c+hf(spark*(0.25+0.5*h.y))*mix(h3(0.35,0.65,1.0),h3(0.95,0.75,1.0),hf(h.z));
}
fn paint(i:u32,x:vec3f)->h3 {
  let b=S.bodies[i];
  let dark=h3(0.012,0.014,0.02);
  let r=bodyRest(i,x);
  if(b.color.w==2.0) {
    let q=r*2.66+vec3f(0,0.31,-0.01);
    if(length(vec3f(abs(q.x),q.yz)-vec3f(0.26,0.84,0.84))<0.12) {return dark;}
    if(q.z>0.90&&q.y<0.80&&q.y>0.42) {return h3(0.90,0.20,0.025);}
  }
  if(b.color.w==3.0) {return marble(r);}
  return h3(b.color.rgb);
}
fn bodyShade(i:u32,x:vec3f,d:vec3f,wet:bool)->h3 {
  let n=bodyNormal(i,x);
  let base=paint(i,x);
  let h=S.bodies[i].center.w;
  let ao=clamp(0.35+0.65*bodySD(i,x+n*0.07*h)/(0.07*h),0.0,1.0)*clamp(0.4+0.6*bodySD(i,x+n*0.18*h)/(0.18*h),0.0,1.0);
  var sun=0.0;
  if(wet) {sun=light(x+n*0.05)*0.9;}
  else {sun=shadow(x+n*0.02);}
  let wrap=max(0.0,(dot(n,S.sun.xyz)+0.25)/1.25);
  let sss=base*base*hf(0.25*max(0.0,0.5-0.5*dot(n,S.sun.xyz)));
  var c=base/hf(PI)*(h3(S.power.rgb)*hf(sun)*(hf(wrap)+sss)+h3(S.ambient.rgb)*hf((0.55+0.45*n.y)*ao)+h3(S.power.rgb)*hf(0.30*S.sun.y*(0.5-0.5*n.y)*ao));
  if(wet) {c+=base/hf(PI)*(h3(S.power.rgb)*hf(0.32)+h3(S.ambient.rgb)*hf(0.35))*hf(ao);}
  if(!wet) {
    let r=reflect(d,n);
    let f=0.04+0.96*pow(clamp(1.0+dot(d,n),0.0,1.0),5.0);
    let gloss=S.bodies[i].color.w==3.0;
    c+=world(x,r,select(1.5,0.0,gloss),select(90.0,900.0,gloss))*hf(mix(0.35,1.0,ao)*f);
  }
  return c;
}
fn panel(x:vec3f,n:vec3f,tone:h3,wet:bool)->h3 {
  var sun=0.0;
  if(wet) {sun=light(x+n*0.06);} else {sun=max(0.0,dot(n,S.sun.xyz));}
  if(GATES>0u&&!wet&&sun>0.0) {sun*=shadow(x+n*0.02);}
  let ao=0.55+0.45*smoothstep(0.0,0.7,x.y);
  return tone/hf(PI)*(h3(S.power.rgb)*hf(sun)+h3(S.ambient.rgb)*hf((0.5+0.5*n.y)*ao)+h3(S.power.rgb)*hf(0.36*S.sun.y*(1.0-abs(n.y))));
}
const plate=vec3f(0.17,0.22,0.27);
const stone=vec3f(0.80,0.79,0.765);
const sigma=vec3f(0.36,0.088,0.066);
const murk=vec3f(0.006,0.022,0.028);
const milk=vec3f(0.74,0.95,1.0);
struct Hit {color:h3,depth:f32}
fn octEnc(d:vec3f)->vec2f {
  let p=d.xy/(abs(d.x)+abs(d.y)+abs(d.z));
  return select(p,(1.0-abs(p.yx))*select(vec2f(-1.0),vec2f(1.0),p>=vec2f(0.0)),d.z<0.0);
}
fn octDec(e:vec2f)->vec3f {
  var n=vec3f(e,1.0-abs(e.x)-abs(e.y));
  if(n.z<0.0) {let t=(1.0-abs(n.yx))*select(vec2f(-1.0),vec2f(1.0),n.xy>=vec2f(0.0)); n.x=t.x; n.y=t.y;}
  return normalize(n);
}
struct Ray {o:vec3f,d:vec3f,thr:h3,place:u32}
fn packRay(o:vec3f,d:vec3f,thr:vec3f,ins:bool)->vec3u {
  let lo=vec3f(S.wall.x-0.25,-0.25,-0.25);
  let po=clamp((o-lo)/(S.tank.xyz-lo+0.25),vec3f(0.0),vec3f(1.0));
  let px=u32(round(po.x*16383.0));
  let py=u32(round(po.y*8191.0));
  let pz=u32(round(po.z*4095.0));
  let oc=clamp(octEnc(d),vec2f(-1.0),vec2f(1.0))*0.5+0.5;
  let dx=u32(round(oc.x*4095.0));
  let dy=u32(round(oc.y*4095.0));
  let pt=clamp(thr,vec3f(0.0),vec3f(1.0));
  let tr=u32(round(pt.x*1023.0));
  let tg=u32(round(pt.y*1023.0));
  let tb=u32(round(pt.z*1023.0));
  let w0=px|(py<<14u)|((pz&31u)<<27u);
  let w1=(pz>>5u)|(dx<<7u)|(dy<<19u)|(u32(ins)<<31u);
  return vec3u(w0,w1,tr|(tg<<10u)|(tb<<20u));
}
fn unpackRay(s:vec3u)->Ray {
  let lo=vec3f(S.wall.x-0.25,-0.25,-0.25);
  let px=f32(s.x&0x3fffu)*(1.0/16383.0);
  let py=f32((s.x>>14u)&0x1fffu)*(1.0/8191.0);
  let pz=f32(((s.x>>27u)&0x1fu)|((s.y&0x7fu)<<5u))*(1.0/4095.0);
  let o=lo+vec3f(px,py,pz)*(S.tank.xyz-lo+0.25);
  let ox=f32((s.y>>7u)&0xfffu)*(2.0/4095.0)-1.0;
  let oy=f32((s.y>>19u)&0xfffu)*(2.0/4095.0)-1.0;
  let tr=f32(s.z&0x3ffu);
  let tg=f32((s.z>>10u)&0x3ffu);
  let tb=f32((s.z>>20u)&0x3ffu);
  let thr=h3(vec3f(tr,tg,tb)*(0.5/1023.0));
  return Ray(o,octDec(vec2f(ox,oy)),thr,select(1u,2u,(s.y>>31u)!=0u));
}
fn rim(x:vec3f)->f32 {
  let e=min(x-vec3f(S.wall.x,0,0),vec3f(S.tank.x,GLASS,S.tank.z)-x);
  return min(max(e.x,e.z),min(max(e.x,e.y),max(e.y,e.z)));
}
fn trace(eye:vec3f,dir:vec3f,seed:f32)->Hit {
  var s0=vec3u(0u); var s1=vec3u(0u); var s2=vec3u(0u); var s3=vec3u(0u);
  var o=eye;
  var d=dir;
  var thr=h3(1);
  var color=h3(0);
  var depth=1e4;
  var st=4u;
  if(all(eye>vec3f(S.wall.x,0,0))&&all(eye<S.tank.xyz)&&slope(eye)>0.0) {st=4u|select(1u,2u,WATER&&sd(eye)<0.0);}
  for(var i=0;i<13;i++) {
    var alive=true;
    let place=st&3u;
    let first=(st&4u)!=0u;
    if(place==0u) {
      let e=boxIn(o,d);
      let w=paddle(o,d);
      var tb=-1.0;
      if(S.ambient.w>0.0) {tb=bodyMarch(o,d,select(60.0,e.w,e.w>=0.0));}
      if(tb>=0.0) {
        color+=thr*bodyShade(hit,o+d*tb,d,false);
        if(first) {depth=select(0.0,depth,depth<1e4)+tb;}
        alive=false;
      } else if(w.w>0.0&&(e.w<0.0||w.w<=e.w+1e-4)) {
        color+=thr*panel(o+d*w.w,w.xyz,h3(plate),false);
        if(first) {depth=w.w;}
        alive=false;
      } else if(e.w<0.0) {
        color+=thr*world(o,d,0.0,300.0);
        if(first) {if(d.y<0.0) {depth=select(0.0,depth,depth<1e4)-o.y/d.y;} else {depth=1e4;}}
        alive=false;
      } else {
        o+=d*e.w;
        if(first) {depth=e.w;}
        let c=-dot(d,e.xyz);
        if(e.y==0.0&&o.y<GLASS) {
          let f=fresnel(c,1.5)*1.7;
          let w=min(f,1.0);
          let r=reflect(d,e.xyz);
          color+=thr*hf(w)*world(o,r,0.0,300.0);
          thr*=hf(1.0-w)*h3(0.975,0.992,0.985);
          let a=rim(o);
          let width=0.013+S.front.w*depth;
          let k=1.0-smoothstep(width*0.6,width,a);
          if(k>0.0) {
            let glass=h3(0.30,0.52,0.47)*(hf(0.35)+hf(0.4)*skyColor(normalize(vec3f(d.x,0.4,d.z)),5.0));
            color+=thr*hf(k*0.75)*glass;
            thr*=hf(1.0-0.75*k);
          }
        }
        if(slope(o)<0.0) {
          color+=thr*panel(o,e.xyz,h3(stone),false);
          alive=false;
        } else if(gateIn(o)) {
          color+=thr*panel(o,e.xyz,h3(plate),false);
          alive=false;
        } else if(max(thr.x,max(thr.y,thr.z))<hf(0.015)) {
          alive=false;
        } else if(WATER&&sd(o+d*0.003)<0.0) {
          let r=refract(d,e.xyz,0.75);
          d=normalize(r);
          st=(st&~7u)|2u;
        } else {st=(st&~3u)|1u;}
        o+=d*0.0015;
      }
    } else {
      let inside=place==2u;
      let out=boxOut(o,d);
      let water=crossing(o,d,out.w,select(1.0,-1.0,inside));
      if(inside&&water.x==0.0&&water.y==0.0) {st=(st&~3u)|1u;continue;}
      let tb=solid(o,d,select(out.w,water.x,water.x>=0.0));
      let end=select(out.w,tb,tb>=0.0);
      let t=select(water.x,-1.0,tb>=0.0);
      let len=select(end,t,t>=0.0);
      if(first) {depth=select(0.0,depth,depth<1e4)+len;}
      if(inside) {
        let steps=select(4,clamp(i32(ceil(len*5.0)),5,14),(st>>6u)<2u);
        let dl=len/f32(steps);
        for(var k=0;k<steps;k++) {
          let x=o+d*dl*(f32(k)+seed);
          let b=density(x)*4.2e-6;
          let l=light(x);
          let ext=sigma+murk+b;
          let source=S.power.rgb*l*(murk*0.16+b*milk*0.115)+S.ambient.rgb*exp(-0.30*max(0.0,1.0-x.y))*(murk*0.15+b*milk*0.10);
          let a=exp(-ext*dl);
          color+=thr*h3(source*(1.0-a)/ext);
          thr*=h3(a);
          if(b>0.0&&max(thr.x,max(thr.y,thr.z))<hf(0.001)) {thr=h3(0);alive=false;break;}
        }
      } else if(len>0.05) {
        let steps=3;
        let dl=len/f32(steps);
        let sy=fract(seed+0.381966);
        for(var k=0;k<steps;k++) {
          let x=o+d*dl*(f32(k)+sy);
          let b=density(x)*1.6e-6;
          if(b>0.001) {
            let a=1.0-exp(-b*dl);
            color+=thr*hf(a*0.8/PI)*(h3(S.power.rgb)*hf(0.55)+h3(S.ambient.rgb)*hf(0.8));
            thr*=hf(1.0-a);
          }
        }
      }
      if(!alive) {
      } else if(t<0.0&&tb>=0.0) {
        if(hit<BODIES) {color+=thr*bodyShade(hit,o+d*tb,d,inside);}
        else {color+=thr*panel(o+d*tb,gateFace(o,d,S.gates[hit-BODIES]),h3(plate),inside);}
        alive=false;
      } else if(t<0.0) {
        o+=d*out.w;
        if(out.y<0.0) {
          color+=thr*ground(o,1.0);
          alive=false;
        } else if(out.x<0.0&&o.y<PADDLE) {
          color+=thr*panel(o,-out.xyz,h3(plate),inside);
          alive=false;
        } else if((out.y>0.0||o.y>GLASS)&&!inside&&(S.ambient.w>0.0||(PADDLE>0.0&&out.x<0.0))) {
          st&=~3u;
          o+=d*0.003;
        } else {
          let open=(out.y>0.0||o.y>GLASS)&&!inside;
          if(!open&&o.y<GLASS) {
            let k=1.0-smoothstep(0.012,0.02,rim(o));
            if(k>0.0) {
              color+=thr*hf(k*0.6)*h3(0.16,0.30,0.27);
              thr*=hf(1.0-0.6*k);
            }
          }
          if(inside) {
            let e=refract(d,-out.xyz,1.333);
            if(dot(e,e)<0.1) {
              d=reflect(d,out.xyz);
              o+=d*0.003;
              thr*=hf(0.97);
            } else {
              let f=fresnel(dot(d,out.xyz),0.75);
              color+=thr*hf((1.0-f)*0.93)*world(o,normalize(e),1.0,120.0);
              alive=false;
            }
          } else {
            let f=select(min(1.0,fresnel(dot(d,out.xyz),1.5)*1.7),0.0,open);
            if(f<1.0) {color+=thr*hf(1.0-f)*world(o,d,0.0,300.0);}
            if(open&&first) {if(d.y<0.0) {depth=select(0.0,depth,depth<1e4)-o.y/d.y;} else {depth=1e4;}}
            if(!open&&f32(max(thr.x,max(thr.y,thr.z)))*f>0.08) {
              thr*=hf(f);
              d=reflect(d,out.xyz);
              o+=d*0.003;
            } else {alive=false;}
          }
        }
      } else {
        o+=d*t;
        let n0=normal(o);
        let q=density(o-n0*(0.5*S.field.w))*1.0e-4*S.field.w;
        if(q>0.011489) {
          let a=1.0-exp(-q*min(1.6,0.25+q));
          color+=thr*hf(a)*whiteness(n0,select(1.0,0.5,inside));
          thr*=hf(1.0-a);
        }
        st=(st&~4u)+64u;
        if(max(thr.x,max(thr.y,thr.z))<hf(0.015)) {
          alive=false;
        } else {
          let face=select(n0,-n0,inside);
          var n=face;
          if(dot(n,d)>-0.02) {n=normalize(n-d*(dot(n,d)+0.02));}
          let eta=select(1.0/1.333,1.333,inside);
          let f=fresnel(-dot(d,n),1.0/eta);
          let e=refract(d,n,eta);
          let r=reflect(d,n);
          let h=S.field.w*0.6;
          if(f>0.995||dot(e,e)<0.1) {
            d=r;
            o+=face*h;
          } else {
            let en=normalize(e);
            let main=f<0.5;
            let w=select(1.0-f,f,main);
            let up=f32(max(thr.x,max(thr.y,thr.z)))*w;
            if(up>0.025&&((st>>3u)&7u)<4u) {
              s3=s2; s2=s1; s1=s0;
              let po=select(o+face*h,o-face*h,!main);
              let pd=select(en,r,main);
              s0=packRay(po,pd,vec3f(thr)*(w*2.0),select(!inside,inside,main));
              st+=8u;
            }
            thr*=hf(1.0-w);
            if(main) {d=en;o-=face*h;st=(st&~3u)|(3u-place);}
            else {d=r;o+=face*h;}
          }
        }
      }
    }
    if(!alive||max(thr.x,max(thr.y,thr.z))<hf(0.015)) {
      if(((st>>3u)&7u)==0u) {break;}
      st=(st-8u)&~7u;
      let r=unpackRay(s0);
      o=r.o; d=r.d; thr=r.thr; st|=r.place;
      s0=s1; s1=s2; s2=s3;
    }
  }
  return Hit(color,depth);
}
`;
const fullscreen=`@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
  return vec4f(f32(i&1u)*4.0-1.0,f32(i>>1u)*4.0-1.0,0,1);
}`;
export const main=shading+`
struct Out {@location(0) color:vec4f,@location(1) depth:vec4f}
${fullscreen}
fn sampleView(p:vec4f)->Out {
  let uv=((p.xy+vec2f(S.right.w,S.up.w))/S.size.xy*2.0-1.0)*vec2f(1,-1);
  let d=normalize(S.front.xyz+uv.x*S.right.xyz+uv.y*S.up.xyz);
  let q=fract(52.9829189*fract(dot(p.xy,vec2f(0.06711056,0.00583715))))+fract(0.61803399*(S.frame%1024.0));
  let h=trace(S.eye.xyz,d,fract(q));
  return Out(vec4f(min(vec3f(h.color),vec3f(60)),1),vec4f(h.depth,0,0,0));
}
@fragment fn fs(@builtin(position) p:vec4f)->Out {return sampleView(p);}
struct Wet {@location(0) color:vec4f,@location(1) depth:vec4f,@builtin(frag_depth) z:f32}
@fragment fn wet(@builtin(position) p:vec4f)->Wet {
  let h=sampleView(p);
  return Wet(h.color,h.depth,(h.depth.x+0.03)/16384.0);
}`;
export const spray=`
@group(1) @binding(0) var<storage,read> drops:array<Drop>;
struct Visible {vertices:u32,count:u32,first:u32,base:u32,ids:array<u32>}
@group(1) @binding(1) var<storage,read> seen:Visible;
struct V {@builtin(position) p:vec4f,@location(0) uv:vec2f,@location(1) @interpolate(flat) a:f32,@location(2) @interpolate(flat) lit:f32}
@vertex fn vs(@builtin(vertex_index) vertex:u32)->V {
  let j=vertex%3u;
  let i=vertex/3u;
  var v:V;
  v.p=vec4f(0,0,-1,1);
  let d=drops[seen.ids[i]];
  let c=S.proj*vec4f(d.pos,1);
  if(c.w<0.05) {return v;}
  let air=d.kind<0.0;
  let k=abs(d.kind);
  let k2=k*k;
  let k3=k2*k;
  let r=select(mix(0.0010,0.0040,k3),mix(0.0009,0.0052,k3*k2),air);
  let px=r*S.size.z/c.w;
  if(!air&&px*px*min(1.0,d.life*4.0)<0.018) {return v;}
  let w=max(px,0.62);
  let corner=vec2f(f32(j&1u),f32(j>>1u))*4.0-1.0;
  let blur=c+S.proj*vec4f(d.vel*S.shutter,0);
  let at=c.xy/c.w;
  var along=(blur.xy/max(blur.w,0.05)-at)*S.size.xy*0.5;
  let l=length(along);
  let dir=select(vec2f(1,0),along/max(l,1e-5),l>0.01);
  let stretch=select(0.0,min(l,26.0)*0.5,air);
  let off=dir*corner.x*(w+stretch)+vec2f(-dir.y,dir.x)*corner.y*w+vec2f(-S.right.w,S.up.w);
  let z=length(d.pos-S.eye.xyz);
  v.p=vec4f(at+off/S.size.xy*2.0,z/16384.0,1);
  v.uv=corner;
  let cover=min(1.0,px*px/(w*w))*w/(w+stretch);
  v.a=cover*min(1.0,d.life*4.0)*select(0.72,0.9,air);
  v.lit=0.75+0.35*fract(k*37.3);
  return v;
}
@fragment fn fs(v:V)->@location(0) vec4f {
  let r=dot(v.uv,v.uv);
  if(r>1.0) {discard;}
  let a=v.a*(1.0-r*r);
  let c=0.86/PI*(S.power.rgb*0.72+S.ambient.rgb)*v.lit;
  return vec4f(c*a,a);
}`;
export const resolve=`
@group(1) @binding(0) var now:texture_2d<f32>;
@group(1) @binding(1) var depthT:texture_2d<f32>;
@group(1) @binding(2) var before:texture_2d<f32>;
@group(1) @binding(3) var samp:sampler;
${fullscreen}
fn squash(c:vec3f)->vec3f {return c/(1.0+max(c.r,max(c.g,c.b)));}
fn expand(c:vec3f)->vec3f {return c/max(1e-4,1.0-max(c.r,max(c.g,c.b)));}
@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f {
  let out=vec2f(textureDimensions(before));
  let uv=p.xy/out;
  let q=uv*S.size.xy;
  let c=vec2i(q);
  let top=vec2i(S.size.xy)-1;
  let ratio=out.x/S.size.x;
  let j=vec2f(S.right.w,S.up.w);
  if(S.misc.z>0.5) {
    var raw=vec3f(0); var w=0.0;
    for(var y=-1;y<=1;y++) {for(var x=-1;x<=1;x++) {
      let n=clamp(c+vec2i(x,y),vec2i(0),top);
      let t=textureLoad(now,n,0).rgb;
      let e=vec2f(c+vec2i(x,y))+0.5+j-q;
      let o=e*ratio;
      let k=exp(-1.9*dot(o,o))+1e-5;
      raw+=t*k; w+=k;
    }}
    let old=textureLoad(before,vec2i(p.xy),0);
    let total=min(old.a,S.misc.w)+w;
    return vec4f(mix(old.rgb,raw/w,w/total),total);
  }
  var sum=vec3f(0); var sq=vec3f(0); var mass=0.0;
  for(var y=-1;y<=1;y++) {for(var x=-1;x<=1;x++) {
    let n=clamp(c+vec2i(x,y),vec2i(0),top);
    let t=textureLoad(now,n,0).rgb;
    let v=squash(t);
    let e=vec2f(c+vec2i(x,y))+0.5+j-q;
    let g=exp(-1.7*dot(e,e));
    sum+=v*g; sq+=v*v*g; mass+=g;
  }}
  let o=(floor(q-j)+0.5+j-q)*ratio;
  let near=exp(-1.9*dot(o,o))+1e-5;
  let mean=sum/mass;
  let dev=sqrt(max(vec3f(0),sq/mass-mean*mean));
  let r=(uv*2.0-1.0)*vec2f(1,-1);
  let d=normalize(S.front.xyz+r.x*S.right.xyz+r.y*S.up.xyz);
  var x=S.eye.xyz+d*min(textureLoad(depthT,c,0).r,500.0);
  if(S.size.w!=0.0&&all(x>vec3f(S.wall.x,0,0)+0.01)&&all(x<S.tank.xyz-0.01)) {x-=flow(x)*S.size.w;}
  let e=S.last*vec4f(x,1);
  let at=e.xy/e.w*vec2f(0.5,-0.5)+0.5;
  if(e.w<=0.0||any(at<vec2f(0))||any(at>vec2f(1))||S.eye.w<0.5) {return vec4f(expand(mean),0.05);}
  let old=squash(max(textureSampleLevel(before,samp,at,0.0).rgb,vec3f(0)));
  let held=clamp(old,mean-1.25*dev,mean+1.25*dev);
  return vec4f(expand(mix(held,mean,max(S.misc.x,clamp(0.24*near,0.05,0.2)))),0.05);
}`;
export const shrink=`
@group(0) @binding(0) var src:texture_2d<f32>;
${fullscreen}
@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f {
  let c=vec2i(p.xy)*2;
  return 0.25*(textureLoad(src,c,0)+textureLoad(src,c+vec2i(1,0),0)+textureLoad(src,c+vec2i(0,1),0)+textureLoad(src,c+vec2i(1,1),0));
}`;
export const bloom=`
@group(0) @binding(0) var src:texture_2d<f32>;
@group(0) @binding(1) var samp:sampler;
${fullscreen}
@fragment fn down(@builtin(position) p:vec4f)->@location(0) vec4f {
  let e=1.0/vec2f(textureDimensions(src));
  let uv=p.xy*2.0*e;
  var c=textureSampleLevel(src,samp,uv,0.0).rgb*4.0;
  for(var k=0;k<4;k++) {
    let o=vec2f(f32(k&1),f32(k>>1))*2.0-1.0;
    c+=textureSampleLevel(src,samp,uv+o*e*1.5,0.0).rgb;
  }
  return vec4f(c/8.0,1);
}
@fragment fn up(@builtin(position) p:vec4f)->@location(0) vec4f {
  let e=1.0/vec2f(textureDimensions(src));
  let uv=p.xy*0.5*e;
  var c=vec3f(0);
  for(var y=-1;y<=1;y++) {for(var x=-1;x<=1;x++) {
    c+=textureSampleLevel(src,samp,uv+vec2f(f32(x),f32(y))*e,0.0).rgb*f32((2-abs(x))*(2-abs(y)));
  }}
  return vec4f(c/16.0*0.55,1);
}`;
export const show=`
@group(0) @binding(0) var src:texture_2d<f32>;
@group(0) @binding(1) var samp:sampler;
@group(0) @binding(2) var glare:texture_2d<f32>;
struct Show {size:vec2f,exposure:f32,fade:f32}
@group(0) @binding(3) var<uniform> U:Show;
${fullscreen}
fn film(x:vec3f)->vec3f {
  let l=dot(x,vec3f(0.2126,0.7152,0.0722));
  var c=max(vec3f(0),l+0.99*(x-l));
  c=0.18*pow(c/0.18,vec3f(1.16));
  let low=min(c.r,min(c.g,c.b));
  c-=select(0.04,low-6.25*low*low,low<0.08);
  let peak=max(c.r,max(c.g,c.b));
  let start=0.72;
  if(peak>start) {
    let d=1.0-start;
    let next=1.0-d*d/(peak+d-start);
    c*=next/peak;
    c=mix(c,vec3f(next),1.0-1.0/(0.17*(peak-next)+1.0));
  }
  return select(1.055*pow(c,vec3f(1.0/2.4))-0.055,12.92*c,c<vec3f(0.0031308));
}
@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f {
  let uv=p.xy/U.size;
  let n=vec2f(textureDimensions(src));
  let e=0.75/n;
  let c=max(textureSampleLevel(src,samp,uv,0.0).rgb,vec3f(0));
  let s=(textureSampleLevel(src,samp,uv+vec2f(e.x,0),0.0).rgb+textureSampleLevel(src,samp,uv-vec2f(e.x,0),0.0).rgb
    +textureSampleLevel(src,samp,uv+vec2f(0,e.y),0.0).rgb+textureSampleLevel(src,samp,uv-vec2f(0,e.y),0.0).rgb)*0.25;
  let k=1.0/(1.0+max(c.r,max(c.g,c.b)));
  var x=max(vec3f(0),c+(c-s)*0.45*k);
  x=mix(x,textureSampleLevel(glare,samp,uv,0.0).rgb,0.045);
  let o=film(x*U.exposure*U.fade);
  let g=fract(52.9829189*fract(dot(p.xy,vec2f(0.06711056,0.00583715))))-0.5;
  return vec4f(o+g/255.0,1);
}`;

export const tracers=`
@group(1) @binding(0) var<uniform> T:Step;
@group(1) @binding(1) var<storage,read_write> dots:array<vec4f>;
@group(1) @binding(2) var<storage,read> wet:array<u32>;
const SHELL=0.07;
fn edge(x:vec3f)->f32 {
  let e=min(x-vec3f(S.wall.x,0,0),S.tank.xyz-x);
  return min(e.x,e.z);
}
fn kept(x:vec3f,s:f32,reach:f32)->bool {
  return s<-0.3*S.field.w&&slope(x)>0.0&&!gateIn(x)&&edge(x)>0.0&&(s>-reach||edge(x)<reach);
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g:vec3u) {
  let i=g.x+g.y*65536u;
  if(i>=T.count) {return;}
  var p=dots[i];
  let h=S.field.w;
  let r=hash4(vec4u(i,T.seed,3u,9u));
  if(p.y>0.0&&p.w>=0.0&&r.x>0.25*T.dt) {
    let u=flow(p.xyz);
    var x=p.xyz+u*T.dt;
    x=clamp(x,vec3f(S.wall.x,0,0)+0.004,S.tank.xyz-0.004);
    x.y+=max(0.0,0.004-slope(x));
    var s=sd(x);
    if(s>-0.45*h&&s<3.0*h) {
      x-=normal(x)*(s+0.55*h);
      s=sd(x);
    }
    if(kept(x,s,SHELL*1.6)) {
      dots[i]=vec4f(x,mix(p.w,length(u),0.35));
      return;
    }
  }
  p.w=-1.0;
  let bricks=vec3u(S.field.xyz)/8u;
  let long=S.tank.x-S.wall.x;
  for(var k=0u;k<8u;k++) {
    let q=hash4(vec4u(i,T.seed,k,21u));
    var x:vec3f;
    if(k%5u<2u) {
      let at=q.x*(long+S.tank.z);
      let deep=q.z*SHELL;
      let far=q.w<0.5;
      x=select(vec3f(select(S.wall.x+deep,S.tank.x-deep,far),0,at-long),vec3f(S.wall.x+at,0,select(deep,S.tank.z-deep,far)),at<long);
      x.y=q.y*GLASS*select(0.6,1.0,GATES>0u);
    } else {
      let n=wet[0];
      let id=wet[1u+min(u32(q.w*f32(n)),n-1u)];
      let yz=id/bricks.x;
      let bz=yz/bricks.y;
      x=(vec3f(vec3u(id-yz*bricks.x,yz-bz*bricks.y,bz))+q.xyz)*(8.0*h)-S.tank.w;
    }
    let d=edge(x);
    if(d>0.0&&slope(x)>0.0&&!gateIn(x)) {
      let s=sd(x);
      if(s<-0.3*h&&(s>-SHELL||d<SHELL)) {
        p=vec4f(x,length(flow(x)));
        break;
      }
    }
  }
  dots[i]=p;
}`;
export const points=`
struct Visible {vertices:u32,count:u32,first:u32,base:u32,ids:array<u32>}
@group(1) @binding(0) var<storage,read> dots:array<vec4f>;
@group(1) @binding(1) var depthT:texture_2d<f32>;
@group(1) @binding(2) var<storage,read> drops:array<Drop>;
@group(1) @binding(3) var<storage,read> seen:Visible;
@group(1) @binding(4) var glowT:texture_3d<f32>;
struct V {@builtin(position) p:vec4f,@location(0) uv:vec2f,@location(1) @interpolate(flat) color:vec3f,@location(2) @interpolate(flat) z:f32,@location(3) @interpolate(flat) sun:f32}
fn ramp(v:f32)->vec3f {
  let c=array<vec3f,6>(vec3f(0.24,0.20,0.62),vec3f(0.45,0.16,0.72),vec3f(0.8,0.2,0.9),vec3f(1.0,0.4,0.2),vec3f(1.0,0.9,0.1),vec3f(1.0,0.0,0.0));
  let e=array<f32,6>(0.0,0.15,0.35,0.55,0.8,1.0);
  var k=0;
  while(k<4&&v>e[k+1]) {k++;}
  return mix(c[k],c[k+1],(v-e[k])/(e[k+1]-e[k]));
}
fn make(x:vec3f,speed:f32,r:f32,j:u32)->V {
  var v:V;
  v.p=vec4f(0,0,-1,1);
  let c=S.proj*vec4f(x,1);
  if(c.w<0.05) {return v;}
  let px=max(r*S.size.z/c.w,0.7);
  let corner=array<vec2f,3>(vec2f(0,2),vec2f(-1.7320508,-1),vec2f(1.7320508,-1))[j];
  let at=c.xy/c.w+(corner*px+vec2f(-S.right.w,S.up.w))/S.size.xy*2.0;
  v.p=vec4f(at*c.w,0.05,c.w);
  v.uv=corner;
  v.z=length(x-S.eye.xyz);
  v.color=pow(ramp(clamp(speed/(6.0*sqrt(G/9.81)),0.0,1.0)),vec3f(2.2));
  v.sun=min(1.3,textureSampleLevel(glowT,smooth3,x/S.tank.xyz,0.0).r);
  return v;
}
@vertex fn vs(@builtin(vertex_index) vertex:u32)->V {
  let d=dots[vertex/3u];
  if(d.w<0.0) {var v:V;v.p=vec4f(0,0,-1,1);return v;}
  return make(d.xyz,d.w,S.radius,vertex%3u);
}
@vertex fn fly(@builtin(vertex_index) vertex:u32)->V {
  let j=vertex%3u;
  let i=vertex/3u;
  let d=drops[seen.ids[i]];
  if(d.kind>=0.0) {var v:V;v.p=vec4f(0,0,-1,1);return v;}
  return make(d.pos,length(d.vel),S.radius*(0.45+0.4*abs(d.kind)),j);
}
@fragment fn fs(v:V)->@location(0) vec4f {
  let q=dot(v.uv,v.uv);
  if(q>1.0||v.z>textureLoad(depthT,vec2i(v.p.xy),0).r+0.03) {discard;}
  let z=sqrt(1.0-q);
  let n=v.uv.x*normalize(S.right.xyz)+v.uv.y*normalize(S.up.xyz)-z*S.front.xyz;
  let sun=max(0.0,dot(n,S.sun.xyz));
  let c=v.color*(0.3+0.7*z)*(S.power.rgb*(0.24+0.72*sun*(0.35+0.65*v.sun))+S.ambient.rgb*(0.34+0.26*n.y));
  return vec4f(c+S.power.rgb*0.05*pow(1.0-z,3.0),1);
}`;
