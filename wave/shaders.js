export const shared=(meta,fast=false)=>{
const f=v=>{const s=String(v);return /[eE.]/.test(s)?s:s+'.0';};
return `
const BODIES=${meta.bodies.length}u;
const HAS_BALL=${meta.bodies.some(b=>b.shape===3)};
const GATES=${meta.gates.length}u;
const PADDLE=${meta.plate.toFixed(3)};
const GLASS=${(meta.glass??meta.tank[1]).toFixed(3)};
const G=${(meta.gravity??9.81).toFixed(3)};
const PACE=${Math.sqrt((meta.gravity??9.81)/9.81).toFixed(6)};
const STEP=${(1/meta.fps).toFixed(6)};
const BEND_N=${f(meta.bend)};
const INV_BEND=${f(1/meta.bend)};
const INV_BEND_Z=${f(1/(meta.bend*meta.bodies.length))};
const INV_2HALF=${f(0.5/meta.half)};
const TWO_HALF=${f(2*meta.half)};
const FOAM_SCALE=${f(16/(2*meta.voxel)**3)};
struct Body {m0:vec4f,m1:vec4f,m2:vec4f,center:vec4f,rest:vec4f,color:vec4f}
struct Drop {px:f32,py:f32,pz:f32,vxy:u32,vzl:u32,kind:f32}
struct Birth {pos:vec3f,life:f32,vel:vec3f,kind:f32}
fn dropPos(d:Drop)->vec3f {return vec3f(d.px,d.py,d.pz);}
fn dropVel(d:Drop)->vec3f {let xy=unpack2x16float(d.vxy); let zl=unpack2x16float(d.vzl); return vec3f(xy,zl.x);}
fn dropLife(d:Drop)->f32 {return unpack2x16float(d.vzl).y;}
fn makeDrop(pos:vec3f,life:f32,vel:vec3f,kind:f32)->Drop {return Drop(pos.x,pos.y,pos.z,pack2x16float(vel.xy),pack2x16float(vec2f(vel.z,life)),kind);}
struct Step {dt:f32,births:u32,copies:u32,head:u32,capacity:u32,visible:u32,pad1:u32,weight:f32}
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
  ultraMode:f32,frame:f32,pad:f32,dx:f32,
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
fn ultra()->bool {return ${fast?"false":"S.ultraMode>0.5"};}
const WET_SIZE=vec3u(${Math.ceil(meta.tank[0]*16)},${Math.ceil((meta.glass??meta.tank[1])*16)},${Math.ceil(meta.tank[2]*16)});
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
fn normal4(x:vec3f)->vec4f {
  let p=uvw(x);
  let e=1.15/S.field.xyz;
  let g=vec3f(
    textureSampleLevel(phiT,smooth3,p+vec3f(e.x,0,0),0.0).r-textureSampleLevel(phiT,smooth3,p-vec3f(e.x,0,0),0.0).r,
    textureSampleLevel(phiT,smooth3,p+vec3f(0,e.y,0),0.0).r-textureSampleLevel(phiT,smooth3,p-vec3f(0,e.y,0),0.0).r,
    textureSampleLevel(phiT,smooth3,p+vec3f(0,0,e.z),0.0).r-textureSampleLevel(phiT,smooth3,p-vec3f(0,0,e.z),0.0).r);
  return vec4f(normalize(g+vec3f(0,1e-6,0)),length(g));
}
fn normal(x:vec3f)->vec3f {return normal4(x).xyz;}
fn flow(x:vec3f)->vec3f {return textureSampleLevel(flowT,smooth3,grid(x)/S.field.xyz,0.0).xyz*FLOW;}
const H=${f(meta.voxel)};
const INV_BRICK=${f(1/(8*meta.voxel))};
const BRICK_OFF=${f(meta.lo/(8*meta.voxel)+0.0625)};
const INV_BLOCKS=vec3f(${meta.field.map(n=>f(8/n)).join(',')});
const FAR_TOP=vec3i(${meta.field.map(n=>n/8-1).join(',')});
fn crossing(o:vec3f,d:vec3f,end:f32,side:f32)->vec2f {return crossingFrom(o,d,end,side,0.0);}
fn crossingFrom(o:vec3f,d:vec3f,end:f32,side:f32,t0:f32)->vec2f {
  let g=o*INV_BRICK+BRICK_OFF;
  let q=d*INV_BRICK;
  let inv=1.0/max(abs(q),vec3f(1e-9));
  let hs=H*side;
  var t=t0;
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
  if(HAS_BALL&&b.color.w==3.0) {return bowling(p)*b.center.w;}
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
fn bodyMarchMask(o:vec3f,d:vec3f,end:f32,mask:u32)->f32 {
  if(mask==0u) {return -1.0;}
  var best=end;
  var found=-1.0;
  for(var k=0u;k<BODIES;k++) {
    if((mask&(1u<<k))==0u) {continue;}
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
fn bodyMarch(o:vec3f,d:vec3f,end:f32)->f32 {return bodyMarchMask(o,d,end,~0u);}
fn bodyNormal(i:u32,x:vec3f)->vec4f {
  if(S.bodies[i].color.w<2.0) {
    let h=vec2f(0.008*S.bodies[i].center.w,0);
    let a=vec3f(bodySD(i,x+h.xyy),bodySD(i,x+h.yxy),bodySD(i,x+h.yyx));
    let b=vec3f(bodySD(i,x-h.xyy),bodySD(i,x-h.yxy),bodySD(i,x-h.yyx));
    let curve=(dot(a+b,vec3f(1))-6.0*bodySD(i,x))/h.x;
    return vec4f(normalize(a-b+vec3f(0,1e-6,0)),clamp(1.0+0.46*curve,0.48,1.06));
  }
  let e=vec2f(1,-1)*0.005;
  return vec4f(normalize(e.xyy*bodySD(i,x+e.xyy)+e.yyx*bodySD(i,x+e.yyx)+e.yxy*bodySD(i,x+e.yxy)+e.xxx*bodySD(i,x+e.xxx)+vec3f(0,1e-6,0)),1.0);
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
@compute @workgroup_size(8,8) fn main(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_id) l:vec3u) {
  let task=w.x+w.y*256u;
  let n=wet[0];
  var i=-3;
  var b=0u;
  if(task<n) {b=wet[task+1u];i=i32(task);}
  else if(task-n<u32(table[0])) {
    let f=u32(table[1u+task-n]);
    b=f>>1u;
    i=-1-i32(f&1u);
  }
  let q=b/${meta.field[0]/8}u;
  let g=vec3u(b%${meta.field[0]/8}u,q%${meta.field[1]/8}u,q/${meta.field[1]/8}u);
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
  } else if(i!=-3) {
    let fill=vec4f(select(8.0,-8.0,i==-1),0,0,0);
    for(var z=0u;z<8u;z++) {textureStore(out,g*8u+vec3u(l.xy,z),fill);}
  }`:`if(i>=0) {
    for(var x=0u;x<8u;x++) {v[x]=a[x+l.x*8u+l.y*64u];}
    let row=g.x*4u+(g.y*8u+l.x+(g.z*8u+l.y)*${meta.field[1]}u)*${stride}u;
    for(var x=0u;x<4u;x++) {out[row+x]=pack2x16float(vec2f(idct(v,x*2u),idct(v,x*2u+1u)));}
  } else if(i!=-3&&l.x<4u) {
    let fill=pack2x16float(vec2f(select(8.0,-8.0,i==-1)));
    let base=g.x*4u+l.x+(g.y*8u+l.y+g.z*8u*${meta.field[1]}u)*${stride}u;
    for(var z=0u;z<8u;z++) {out[base+z*${meta.field[1]*stride}u]=fill;}
  }`}
}`;

export const far=(meta,farStride)=>`
const BX=${meta.field[0]/8}u;
const BY=${meta.field[1]/8}u;
const BZ=${meta.field[2]/8}u;
const BXY=${(meta.field[0]/8)*(meta.field[1]/8)}u;
const BRICKS=${(meta.field[0]/8)*(meta.field[1]/8)*(meta.field[2]/8)}u;
const FAR_STRIDE=${farStride}u;
const V_SCALE=${(25.4/meta.fps/meta.voxel).toFixed(8)};
struct FarU {mode:u32,needScan:u32,overlap:u32,pad:u32}
@group(0) @binding(0) var<uniform> U:FarU;
@group(0) @binding(1) var<storage,read> tabA:array<u32>;
@group(0) @binding(2) var<storage,read> tabB:array<u32>;
@group(0) @binding(3) var va:texture_3d<f32>;
@group(0) @binding(4) var vb:texture_3d<f32>;
@group(0) @binding(5) var<storage,read_write> farTmpA:array<u32>;
fn getTabA(i:u32)->i32 {return bitcast<i32>(tabA[i>>2u]<<((3u-(i&3u))*8u))>>24u;}
fn getTabB(i:u32)->i32 {return bitcast<i32>(tabB[i>>2u]<<((3u-(i&3u))*8u))>>24u;}
fn clI(v:f32,m:i32)->i32 {return clamp(i32(floor(v*0.125)),0,m-1);}
fn hitDiffA(s0:i32,x0:i32,x1:i32,y0:i32,y1:i32,z0:i32,z1:i32)->bool {
  for(var cz=z0;cz<=z1;cz++) {for(var cy=y0;cy<=y1;cy++) {
    let yo=u32(cz)*BXY+u32(cy)*BX;
    for(var cx=x0;cx<=x1;cx++) {if(getTabA(yo+u32(cx))!=s0) {return true;}}
  }}
  return false;
}
fn hitDiffB(s0:i32,x0:i32,x1:i32,y0:i32,y1:i32,z0:i32,z1:i32)->bool {
  for(var cz=z0;cz<=z1;cz++) {for(var cy=y0;cy<=y1;cy++) {
    let yo=u32(cz)*BXY+u32(cy)*BX;
    for(var cx=x0;cx<=x1;cx++) {if(getTabB(yo+u32(cx))!=s0) {return true;}}
  }}
  return false;
}
@compute @workgroup_size(64) fn farX(@builtin(global_invocation_id) gid:vec3u) {
  let row=gid.x;
  if(row>=BY*BZ) {return;}
  let y=row%BY; let z=row/BY;
  let base=z*BXY+y*BX;
  var d=255u;
  for(var x=0u;x<BX;x++) {
    let idx=base+x;
    let tA=getTabA(idx);
    var seed=tA==0;
    if(U.mode!=0u&&!seed) {
      let tB=getTabB(idx);
      if(tB==0||tA!=tB) {seed=true;}
      else {
        let g=vec3u(x,y,z);
        let vaV=textureLoad(va,g,0).xyz*V_SCALE;
        let vbV=textureLoad(vb,g,0).xyz*V_SCALE;
        let sqA=dot(vaV,vaV); let sqB=dot(vbV,vbV);
        if(sqA>=49.0||sqB>=49.0) {
          var adj=false;
          let x0=select(0u,x-1u,x>0u); let x1=min(BX-1u,x+1u);
          let y0=select(0u,y-1u,y>0u); let y1=min(BY-1u,y+1u);
          let z0=select(0u,z-1u,z>0u); let z1=min(BZ-1u,z+1u);
          for(var cz=z0;cz<=z1&&!adj;cz++) {for(var cy=y0;cy<=y1&&!adj;cy++) {
            let zo=cz*BXY+cy*BX;
            for(var cx=x0;cx<=x1;cx++) {if(getTabA(zo+cx)==0||getTabB(zo+cx)==0) {adj=true;break;}}
          }}
          if(adj) {
            var mf=0u;
            let gx=f32(x)*8.0; let gy=f32(y)*8.0; let gz=f32(z)*8.0;
            if(sqA>=49.0) {
              let px=max(vaV.x,0.0); let nx=min(vaV.x,0.0);
              let py=max(vaV.y,0.0); let ny=min(vaV.y,0.0);
              let pz=max(vaV.z,0.0); let nz=min(vaV.z,0.0);
              let up=hitDiffA(tA,clI(gx-px+1.5,i32(BX)),clI(gx+5.5-nx,i32(BX)),clI(gy-py+1.5,i32(BY)),clI(gy+5.5-ny,i32(BY)),clI(gz-pz+1.5,i32(BZ)),clI(gz+5.5-nz,i32(BZ)));
              let dn=hitDiffA(tA,clI(gx+nx+1.5,i32(BX)),clI(gx+5.5+px,i32(BX)),clI(gy+ny+1.5,i32(BY)),clI(gy+5.5+py,i32(BY)),clI(gz+nz+1.5,i32(BZ)),clI(gz+5.5+pz,i32(BZ)));
              if(up||dn) {mf|=select(0u,1u,up)|select(0u,4u,sqA>=256.0);}
            }
            if(sqB>=49.0) {
              let px=max(vbV.x,0.0); let nx=min(vbV.x,0.0);
              let py=max(vbV.y,0.0); let ny=min(vbV.y,0.0);
              let pz=max(vbV.z,0.0); let nz=min(vbV.z,0.0);
              let up=hitDiffB(tB,clI(gx-px+1.5,i32(BX)),clI(gx+5.5-nx,i32(BX)),clI(gy-py+1.5,i32(BY)),clI(gy+5.5-ny,i32(BY)),clI(gz-pz+1.5,i32(BZ)),clI(gz+5.5-nz,i32(BZ)));
              let dn=hitDiffB(tB,clI(gx+nx+1.5,i32(BX)),clI(gx+5.5+px,i32(BX)),clI(gy+ny+1.5,i32(BY)),clI(gy+5.5+py,i32(BY)),clI(gz+nz+1.5,i32(BZ)),clI(gz+5.5+pz,i32(BZ)));
              if(up||dn) {mf|=select(0u,2u,dn)|select(0u,4u,sqB>=256.0);}
            }
            if(mf>=3u) {seed=true;}
          }
        }
      }
    }
    d=select(min(d+1u,255u),0u,seed);
    farTmpA[idx]=d;
  }
  d=255u;
  for(var xi=i32(BX)-1;xi>=0;xi--) {
    let idx=base+u32(xi);
    let cur=farTmpA[idx];
    d=select(min(d+1u,255u),0u,cur==0u);
    farTmpA[idx]=min(cur,d);
  }
}
`;
export const farZ=meta=>`
const BX=${meta.field[0]/8}u;
const BY=${meta.field[1]/8}u;
const BZ=${meta.field[2]/8}u;
const BXY=${(meta.field[0]/8)*(meta.field[1]/8)}u;
@group(0) @binding(0) var<storage,read> farTmpA:array<u32>;
@group(0) @binding(1) var<storage,read_write> farTmpB:array<u32>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) gid:vec3u) {
  let x=gid.x; let y=gid.y;
  if(x>=BX||y>=BY) {return;}
  var col:array<u32,${meta.field[2]/8}>;
  let off=y*BX+x;
  for(var z=0u;z<BZ;z++) {col[z]=farTmpA[z*BXY+off];}
  for(var z=0u;z<BZ;z++) {
    var best=255u;
    for(var z2=0u;z2<BZ;z2++) {
      let dz=select(z2-z,z-z2,z>z2);
      best=min(best,max(col[z2],dz));
    }
    farTmpB[z*BXY+off]=best;
  }
}
`;
export const farY=(meta,farStride)=>`
const BX=${meta.field[0]/8}u;
const BY=${meta.field[1]/8}u;
const BZ=${meta.field[2]/8}u;
const BXY=${(meta.field[0]/8)*(meta.field[1]/8)}u;
const BRICKS=${(meta.field[0]/8)*(meta.field[1]/8)*(meta.field[2]/8)}u;
const FAR_STRIDE=${farStride}u;
struct FarU {mode:u32,needScan:u32,overlap:u32,pad:u32}
@group(0) @binding(0) var<uniform> U:FarU;
@group(0) @binding(1) var<storage,read> tabA:array<u32>;
@group(0) @binding(2) var<storage,read> farTmpB:array<u32>;
@group(0) @binding(3) var<storage,read_write> farStage:array<u32>;
@group(0) @binding(4) var<storage,read_write> phiState:array<i32>;
@group(0) @binding(5) var<storage,read_write> lists:array<u32>;
@group(0) @binding(6) var<storage,read_write> blendArgs:array<atomic<u32>>;
fn getTabA(i:u32)->i32 {return bitcast<i32>(tabA[i>>2u]<<((3u-(i&3u))*8u))>>24u;}
fn emitBrick(idx:u32,d:u32) {
  if(d<=2u) {
    let k=atomicAdd(&blendArgs[3],1u);
    lists[k]=idx;
    if((k&63u)==0u) {atomicAdd(&blendArgs[0],1u);}
    phiState[idx]=0;
  } else {
    let st=getTabA(idx);
    let prev=select(phiState[idx],0,idx<U.overlap);
    if(prev!=st) {
      phiState[idx]=st;
      let k=atomicAdd(&blendArgs[7],1u);
      lists[BRICKS+k]=(idx<<1u)|select(0u,1u,st==-2);
      if((k&63u)==0u) {atomicAdd(&blendArgs[4],1u);}
    }
  }
}
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) gid:vec3u) {
  let hx=gid.x; let z=gid.y;
  let x0=hx*2u;
  if(x0>=BX||z>=BZ) {return;}
  let has1=x0+1u<BX;
  let zOff=z*BXY;
  var c0:array<u32,${meta.field[1]/8}>;
  var c1:array<u32,${meta.field[1]/8}>;
  for(var y=0u;y<BY;y++) {
    c0[y]=farTmpB[zOff+y*BX+x0];
    if(has1) {c1[y]=farTmpB[zOff+y*BX+x0+1u];}
  }
  for(var y=0u;y<BY;y++) {
    var d0_0=255u; var d1_0=255u;
    var d0_1=255u; var d1_1=255u;
    for(var y2=0u;y2<=y;y2++) {
      let dy=y-y2;
      d0_0=min(d0_0,max(c0[y2],dy));
      if(has1) {d0_1=min(d0_1,max(c1[y2],dy));}
    }
    for(var y2=y;y2<BY;y2++) {
      let dy=y2-y;
      d1_0=min(d1_0,max(c0[y2],dy));
      if(has1) {d1_1=min(d1_1,max(c1[y2],dy));}
    }
    farStage[(z*BY+y)*FAR_STRIDE+hx]=(d0_0|(d1_0<<8u))|((d0_1|(d1_1<<8u))<<16u);
    if(U.needScan!=0u) {
      let idx0=zOff+y*BX+x0;
      emitBrick(idx0,min(d0_0,d1_0));
      if(has1) {emitBrick(idx0+1u,min(d0_1,d1_1));}
    }
  }
}
`;
export const blend=(half,stride,bricks)=>`
struct Mix {f:f32,dt:f32,voxel:f32,pad:u32}
@group(0) @binding(0) var<uniform> m:Mix;
@group(0) @binding(1) var samp:sampler;
@group(0) @binding(2) var A:texture_3d<f32>;
@group(0) @binding(3) var B:texture_3d<f32>;
@group(0) @binding(4) var va:texture_3d<f32>;
@group(0) @binding(5) var vb:texture_3d<f32>;
@group(0) @binding(6) var<storage,read> lists:array<u32>;
@group(0) @binding(7) var<storage,read> blendArgs:array<u32>;
@group(0) @binding(8) ${half?`var out:texture_storage_3d<${half},write>`:`var<storage,read_write> out:array<u32>`};
@group(0) @binding(9) var flowOut:texture_storage_3d<rgba8snorm,write>;
var<workgroup> vf:array<vec3f,27>;
@compute @workgroup_size(4,4,4) fn flow(@builtin(global_invocation_id) g:vec3u) {
  if(any(g>=textureDimensions(va))) {return;}
  textureStore(flowOut,g,mix(textureLoad(va,g,0),textureLoad(vb,g,0),m.f));
}
@compute @workgroup_size(${half?'8,8,1':'4,8,1'}) fn fill(@builtin(workgroup_id) wg:vec3u,@builtin(local_invocation_id) l:vec3u) {
  let w=wg.x*64u+wg.y;
  if(w>=blendArgs[7]) {return;}
  let packed=lists[${bricks}u+w];
  let idx=packed>>1u;
  let b=textureDimensions(va);
  let t=idx/b.x;
  let g=vec3u(idx%b.x,t%b.y,t/b.y);
  let s=select(-8.0,8.0,(packed&1u)!=0u);
  ${half?`let base=g*8u+l;
  let val=vec4f(s,0.0,0.0,0.0);
  for(var z=0u;z<8u;z++) {textureStore(out,base+vec3u(0u,0u,z),val);}`:`let fy=b.y*8u;
  let val=pack2x16float(vec2f(s));
  let base=g.x*4u+l.x+(g.y*8u+l.y+g.z*8u*fy)*${stride}u;
  for(var z=0u;z<8u;z++) {out[base+z*fy*${stride}u]=val;}`}
}
fn col(g:vec3u,lx:u32,ly:u32,invN:vec3f)${half?'':'->array<f32,8>'} {
  ${half?'':'var r:array<f32,8>;'}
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
      let s=mix(textureLoad(A,p,0).r,textureLoad(B,p,0).r,mf);
      ${half?'textureStore(out,p,vec4f(s,0.0,0.0,0.0));':'r[z]=s;'}
    }
    return${half?'':' r'};
  }
  let omf=1.0-mf;
  let d0=(vCurr-vPrev)*0.125;
  var v=vPrev+d0*4.5;
  for(var z=0u;z<4u;z++) {
    let p=base+vec3u(0u,0u,z);
    let x=(vec3f(p)+0.5)*invN;
    let s=mix(textureSampleLevel(A,samp,x-v*mf,0.0).r,textureSampleLevel(B,samp,x+v*omf,0.0).r,mf);
    ${half?'textureStore(out,p,vec4f(s,0.0,0.0,0.0));':'r[z]=s;'}
    v+=d0;
  }
  let d1=(vNext-vCurr)*0.125;
  v=vCurr+d1*0.5;
  for(var z=4u;z<8u;z++) {
    let p=base+vec3u(0u,0u,z);
    let x=(vec3f(p)+0.5)*invN;
    let s=mix(textureSampleLevel(A,samp,x-v*mf,0.0).r,textureSampleLevel(B,samp,x+v*omf,0.0).r,mf);
    ${half?'textureStore(out,p,vec4f(s,0.0,0.0,0.0));':'r[z]=s;'}
    v+=d1;
  }
  ${half?'':'return r;'}
}
@compute @workgroup_size(${half?'8,8,1':'4,8,1'}) fn main(@builtin(workgroup_id) wg:vec3u,
    @builtin(local_invocation_id) l:vec3u,@builtin(local_invocation_index) j:u32) {
  let w=wg.x*64u+wg.y;
  if(w>=blendArgs[3]) {return;}
  let idx=lists[w];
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
  ${half?`col(g,l.x,l.y,invN);`:`let r0=col(g,l.x*2u,l.y,invN);
  let r1=col(g,l.x*2u+1u,l.y,invN);
  let fy=b.y*8u;
  let base=g.x*4u+l.x+(g.y*8u+l.y+g.z*8u*fy)*${stride}u;
  for(var z=0u;z<8u;z++) {out[base+z*fy*${stride}u]=pack2x16float(vec2f(r0[z],r1[z]));}`}
}`;

export const foam=halfStore=>`
@group(1) @binding(0) var<uniform> T:Step;
@group(1) @binding(1) var<storage,read_write> drops:array<Drop>;
@group(1) @binding(2) var<storage,read> births:array<Birth>;
@group(1) @binding(3) var<storage,read_write> cells:array<atomic<u32>>;
struct Visible {vertices:atomic<u32>,count:u32,first:u32,base:u32,ids:array<u32>}
@group(1) @binding(4) var<storage,read_write> seen:Visible;
@group(1) @binding(5) var<storage,read_write> aliveBits:array<atomic<u32>>;
@group(1) @binding(6) var<storage,read> wet:array<u32>;
fn packKind(wt:f32,r:f32,air:bool,bub:bool)->f32 {
  let k=clamp(floor(wt),1.0,64.0)+clamp(r,0.002,0.998)+select(0.0,128.0,bub&&!air);
  return select(k,-k,air);
}
fn fastNormal(x:vec3f)->vec3f {
  let p=uvw(x);
  let e=0.8/S.field.xyz;
  let a=textureSampleLevel(phiT,smooth3,p+vec3f(e.x,-e.y,-e.z),0.0).r;
  let b=textureSampleLevel(phiT,smooth3,p+vec3f(-e.x,-e.y,e.z),0.0).r;
  let c=textureSampleLevel(phiT,smooth3,p+vec3f(-e.x,e.y,-e.z),0.0).r;
  let d=textureSampleLevel(phiT,smooth3,p+vec3f(e.x,e.y,e.z),0.0).r;
  return normalize(vec3f(a-b-c+d,-a-b+c+d,-a+b-c+d)+vec3f(0,1e-6,0));
}
@compute @workgroup_size(64) fn spawn(@builtin(global_invocation_id) g:vec3u) {
  let n=T.births*T.copies;
  let i=g.x;
  if(i>=n) {return;}
  let b=births[i/T.copies];
  let sf=u32(floor(S.sun.w*30.0+0.5));
  let r=hash4(vec4u(i,sf,7u,3u))-0.5;
  let q=hash4(vec4u(sf,i,11u,5u));
  let j=hash4(vec4u(i,sf,19u,23u));
  let h=S.field.w;
  let bSpd=length(b.vel);
  let spd=bSpd/PACE;
  var air=b.kind>0.5;
  if(!air&&spd<0.55&&length(flow(b.pos))<0.55*PACE) {return;}
  var bub=false;
  let n0=fastNormal(b.pos);
  let wallD=min(min(b.pos.x-S.wall.x,S.tank.x-b.pos.x),min(b.pos.z,S.tank.z-b.pos.z));
  let nearWall=wallD<3.5*h||slope(b.pos)<3.5*h;
  if(!air) {
    let sprayChance=clamp((spd-1.7)*0.085+select(0.0,0.10,nearWall&&spd>1.6),0.0,0.28);
    if(q.x<sprayChance&&(b.vel.y>0.05*PACE||dot(b.vel,n0)>0.18*PACE||nearWall)) {
      air=true;
    } else if(q.x<sprayChance+clamp(0.18+(spd-1.1)*0.06,0.16,0.32)) {
      bub=true;
    }
  }
  var pos:vec3f; var vel:vec3f;
  let wide=select(2.4,3.2,air||bub)*S.dx;
  pos=b.pos+r.xyz*wide+b.vel*(q.y-0.5)*max(T.dt,STEP);
  if(bub) {
    pos-=n0*h*(1.4+3.6*j.x);
  } else if(air&&b.kind<=0.5) {
    pos+=n0*h*(0.5+1.2*j.x);
  }
  pos=clamp(pos,vec3f(S.wall.x,0,0)+0.004,S.tank.xyz-0.004);
  pos.y+=max(0.0,0.004-slope(pos));
  for(var gi=0u;gi<GATES;gi++) {
    let gg=S.gates[gi];
    if(gg.z>0.0&&min(b.pos.y,pos.y)<gg.z) {
      if(b.pos.x<=gg.x&&pos.x>gg.x-0.004) {pos.x=gg.x-0.004;}
      else if(b.pos.x>=gg.y&&pos.x<gg.y+0.004) {pos.x=gg.y+0.004;}
    }
  }
  pos=gateOut(pos,0.004);
  vel=b.vel*(1.0+0.20*r.w)+(j.xyz-0.5)*(0.35*PACE+0.24*bSpd);
  if(air&&b.kind<=0.5) {
    vel+=n0*(0.4+0.95*q.z)*PACE+vec3f(0.0,(0.25+0.75*j.y)*PACE,0.0);
  } else if(bub) {
    vel-=n0*(0.3+0.75*q.z)*PACE;
  }
  let life=select(0.45+0.55*j.w,0.48+0.47*j.w,bub);
  let wt=max(1.0,floor(T.weight+q.z));
  let kind=packKind(wt,0.002+0.996*q.w,air,bub);
  let dst=(T.head+i)%T.capacity;
  drops[dst]=makeDrop(pos,life,vel,kind);
  atomicOr(&aliveBits[dst>>5u],1u<<(dst&31u));
}
@compute @workgroup_size(64) fn emit(@builtin(global_invocation_id) g:vec3u) {
  let i=g.x;
  let nb=wet[0];
  if(nb==0u) {return;}
  let sf=u32(floor(S.sun.w*30.0+0.5));
  let q=hash4(vec4u(i,sf,31u,13u));
  let j=hash4(vec4u(sf,i,41u,17u));
  let id=wet[1u+min(u32(q.w*f32(nb)),nb-1u)];
  let bricks=vec3u(S.field.xyz)/8u;
  let yz=id/bricks.x;
  let bz=yz/bricks.y;
  let h=S.field.w;
  var x=(vec3f(vec3u(id-yz*bricks.x,yz-bz*bricks.y,bz))+q.xyz)*(8.0*h)-S.tank.w;
  let s0=sd(x);
  if(abs(s0)>2.8*h) {return;}
  let n0=fastNormal(x);
  x-=n0*s0;
  let low=vec3f(S.wall.x+0.005,0.005,0.005);
  let high=S.tank.xyz-0.005;
  let sx=slope(x);
  if(any(x<low)||any(x>high)||sx<=0.005||gateIn(x)) {return;}
  let u=flow(x);
  let uSpd=length(u);
  let spd=uSpd/PACE;
  if(spd<0.8) {return;}
  let e=2.0*h;
  let s=sd(x);
  let curv=(sd(x+vec3f(e,0,0))+sd(x-vec3f(e,0,0))+sd(x+vec3f(0,e,0))+sd(x-vec3f(0,e,0))+sd(x+vec3f(0,0,e))+sd(x-vec3f(0,0,e))-6.0*s)/e;
  let fstep=3.0*h;
  let dux=flow(x+vec3f(fstep,0,0))-u;
  let duy=flow(x+vec3f(0,fstep,0))-u;
  let duz=flow(x+vec3f(0,0,fstep))-u;
  let conv=max(0.0,-(dux.x+duy.y+duz.z))/PACE;
  let turb=sqrt(dot(dux,dux)+dot(duy,duy)+dot(duz,duz))/PACE;
  let wallD=min(min(x.x-S.wall.x,S.tank.x-x.x),min(x.z,S.tank.z-x.z));
  let solidProx=max(1.0-smoothstep(0.0,3.5*h,wallD),1.0-smoothstep(0.0,3.5*h,sx));
  let score=smoothstep(0.75,2.3,spd)*(max(0.0,curv-0.16)*1.55+conv*0.58+turb*0.28+solidProx*smoothstep(0.9,2.4,spd)*1.15);
  if(score<=0.15+j.x*0.95) {return;}
  let air=j.y<clamp((spd-1.6)*0.12+max(0.0,curv-0.30)*0.22+solidProx*0.20,0.0,0.35)&&(n0.y>0.0||solidProx>0.22||curv>0.35);
  let bub=!air&&j.y<0.48&&(conv>0.30||solidProx>0.28||turb>1.0);
  var pos=x+select(n0*(0.003),select(-n0*h*(1.5+3.6*j.z),n0*h*(0.5+1.2*j.z),air),air||bub);
  pos=clamp(pos,low,high);
  pos.y+=max(0.0,0.004-slope(pos));
  pos=gateOut(pos,0.004);
  let vel=u+(j.xyz-0.5)*(0.50*PACE+0.28*uSpd)+select(vec3f(0),n0*(0.75*PACE)+vec3f(0,0.65*PACE,0),air);
  let life=0.52+0.55*j.w;
  let areaW=f32(nb)*(64.0*h*h)*(1.0/2560.0)*6.8;
  let wt=max(1.0,floor(areaW+j.z));
  let kind=packKind(wt,0.002+0.996*fract(j.w*17.3+q.x),air,bub);
  let dst=(T.head+T.births*T.copies+i)%T.capacity;
  drops[dst]=makeDrop(pos,life,vel,kind);
  atomicOr(&aliveBits[dst>>5u],1u<<(dst&31u));
}
@compute @workgroup_size(256) fn advance(@builtin(global_invocation_id) g:vec3u) {
  let i=g.x;
  if(i>=T.capacity) {return;}
  if((atomicLoad(&aliveBits[i>>5u])&(1u<<(i&31u)))==0u) {return;}
  let dr=drops[i];
  var pos=dropPos(dr);
  var vel=dropVel(dr);
  var life=dropLife(dr);
  let h=S.field.w;
  let s=sd(pos);
  let dt=T.dt;
  let ak=abs(dr.kind);
  var air=dr.kind<0.0;
  var bub=!air&&ak>=128.0;
  let baseK=select(ak,ak-128.0,bub);
  let fk=floor(baseK);
  let wt=max(1.0,fk);
  let r=baseK-fk;
  if(air&&(s<-0.8*h||(s<-0.3*h&&vel.y<=0.0))) {
    air=false;
    bub=false;
    life*=select(0.72,0.35,r<0.38);
  }
  if(!air&&!bub&&s<-2.2*h) {bub=true;}
  if(bub&&s>-0.45*h) {bub=false;}
  var fade=0.0;
  if(bub) {
    let u=flow(pos);
    let rise=vec3f(0.0,PACE*(0.16+0.52*r*r),0.0);
    vel=mix(u+rise,vel,exp(-10.0*dt));
    fade=0.30+0.18*r;
  } else if(!air) {
    if(s>clamp(2.4*h,0.07,0.18)) {
      air=true;
    } else {
      let u=flow(pos);
      let n=fastNormal(pos);
      air=s>0.35*h&&dot(vel-u,n)>0.62*PACE&&length(vel)>2.1*PACE;
      if(!air) {
        vel=mix(u,vel,exp(-12.0*dt));
        pos-=n*(s-0.002)*(1.0-exp(-45.0*dt));
        let calm=1.0-smoothstep(0.15*PACE,0.65*PACE,length(u));
        fade=0.16+0.52*r*r+0.36*calm;
      }
    }
  }
  if(air) {
    vel.y-=G*dt;
    let m=1.0-r;
    let drag=0.10+1.65*m*m+(0.06+0.42*m*m)*length(vel)/PACE;
    vel*=exp(-drag*dt);
    fade=0.30+0.42*m*m;
  }
  let oldPos=pos;
  pos+=vel*dt;
  let low=vec3f(S.wall.x+0.003,0.003,0.003);
  let high=S.tank.xyz-0.003;
  let wall=(pos<low)|((pos>high)&vec3<bool>(true,false,true));
  vel=select(vel,vec3f(0),wall);
  pos=clamp(pos,low,high+vec3f(0,9,0));
  let sunk=0.003-slope(pos);
  if(sunk>0.0) {pos.y+=sunk;vel.y=max(vel.y,S.wall.z*vel.x);}
  var hitGate=false;
  for(var gi=0u;gi<GATES;gi++) {
    let gg=S.gates[gi];
    if(gg.z>0.0&&min(oldPos.y,pos.y)<gg.z) {
      if(oldPos.x<=gg.x&&pos.x>gg.x-0.003) {pos.x=gg.x-0.003;vel.x=0.0;hitGate=true;}
      else if(oldPos.x>=gg.y&&pos.x<gg.y+0.003) {pos.x=gg.y+0.003;vel.x=0.0;hitGate=true;}
    }
  }
  let free=gateOut(pos,0.003);
  let outGate=free!=pos;
  vel=select(vel,vec3f(0),outGate);
  if(air&&(any(wall)||sunk>0.0||hitGate||any(outGate))) {
    air=false;
    bub=false;
    vel*=0.35;
    life*=0.55;
  }
  pos=free;
  life-=dt*fade;
  if(life<=0.0) {atomicAnd(&aliveBits[i>>5u],~(1u<<(i&31u)));return;}
  let kind=packKind(wt,r,air,bub);
  drops[i]=makeDrop(pos,life,vel,kind);
  if(T.visible==0u) {return;}
  if(air||(!bub&&r>0.84&&life>0.25&&s>-1.5*h)) {seen.ids[atomicAdd(&seen.vertices,3u)/3u]=i;}
  let n=vec3i(vec3u(S.field.xyz)/2u);
  let jit=hash4(vec4u(i,3u,17u,5u)).xyz;
  let c=vec3i(floor(grid(pos)/2.0-0.25+jit));
  if(all(c>=vec3i(0))&&all(c<n)) {
    let age=min(1.0,life*2.8);
    let roleW=select(select(1.0,0.85,bub),select(0.55,1.25,r<0.22),air);
    let val=u32(age*wt*roleW*256.0);
    if(val>0u) {
      atomicAdd(&cells[c.x+n.x*(c.y+n.y*c.z)],val);
      ${halfStore?`let b=c/4;
      atomicStore(&cells[n.x*n.y*n.z+b.x+(n.x/4)*(b.y+(n.y/4)*b.z)],1u);`:''}
    }
  }
}`;
export const mark=([x,y,z])=>`
@group(0) @binding(0) var<storage,read> cells:array<u32>;
@group(0) @binding(1) var<storage,read_write> tiles:array<atomic<u32>>;
@group(0) @binding(2) var<storage,read_write> args:array<atomic<u32>>;
@compute @workgroup_size(128) fn main(@builtin(global_invocation_id) g:vec3u) {
  let n=${x*y*z}u;
  let i=g.x;
  if(i>=n) {return;}
  let start=n*64u;
  let end=start+n-1u;
  let j=start+i;
  let xy=${x*y}u;
  let cur=cells[j]|cells[max(j,start+1u)-1u]|cells[min(j+1u,end)]
    |cells[max(j,start+${x}u)-${x}u]|cells[min(j+${x}u,end)]
    |cells[max(j,start+xy)-xy]|cells[min(j+xy,end)];
  let prev=atomicExchange(&tiles[1u+n+i],cur);
  if((prev|cur)!=0u) {
    let k=atomicAdd(&tiles[0],1u);
    atomicStore(&tiles[k+1u],i);
    if((k&31u)==0u) {atomicAdd(&args[0],1u);}
  }
}`;
export const gather=(half,fine,stride)=>`
@group(0) @binding(0) var<storage,${half?"read":"read_write"}> cells:array<u32>;
fn smoothCell(g:vec3u,n:vec3u)->f32 {
  let nx=n.x;
  let nxy=nx*n.y;
  let i=g.x+nx*g.y+nxy*g.z;
  let c=f32(cells[i]);
  let xm=f32(cells[i-select(0u,1u,g.x>0u)]);
  let xp=f32(cells[i+select(0u,1u,g.x+1u<n.x)]);
  let ym=f32(cells[i-select(0u,nx,g.y>0u)]);
  let yp=f32(cells[i+select(0u,nx,g.y+1u<n.y)]);
  let zm=f32(cells[i-select(0u,nxy,g.z>0u)]);
  let zp=f32(cells[i+select(0u,nxy,g.z+1u<n.z)]);
  return (c*0.52+(xm+xp+ym+yp+zm+zp)*0.08)*(1.0/4096.0);
}
`+(half?`
@group(0) @binding(1) var out:texture_storage_3d<${half},write>;
@group(0) @binding(2) var<storage,read> tiles:array<u32>;
@compute @workgroup_size(4,4,4) fn main(@builtin(local_invocation_id) l:vec3u,@builtin(workgroup_id) w:vec3u) {
  let k=w.x*32u+w.y;
  if(k>=tiles[0]) {return;}
  let n=textureDimensions(out);
  let d=n/4u;
  let i=tiles[k+1u];
  let q=i/d.x;
  let g=vec3u(i%d.x,q%d.y,q/d.y)*4u+l;
  textureStore(out,g,vec4f(smoothCell(g,n),0,0,0));
}`:`
@group(0) @binding(1) var<storage,read_write> out:array<u32>;
@compute @workgroup_size(32,4,1) fn main(@builtin(global_invocation_id) g:vec3u) {
  let n=vec3u(${fine[0]}u,${fine[1]}u,${fine[2]}u);
  if(g.x>=${fine[0]>>1}u||g.y>=n.y||g.z>=n.z) {return;}
  let a=smoothCell(vec3u(g.x*2u,g.y,g.z),n);
  let b=smoothCell(vec3u(g.x*2u+1u,g.y,g.z),n);
  out[g.x+(g.y+n.y*g.z)*${stride}u]=pack2x16float(min(vec2f(a,b),vec2f(65504.0)));
}`);

export const damp=`
@group(1) @binding(0) var<storage,read_write> lastWet:array<f32>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) g:vec3u) {
  let n=WET_SIZE;
  if(g.x>=n.x||g.y>=n.z+2u*n.y) {return;}
  let x=(f32(g.x)+0.5)/16.0;
  let h=S.field.w;
  var p:vec3f;
  if(g.y<n.z) {
    p=vec3f(x,S.wall.z*max(0.0,x-S.wall.y)+h,(f32(g.y)+0.5)/16.0);
  } else {
    let j=g.y-n.z;
    p=vec3f(x,(f32(j%n.y)+0.5)/16.0,select(h,S.tank.z-h,j>=n.y));
  }
  if(p.x>S.wall.x&&slope(p)>0.0&&!gateIn(p)&&sd(p)<0.35*h) {
    lastWet[g.y*n.x+g.x]=S.sun.w+1.0;
  }
}`;
export const photons=`
@group(1) @binding(0) var<storage,read_write> land:array<atomic<u32>>;
@group(1) @binding(1) var<storage,read_write> glow:array<atomic<u32>>;
@group(1) @binding(2) var<uniform> slice:vec4f;
override LX:u32; override LZ:u32; override GX:u32; override GY:u32; override GZ:u32;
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
  let slot=u32(max(slice.w,0.0))+g.z;
  let sub=select(vec2f(0.25),vec2f(0.75),((g.x+g.y+slot)&1u)!=0u);
  let j=vec2f((u32(S.frame)*vec2u(3242174889u,2447445414u))>>vec2u(8u))/16777216.0;
  let uv=(vec2f(g.xy)+select(sub,j,S.size.w==0.0))/size;
  let start=S.region.xy+uv*S.region.zw;
  let r=hash4(vec4u(g.xy,u32(S.frame),17u));
  var o=vec3f(start.x,0,start.y)+S.sun.xyz*((S.tank.y+0.05)/S.sun.y);
  var d=-S.sun.xyz;
  if(ultra()) {
    let a=r.x*2.0*PI;
    let u=normalize(cross(d,vec3f(1,0,0)));
    d=normalize(d+0.00465*sqrt(r.y)*(cos(a)*u+sin(a)*cross(d,u)));
    o=vec3f(start.x,0,start.y)+d*((S.tank.y+0.05)/d.y);
  }
  var power=1.0;
  var hit=vec3f(start.x,0,start.y);
  let entry=boxIn(o,d);
  let plate=paddle(o,d);
  if(plate.w>0.0&&(entry.w<0.0||plate.w<=entry.w)) {return;}
  if(entry.w>0.0) {
    o+=d*entry.w;
    if(slope(o)<0.0||gateIn(o)) {return;}
    var inside=sd(o+d*0.002)<0.0;
    if(entry.y==0.0&&o.y<GLASS) {power*=0.92;}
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
        power*=exp(-0.045*len);
      }
      if(tb>=0.0) {return;}
      if(t<0.0) {
        o+=d*out.w;
        if(out.y<0.0) {hit=o;break;}
        if(out.y>0.0||(out.x<0.0&&o.y<PADDLE)) {return;}
        if(inside) {
          let e=refract(d,-out.xyz,1.333);
          if(dot(e,e)<0.1) {if(i==6) {return;} d=reflect(d,out.xyz);o+=d*0.002;continue;}
          d=e;
        }
        if(o.y<GLASS) {power*=select(0.92,0.95,inside);}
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
export const settle=p=>`
@group(0) @binding(0) var<storage,read> land:array<u32>;
@group(0) @binding(1) var<storage,read> glow:array<u32>;
@group(0) @binding(2) ${p?'var<storage,read_write> landOut:array<u32>':'var landOut:texture_storage_2d<r32float,read_write>'};
@group(0) @binding(3) ${p?'var<storage,read_write> glowOut:array<u32>':'var glowOut:texture_storage_3d<r32float,read_write>'};
struct Settle {land:f32,glow:f32,keep:f32,slot:f32}
@group(0) @binding(4) var<uniform> U:Settle;
fn landAt(p:vec2u,n:vec2u)->f32 {
  let stride=select(n.x*n.y,0u,U.slot<0.0);
  var s=0.0; var sharp=0.0; var total=0.0; var sTot=0.0;
  var hi=0.0;
  for(var y=-1;y<=1;y++) {for(var x=-1;x<=1;x++) {
    let c=vec2i(p)+vec2i(x,y);
    if(any(c<vec2i(1))||any(c>=vec2i(n)-1)) {continue;}
    let i=u32(c.x)+n.x*u32(c.y);
    let val=f32(land[i]+land[i+stride])*U.land;
    let w=f32((2-abs(x))*(2-abs(y)));
    let ws=select(select(0.0,0.75,abs(x)+abs(y)==1),10.5,x==0&&y==0);
    s+=w*val; total+=w;
    sharp+=ws*val; sTot+=ws;
    hi=max(hi,val);
  }}
  if(total<=0.0) {return 1.0;}
  let v=s/total; let vs=sharp/sTot;
  return mix(v,vs+max(0.0,vs-v)*0.22,smoothstep(1.04,1.24,hi));
}
fn glowAt(g:vec3u,n:vec3u)->f32 {
  let stride=select(n.x*n.y*n.z,0u,U.slot<0.0);
  let i=g.x+n.x*(g.y+n.y*g.z);
  let raw=glow[i]+glow[i+stride];
  var v=f32(raw)*U.glow;
  if(U.keep<0.0) {
    var s=f32(raw);
    var tw=0.0;
    let nx=n.x; let nxy=n.x*n.y;
    if(g.x>0u) {let u=glow[i-1u]+glow[i-1u+stride]; if(u>0u) {s+=0.16*f32(u); tw+=0.16;}}
    if(g.x+1u<n.x) {let u=glow[i+1u]+glow[i+1u+stride]; if(u>0u) {s+=0.16*f32(u); tw+=0.16;}}
    if(g.y>0u) {let u=glow[i-nx]+glow[i-nx+stride]; if(u>0u) {s+=0.16*f32(u); tw+=0.16;}}
    if(g.y+1u<n.y) {let u=glow[i+nx]+glow[i+nx+stride]; if(u>0u) {s+=0.16*f32(u); tw+=0.16;}}
    if(g.z>0u) {let u=glow[i-nxy]+glow[i-nxy+stride]; if(u>0u) {s+=0.16*f32(u); tw+=0.16;}}
    if(g.z+1u<n.z) {let u=glow[i+nxy]+glow[i+nxy+stride]; if(u>0u) {s+=0.16*f32(u); tw+=0.16;}}
    if(raw>0u||tw>=0.55) {v=s/(1.0+tw)*U.glow;}
  }
  return v;
}
${!p?`
@compute @workgroup_size(8,8) fn ground(@builtin(global_invocation_id) g:vec3u) {
  let n=textureDimensions(landOut);
  if(any(g.xy>=n)) {return;}
  let v=landAt(g.xy,n);
  let old=textureLoad(landOut,g.xy).r;
  let k=select(U.keep,(-U.keep)*(1.0-0.85*smoothstep(0.10,0.45,abs(v-old)/(0.45+max(v,old)))),U.keep<0.0);
  textureStore(landOut,g.xy,vec4f(mix(v,old,k),0,0,0));
}
@compute @workgroup_size(4,4,4) fn volume(@builtin(global_invocation_id) g:vec3u) {
  let n=textureDimensions(glowOut);
  if(any(g>=n)) {return;}
  let v=glowAt(g,n);
  let old=textureLoad(glowOut,g).r;
  let k=select(U.keep,(-U.keep)*(1.0-0.55*smoothstep(0.15,0.55,abs(v-old)/(0.35+max(v,old)))),U.keep<0.0);
  textureStore(glowOut,g,vec4f(mix(v,old,k),0,0,0));
}`:`
@group(0) @binding(5) var landPrev:texture_2d<f32>;
@group(0) @binding(6) var glowPrev:texture_3d<f32>;
@compute @workgroup_size(8,8) fn ground(@builtin(global_invocation_id) g:vec3u) {
  let n=vec2u(${p.LX}u,${p.LZ}u);
  if(g.x>=${p.LX>>1}u||g.y>=n.y) {return;}
  let x2=g.x*2u;
  let v=vec2f(landAt(vec2u(x2,g.y),n),landAt(vec2u(x2+1u,g.y),n));
  var prev=vec2f(0.0);
  if(U.keep!=0.0) {prev=vec2f(textureLoad(landPrev,vec2u(x2,g.y),0).r,textureLoad(landPrev,vec2u(x2+1u,g.y),0).r);}
  let k=select(vec2f(U.keep),(-U.keep)*(1.0-0.85*smoothstep(vec2f(0.10),vec2f(0.45),abs(v-prev)/(0.45+max(v,prev)))),U.keep<0.0);
  landOut[g.x+g.y*${p.landStride}u]=pack2x16float(min(mix(v,prev,k),vec2f(65504.0)));
}
@compute @workgroup_size(4,4,4) fn volume(@builtin(global_invocation_id) g:vec3u) {
  let n=vec3u(${p.G[0]}u,${p.G[1]}u,${p.G[2]}u);
  if(g.x>=${p.G[0]>>1}u||g.y>=n.y||g.z>=n.z) {return;}
  let x2=g.x*2u;
  let v=vec2f(glowAt(vec3u(x2,g.y,g.z),n),glowAt(vec3u(x2+1u,g.y,g.z),n));
  var prev=vec2f(0.0);
  if(U.keep!=0.0) {prev=vec2f(textureLoad(glowPrev,vec3u(x2,g.y,g.z),0).r,textureLoad(glowPrev,vec3u(x2+1u,g.y,g.z),0).r);}
  let k=select(vec2f(U.keep),(-U.keep)*(1.0-0.55*smoothstep(vec2f(0.15),vec2f(0.55),abs(v-prev)/(0.35+max(v,prev)))),U.keep<0.0);
  glowOut[g.x+(g.y+n.y*g.z)*${p.glowStride}u]=pack2x16float(min(mix(v,prev,k),vec2f(65504.0)));
}`}`;

export const tileClassify=`
@group(1) @binding(0) var<storage,read_write> tileInfo:array<vec2u>;
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) gid:vec3u) {
  let tx=gid.x; let ty=gid.y;
  let nT=(vec2u(S.size.xy)+7u)>>vec2u(3u);
  if(tx>=nT.x||ty>=nT.y) {return;}
  let pc=vec2f(f32(tx*8u)+4.0,f32(ty*8u)+4.0);
  let uv=(pc/S.size.xy*2.0-1.0)*vec2f(1.0,-1.0);
  let d=normalize(S.front.xyz+uv.x*S.right.xyz+uv.y*S.up.xyz);
  let rSlope=6.2*S.front.w;
  let eye=S.eye.xyz;
  let bLo=vec3f(S.wall.x-select(0.0,0.12,PADDLE>0.0),0.0,0.0);
  let bHi=S.tank.xyz;
  let pad=vec3f(rSlope*(distance(eye,0.5*(bLo+bHi))+length(0.5*(bHi-bLo)))+0.02);
  let inv=1.0/select(d,vec3f(1e-9),abs(d)<vec3f(1e-9));
  let a=(bLo-pad-eye)*inv; let b=(bHi+pad-eye)*inv;
  let lo=min(a,b); let hi=max(a,b);
  let t0=max(0.0,max(lo.x,max(lo.y,lo.z)));
  let t1=min(hi.x,min(hi.y,hi.z));
  let hitBox=t0<=t1;
  var bMask=0u;
  for(var k=0u;k<BODIES;k++) {
    let bd=S.bodies[k];
    if(bd.rest.w<=0.0) {continue;}
    let v=bd.center.xyz-eye;
    let c=dot(v,d);
    let rad=bd.rest.w+rSlope*(max(0.0,c)+bd.rest.w)+0.02;
    if(c+rad<0.0) {continue;}
    if(dot(v,v)-max(0.0,c)*max(0.0,c)<=rad*rad) {bMask|=1u<<k;}
  }
  var tWater=1e4;
  if(hitBox) {
    var t=t0;
    let brickSize=8.0*H;
    let invSlope=1.0/(1.0+rSlope);
    let tLo=vec3f(S.wall.x,0.0,0.0);
    for(var i=0;i<48;i++) {
      if(t>=t1) {break;}
      let P=fma(d,vec3f(t),eye);
      let rCone=rSlope*t;
      let pC=clamp(P,tLo,bHi);
      let dTank=length(P-pC);
      let f2=textureLoad(farT,clamp(vec3i(floor(pC*INV_BRICK+BRICK_OFF)),vec3i(0),FAR_TOP),0).rg;
      let dSafe=max(dTank,(f32(min(f2.x,f2.y))-1.25)*brickSize);
      if(dSafe<=rCone+0.15*H) {tWater=max(0.0,t-0.15*H);break;}
      t+=(dSafe-rCone)*invSlope;
      if(i==47) {tWater=max(0.0,t-0.15*H);}
    }
  }
  tileInfo[ty*nT.x+tx]=vec2u(select(0u,0x80000000u,hitBox)|bMask,bitcast<u32>(tWater));
}
`;
const makeShading=fast=>`
@group(1) @binding(0) var sky:texture_2d<f32>;
@group(1) @binding(1) var skySamp:sampler;
@group(1) @binding(2) var foamT:texture_3d<f32>;
@group(1) @binding(3) var landT:texture_2d<f32>;
@group(1) @binding(4) var glowT:texture_3d<f32>;
@group(1) @binding(5) var<storage,read> lastWet:array<f32>;
fn moisture(p:vec2f,row:u32,h:u32)->f32 {
  let n=WET_SIZE.x;
  let q=clamp(p*16.0-0.5,vec2f(0),vec2f(f32(n-1u),f32(h-1u))-0.001);
  let i=u32(q.x)+(row+u32(q.y))*n;
  let t=vec4f(lastWet[i],lastWet[i+1u],lastWet[i+n],lastWet[i+n+1u]);
  let v=select(vec4f(0),1.0-smoothstep(vec4f(0.15),vec4f(2.4),S.sun.w+1.0-t),t>vec4f(0));
  let f=fract(q);
  return mix(mix(v.x,v.y,f.x),mix(v.z,v.w,f.x),f.y);
}
fn skyColor(d:vec3f,lod:f32)->h3 {
  let e=asin(clamp(d.y,-1.0,1.0))/(0.5*PI);
  let up=(sqrt(0.617796+0.856*max(e,0.0))-0.786)/0.428;
  let v=select(1888.0*(1.0-up),1888.0-2400.0*e,e<0.0)/2048.0;
  let c=textureSampleLevel(sky,skySamp,vec2f(atan2(d.x,select(-d.z,1.0,d.x==0.0&&d.z==0.0))/(2.0*PI)+0.5,v),lod*1.6+select(0.0,0.65,ultra())).rgb;
  let skyLight=4.0*c/(1.004-c);
  if(ultra()) {
    let horizon=1.0-smoothstep(0.0,0.35,abs(d.y));
    return h3(mix(skyLight,vec3f(1.25,1.48,1.80),0.065*horizon));
  }
  return h3(skyLight);
}
const GLINT_CORE=0.40;
const GLINT_TAIL=0.03;
const GLINT_TIGHT=1.45;
fn sunSpot(d:vec3f,sharp:f32)->h3 {
  let c=dot(d,S.sun.xyz);
  let u=max(0.0,1.0-c);
  let a=1.0/(sharp*GLINT_TIGHT);
  let g=a/(u+a);
  let core=sharp*GLINT_CORE*exp(-u*sharp*4.8);
  let glow=sharp*GLINT_TAIL*g*g;
  return h3(min(S.power.rgb*(core+glow),vec3f(8000.0)));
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
  let pr=vec2f(p.x*0.866-p.y*0.5,p.x*0.5+p.y*0.866);
  let pixel=far*S.front.w;
  let span=pixel*far/max(S.eye.y,pixel);
  let q=p-S.tank.xz*0.5;
  let scale=1.0/(1.0+0.11*length(q));
  let footprint=vec4f(0.4,1.6,34.0*scale*(scale+0.09),18.0)*span;
  let weight=inverseSqrt(vec4f(1.0)+footprint*footprint);
  let nA=noise2(pr*0.046+11.3);
  let nB=noise2(vec2f(pr.x-pr.y,pr.x+pr.y)*0.105+19.0);
  let tufts=(noise2(pr*0.46)-0.5)*weight.x;
  let grass=(noise2(p*1.8)-0.5)*weight.y;
  let low=1.0-smoothstep(1.25,11.0,S.eye.y);
  let blades=(noise2(q*(34.0*scale)+0.7*vec2f(tufts,grass))-0.5)*weight.z;
  let cover=0.5+(0.28*nA+0.32*nB-0.30+0.32*tufts)*(1.0-0.46*low)+0.26*grass+0.14*low*blades;
  var c=mix(h3(0.052,0.116,0.019),h3(0.122,0.181,0.029),hf(smoothstep(0.21,0.78,cover)));
  c=mix(c,h3(0.206,0.228,0.055),hf(smoothstep(0.56,0.85,cover)*0.68));
  c*=hf(1.0+0.13*tufts+0.25*grass+0.36*low*blades+weight.w*(noise2(p*vec2f(37.0,23.0))-0.5));
  let g=p*2.6;
  let h=hash4(vec4u(vec2u(vec2i(floor(g))+100000),3u,8u));
  let r=length(fract(g)-0.2-0.6*h.xy);
  let flw=step(0.68,h.z)*smoothstep(0.44,0.62,nB)*(1.0-smoothstep(0.025,0.07,r))*weight.w*0.78;
  return mix(c,select(select(h3(0.76,0.74,0.64),h3(0.78,0.56,0.08),h.w>0.42),h3(0.36,0.24,0.60),h.w>0.74),hf(flw));
}
fn concrete(p:vec2f,dist:f32)->h3 {
  let m=noise2(p*1.35)-0.5;
  let grain=noise2(p*18.0+1.6*m)-0.5;
  let flecks=noise2(p*62.0);
  let pore=smoothstep(0.73,0.96,flecks)*(1.0-smoothstep(0.004,0.025,S.front.w*dist));
  let v=0.91+0.11*m+0.108*grain*exp(-0.035*dist)-0.19*pore;
  return h3(1.035,1.0,0.949)*hf(v);
}
fn yard(x:vec3f,far:f32)->h3 {
  let uv=(x.xz-S.region.xy)/S.region.zw;
  let inUv=all(uv>vec2f(0))&&all(uv<vec2f(1));
  var sun=1.0;
  if(inUv) {sun=textureSampleLevel(landT,skySamp,uv,0.0).r;}
  let q=abs(x.xz-clamp(x.xz,vec2f(S.wall.x,0),S.tank.xz));
  let away=length(q);
  let edge=9.0-max(q.x,q.y);
  let ao=(1.0-0.24*exp(-away*1.8))*(1.0-0.54*exp(-away*16.0));
  let contact=1.0-0.38*exp(-away*24.0);
  var albedo:h3;
  if(edge<0.0) {
    albedo=meadow(x.xz,far)*hf(1.0-0.48*exp(edge*3.8));
    if(ultra()) {albedo=mix(albedo,h3(0.135,0.148,0.112),hf(0.28));}
  } else {
    if(away>0.25&&inUv) {
      let sr=min(away*0.015,0.085)/S.region.zw;
      let a=vec2f(0.9239,0.3827)*sr; let b=vec2f(-0.3827,0.9239)*sr;
      let s1=textureSampleLevel(landT,skySamp,uv+a,0.0).r;
      let s2=textureSampleLevel(landT,skySamp,uv-a,0.0).r;
      let s3=textureSampleLevel(landT,skySamp,uv+b,0.0).r;
      let s4=textureSampleLevel(landT,skySamp,uv-b,0.0).r;
      let soft=0.2*(sun+s1+s2+s3+s4);
      let keep=smoothstep(1.04,1.22,max(sun,max(max(s1,s2),max(s3,s4))));
      sun=mix(soft,sun,keep);
    }
    let g1=noise2(x.xz*0.45)-0.5;
    let grain=1.0+0.13*g1+exp(-far*0.025)*0.11*(noise2(x.xz*1.9)-0.5)+exp(-far*0.07)*0.09*(noise2(x.xz*9.5)-0.5);
    let tid=floor(x.xz/3.0+0.5);
    let th=hash4(vec4u(vec2u(vec2i(tid)+10000),13u,29u));
    let j=abs(fract(x.xz/3.0+0.5)-0.5)*3.0;
    let jd=min(min(j.x,j.y),edge);
    let w=0.022+far*0.0007;
    let line=(1.0-smoothstep(w*0.45,w,jd))*0.022/w;
    let bevel=smoothstep(w,w*3.5,jd)*(1.0-smoothstep(w*3.5,w*8.0,jd))*0.032;
    let baseCol=mix(h3(0.488,0.470,0.438),h3(0.465,0.458,0.442),hf(smoothstep(-0.25,0.25,g1*0.7+(th.y-0.5)*0.5)));
    albedo=baseCol*hf(grain*(0.965+0.07*th.x)*(1.0-0.06*exp(-edge*2.0))*(1.0-0.68*line+bevel));
    if(ultra()) {albedo*=concrete(x.xz,far)*hf(1.0-0.28*exp(-away*7.0));}
  }
  let cSun=sun-max(0.0,sun-1.0)*0.55;
  return albedo/hf(PI)*(h3(S.power.rgb)*hf(S.sun.y*cSun*contact)+h3(S.ambient.rgb)*hf(ao*contact));
}
fn ground(x:vec3f)->h3 {
  let uv=(x.xz-S.region.xy)/S.region.zw;
  var sun=1.0;
  if(all(uv>vec2f(0))&&all(uv<vec2f(1))) {sun=textureSampleLevel(landT,skySamp,uv,0.0).r;}
  let e=max(vec2f(0),min(x.xz-vec2f(S.wall.x,0),S.tank.xz-x.xz));
  let me=min(e.x,e.y);
  var ao=0.88-0.26*exp(-me*5.5)-0.14*exp(-me*1.1);
  var contact=1.0-0.24*exp(-me*16.0);
  if(S.wall.z>0.0) {ao*=1.0-0.24*exp(-abs(x.x-S.wall.y)*5.5);}
  for(var i=0u;i<GATES;i++) {
    let g=S.gates[i];
    if(g.z>0.0) {
      let dg=length(x.xz-clamp(x.xz,vec2f(g.x,0),vec2f(g.y,S.tank.z)));
      let gw=min(1.0,g.z);
      ao*=1.0-0.40*gw*exp(-dg*1.4);
      contact*=1.0-0.38*gw*exp(-dg*18.0);
    }
  }
  for(var k=0u;k<BODIES;k++) {
    let b=S.bodies[k];
    let v=x-b.center.xyz;
    let d2=dot(v,v);
    let r=select(b.rest.w*0.44,0.5*b.center.w,b.color.w==3.0);
    let r2=r*r;
    if(b.rest.w>0.0&&d2<r2*18.0) {
      let h=max(0.0,-v.y);
      ao*=1.0-0.56*clamp(h*r2/pow(max(d2,r2*0.95),1.5),0.0,0.80);
      let cm=exp(-max(0.0,sqrt(d2)-r)/(0.16*b.center.w));
      ao*=1.0-0.38*cm;
      contact*=1.0-0.32*cm;
    }
  }
  let g1=noise2(x.xz*0.45)-0.5;
  let grain=1.0+0.12*g1+0.09*(noise2(x.xz*2.1)-0.5);
  var albedo=mix(h3(0.536,0.528,0.508),h3(0.504,0.504,0.492),hf(smoothstep(-0.3,0.3,g1)))*hf(grain);
  if(ultra()) {albedo*=concrete(x.xz,distance(x,S.eye.xyz));}
  if(x.y>0.01) {sun*=inverseSqrt(1.0+S.wall.z*S.wall.z);}
  let cSun=sun-max(0.0,sun-1.0)*0.55;
  return albedo/hf(PI)*(h3(S.power.rgb)*hf(S.sun.y*cSun*contact)+h3(S.ambient.rgb)*hf(ao*contact));
}
fn world(o:vec3f,d:vec3f,lod:f32,sharp:f32)->h3 {
  if(d.y<-0.0005) {
    let t=-o.y/d.y;
    let x=o+d*t;
    let lift=clamp(S.eye.y,4.0,18.0);
    let q=vec3f(x.x-S.eye.x,-lift,x.z-S.eye.z);
    let r=distance(x.xz,S.tank.xz*0.5);
    let k=smoothstep(100.0,175.0,r)*smoothstep(9.6,14.0,length(q.xz)/lift);
    var c:h3;
    if(k>=1.0) {c=skyColor(normalize(q),lod);}
    else {
      c=yard(x,t);
      if(k>0.0) {c=mix(c,skyColor(normalize(q),lod),hf(k));}
    }
    let hz=min(1.0-exp(-max(0.0,t-45.0)*0.00030),0.032)*(1.0-smoothstep(240.0,340.0,r));
    return mix(c,h3(0.62,0.86,1.34),hf(hz));
  }
  return skyColor(d,lod)+sunSpot(d,sharp);
}
fn laceSample(p:vec3f)->vec2f {
  let g1=dot(sin(p),cos(p.yzx));
  let q=p*2.35+vec3f(g1*1.15);
  let g2=dot(sin(q),cos(q.yzx));
  let clump=g1*(1.0/3.0)+0.5;
  let web=1.0-clamp(abs(g2)*0.78,0.0,1.0);
  let fine=1.0-clamp(abs(dot(sin(q*2.1),cos(q.yzx*2.1)))*0.75,0.0,1.0);
  return vec2f(clump,web*web*0.75+fine*fine*0.25);
}
fn foamLace(o:vec3f,u:vec3f,scale:f32)->vec2f {
  let spd=length(u);
  let dir=select(vec3f(1,0,0),u/max(spd,1e-4),spd>0.1);
  let p0=o-dir*dot(o,dir)*clamp(spd*0.035,0.0,0.44);
  let per=0.9;
  let ph=fract(S.sun.w/per);
  let ph2=fract(ph+0.5);
  let w=abs(2.0*ph-1.0);
  let adv=u*min(1.0,3.5/max(spd,3.5));
  let s1=laceSample((p0-adv*(ph-0.5)*per)*scale);
  let s2=laceSample((p0-adv*(ph2-0.5)*per)*scale);
  return mix(s1,s2,w);
}
fn turbulence(p:vec3f)->vec3f {
  let a=dot(sin(p),cos(p.yzx));
  let q=2.13*p.zxy+vec3f(a,-0.75*a,1.3*a);
  let b=dot(sin(q),cos(q.yzx));
  let t=q*2.4+b;
  return vec3f(a,b,dot(sin(t),cos(t.yzx)));
}
fn advect(p:vec3f,u:vec3f,freq:f32)->vec3f {
  let per=0.96/PACE;
  let f=fract(S.sun.w/per);
  let v=u*(per*min(1.0,3.2*PACE/max(length(u),0.001)));
  let a=turbulence((p-v*(f-0.5))*freq);
  let b=turbulence((p-v*(fract(f+0.5)-0.5))*freq+vec3f(31,13,27));
  let w=sin(PI*f);
  return mix(b,a,w*w);
}
fn density(x:vec3f)->f32 {return textureSampleLevel(foamT,smooth3,uvw(x),0.0).r*FOAM_SCALE;}
fn light(x:vec3f)->f32 {return textureSampleLevel(glowT,smooth3,x/S.tank.xyz,0.0).r;}
fn whiteness(n:vec3f,direct:f32,grain:f32)->h3 {
  let up=0.5+0.5*n.y;
  let wrap=max(0.0,(dot(n,S.sun.xyz)+0.35)/1.35);
  let sss=0.16*(1.0-wrap)*direct;
  let tint=mix(h3(0.85,0.95,0.98),h3(1.0,1.0,0.99),hf(clamp(0.48+0.52*wrap,0.0,1.0)));
  let lit=h3(S.power.rgb)*hf(direct*(0.18+0.82*wrap)+sss)+h3(S.ambient.rgb)*hf(0.40+0.60*up);
  return tint*lit*hf((0.80/PI)*(0.86+0.20*grain));
}
fn wetMark(o:vec3f,d:vec3f,n:vec3f,col:h3)->h3 {
  let sv=sd(o)/S.field.w;
  let edge=4.6+1.4*sin(o.x*2.7+o.z*1.9)*cos(o.x*1.1-o.z*3.3);
  let near=1.0-smoothstep(0.4,edge,sv);
  var damp=clamp(max(near*0.78,1.0-exp(-density(o)*5.5e-5*S.field.w)),0.0,1.0);
  if(ultra()&&n.y>0.5) {damp=max(damp,0.86*moisture(o.xz,0u,WET_SIZE.z));}
  if(damp<=0.01) {return col;}
  let f=fresnel(max(0.0,-dot(d,n)),1.333);
  let r=reflect(d,n);
  let sheen=skyColor(normalize(vec3f(r.x,abs(r.y),r.z)),1.5)*hf(f*0.48*damp);
  return col*hf(1.0-0.33*damp)+sheen;
}
fn shadow(x:vec3f)->f32 {
  let end=boxOut(x,S.sun.xyz).w;
  if(solid(x,S.sun.xyz,end)>=0.0) {return 0.0;}
  let t=crossing(x,S.sun.xyz,end,1.0).x;
  if(t<0.0) {return 1.0;}
  if(!ultra()) {return 0.52;}
  let p=x+t*S.sun.xyz;
  let h=S.field.w;
  let water=1.0-smoothstep(-h,h,sd(p+S.sun.xyz*min(0.45,(end-t)*0.5)));
  return (0.85-0.43*water)*(0.6+0.4*exp(-density(p)*3e-5*h));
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
  let q2=q*2.3+4.0*w;
  let w2=vec3f(noise3(q2),noise3(q2+23.0),noise3(q2+51.0))-0.5;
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
  if(HAS_BALL&&b.color.w==3.0) {return marble(r);}
  return h3(b.color.rgb);
}
fn bodyShade(i:u32,x:vec3f,n:vec3f,d:vec3f,ao:f32,shVal:f32,wet:bool)->h3 {
  var base=paint(i,x);
  if(ultra()) {
    let contact=exp(-max(slope(x),0.0)*5.0)*(0.5-0.5*n.y);
    base*=mix(h3(1),h3(0.68,0.60,0.54),hf(contact));
  }
  let b=S.bodies[i];
  if(b.color.w<2.0) {
    let l=select(S.sun.xyz,-refract(-S.sun.xyz,vec3f(0,1,0),0.75),wet);
    var direct=shVal;
    if(wet) {direct=min(3.0,light(x+n*0.055+l*0.04));}
    let nl=dot(n,l);
    let wrap=max(0.0,(nl+0.18)/1.18);
    let thin=smoothstep(-0.055,0.025,bodySD(i,x-n*0.07*b.center.w)/b.center.w);
    let scatter=thin*(0.18+0.48*max(0.0,-nl))*mix(0.65,1.0,min(direct,1.0));
    let up=0.5+0.5*n.y;
    let rim=pow(clamp(1.0+dot(d,n),0.0,1.0),3.0);
    let bounce=select(0.12-0.08*up,0.22+0.12*up+0.21*rim,wet);
    let fill=h3(S.ambient.rgb)*hf(0.08+0.96*up)+h3(S.power.rgb)*hf(bounce);
    let sun=h3(S.power.rgb)*hf(direct*wrap);
    let diffuse=base/hf(PI)*((fill+sun)*hf(ao)+h3(S.power.rgb)*sqrt(base)*hf(scatter*ao));
    let r=reflect(d,n);
    let spec=pow(max(0.0,dot(r,l)),14.0)*direct*smoothstep(0.0,0.25,nl);
    var sheen=h3(S.ambient.rgb)*hf(0.04*pow(max(0.0,r.y),3.0))+h3(S.power.rgb)*hf(0.075*spec);
    if(ultra()) {
      let film=select(1.0-smoothstep(0.0,0.14,sd(x)),0.0,wet);
      sheen+=h3(S.power.rgb)*hf(film*direct*pow(max(0.0,dot(r,l)),85.0)*0.24);
    }
    return diffuse+sheen*hf(ao*select(1.0,0.42,wet));
  }
  var sun=shVal;
  if(wet) {sun=light(x+n*0.05)*0.9;}
  let ndl=dot(n,S.sun.xyz);
  let wrap=max(0.0,(ndl+0.25)/1.25);
  let sss=base*base*hf(0.25*max(0.0,0.5-0.5*ndl));
  let alb=base/hf(PI);
  var c=alb*(h3(S.power.rgb)*hf(sun)*(hf(wrap)+sss)+h3(S.ambient.rgb)*hf((0.55+0.45*n.y)*ao)+h3(S.power.rgb)*hf(0.30*S.sun.y*(0.5-0.5*n.y)*ao));
  if(wet) {c+=alb*(h3(S.power.rgb)*hf(0.32)+h3(S.ambient.rgb)*hf(0.35))*hf(ao);}
  return c;
}
fn panel(x:vec3f,n:vec3f,isStone:bool,wet:bool,shVal:f32)->h3 {
  let ndl=max(0.0,dot(n,S.sun.xyz));
  var sun=ndl;
  if(wet) {sun=light(x+n*0.06)*(0.18+0.82*ndl);}
  else if(GATES>0u&&sun>0.0) {sun*=shVal;}
  let p=select(x.xy,x.zy,abs(n.x)>0.5);
  let n0=noise2(p*0.45)-0.5;
  let n1=noise2(p*2.4)-0.5;
  var col:h3;
  if(isStone) {
    let seam=(1.0-smoothstep(0.008,0.022,abs(fract(p.y/1.5+0.5)-0.5)*1.5))*0.09+(1.0-smoothstep(0.008,0.022,abs(fract(p.x/3.0+0.5)-0.5)*3.0))*0.07;
    col=mix(h3(0.84,0.84,0.835),h3(0.77,0.775,0.775),hf(smoothstep(-0.3,0.3,n0)))*hf((1.0+0.12*n0+0.11*n1)*(1.0-seam));
    if(ultra()) {col*=concrete(p,distance(x,S.eye.xyz))*hf(0.85+0.15*smoothstep(0.0,0.5,x.y));}
  } else {
    col=h3(0.17,0.22,0.27)*hf(1.0+0.10*n0+0.08*n1);
  }
  let ao=(0.66+0.34*smoothstep(0.0,1.2,x.y))*(1.0-0.34*exp(-x.y*10.0));
  let contact=1.0-0.30*exp(-x.y*18.0);
  let bounce=select((0.34+0.12*ndl)*(0.6+0.4*ao),0.08,wet);
  return col/hf(PI)*(h3(S.power.rgb)*hf(sun*contact)+h3(S.ambient.rgb)*hf((0.5+0.5*n.y)*ao*contact)+h3(S.power.rgb)*hf(bounce*S.sun.y*(1.0-abs(n.y))*contact));
}
const sigma=vec3f(0.30,0.094,0.052);
const murk=vec3f(0.0032,0.0170,0.0215);
const milk=vec3f(0.84,0.96,1.0);
fn waterSigma()->vec3f {return select(sigma,vec3f(0.30,0.105,0.063),ultra());}
fn waterMurk()->vec3f {return select(murk,vec3f(0.0047,0.0096,0.0118),ultra());}
fn waterFresnel(c:f32,inside:bool,act:f32)->f32 {
  if(inside) {return fresnel(c,0.75);}
  if(!ultra()) {return fresnel(c,REFL_IOR);}
  let s=0.065*act;
  let s2=s*s;
  return fresnel(sqrt(s2+(1.0-s2)*c*c),1.333);
}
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
fn pane(c:f32,dry:f32,end:bool)->f32 {
  let f=fresnel(c,1.50);
  let slab=mix(f,2.0*f/(1.0+f),dry);
  return slab*select(0.79,0.53,end)/(1.0+slab*2.45);
}
fn rim(x:vec3f)->f32 {
  let e=min(x-vec3f(S.wall.x,0,0),vec3f(S.tank.x,GLASS,S.tank.z)-x);
  return min(max(e.x,e.z),min(max(e.x,e.y),max(e.y,e.z)));
}
const RIPPLE_AMP=0.22;
const REFL_IOR=1.44;
const GLITTER_CORE=0.3;
const GLITTER_SHEEN=0.09;
const MEN_STR=0.11;
const SHEET_BACK=0.045;
fn waveGrad(p:vec3f,f0:f32,f1:f32,f2:f32)->vec3f {
  let q=p*(1.0/PACE);
  let a0=dot(q,vec3f(13.60,3.55,4.59)); let s0=sin(a0);
  var g=vec3f(0.919,0.240,0.310)*(cos(a0)*0.46*f0);
  if(f1>0.01) {
    let a1=dot(q,vec3f(-7.25,5.97,19.22))+0.65*s0; let s1=sin(a1);
    let a2=dot(q,vec3f(-20.98,-13.89,-17.90))+0.60*s1-0.35*s0; let s2=sin(a2);
    g+=(vec3f(-0.339,0.279,0.898)*(cos(a1)*0.42)+vec3f(-0.681,-0.451,-0.581)*(cos(a2)*0.38))*f1;
    if(f2>0.01) {
      let a3=dot(q,vec3f(18.61,-23.91,-32.31))+0.70*s1+0.55*s2;
      let a4=dot(q,vec3f(-34.44,38.81,35.06))-0.65*s2+0.55*s0;
      g+=(vec3f(0.421,-0.541,-0.731)*(cos(a3)*0.32)+vec3f(-0.551,0.621,0.561)*(cos(a4)*0.26))*f2;
    }
  }
  return g;
}
fn ripple(o:vec3f,n0:vec3f,u:vec3f,d:vec3f,dist:f32,act:f32)->vec3f {
  if(act<=0.002) {return n0;}
  let c=abs(dot(d,n0));
  let fp=S.front.w*dist/max(c,0.22);
  let f0=smoothstep(2.4*fp,5.5*fp,0.425*PACE);
  if(f0<=0.01) {return n0;}
  let f1=smoothstep(2.4*fp,5.5*fp,0.25*PACE);
  let f2=smoothstep(2.4*fp,5.5*fp,0.12*PACE);
  let T=0.90/PACE;
  let ph0=fract(S.sun.w/T);
  let ph1=fract(ph0+0.5);
  let w0=sin(ph0*PI);
  let w1=sin(ph1*PI);
  var g=vec3f(0.0);
  if(w0>0.015) {g+=w0*waveGrad(o-u*((ph0-0.5)*T),f0,f1,f2);}
  if(w1>0.015) {g+=w1*waveGrad(o-u*((ph1-0.5)*T)+vec3f(37.1,17.3,53.7),f0,f1,f2);}
  if(ultra()) {
    let tangent=u-n0*dot(n0,u);
    let speed=length(tangent);
    let dir=tangent/max(speed,1e-4);
    g-=dir*(0.38*smoothstep(0.1,0.9,speed)*dot(g,dir));
    let detail=1.0-smoothstep(0.007,0.025,fp);
    if(detail>0.01) {
      g+=detail*0.28*waveGrad(o*3.9-vec3f(0,0,S.sun.w*1.55*PACE),f0,f1,f2);
    }
  }
  let tg=g-n0*dot(g,n0);
  let amp=RIPPLE_AMP*act*smoothstep(0.04,0.24,c);
  return normalize(n0-tg*amp);
}
fn contactDist(o:vec3f)->f32 {
  var c=min(min(o.x-S.wall.x,S.tank.x-o.x),min(o.z,S.tank.z-o.z));
  if(o.x>S.wall.y-0.2) {c=min(c,max(0.0,slope(o)));}
  for(var i=0u;i<GATES;i++) {
    let g=S.gates[i];
    if(g.z>0.0&&o.y<g.z+0.15) {
      let gx=max(g.x-o.x,o.x-g.y);
      let gy=o.y-g.z;
      c=min(c,abs(length(max(vec2f(gx,gy),vec2f(0.0)))+min(max(gx,gy),0.0)));
    }
  }
  for(var k=0u;k<BODIES;k++) {
    let b=S.bodies[k];
    let v=o-b.center.xyz;
    let rm=b.rest.w+0.12;
    if(b.rest.w>0.0&&dot(v,v)<rm*rm) {
      let p=bodyRest(k,o);
      let ext=vec3f(b.m0.w,b.m1.w,b.m2.w)+0.12/b.center.w;
      if(all(abs(p)<ext)) {c=min(c,abs(bodySD(k,o)));}
    }
  }
  return c;
}
fn waterGlitter(o:vec3f,n:vec3f,n0:vec3f,d:vec3f,act:f32,fp:f32,f:f32)->h3 {
  let nl=dot(n,S.sun.xyz);
  if(nl<=0.01) {return h3(0);}
  let hv=normalize(S.sun.xyz-d);
  let nh=max(0.0,dot(n,hv));
  if(nh<0.76) {return h3(0);}
  if(panels(o+n0*(S.field.w*0.6),S.sun.xyz,18.0,-1.0)>=0.0) {return h3(0);}
  let a1=clamp(0.026+0.032*act+fp*0.16,0.026,0.11);
  let a2=clamp(0.062+0.068*act+fp*0.24,0.062,0.19);
  let d1=nh*nh*(a1*a1-1.0)+1.0;
  let d2=nh*nh*(a2*a2-1.0)+1.0;
  let g1=(a1*a1)/(PI*d1*d1);
  let g2=(a2*a2)/(PI*d2*d2);
  if(ultra()) {
    let nv=max(0.02,-dot(d,n));
    let vis=0.5/max(nl*sqrt(a1*a1+(1.0-a1*a1)*nv*nv)+nv*sqrt(a1*a1+(1.0-a1*a1)*nl*nl),1e-5);
    let gain=0.08+0.92*smoothstep(0.02,0.45,act);
    let raw=S.power.rgb*((g1*0.30+g2*0.09)*vis*nl*max(f,0.025)*gain);
    return h3(raw/(1.0+max(raw.r,max(raw.g,raw.b))/16.0));
  }
  let glint=(g1*GLITTER_CORE+g2*GLITTER_SHEEN)*nl*max(f,0.05)*(0.25+0.75*act);
  return h3(min(S.power.rgb*glint,vec3f(36.0)));
}
fn surfaceY(p:vec3f)->f32 {
  var lo=p.y; var hi=max(GLASS,p.y);
  var slo=-8.0*H; var shi=8.0*H;
  for(var i=0;i<4;i++) {
    let m=0.5*(lo+hi);
    let sm=sd(vec3f(p.x,m,p.z));
    let w=sm<0.0;
    lo=select(lo,m,w); slo=select(slo,sm,w);
    hi=select(m,hi,w); shi=select(sm,shi,w);
  }
  return mix(lo,hi,slo/(slo-shi));
}
var<private> tWater:f32;
var<private> tileBodyMask:u32;
fn trace(eye:vec3f,dir:vec3f,seed:f32)->Hit {
  ${fast?'var s0=vec3u(0u); var u=fract(seed+0.75487767);':'var s0=vec3u(0u); var s1=vec3u(0u); var s2=vec3u(0u); var s3=vec3u(0u);'}
  var o=eye;
  var d=dir;
  var thr=h3(1);
  var color=h3(0);
  var depth=1e4;
  var st=4u;
  var priAir=true;
  if(all(eye>vec3f(S.wall.x,0,0))&&all(eye<S.tank.xyz)&&slope(eye)>0.0) {st=4u|select(1u,2u,sd(eye)<0.0);}
  var alive=true;
  for(var i=0;i<13;i++) {
    alive=true;
    var ev=0u;
    var wn=vec3f(0,1,0);
    var wMul=h3(0);
    let place=st&3u;
    let first=(st&4u)!=0u;
    if(place==0u) {
      let e=boxIn(o,d);
      let w=paddle(o,d);
      var tb=-1.0;
      if(S.ambient.w>0.0) {tb=bodyMarchMask(o,d,select(60.0,e.w,e.w>=0.0),select(~0u,tileBodyMask,i==0));}
      if(tb>=0.0) {
        ev=8u|(hit<<9u); o+=d*tb;
        if(first) {depth=select(0.0,depth,depth<1e4)+tb;}
        alive=false;
      } else if(w.w>0.0&&(e.w<0.0||w.w<=e.w+1e-4)) {
        ev=16u; o+=d*w.w; wn=w.xyz;
        if(first) {depth=w.w;}
        alive=false;
      } else if(e.w<0.0) {
        ev=1u; wMul=thr;
        if(first) {if(d.y<0.0) {depth=select(0.0,depth,depth<1e4)-o.y/d.y;} else {depth=1e4;}}
        alive=false;
      } else {
        o+=d*e.w;
        if(first) {depth=e.w;}
        let c=-dot(d,e.xyz);
        let underSlope=slope(o)<0.0;
        let inGate=!underSlope&&gateIn(o);
        if(e.y==0.0&&o.y<GLASS) {
          let fMul=select(mix(1.70,0.72,c*c),1.70,underSlope||inGate);
          var w=min(fresnel(c,1.5)*fMul,select(0.12,0.04,e.x!=0.0));
          if(ultra()) {
            let dry=select(smoothstep(-0.015,0.015,sd(o+d*0.003)),1.0,underSlope||inGate);
            w=pane(c,dry,e.x!=0.0);
          }
          ev=3u; wn=select(reflect(d,e.xyz),e.xyz,underSlope||inGate); wMul=thr*hf(w);
          if(underSlope||inGate) {ev|=256u;}
          thr*=hf(1.0-w)*h3(0.985,0.996,0.992);
          if(ultra()&&first&&e.z!=0.0&&!underSlope&&!inGate&&sd(o)>0.25*H) {
            let film=moisture(o.xy,WET_SIZE.z+select(0u,WET_SIZE.y,e.z>0.0),WET_SIZE.y);
            if(film>0.01) {
              let fall=1.0-film;
              let p=o.xy+vec2f(0,fall*0.46);
              let streak=smoothstep(0.60,0.90,noise2(p*vec2f(36,2.5)));
              let q=p*vec2f(14,9)+vec2f(1.7*sin(5.1*p.y+1.8*p.x),sin(4.7*p.x));
              let id=hash4(vec4u(vec2u(q),13u,79u));
              let v=fract(q)-0.24-0.52*id.xy;
              let r=length(v);
              let size=0.04+0.10*id.w;
              let mask=(1.0-smoothstep(size*0.52,size,r))*smoothstep(0.52,0.98,id.z);
              let wet=film*(0.04+0.21*streak+mask);
              let spec=smoothstep(0.0,size,-v.y)*mask;
              color+=thr*hf(film*spec*0.24)*h3(S.power.rgb);
              thr*=hf(1.0-0.15*wet);
              d=normalize(d+vec3f(v*mask*film*0.24,0));
              if(mask>0.0) {priAir=false;}
            }
          }
          let a=rim(o);
          let width=0.008+0.90*S.front.w*depth;
          let k=1.0-smoothstep(width*0.45,width,a);
          if(k>0.0) {
            var glass=h3(0.24,0.44,0.40)*(hf(0.26)+hf(0.32)*skyColor(normalize(vec3f(d.x,0.45,d.z)),3.0));
            if(ultra()) {
              let bevel=normalize(e.xyz+vec3f(0,1,0));
              let glint=pow(max(0.0,dot(reflect(d,bevel),S.sun.xyz)),48.0);
              let top=1.0-smoothstep(width,2.0*width,GLASS-o.y);
              glass=mix(glass,h3(0.68,0.79,0.76)+h3(S.power.rgb)*hf(glint),hf(top))*hf(0.28+0.72*smoothstep(0.0,0.25,o.y));
            }
            color+=thr*hf(k*0.42)*glass;
            thr*=hf(1.0-0.42*k);
          }
        }
        if(underSlope) {
          ev|=16u|64u; wn=e.xyz;
          alive=false;
        } else if(inGate) {
          ev|=16u; wn=e.xyz;
          alive=false;
        } else if(max(thr.x,max(thr.y,thr.z))<hf(0.015)) {
          alive=false;
        } else if(sd(o+d*0.003)<0.0) {
          let r=refract(d,e.xyz,0.75);
          d=normalize(r);
          st=(st&~7u)|2u;
          o+=d*0.0015;
        } else {
          st=(st&~3u)|1u;
          o+=d*0.0015;
        }
      }
    } else {
      let inside=place==2u;
      let usePri=priAir&&!inside;
      priAir=false;
      let out=boxOut(o,d);
      let distEye=select(0.0,depth,depth<1e4);
      let t0=select(0.0,max(0.0,tWater-distEye-0.002),usePri);
      let water=crossingFrom(o,d,out.w,select(1.0,-1.0,inside),t0);
      if(inside&&water.x==0.0&&water.y==0.0) {st=(st&~3u)|1u;continue;}
      let wEnd=select(out.w,water.x,water.x>=0.0);
      let tb=panels(o,d,wEnd,bodyMarchMask(o,d,wEnd,select(~0u,tileBodyMask,usePri)));
      let end=select(out.w,tb,tb>=0.0);
      let t=select(water.x,-1.0,tb>=0.0);
      let len=select(end,t,t>=0.0);
      if(first) {depth=select(0.0,depth,depth<1e4)+len;}
      if(inside) {
        let primary=(st>>6u)<2u;
        let steps=select(4,clamp(i32(ceil(len*5.0)),5,14),primary);
        let dl=len/f32(steps);
        let bFreq=0.28/S.field.w;
        let top=surfaceY(o+d*(len*0.5));
        let mu=dot(d,vec3f(S.sun.x*0.75,sqrt(max(0.0,1.0-0.5625*(1.0-S.sun.y*S.sun.y))),S.sun.z*0.75));
        let pt=1.1936-0.88*mu;
        let ph=0.52+0.48*0.8064/(pt*sqrt(pt));
        let sig=waterSigma();
        let mrk=waterMurk();
        for(var k=0;k<steps;k++) {
          let x=o+d*dl*(f32(k)+seed);
          var b=density(x)*2.2e-6;
          if(ultra()) {
            b=min(80.0,b);
            if(primary&&b>0.006) {
              let drift=flow(x)+vec3f(0,0.22*PACE,0);
              let g=advect(x,drift,bFreq*0.65);
              let bandLimit=1.0-smoothstep(0.4,2.4,dl*bFreq);
              let cloud=clamp(0.76+0.36*g.x+bandLimit*(0.22*g.y+0.16*g.z),0.15,1.5);
              b*=mix(1.0,cloud*cloud,smoothstep(0.006,0.055,b));
            }
          } else if(primary&&b>0.012) {
            let bp=x*bFreq;
            let bg1=dot(sin(bp),cos(bp.yzx));
            let bp2=bp*2.5+vec3f(bg1*1.2);
            let bg2=dot(sin(bp2),cos(bp2.yzx));
            let g=clamp(0.48+0.32*bg1+0.26*bg2,0.08,1.32);
            b*=g*g*1.32;
          }
          let l=light(x);
          let sub=max(0.0,top-x.y);
          let att=exp(-(sig*0.75+0.08)*sub);
          let aAtt=att/(1.0+sub*0.20);
          let rim=1.0+1.20/(1.0+sub*1.3);
          let lMod=l*(0.85+0.15*min(l,2.2));
          let ext=sig+mrk+b*select(vec3f(1.05,0.98,0.95),vec3f(0.993),ultra());
          var source=S.power.rgb*(mrk*(0.29*ph*rim*lMod)*att+b*(0.22+0.78*l)*milk*0.215*mix(vec3f(1.0),att,0.5))
            +S.ambient.rgb*(mrk*0.075*aAtt+b*milk*0.185*mix(vec3f(1.0),aAtt,0.45));
          if(ultra()&&b>0.006) {
            let scatter=b*(1.0-exp(-b*0.6));
            source+=scatter*att*milk*(S.ambient.rgb*0.075+S.power.rgb*0.045);
          }
          let a=exp(-ext*dl);
          color+=thr*h3(source*(1.0-a)/ext);
          thr*=h3(a);
          if(b>0.0&&max(thr.x,max(thr.y,thr.z))<hf(0.001)) {thr=h3(0);alive=false;break;}
        }
      } else if(len>0.06) {
        let steps=3;
        let dl=len/f32(steps);
        let sy=fract(seed+0.381966);
        let fwd=0.68+0.55*pow(max(0.0,dot(d,S.sun.xyz)),3.0);
        for(var k=0;k<steps;k++) {
          let x=o+d*dl*(f32(k)+sy);
          let b0=density(x)*2.3e-6;
          if(b0>0.0020) {
            let gate=smoothstep(1.2*S.field.w,3.6*S.field.w,sd(x));
            let b=b0*gate;
            if(b>0.001) {
              let a=min(0.52,1.0-exp(-b*dl));
              color+=thr*hf(a*0.88/PI)*(h3(S.power.rgb)*hf(0.62*fwd)+h3(S.ambient.rgb)*hf(0.86));
              thr*=hf(1.0-a);
            }
          }
        }
      }
      if(!alive) {
      } else if(tb>=0.0) {
        if(hit<BODIES) {
          ev=8u|select(0u,32u,inside)|(hit<<9u); o+=d*tb;
        } else {
          ev=16u|select(128u,32u,inside); wn=gateFace(o,d,S.gates[hit-BODIES]); o+=d*tb;
        }
        alive=false;
      } else if(t<0.0) {
        o+=d*out.w;
        if(out.y<0.0) {
          var gc=ground(o);
          if(!inside) {gc=wetMark(o,d,-out.xyz,gc);}
          color+=thr*gc;
          alive=false;
        } else if(out.x<0.0&&o.y<PADDLE) {
          ev=16u|select(128u,32u,inside); wn=-out.xyz;
          alive=false;
        } else if((out.y>0.0||o.y>GLASS)&&!inside&&(S.ambient.w>0.0||(PADDLE>0.0&&out.x<0.0))) {
          st&=~3u;
          o+=d*0.003;
        } else {
          let open=(out.y>0.0||o.y>GLASS)&&!inside;
          if(!open&&o.y<GLASS) {
            let bw=0.008+0.90*S.front.w*min(depth,80.0);
            let k=1.0-smoothstep(bw*0.45,bw,rim(o));
            if(k>0.0) {
              color+=thr*hf(k*0.22)*h3(0.14,0.26,0.24);
              thr*=hf(1.0-0.22*k);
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
              ev=2u; d=normalize(e); wMul=thr*hf((1.0-f)*0.95);
              alive=false;
            }
          } else {
            let cb=dot(d,out.xyz);
            var f=select(min(select(0.12,0.04,out.x!=0.0),fresnel(cb,1.5)*mix(1.65,0.72,cb*cb)),0.0,open);
            if(ultra()&&!open) {
              let r=pane(cb,1.0,out.x!=0.0);
              f=r*smoothstep(0.08,0.15,r*f32(max(thr.x,max(thr.y,thr.z))));
            }
            if(open&&first) {if(d.y<0.0) {depth=select(0.0,depth,depth<1e4)-o.y/d.y;} else {depth=1e4;}}
            if(!open&&select(f32(max(thr.x,max(thr.y,thr.z)))*f>0.08,f>0.0,ultra())) {
              ev=3u; wn=d; wMul=thr*hf(1.0-f);
              thr*=hf(f);
              d=reflect(d,out.xyz);
              o+=d*0.003;
            } else {
              ev=1u; wMul=thr*hf(1.0-f);
              alive=false;
            }
          }
        }
      } else {
        o+=d*t;
        let nw=normal4(o);
        let n0=nw.xyz;
        let gn=nw.w;
        var fa=0.0;
        var q=max(0.0,density(o)*5.9e-5*sqrt(S.field.w*0.036)-0.10);
        if(ultra()) {q=min(40.0,q*1.25+0.08*smoothstep(0.0,0.2,q));}
        if(q>0.010) {
          var a=0.0;
          var grain=0.55;
          if(ultra()&&(st>>6u)<2u) {
            let u=flow(o);
            let crest=smoothstep(0.8,3.0,length(u)/PACE)*(1.0-smoothstep(0.1,0.95,n0.y));
            let scale=9.6*pow(0.036/S.field.w,0.22);
            let g=advect(o,u,scale);
            let fp=S.front.w*depth*scale/max(abs(dot(d,n0)),0.22);
            let fine=1.0-smoothstep(0.16,0.72,fp);
            let clump=smoothstep(-0.7,0.9,g.x+0.5*g.y+0.35*crest);
            let web=1.0-smoothstep(0.02,0.45+0.24*clump,abs(g.y+0.25*g.z*fine));
            let fill=1.0-exp(-q*0.65);
            grain=mix(0.5,clump,0.8)+fine*(web-0.35)*0.27;
            let pat=clamp(clump*(0.6+0.42*fill)+mix(0.32,web,fine)*0.52,0.0,1.0);
            a=min(0.96,(1.0-exp(-q*(0.38+1.72*pat)))*smoothstep(0.0,0.58,pat+0.3*fill));
          } else if((st>>6u)<2u) {
            let lc=foamLace(o,flow(o),0.25/S.field.w);
            let fill=clamp(log(1.0+q)*0.52,0.0,0.95);
            grain=lc.x*0.55+lc.y*0.45;
            let pat=mix(lc.y,grain,fill);
            let cut=smoothstep(0.38-fill*0.44,0.82-fill*0.42,pat);
            a=clamp((1.0-exp(-q*(0.52+0.96*cut)))*smoothstep(0.02,0.34,cut+fill*0.50),0.0,0.97);
          } else {
            a=clamp(1.0-exp(-q*0.75),0.0,0.94);
          }
          if(a>0.005) {
            fa=a;
            color+=thr*hf(a)*whiteness(n0,select(1.0,0.55,inside),grain);
            thr*=hf(1.0-a);
          }
        }
        let primary=(st>>6u)==0u;
        st=(st&~4u)+64u;
        if(max(thr.x,max(thr.y,thr.z))<hf(0.015)) {
          alive=false;
        } else {
          var nSurf=n0;
          var thin=0.0;
          var act=0.0;
          if(!inside&&primary) {
            let u=flow(o);
            let spd=length(u);
            let cd=contactDist(o);
            let flatM=smoothstep(0.55,0.85,n0.y)*(1.0-fa);
            let mw=max(0.011*PACE,0.85*S.front.w*depth);
            if(flatM>0.01&&cd<mw*1.6) {
              let td=(cd-0.9*mw)/(0.35*mw);
              let dark=exp(-td*td)*0.14*flatM;
              thr*=hf(1.0-dark);
              let br=(1.0-smoothstep(0.0,mw*0.65,cd))*flatM*MEN_STR*(0.15+0.85*max(0.0,dot(n0,S.sun.xyz)));
              if(br>0.005) {
                let mcol=skyColor(normalize(vec3f(d.x,0.6,d.z)),1.0)+h3(S.power.rgb)*hf(0.25);
                color+=thr*hf(br)*mcol;
                thr*=hf(1.0-br*0.35);
              }
            }
            act=smoothstep(0.32*PACE,1.8*PACE,spd)*smoothstep(0.015*PACE,0.10*PACE,cd)*(1.0-0.75*fa);
            if(ultra()) {
              act=max(act,0.18*smoothstep(0.14*PACE,0.54*PACE,spd)*smoothstep(0.01,0.1,cd)*(1.0-fa));
            }
            nSurf=ripple(o,n0,u,d,depth,act);
            thin=(1.0-smoothstep(1.10,1.90,gn))*smoothstep(0.30*PACE,1.5*PACE,spd);
            if(thin>0.01) {
              let bs=max(0.0,dot(d,S.sun.xyz));
              if(ultra()) {
                let bs2=bs*bs;
                let sa=thin*(bs2*(0.35+0.65*bs2))*0.068;
                if(sa>0.003) {
                  let sheetT=exp(-waterSigma()*(0.28-0.16*thin));
                  color+=thr*h3(sheetT*(S.power.rgb*0.58+S.ambient.rgb*0.22)*sa);
                  thr*=hf(1.0-sa);
                }
              } else {
                let sa=thin*bs*bs*SHEET_BACK;
                if(sa>0.003) {
                  color+=thr*hf(sa)*(h3(S.power.rgb)*hf(0.45)+h3(S.ambient.rgb)*hf(0.25));
                  thr*=hf(1.0-sa);
                }
              }
            }
          } else if(inside) {
            thin=1.0-smoothstep(1.10,1.90,gn);
          }
          let geoFace=select(n0,-n0,inside);
          var n=select(nSurf,-nSurf,inside);
          if(dot(n,d)>-0.02) {n=normalize(n-d*(dot(n,d)+0.02));}
          let eta=select(1.0/1.333,1.333,inside);
          let f=waterFresnel(-dot(d,n),inside,act);
          if(!inside&&primary) {
            let fp=S.front.w*depth/max(abs(dot(d,n0)),0.22);
            color+=thr*waterGlitter(o,n,n0,d,act,fp,f);
          }
          let e=refract(d,n,eta);
          var r=reflect(d,n);
          if(dot(r,geoFace)<0.02) {r=normalize(r+geoFace*(0.02-dot(r,geoFace)));}
          let h=S.field.w*mix(0.6,0.30,thin);
          if(f>0.995||dot(e,e)<0.1) {
            if(inside) {
              if(ultra()) {
                let thinLen=1.0-smoothstep(min(3.5*S.field.w,0.18),min(9.0*S.field.w,0.45),len);
                if(thin>0.14||thinLen>0.01||(st>>6u)>=3u) {
                  let esc=clamp(thin*0.85+thinLen*0.65+select(0.0,0.75,(st>>6u)>=3u),0.0,1.0);
                  let ed=normalize(mix(d,r,0.14));
                  ev=4u; wn=ed; wMul=thr*hf(esc*0.98);
                  thr*=hf(1.0-esc);
                }
              } else if(thin>0.14||len<0.26*PACE||(st>>6u)>=3u) {
                let esc=clamp(thin*0.80+select(0.0,0.55,len<0.24*PACE)+select(0.0,0.75,(st>>6u)>=3u),0.0,1.0);
                let ed=normalize(mix(d,r,0.28));
                ev=4u; wn=ed; wMul=thr*hf(esc*0.95);
                color+=thr*hf(esc*0.03)*h3(S.ambient.rgb);
                thr*=hf(1.0-esc);
              }
            }
            d=r;
            o+=geoFace*h;
          } else {
            let en=normalize(e);
            ${fast?`if((st>>6u)==1u) {
              let main=f<0.5;
              let w=select(1.0-f,f,main);
              if(f32(max(thr.x,max(thr.y,thr.z)))*w>0.025) {
                s0=packRay(select(o+geoFace*h,o-geoFace*h,!main),select(en,r,main),vec3f(thr)*(w*2.0),select(!inside,inside,main));
                st|=8u;
              }
              thr*=hf(1.0-w);
              if(main) {d=en;o-=geoFace*h;st=(st&~3u)|(3u-place);}
              else {d=r;o+=geoFace*h;}
            } else {
              u=fract(u+0.61803399);
              if(u>=f) {d=en;o-=geoFace*h;st=(st&~3u)|(3u-place);}
              else {d=r;o+=geoFace*h;}
            }`:`let main=f<0.5;
            let w=select(1.0-f,f,main);
            if(f32(max(thr.x,max(thr.y,thr.z)))*w>0.042&&((st>>3u)&7u)<4u) {
              s3=s2; s2=s1; s1=s0;
              s0=packRay(select(o+geoFace*h,o-geoFace*h,!main),select(en,r,main),vec3f(thr)*(w*2.0),select(!inside,inside,main));
              st+=8u;
            } else if(!inside&&main&&panels(o+geoFace*h,r,12.0,-1.0)<0.0) {
              ev=3u; wn=r; wMul=thr*hf(w);
            }
            thr*=hf(1.0-w);
            if(main) {d=en;o-=geoFace*h;st=(st&~3u)|(3u-place);}
            else {d=r;o+=geoFace*h;}`}
          }
        }
      }
    }
    if(i==12&&alive&&ev==0u&&max(thr.x,max(thr.y,thr.z))>=hf(0.015)) {
      ev=5u; wMul=thr;
    }
    if(ev!=0u) {
      let surfKind=(ev>>3u)&3u;
      var wm=ev&7u;
      if(surfKind!=0u) {
        let surfWet=(ev&32u)!=0u;
        let arg=(ev>>9u)&15u;
        var sn=wn;
        var bodyAo=1.0;
        if(surfKind==1u) {
          let normalAo=bodyNormal(arg,o);
          sn=normalAo.xyz;
          let bh=S.bodies[arg].center.w;
          let reach=select(vec2f(0.07,0.18),vec2f(0.025,0.09),S.bodies[arg].color.w<2.0);
          bodyAo=normalAo.w*clamp(0.35+0.65*bodySD(arg,o+sn*reach.x*bh)/(reach.x*bh),0.0,1.0)*clamp(0.4+0.6*bodySD(arg,o+sn*reach.y*bh)/(reach.y*bh),0.0,1.0);
        }
        var shVal=1.0;
        if(!surfWet&&(surfKind==1u||(GATES>0u&&dot(sn,S.sun.xyz)>0.0))) {
          shVal=shadow(o+sn*0.02);
        }
        var sc=h3(0);
        if(surfKind==1u) {
          sc=bodyShade(arg,o,sn,d,bodyAo,shVal,surfWet);
          if(!surfWet) {
            let f=0.04+0.96*pow(clamp(1.0+dot(d,sn),0.0,1.0),5.0);
            let gloss=S.bodies[arg].color.w==3.0;
            d=reflect(d,sn); wMul=thr*hf(mix(0.35,1.0,bodyAo)*f);
            wm=select(7u,6u,gloss);
          }
        } else {
          sc=panel(o,sn,(ev&64u)!=0u,surfWet,shVal);
        }
        if((ev&128u)!=0u) {sc=wetMark(o,d,sn,sc);}
        color+=thr*sc;
      }
      if(wm!=0u) {
        let wd=select(select(d,wn,wm==3u||wm==4u),reflect(d,wn),(ev&256u)!=0u);
        let wLod=select(select(select(select(0.0,0.35,wm==2u),0.25,wm==4u),0.4,wm==5u),1.5,wm==7u);
        let wSharp=select(select(select(select(300.0,240.0,wm==2u||wm==5u),320.0,wm==4u),900.0,wm==6u),90.0,wm==7u);
        color+=wMul*world(o,wd,wLod,wSharp);
      }
    }
    if(!alive||max(thr.x,max(thr.y,thr.z))<hf(0.015)) {
      ${fast?`if((st&8u)==0u) {break;}
      st&=~15u;
      let r=unpackRay(s0);
      o=r.o; d=r.d; thr=r.thr; st|=r.place;`:`if(((st>>3u)&7u)==0u) {break;}
      st=(st-8u)&~7u;
      let r=unpackRay(s0);
      o=r.o; d=r.d; thr=r.thr; st|=r.place;
      s0=s1; s1=s2; s2=s3;`}
    }
  }
  return Hit(color,depth);
}
`;
const fullscreen=`@vertex fn vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
  return vec4f(f32(i&1u)*4.0-1.0,f32(i>>1u)*4.0-1.0,0,1);
}`;
const mainTail=`
@group(1) @binding(6) var<storage,read> tileInfo:array<vec2u>;
@group(1) @binding(7) var outColor:texture_storage_2d<rgba16float,write>;
@group(1) @binding(8) var outDepth:texture_storage_2d<r32float,write>;
@compute @workgroup_size(8,8) fn wet(@builtin(global_invocation_id) gid:vec3u,@builtin(workgroup_id) wg:vec3u) {
  let px=gid.x; let py=gid.y;
  if(px>=u32(S.size.x)||py>=u32(S.size.y)) {return;}
  let p=vec2f(f32(px)+0.5,f32(py)+0.5);
  let uv=((p+vec2f(S.right.w,S.up.w))/S.size.xy*2.0-1.0)*vec2f(1,-1);
  let d=normalize(S.front.xyz+uv.x*S.right.xyz+uv.y*S.up.xyz);
  let nTx=(u32(S.size.x)+7u)>>3u;
  let info=tileInfo[wg.y*nTx+wg.x];
  if((info.x&0x80000000u)==0u&&(S.ambient.w<=0.0||(info.x&0x7fffffffu)==0u)) {
    let c=world(S.eye.xyz,d,0.0,300.0);
    textureStore(outColor,vec2i(i32(px),i32(py)),vec4f(min(vec3f(c),vec3f(60)),1));
    textureStore(outDepth,vec2i(i32(px),i32(py)),vec4f(select(1e4,-S.eye.y/d.y,d.y<0.0),0,0,0));
    return;
  }
  tileBodyMask=info.x&0x7fffffffu;
  tWater=bitcast<f32>(info.y);
  let q=fract(52.9829189*fract(dot(p,vec2f(0.06711056,0.00583715))))+fract(0.61803399*(S.frame%1024.0));
  let h=trace(S.eye.xyz,d,fract(q));
  textureStore(outColor,vec2i(i32(px),i32(py)),vec4f(min(vec3f(h.color),vec3f(60)),1));
  textureStore(outDepth,vec2i(i32(px),i32(py)),vec4f(h.depth,0,0,0));
}`;
export const main=makeShading(false)+mainTail;
export const mainFast=makeShading(true)+mainTail;
export const spray=`
@group(1) @binding(0) var<storage,read> drops:array<Drop>;
struct Visible {vertices:u32,count:u32,first:u32,base:u32,ids:array<u32>}
@group(1) @binding(1) var<storage,read> seen:Visible;
@group(1) @binding(2) var depthT:texture_2d<f32>;
struct V {@builtin(position) p:vec4f,@location(0) uv:vec2f,@location(1) @interpolate(flat) a:f32,@location(2) @interpolate(flat) lit:f32,@location(3) @interpolate(flat) info:vec4f,@location(4) @interpolate(flat) halfV:vec3f,@location(5) @interpolate(flat) dist:f32}
@vertex fn vs(@builtin(vertex_index) vertex:u32)->V {
  let j=vertex%3u;
  let i=vertex/3u;
  var v:V;
  v.p=vec4f(0,0,-1,1);
  let d=drops[seen.ids[i]];
  let dPos=dropPos(d);
  let dLife=dropLife(d);
  let c=S.proj*vec4f(dPos,1);
  if(c.w<0.05) {return v;}
  let air=d.kind<0.0;
  let ak=abs(d.kind);
  let baseK=select(ak,ak-128.0,!air&&ak>=128.0);
  let k=baseK-floor(baseK);
  let mist=air&&k<0.18;
  let sc=clamp(S.dx/0.02,1.0,2.0);
  let k2=k*k;
  let k3=k2*k;
  let r=select(
    mix(0.0022,0.0068,k3)*sc,
    select(mix(0.0024,0.0118,pow(max(0.0,(k-0.18)/0.82),2.2))*sc,mix(0.016,0.038,1.0-k/0.18)*sc,mist),
    air);
  let px=r*S.size.z/c.w;
  if(!air&&px*px*min(1.0,dLife*4.0)<0.014) {return v;}
  let w=select(max(px,0.68),select(max(px,1.35),max(px*1.7,2.5),mist),air);
  let corner=vec2f(f32(j&1u),f32(j>>1u))*4.0-1.0;
  let at=c.xy/c.w;
  var delta=corner*w;
  var stretch=1.0;
  if(ultra()&&air) {
    let cv=S.proj*vec4f(dropVel(d),0.0);
    let vPx=(cv.xy-at*cv.w)*S.size.xy*(0.0028/(c.w*PACE));
    let speed=length(vPx);
    let dir=vPx/max(speed,1e-5);
    stretch+=min(speed/w,select(1.8,0.55,mist));
    delta+=dir*(dot(dir,delta)*(stretch-1.0));
  }
  let off=delta+vec2f(-S.right.w,S.up.w);
  let dp=dPos-S.eye.xyz;
  let z=length(dp);
  v.p=vec4f(at+off/S.size.xy*2.0,0.0,1);
  v.dist=z;
  v.uv=corner;
  let cover=px*px/(w*w);
  let fade=min(1.0,dLife*3.2);
  v.a=cover*fade*select(0.58,select(0.36,0.090,mist),air);
  if(air) {
    let gap=min(dPos.xz-vec2f(S.wall.x,0),S.tank.xz-dPos.xz);
    v.a*=smoothstep(0.003,S.dx,min(gap.x,gap.y));
    if(ultra()) {
      let sizeFade=1.0-smoothstep(0.018,0.06,px/S.size.y);
      v.a*=sizeFade*smoothstep(0.15,1.2,z)*select(1.25,1.65,mist)/stretch;
    }
  }
  let vd=dp/z;
  let bs=max(0.0,dot(vd,S.sun.xyz));
  let back=bs*bs*bs;
  v.lit=(0.82+0.30*fract(k*37.3))*(0.82+0.44*back);
  let gleam=select(0.0,smoothstep(1.5,3.5,px),air);
  if(air&&!mist) {v.lit*=0.88+1.25*smoothstep(0.82,1.0,fract(k*83.7));}
  if(ultra()&&mist) {v.lit*=0.85+0.52*back/(1.15-bs);}
  v.info=vec4f(select(0.0,1.0,air),back,gleam,select(0.0,1.0,mist));
  v.halfV=normalize(S.sun.xyz-vd);
  return v;
}
@fragment fn fs(v:V)->@location(0) vec4f {
  let r=dot(v.uv,v.uv);
  if(r>1.0||v.dist>textureLoad(depthT,vec2i(v.p.xy),0).r+0.03) {discard;}
  let t=1.0-r;
  if(v.info.w>0.5) {
    let a=v.a*t*t*t;
    let c=0.90/PI*(S.power.rgb*0.78+S.ambient.rgb)*v.lit;
    return vec4f(c*a,a);
  }
  let z=sqrt(max(0.0,1.0-r));
  let n=v.uv.x*normalize(S.right.xyz)+v.uv.y*normalize(S.up.xyz)-z*S.front.xyz;
  let nl=max(0.0,dot(n,S.sun.xyz));
  let up=0.5+0.5*n.y;
  let air=v.info.x>0.5;
  let a=v.a*t*t;
  let sh=max(0.0,dot(n,v.halfV));
  let s2=sh*sh; let s4=s2*s2; let s16=s4*s4*s4*s4;
  let sp=s16*s16*v.info.z;
  let c=0.86/PI*(S.power.rgb*(select(0.32+0.64*nl,0.90+0.62*nl+0.52*v.info.y,air))+S.ambient.rgb*select(0.46+0.54*up,1.2,air))*v.lit+S.power.rgb*(2.6*sp);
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
  if(S.wall.w>0.5) {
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
    let total=min(old.a,96.0)+w;
    return vec4f(mix(old.rgb,raw/w,w/total),total);
  }
  var sum=vec4f(0); var sq=vec3f(0); var mass=0.0;
  for(var y=-1;y<=1;y++) {for(var x=-1;x<=1;x++) {
    let n=clamp(c+vec2i(x,y),vec2i(0),top);
    let t=textureLoad(now,n,0);
    let v=squash(t.rgb);
    let e=vec2f(c+vec2i(x,y))+0.5+j-q;
    let g=exp(-1.7*dot(e,e));
    sum+=vec4f(v,1.0-t.a)*g; sq+=v*v*g; mass+=g;
  }}
  let o=(floor(q-j)+0.5+j-q)*ratio;
  let near=exp(-1.9*dot(o,o))+1e-5;
  let mean=sum.rgb/mass;
  let dev=sqrt(max(vec3f(0),sq/mass-mean*mean));
  let r=(uv*2.0-1.0)*vec2f(1,-1);
  let d=normalize(S.front.xyz+r.x*S.right.xyz+r.y*S.up.xyz);
  var x=S.eye.xyz+d*min(textureLoad(depthT,c,0).r,500.0);
  let inside=all(x>vec3f(S.wall.x,0,0)+0.01)&&all(x<S.tank.xyz-0.01);
  if(S.size.w!=0.0&&inside) {x-=flow(x)*S.size.w;}
  let e=S.last*vec4f(x,1);
  let at=e.xy/e.w*vec2f(0.5,-0.5)+0.5;
  if(e.w<=0.0||any(at<vec2f(0))||any(at>vec2f(1))||S.eye.w<0.5) {return vec4f(expand(mean),0.05);}
  let prev=textureSampleLevel(before,samp,at,0.0);
  let old=squash(max(prev.rgb,vec3f(0)));
  let held=clamp(old,mean-1.25*dev,mean+1.25*dev);
  let fresh=clamp(0.24*near,0.05,0.2);
  let spray=select(min(1.0,6.0*sum.a/mass),0.0,inside);
  let weight=max(fresh,0.85*max(spray,1.0-prev.a/0.05));
  return vec4f(expand(mix(held,mean,weight)),0.05*(1.0-spray));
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
  return vec4f(c/16.0*0.46,1);
}`;
export const show=`
@group(0) @binding(0) var src:texture_2d<f32>;
@group(0) @binding(1) var samp:sampler;
@group(0) @binding(2) var glare:texture_2d<f32>;
struct Show {size:vec2f,exposure:f32,fade:f32,ultra:f32}
@group(0) @binding(3) var<uniform> U:Show;
${fullscreen}
fn toSrgb(c:vec3f)->vec3f {
  return select(1.055*pow(c,vec3f(1.0/2.4))-0.055,12.92*c,c<vec3f(0.0031308));
}
fn film(x:vec3f)->vec3f {
  let l0=dot(x,vec3f(0.2126,0.7152,0.0722));
  var c=max(vec3f(0),x)*(l0/(l0+0.011));
  c=0.18*pow(max(c,vec3f(1e-6))/0.18,vec3f(1.21));
  let l=dot(c,vec3f(0.2126,0.7152,0.0722));
  c=max(vec3f(0),l+1.07*(c-l));
  let peak=max(c.r,max(c.g,c.b));
  let start=0.72;
  if(peak>start) {
    let d=1.0-start;
    let next=1.0-d*d/(peak+d-start);
    c*=next/peak;
    c=mix(c,vec3f(next),1.0-1.0/(0.20*(peak-next)+1.0));
  }
  return toSrgb(c);
}
fn filmUltra(x:vec3f)->vec3f {
  let w=vec3f(0.2126,0.7152,0.0722);
  let raw=max(vec3f(0),x);
  let l0=dot(raw,w);
  if(l0<=1e-6) {return vec3f(0);}
  let l1=l0*(l0/(l0+0.008));
  let l2=0.18*pow(l1/0.18,1.12);
  var c=max(vec3f(0),l2+1.06*(raw*(l2/l0)-l2));
  let peak=max(c.r,max(c.g,c.b));
  let start=0.48;
  if(peak>start) {
    let d=1.0-start;
    let next=1.0-d*d/(peak+d-start);
    c*=next/peak;
    c=mix(c,vec3f(next),1.0-1.0/(0.24*(peak-next)+1.0));
  }
  return toSrgb(clamp(c,vec3f(0),vec3f(1)));
}
@fragment fn fs(@builtin(position) p:vec4f)->@location(0) vec4f {
  let uv=p.xy/U.size;
  let n=vec2f(textureDimensions(src));
  let e=0.75/n;
  let c=max(textureSampleLevel(src,samp,uv,0.0).rgb,vec3f(0));
  let c0=textureSampleLevel(src,samp,uv+vec2f(e.x,0),0.0).rgb;
  let c1=textureSampleLevel(src,samp,uv-vec2f(e.x,0),0.0).rgb;
  let c2=textureSampleLevel(src,samp,uv+vec2f(0,e.y),0.0).rgb;
  let c3=textureSampleLevel(src,samp,uv-vec2f(0,e.y),0.0).rgb;
  let gl=max(textureSampleLevel(glare,samp,uv,0.0).rgb,vec3f(0))/1.833;
  let lumG=dot(gl,vec3f(0.2126,0.7152,0.0722));
  if(U.ultra>0.5) {
    let w=vec3f(0.2126,0.7152,0.0722);
    let lc=dot(c,w);
    let tc=lc/(1.0+lc);
    let l0=max(0.0,dot(c0,w)); let l1=max(0.0,dot(c1,w)); let l2=max(0.0,dot(c2,w)); let l3=max(0.0,dot(c3,w));
    let ts=(l0/(1.0+l0)+l1/(1.0+l1)+l2/(1.0+l2)+l3/(1.0+l3))*0.25;
    let delta=clamp((tc-ts)*0.38,-0.08*tc,0.12*(1.0-tc));
    var x=c*clamp((tc+delta)/max(tc,1e-5),0.78,1.25);
    let knee=max(0.0,lumG-1.55);
    let bloomW=knee*knee/(knee+0.65)/max(lumG,1e-4);
    x=mix(x,gl,0.004)+gl*bloomW*0.085;
    let o=filmUltra(x*U.exposure*U.fade);
    let g0=fract(52.9829189*fract(dot(p.xy,vec2f(0.06711056,0.00583715))));
    let g1=fract(52.9829189*fract(dot(p.xy,vec2f(0.03171039,0.08914317))));
    return vec4f(o+(g0-g1)/255.0,1);
  }
  let s=(c0+c1+c2+c3)*0.25;
  let k=1.0/(1.0+max(c.r,max(c.g,c.b)));
  var x=max(vec3f(0),c+(c-s)*0.45*k);
  let knee=max(0.0,lumG-1.05);
  let bloomW=knee*knee/(knee+0.55)/max(lumG,1e-4);
  x=mix(x,gl,0.008)+gl*bloomW*0.095;
  let o=film(x*U.exposure*U.fade);
  let g=fract(52.9829189*fract(dot(p.xy,vec2f(0.06711056,0.00583715))))-0.5;
  return vec4f(o+g/255.0,1);
}`;
