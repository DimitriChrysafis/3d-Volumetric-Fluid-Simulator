#pragma once
#include <metal_stdlib>
#include "shared.h"
using namespace metal;

constant float unit=67108864.f;
constant float fixedPos=2097152.f;
constant int S=10;
constant int margin=3;
constant int S3=S*S*S;
struct Node { atomic_int x,y,z,m,fx,fy,fz,pad; };
struct Speed { float4 v,dv; };

inline float3 position(device const Water& w){return float3(w.x&0x7fffffffu,w.y,w.z)/fixedPos;}
inline float3 position(uint4 w){return float3(w.x&0x7fffffffu,w.y,w.z)/fixedPos;}
inline uint blockId(int3 b,constant Params& p){return b.x+p.blocks.x*(b.y+p.blocks.y*b.z);}
inline uint cellId(int3 n,constant Params& p){
    int3 l=n&3;
    return blockId(n>>2,p)*64+l.x+4*(l.y+4*l.z);
}
inline float3x3 weights(float3 d){
    return float3x3(.5f*(.5f-d)*(.5f-d),.75f-d*d,.5f*(.5f+d)*(.5f+d));
}
inline float3 rampNormal(constant Params& p){return float3(-p.rampS,1.f,0)*rsqrt(1.f+p.rampS*p.rampS);}
inline float rampDistance(float3 x,constant Params& p){
    return (x.y-float(p.lo.y)-p.rampS*(x.x-p.rampX))*rsqrt(1.f+p.rampS*p.rampS);
}
inline float3 inward(float3 x,float gap,constant Params& p){
    x=clamp(x,float3(p.pad,p.lo.y,p.lo.z)+gap,float3(p.hi)-gap);
    float d=rampDistance(x,p)-gap;
    if(d<0) x-=d*rampNormal(p);
    for(uint i=0;i<p.gates;i++){
        float4 g=p.gate[i];
        float3 e=float3(x.x-g.x,g.y-x.x,g.z-x.y)+gap;
        if(g.z<=float(p.lo.y)||any(e<=0)) continue;
        if(e.z<min(e.x,e.y)) x.y+=e.z;
        else x.x+=e.x<e.y?-e.x:e.y;
    }
    return x;
}
inline float2 sides(float3 x,constant Params& p){
    float2 s=float2(p.pad,p.hi.x);
    for(uint i=0;i<p.gates;i++){
        float4 g=p.gate[i];
        if(x.y>=g.z) continue;
        if(x.x>.5f*(g.x+g.y)) s.x=max(s.x,g.y);
        else s.y=min(s.y,g.x);
    }
    return s;
}
inline uint hash(uint v){
    v=v*747796405u+2891336453u;
    v=((v>>((v>>28u)+4u))^v)*277803737u;
    return (v>>22u)^v;
}
inline float3 random(uint i){
    uint a=hash(i),b=hash(a),c=hash(b);
    return float3(a,b,c)/4294967296.f;
}
inline void packC(float3x3 C,float rho,device Motion& m,device uint4& affine){
    affine=uint4(as_type<uint>(half2(C[0].xy)),as_type<uint>(half2(half(C[0].z),half(C[1].x))),
                 as_type<uint>(half2(C[1].yz)),as_type<uint>(half2(C[2].xy)));
    m.c4=as_type<uint>(half2(half(C[2].z),half(rho)));
}
inline float3x3 unpackC(uint c4,uint4 affine){
    float2 a=float2(as_type<half2>(affine.x)),b=float2(as_type<half2>(affine.y));
    float2 c=float2(as_type<half2>(affine.z)),d=float2(as_type<half2>(affine.w));
    return float3x3(float3(a,b.x),float3(b.y,c),float3(d,as_type<half2>(c4).x));
}
