#pragma once
#include <simd/simd.h>
enum {flowLanes=32,maxJob=1536};
struct Params {
    simd_uint3 cells;
    simd_uint3 blocks;
    simd_uint3 lo;
    simd_uint3 hi;
    unsigned water,jelly,seed;
    float cfl,gravity,flip,relax;
    float dt,dx,rho;
    float mu,lambda,support,calm;
    simd_uint3 field;
    float fine,pad,padV;
    float rampX,rampS,fastest;
    unsigned gates;
    simd_uint4 packs;
    float pack,shove,own,pace;
    unsigned ball;
    simd_float4 gate[3],lake[3];
};
struct Water {
    unsigned x,y,z;
    float J;
};
struct Motion {
    float vx,vy,vz;
    unsigned c4;
};
struct Jelly {
    simd_float4 x;
    simd_float4 v;
    simd_float3x3 C;
    simd_float4 rest,turn;
};
struct Tie {
    simd_float4 at,gap;
    simd_float3x3 inv;
    simd_uint4 grid;
};
struct Birth {
    simd_float4 pos;
    simd_float4 vel;
};
struct Ball {
    simd_float4 center,v,spin,turn;
    float radius,scale,mass;
    unsigned first;
};
struct Rigid {
    simd_float4 anchor,center,v,spin,part;
};
