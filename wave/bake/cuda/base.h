#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_fp16.h>
#define FN __host__ __device__ inline
#define GPU __device__ inline
#else
#define FN inline
#define GPU inline
#endif

using uint=unsigned;
struct f2 {float x,y;};
struct alignas(16) f3 {
    float x,y,z;
    f3()=default;
    FN f3(float a):x(a),y(a),z(a) {}
    FN f3(float a,float b,float c):x(a),y(b),z(c) {}
    FN float& operator[](int i) {return (&x)[i];}
    FN float operator[](int i) const {return (&x)[i];}
};
struct alignas(16) i3 {
    int x,y,z;
    i3()=default;
    FN i3(int a):x(a),y(a),z(a) {}
    FN i3(int a,int b,int c):x(a),y(b),z(c) {}
    FN int& operator[](int i) {return (&x)[i];}
    FN int operator[](int i) const {return (&x)[i];}
};
struct alignas(16) u3 {
    uint x,y,z;
    u3()=default;
    FN u3(uint a,uint b,uint c):x(a),y(b),z(c) {}
    FN uint& operator[](int i) {return (&x)[i];}
    FN uint operator[](int i) const {return (&x)[i];}
};
struct alignas(16) f4 {
    float x,y,z,w;
    f4()=default;
    FN f4(float a):x(a),y(a),z(a),w(a) {}
    FN f4(float a,float b,float c,float d):x(a),y(b),z(c),w(d) {}
    FN f4(f3 v,float d):x(v.x),y(v.y),z(v.z),w(d) {}
    FN f3 xyz() const {return {x,y,z};}
    FN void xyz(f3 v) {x=v.x;y=v.y;z=v.z;}
};
struct alignas(16) i4 {int x,y,z,w;};
struct alignas(16) u4 {uint x,y,z,w;};
struct alignas(8) h4 {uint16_t x,y,z,w;};

FN f3 operator+(f3 a,f3 b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
FN f3 operator-(f3 a,f3 b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
FN f3 operator*(f3 a,f3 b) {return {a.x*b.x,a.y*b.y,a.z*b.z};}
FN f3 operator/(f3 a,f3 b) {return {a.x/b.x,a.y/b.y,a.z/b.z};}
FN f3 operator*(f3 a,float b) {return {a.x*b,a.y*b,a.z*b};}
FN f3 operator*(float a,f3 b) {return b*a;}
FN f3 operator/(f3 a,float b) {return {a.x/b,a.y/b,a.z/b};}
FN f3 operator-(f3 a) {return {-a.x,-a.y,-a.z};}
FN f3& operator+=(f3& a,f3 b) {return a=a+b;}
FN f3& operator-=(f3& a,f3 b) {return a=a-b;}
FN f3& operator*=(f3& a,float b) {return a=a*b;}
FN f3& operator/=(f3& a,float b) {return a=a/b;}
FN f4 operator+(f4 a,f4 b) {return {a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w};}
FN f4 operator*(f4 a,float b) {return {a.x*b,a.y*b,a.z*b,a.w*b};}
FN f4& operator+=(f4& a,f4 b) {return a=a+b;}
FN i3 operator+(i3 a,i3 b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
FN i3 operator-(i3 a,i3 b) {return {a.x-b.x,a.y-b.y,a.z-b.z};}
FN i3 operator*(i3 a,int b) {return {a.x*b,a.y*b,a.z*b};}
FN i3 operator>>(i3 a,int b) {return {a.x>>b,a.y>>b,a.z>>b};}
FN f3 toF(i3 a) {return {float(a.x),float(a.y),float(a.z)};}
FN f3 toF(u3 a) {return {float(a.x),float(a.y),float(a.z)};}
FN i3 toI(f3 a) {return {int(a.x),int(a.y),int(a.z)};}
FN i3 toI(u3 a) {return {int(a.x),int(a.y),int(a.z)};}

FN int lower(int a,int b) {return a<b?a:b;}
FN int upper(int a,int b) {return a>b?a:b;}
FN int clamp(int x,int a,int b) {return lower(upper(x,a),b);}
FN i3 clamp(i3 x,i3 a,i3 b) {return {clamp(x.x,a.x,b.x),clamp(x.y,a.y,b.y),clamp(x.z,a.z,b.z)};}
FN float lower(float a,float b) {return fminf(a,b);}
FN float upper(float a,float b) {return fmaxf(a,b);}
FN float clamp(float x,float a,float b) {return fminf(fmaxf(x,a),b);}
FN float saturate(float x) {return clamp(x,0.f,1.f);}
FN float mix(float a,float b,float t) {return a+(b-a)*t;}
FN float smoothstep(float a,float b,float x) {float t=saturate((x-a)/(b-a));return t*t*(3-2*t);}
FN f3 lower(f3 a,f3 b) {return {lower(a.x,b.x),lower(a.y,b.y),lower(a.z,b.z)};}
FN f3 upper(f3 a,f3 b) {return {upper(a.x,b.x),upper(a.y,b.y),upper(a.z,b.z)};}
FN f3 clamp(f3 x,f3 a,f3 b) {return lower(upper(x,a),b);}
FN f3 mix(f3 a,f3 b,float t) {return a+(b-a)*t;}
FN f3 mix(f3 a,f3 b,f3 t) {return a+(b-a)*t;}
FN f3 floor(f3 a) {return {floorf(a.x),floorf(a.y),floorf(a.z)};}
FN f3 ceil(f3 a) {return {ceilf(a.x),ceilf(a.y),ceilf(a.z)};}
FN f3 rint(f3 a) {return {rintf(a.x),rintf(a.y),rintf(a.z)};}
FN float least(f3 a) {return lower(lower(a.x,a.y),a.z);}
FN float most(f3 a) {return upper(upper(a.x,a.y),a.z);}
FN int least(i3 a) {return lower(lower(a.x,a.y),a.z);}
FN int most(i3 a) {return upper(upper(a.x,a.y),a.z);}
FN float dot(f3 a,f3 b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
FN float dot(f4 a,f4 b) {return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;}
FN f3 cross(f3 a,f3 b) {return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
FN float length(f3 a) {return sqrtf(dot(a,a));}
FN f3 normalize(f3 a) {return a*(1/length(a));}
FN f4 normalize(f4 a) {return a*(1/sqrtf(dot(a,a)));}

struct m3 {
    f3 c[3];
    m3()=default;
    FN m3(f3 a,f3 b,f3 d):c{a,b,d} {}
    FN f3& operator[](int i) {return c[i];}
    FN f3 operator[](int i) const {return c[i];}
};
FN m3 diagonal(float a) {return {{a,0,0},{0,a,0},{0,0,a}};}
FN f3 operator*(const m3& a,f3 b) {return a.c[0]*b.x+a.c[1]*b.y+a.c[2]*b.z;}
FN m3 operator*(const m3& a,const m3& b) {return {a*b.c[0],a*b.c[1],a*b.c[2]};}
FN m3 operator*(const m3& a,float b) {return {a.c[0]*b,a.c[1]*b,a.c[2]*b};}
FN m3 operator*(float a,const m3& b) {return b*a;}
FN m3 operator+(const m3& a,const m3& b) {return {a.c[0]+b.c[0],a.c[1]+b.c[1],a.c[2]+b.c[2]};}
FN m3 operator-(const m3& a,const m3& b) {return {a.c[0]-b.c[0],a.c[1]-b.c[1],a.c[2]-b.c[2]};}
FN m3 transpose(const m3& a) {return {{a.c[0].x,a.c[1].x,a.c[2].x},{a.c[0].y,a.c[1].y,a.c[2].y},{a.c[0].z,a.c[1].z,a.c[2].z}};}
FN m3 inverse(const m3& a) {
    f3 x=cross(a.c[1],a.c[2]),y=cross(a.c[2],a.c[0]),z=cross(a.c[0],a.c[1]);
    return transpose(m3(x,y,z))*(1/dot(a.c[0],x));
}

FN uint16_t toHalf(float x) {
#ifdef __CUDACC__
    __half h=__float2half_rn(x);
#else
    _Float16 h=x;
#endif
    uint16_t r;memcpy(&r,&h,2);return r;
}
FN float full(uint16_t x) {
#ifdef __CUDACC__
    __half h;memcpy(&h,&x,2);return __half2float(h);
#else
    _Float16 h;memcpy(&h,&x,2);return h;
#endif
}
FN uint pair(float a,float b) {return toHalf(a)|uint(toHalf(b))<<16;}
FN float first(uint v) {return full(uint16_t(v));}
FN float second(uint v) {return full(uint16_t(v>>16));}

GPU int add(int* p,int v) {
#ifdef __CUDACC__
    return atomicAdd(p,v);
#else
    return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);
#endif
}
GPU uint add(uint* p,uint v) {
#ifdef __CUDACC__
    return atomicAdd(p,v);
#else
    return __atomic_fetch_add(p,v,__ATOMIC_RELAXED);
#endif
}
GPU void add(float* p,float v) {
#ifdef __CUDACC__
    atomicAdd(p,v);
#else
    float old,sum;
    __atomic_load(p,&old,__ATOMIC_RELAXED);
    do sum=old+v; while(!__atomic_compare_exchange(p,&old,&sum,true,__ATOMIC_RELAXED,__ATOMIC_RELAXED));
#endif
}

constexpr uint flowLanes=32;
struct Params {
    u3 cells,blocks,lo,hi;
    uint water,jelly,seed;
    float cfl,gravity,flip,relax;
    float dt,dx,rho;
    float mu,lambda,support,calm;
    u3 field;
    float fine,pad,padV;
    float rampX,rampS,fastest;
    uint gates;
    u4 packs;
    float pack,shove,own,pace;
    uint ball;
    f4 gate[3],lake[3];
};
struct alignas(16) Water {uint x,y,z;float J;};
struct alignas(16) Motion {float vx,vy,vz;uint c[5];};
struct Jelly {f4 x,v;m3 C;f4 rest,turn;};
struct Tie {f4 at,gap;m3 inv;u4 grid;};
struct Birth {f4 pos,vel;};
struct Ball {f4 center,v,spin,turn;float radius,scale,mass;uint first;};
struct Rigid {f4 anchor,center,v,spin,part;};
struct alignas(16) Job {uint start,end,block,pad;};
struct alignas(16) Node {int x,y,z,m,fx,fy,fz,pad;};
struct Speed {f4 v,dv;};
struct View {f4 eye,right,up,front;uint w,h;};
static_assert(sizeof(Water)==16&&sizeof(Motion)==32&&sizeof(Jelly)==112&&sizeof(Tie)==96&&sizeof(Birth)==32);
static_assert(sizeof(Ball)==80&&sizeof(Rigid)==80&&sizeof(Node)==32&&sizeof(Speed)==32&&sizeof(View)==80&&sizeof(m3)==48);

constexpr float unit=67108864.f,fixedPos=2097152.f,sumUnit=65536.f;
constexpr int S=10,margin=3,S3=S*S*S;

FN f3 position(const Water& w) {return f3(float(w.x&0x7fffffffu),float(w.y),float(w.z))/fixedPos;}
FN uint blockId(i3 b,const Params& p) {return b.x+p.blocks.x*(b.y+p.blocks.y*b.z);}
FN uint cellId(i3 n,const Params& p) {return blockId(n>>2,p)*64+(n.x&3)+4*((n.y&3)+4*(n.z&3));}
FN m3 weights(f3 d) {return {.5f*(.5f-d)*(.5f-d),.75f-d*d,.5f*(.5f+d)*(.5f+d)};}
FN float tilt(const Params& p) {return 1/sqrtf(1+p.rampS*p.rampS);}
FN f3 rampNormal(const Params& p) {return f3(-p.rampS,1,0)*tilt(p);}
FN float rampDistance(f3 x,const Params& p) {return (x.y-float(p.lo.y)-p.rampS*(x.x-p.rampX))*tilt(p);}
FN f3 inward(f3 x,float gap,const Params& p) {
    x=clamp(x,f3(p.pad,float(p.lo.y),float(p.lo.z))+gap,toF(p.hi)-gap);
    float d=rampDistance(x,p)-gap;
    if(d<0) x-=d*rampNormal(p);
    for(uint i=0;i<p.gates;i++) {
        f4 g=p.gate[i];
        f3 e=f3(x.x-g.x,g.y-x.x,g.z-x.y)+gap;
        if(g.z<=float(p.lo.y)||least(e)<=0) continue;
        if(e.z<lower(e.x,e.y)) x.y+=e.z;
        else x.x+=e.x<e.y?-e.x:e.y;
    }
    return x;
}
FN f2 sides(f3 x,const Params& p) {
    f2 s={p.pad,float(p.hi.x)};
    for(uint i=0;i<p.gates;i++) {
        f4 g=p.gate[i];
        if(x.y>=g.z) continue;
        if(x.x>.5f*(g.x+g.y)) s.x=upper(s.x,g.y);
        else s.y=lower(s.y,g.x);
    }
    return s;
}
FN uint hash(uint v) {
    v=v*747796405u+2891336453u;
    v=((v>>((v>>28u)+4u))^v)*277803737u;
    return (v>>22u)^v;
}
FN f3 random(uint i) {
    uint a=hash(i),b=hash(a),c=hash(b);
    return f3(float(a),float(b),float(c))/4294967296.f;
}
FN void packC(const m3& C,float rho,Motion& m) {
    m.c[0]=pair(C[0].x,C[0].y);
    m.c[1]=pair(C[0].z,C[1].x);
    m.c[2]=pair(C[1].y,C[1].z);
    m.c[3]=pair(C[2].x,C[2].y);
    m.c[4]=pair(C[2].z,rho);
}
FN m3 unpackC(const Motion& m) {
    return {{first(m.c[0]),second(m.c[0]),first(m.c[1])},{second(m.c[1]),first(m.c[2]),second(m.c[2])},{first(m.c[3]),second(m.c[3]),first(m.c[4])}};
}
FN float density(const Motion& m) {return second(m.c[4]);}
FN f3 velocity(const Motion& m) {return {m.vx,m.vy,m.vz};}
FN m3 turned(f4 q) {
    f3 v=q.xyz(),a=v*q.w,b=v*f3(q.y,q.z,q.x),s=v*v;
    return {{1-2*(s.y+s.z),2*(b.x+a.z),2*(b.z-a.y)},{2*(b.x-a.z),1-2*(s.x+s.z),2*(b.y+a.x)},{2*(b.z+a.y),2*(b.y-a.x),1-2*(s.x+s.y)}};
}
FN uint knotAt(const Tie& t,f3& d) {
    f3 b=floor(t.at.xyz()+.5f);
    d=t.at.xyz()-b;
    return t.grid.x+uint(b.x)-1+t.grid.y*(uint(b.y)-1+t.grid.z*(uint(b.z)-1));
}
FN uint packAt(f3 x,const Params& p,m3& W,m3& G) {
    f3 g=x*p.pack+1.5f,b=floor(g+.5f),d=g-b;
    W=weights(d);
    G={d-.5f,-2.f*d,d+.5f};
    return p.packs.w*(uint(b.x)-1+p.packs.x*(uint(b.y)-1+p.packs.y*(uint(b.z)-1)));
}
FN uint packStep(uint c,const Params& p) {return p.packs.w*(c%3+p.packs.x*(c/3%3+p.packs.y*(c/9)));}
FN f3 slope(uint c,const m3& W,const m3& G) {
    uint x=c%3,y=c/3%3,z=c/9;
    return {G[x].x*W[y].y*W[z].z,W[x].x*G[y].y*W[z].z,W[x].x*W[y].y*G[z].z};
}
FN uint fieldId(i3 c,const Params& p) {return c.x+p.field.x*(c.y+p.field.y*c.z);}
FN i3 fieldCell(uint i,const Params& p) {return {int(i%p.field.x),int(i/p.field.x%p.field.y),int(i/(p.field.x*p.field.y))};}
FN float sampleField(const float* phi,f3 x,const Params& p) {
    x=clamp(x,f3(0),toF(p.field)-1.01f);
    i3 b=toI(x);
    f3 f=x-toF(b);
    float s=0;
    for(int k=0;k<8;k++) {
        i3 o={k&1,k>>1&1,k>>2};
        s+=(o.x?f.x:1-f.x)*(o.y?f.y:1-f.y)*(o.z?f.z:1-f.z)*phi[fieldId(b+o,p)];
    }
    return s;
}
