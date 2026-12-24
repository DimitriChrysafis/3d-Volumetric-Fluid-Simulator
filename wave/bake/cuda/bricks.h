#pragma once
#include "base.h"
#include "field.h"

struct PickBricks {
    Params p;const float* src;uint* count;uint* ids;signed char* sign;
    static constexpr uint lanes=512;
    struct Local {int near,sum;};
    template<class L> GPU void operator()(uint g,Local& t,L each) const {
        u3 n(p.field.x/8,p.field.y/8,p.field.z/8);
        i3 b(int(g%n.x)*8,int(g/n.x%n.y)*8,int(g/(n.x*n.y))*8);
        each([&](uint j){if(!j) {t.near=0;t.sum=0;}});
        each([&](uint j){
            i3 l(int(j&7),int(j>>3&7),int(j>>6));
            float a=src[fieldId(b+l,p)];
            if(fabsf(a)*1000.f<2600.f) add(&t.near,1);
            add(&t.sum,a<0?-1:1);
        });
        each([&](uint j){
            if(j) return;
            bool near=t.near>0;
            sign[g]=near?0:t.sum<0?-1:1;
            if(near) ids[add(count,1u)]=g;
        });
    }
};

struct Dct {
    Params p;const float* src;const uint* ids;int16_t* out;float step;
    static constexpr uint lanes=512;
    struct Local {float a[2][512];};
    template<class L> GPU void operator()(uint g,Local& t,L each) const {
        u3 n(p.field.x/8,p.field.y/8,p.field.z/8);
        uint id=ids[g];
        i3 b(int(id%n.x)*8,int(id/n.x%n.y)*8,int(id/(n.x*n.y))*8);
        each([&](uint j){
            i3 l(int(j&7),int(j>>3&7),int(j>>6));
            t.a[0][j]=clamp(src[fieldId(b+l,p)],-8.f,8.f);
        });
        for(int k=0;k<3;k++) each([&](uint j){
            int stride=k==0?1:k==1?8:64;
            int u=k==0?int(j&7):k==1?int(j>>3&7):int(j>>6);
            float s=0;
            for(int x=0;x<8;x++) s+=t.a[k&1][int(j)+(x-u)*stride]*cosf(3.14159265358979323846f/8.f*(float(x)+.5f)*float(u));
            s*=u==0?.35355339f:.5f;
            if(k<2) t.a[(k&1)^1][j]=s;
            else out[size_t(g)*512+j]=int16_t(clamp(rintf(s/step),-32767.f,32767.f));
        });
    }
};

struct ReduceFlow {
    const i4* sum;i4* low;
    GPU void operator()(uint i) const {
        i4 v{0,0,0,0};
        size_t o=size_t(i)*flowLanes;
        for(uint k=0;k<flowLanes;k++) {
            i4 s=sum[o+k];
            v.x+=s.x;v.y+=s.y;v.z+=s.z;v.w+=s.w;
        }
        low[i]=v;
    }
};

struct Coarse {
    Params p;const Water* w;const Motion* m;Sum* sum;
    GPU void operator()(uint i) const {
        if(density(m[i])<.13f) return;
        i3 n=toI(p.field)>>3;
        f3 x=position(w[i])*p.fine/8.f-.5f;
        i3 b=toI(floor(x));
        f3 f=x-toF(b),v=velocity(m[i]);
        for(int k=0;k<8;k++) {
            i3 o(k&1,k>>1&1,k>>2),c=b+o;
            if(c.x<0||c.y<0||c.z<0||c.x>=n.x||c.y>=n.y||c.z>=n.z) continue;
            f3 a=mix(f3(1.f)-f,f,toF(o));
            float t=a.x*a.y*a.z*4096.f;
            f3 u=v*32.f*t;
            Sum& s=sum[size_t(c.x+n.x*(c.y+n.y*c.z))*flowLanes+i%flowLanes];
            add(&s.w,int(rintf(t)));
            add(&s.x,int(rintf(u.x)));
            add(&s.y,int(rintf(u.y)));
            add(&s.z,int(rintf(u.z)));
        }
    }
};
