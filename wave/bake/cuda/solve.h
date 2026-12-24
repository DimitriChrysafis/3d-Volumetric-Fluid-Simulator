#pragma once
#include "base.h"

struct Solve {
    Params p;
    Speed* grid;
    const uint* list;
    static constexpr uint lanes=64;
    struct Local {};
    template<class L> GPU void operator()(uint g,Local&,L each) const {
        uint b=list[g];
        each([&](uint j) {
            Speed& s=grid[b*64+j];
            i4 q;
            memcpy(&q,&s.v,16);
            if(q.w<=0) {s.v=f4(0);s.dv=f4(0);return;}
            i4 f;
            memcpy(&f,&s.dv,16);
            i3 c=i3(int(b%p.blocks.x),int(b/p.blocks.x%p.blocks.y),int(b/(p.blocks.x*p.blocks.y)))*4+i3(int(j&3),int((j>>2)&3),int(j>>4));
            f3 old=f3(float(q.x),float(q.y),float(q.z))/float(q.w);
            f3 v=old+f3(float(f.x),float(f.y),float(f.z))/float(q.w);
            v.y-=p.gravity;
            i3 lo=toI(p.lo),hi=toI(p.hi);
            for(int a=0;a<3;a++) {
                if(c[a]<=lo[a]) v[a]=upper(v[a],0.f);
                if(c[a]>=hi[a]) v[a]=lower(v[a],0.f);
            }
            if(float(c.x)<=p.pad) v.x=upper(v.x,p.padV);
            if(rampDistance(toF(c),p)<=.5f) {
                f3 n=rampNormal(p);
                v-=lower(0.f,dot(v,n))*n;
            }
            for(uint i=0;i<p.gates;i++) {
                f4 h=p.gate[i];
                f3 e(float(c.x)-h.x,h.y-float(c.x),h.z-float(c.y));
                if(h.z<=float(p.lo.y)||least(e)<0) continue;
                if(least(e)>.5f) v=f3(0,h.w,0);
                else if(e.z<lower(e.x,e.y)) v.y=upper(v.y,h.w);
                else v.x=e.x<e.y?lower(v.x,0.f):upper(v.x,0.f);
            }
            float s2=dot(v,v);
            if(s2>p.fastest*p.fastest) v*=p.fastest/sqrtf(s2);
            s.v=f4(v,float(q.w)/unit);
            s.dv=f4(clamp(v-old,f3(-60.f),f3(60.f)),0);
        });
    }
};
