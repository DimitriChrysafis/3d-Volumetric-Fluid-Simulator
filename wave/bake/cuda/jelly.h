#pragma once
#include "base.h"

struct JellyG2P {
    Params p;Jelly* q;const Speed* grid;const Tie* ties;const Rigid* rigid;
    GPU void operator()(uint i) const {
        Jelly s=q[i];
        f3 at=s.x.xyz();
        i3 b=toI(floor(at+.5f));
        f3 d=at-toF(b);
        m3 W=weights(d);
        f3 v=0,own=s.v.xyz();
        m3 C=diagonal(0);
        for(int z=0;z<3;z++) for(int y=0;y<3;y++) for(int x=0;x<3;x++) {
            Speed n=grid[cellId(b+i3(x,y,z)-1,p)];
            float w=W[x].x*W[y].y*W[z].z;
            f3 u=n.v.xyz()*w;
            own+=n.dv.xyz()*w;
            f3 e=4.f*(f3(float(x-1),float(y-1),float(z-1))-d);
            v+=u;
            C[0]+=u*e.x;C[1]+=u*e.y;C[2]+=u*e.z;
        }
        v=mix(v,own,p.own);
        float fast=dot(v,v);
        if(fast>p.fastest*p.fastest) v*=p.fastest/sqrtf(fast);
        if(ties[i].grid.w==p.ball) {q[i].v.xyz(v);return;}
        f3 up=at.y-float(p.lo.y)<1.5f?f3(0,1,0):rampNormal(p);
        if(lower(at.y-float(p.lo.y),rampDistance(at,p))<1.5f) v=mix(dot(v,up)*up,v,1.f-.2f*(1.f-p.own));
        at+=v+rigid[ties[i].grid.w].part.xyz();
        at=inward(at,.02f,p);
        s.x.xyz(at);
        s.v.xyz(v);s.C=C;
        q[i]=s;
    }
};
