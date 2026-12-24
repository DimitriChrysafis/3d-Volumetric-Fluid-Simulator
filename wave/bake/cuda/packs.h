#pragma once
#include "base.h"

struct PackClear {
    f4* packs;
    GPU void operator()(uint i) const {packs[i]=f4(0);}
};

struct PackJelly {
    Params p;const Jelly* q;const Tie* ties;float* packs;
    GPU void operator()(uint i) const {
        m3 W,G;
        uint o=packAt(q[i].x.xyz(),p,W,G),k=ties[i].grid.w;
        float m=p.rho*p.pack*p.pack*p.pack;
        for(uint c=0;c<27;c++) {
            float w=m*W[c%3].x*W[c/3%3].y*W[c/9].z;
            uint n=o+packStep(c,p);
            add(packs+n+k,w);
            add(packs+n+p.packs.w-2,w*(1.f-q[i].v.w));
            add(packs+n+p.packs.w-1,w);
        }
    }
};

struct JellyP2G {
    Params p;Jelly* q;Node* grid;const Tie* ties;const f4* force;const float* mass;const float* packs;
    GPU void operator()(uint i) const {
        const Tie& t=ties[i];
        f3 d,push=0;
        uint o=knotAt(t,d);
        m3 W=weights(d);
        for(uint c=0;c<27;c++) {
            uint x=c%3,y=c/3%3,z=c/9;
            uint n=o+x+t.grid.y*(y+t.grid.z*z);
            push+=force[n].xyz()*(W[x].x*W[y].y*W[z].z/mass[n]);
        }
        Jelly s=q[i];
        m3 G;
        o=packAt(s.x.xyz(),p,W,G);
        f3 away=0;
        for(uint c=0;c<27;c++) {
            uint n=o+packStep(c,p);
            away+=(packs[n+p.packs.w-1]-packs[n+t.grid.w])*slope(c,W,G);
        }
        f3 v=s.v.xyz();
        v+=push-p.shove*(t.grid.w==p.ball?.35f/s.v.w:1.f)*away;
        s.v.xyz(v);
        q[i].v=s.v;
        i3 b=toI(floor(s.x.xyz()+.5f));
        d=s.x.xyz()-toF(b);
        W=weights(d);
        float heavy=unit*p.rho*s.v.w;
        for(int z=0;z<3;z++) for(int y=0;y<3;y++) for(int x=0;x<3;x++) {
            f3 e=f3(float(x-1),float(y-1),float(z-1))-d;
            float k=W[x].x*W[y].y*W[z].z*heavy;
            i3 a=toI(rint((v+s.C*e)*k));
            Node& n=grid[cellId(b+i3(x-1,y-1,z-1),p)];
            add(&n.x,a.x);
            add(&n.y,a.y);
            add(&n.z,a.z);
            add(&n.m,int(rintf(k)));
        }
    }
};
