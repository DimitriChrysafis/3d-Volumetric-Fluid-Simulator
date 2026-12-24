#pragma once
#include "base.h"

struct P2G {
    static constexpr uint lanes=256;
    struct Local {int tg[7*S3];};
    Params p;const Water* w;const Motion* m;Node* grid;const Job* active;
    template<class L> GPU void operator()(uint g,Local& t,L each) const {
        Job job=active[g];
        i3 o=i3(int(job.block&1023),int((job.block>>10)&1023),int(job.block>>20))*4-margin;
        each([&](uint j) {
            for(uint i=j;i<uint(7*S3);i+=lanes) t.tg[i]=0;
        });
        const float mass=p.rho*unit;
        each([&](uint j) {
            for(uint i=job.start+j;i<job.end;i+=lanes) {
                f3 x=position(w[i]);
                i3 b=toI(floor(x+.5f));
                f3 d=x-toF(b);
                m3 W=weights(d),C=unpackC(m[i]);
                f3 v=velocity(m[i]);
                float f=4.f*p.cfl*p.cfl*(1.f-w[i].J);
                i3 l=b-1-o;
                bool inside=least(l)>=0&&most(l)<=S-3;
                for(int z=0;z<3;z++) for(int y=0;y<3;y++) for(int X=0;X<3;X++) {
                    f3 e=f3(float(X-1),float(y-1),float(z-1))-d;
                    float k=mass*W[X].x*W[y].y*W[z].z;
                    i3 q=toI(rint((v+C*e)*k));
                    int qm=int(rintf(k));
                    i3 r=toI(rint(e*(f*k)));
                    if(inside) {
                        int h=(l.x+X)+S*((l.y+y)+S*(l.z+z));
                        add(t.tg+h,q.x);
                        add(t.tg+h+S3,q.y);
                        add(t.tg+h+2*S3,q.z);
                        add(t.tg+h+3*S3,qm);
                        if(f>0) {
                            add(t.tg+h+4*S3,r.x);
                            add(t.tg+h+5*S3,r.y);
                            add(t.tg+h+6*S3,r.z);
                        }
                    } else {
                        Node& a=grid[cellId(b+i3(X,y,z)-1,p)];
                        add(&a.x,q.x);
                        add(&a.y,q.y);
                        add(&a.z,q.z);
                        add(&a.m,qm);
                        add(&a.fx,r.x);
                        add(&a.fy,r.y);
                        add(&a.fz,r.z);
                    }
                }
            }
        });
        each([&](uint j) {
            for(uint h=j;h<uint(S3);h+=lanes) {
                int q=t.tg[h+3*S3];
                if(!q) continue;
                i3 c=o+i3(int(h)%S,int(h)/S%S,int(h)/(S*S));
                if(least(c)<0||c.x>=int(p.cells.x)||c.y>=int(p.cells.y)||c.z>=int(p.cells.z)) continue;
                Node& a=grid[cellId(c,p)];
                add(&a.x,t.tg[h]);
                add(&a.y,t.tg[h+S3]);
                add(&a.z,t.tg[h+2*S3]);
                add(&a.m,q);
                add(&a.fx,t.tg[h+4*S3]);
                add(&a.fy,t.tg[h+5*S3]);
                add(&a.fz,t.tg[h+6*S3]);
            }
        });
    }
};
