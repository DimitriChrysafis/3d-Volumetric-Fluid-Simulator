#pragma once
#include "base.h"

struct BallSum {
    static constexpr uint lanes=256;
    struct Local {f3 e[256],t[256];};
    const Jelly* q;const Ball* b;float* sum;uint n;
    template<class L> GPU void operator()(uint g,Local& l,L each) const {
        const Ball& o=*b;
        each([&](uint j) {
            f3 e=0,t=0;
            for(uint i=g*4096+j;i<n&&i<(g+1)*4096;i+=lanes) {
                const Jelly& s=q[o.first+i];
                f3 d=s.x.xyz()-o.center.xyz(),v=s.v.xyz()-o.v.xyz()-cross(o.spin.xyz(),d);
                e+=v;t+=cross(d,v);
            }
            l.e[j]=e;l.t[j]=t;
        });
        for(uint h=lanes/2;h;h/=2) each([&](uint j) {if(j<h) {l.e[j]+=l.e[j+h];l.t[j]+=l.t[j+h];}});
        each([&](uint j) {
            if(j<3) {add(sum+j,l.e[0][j]);add(sum+4+j,l.t[0][j]);}
        });
    }
};

FN void touch(Ball& b,f3 n,float deep,const Params& p) {
    if(deep<=0) return;
    b.center.xyz(b.center.xyz()+deep*n);
    float hit=-dot(b.v.xyz(),n);
    if(hit<=0) return;
    float push=hit*(hit>30.f*p.gravity?1.25f:1.f);
    b.v.xyz(b.v.xyz()+push*n);
    f3 r=-b.radius*n,u=b.v.xyz()+cross(b.spin.xyz(),r);
    u-=dot(u,n)*n;
    float s=length(u);
    if(s<1e-9f) return;
    f3 j=-lower(.25f*push,s*2.f/7.f)/s*u;
    b.v.xyz(b.v.xyz()+j);
    b.spin.xyz(b.spin.xyz()+cross(r,j)/(.4f*b.radius*b.radius));
}

struct BallMove {
    Params p;Ball* ball;f4* sum;
    GPU void operator()(uint) const {
        Ball b=*ball;
        b.v.xyz(b.v.xyz()+sum[0].xyz()/b.mass);
        b.spin.xyz(b.spin.xyz()+sum[1].xyz()/(b.mass*.4f*b.radius*b.radius));
        sum[0]=f4(0);sum[1]=f4(0);
        b.center.xyz(b.center.xyz()+b.v.xyz());
        f3 c=b.center.xyz();
        for(int a=0;a<3;a++) {
            f3 n=0;n[a]=1;
            touch(b,n,float(p.lo[a])+b.radius-c[a],p);
            touch(b,-n,c[a]+b.radius-float(p.hi[a]),p);
        }
        touch(b,rampNormal(p),b.radius-rampDistance(b.center.xyz(),p),p);
        for(uint k=0;k<p.gates;k++) {
            f4 g=p.gate[k];
            if(g.z<=float(p.lo.y)) continue;
            c=b.center.xyz();
            f3 d=c-f3(clamp(c.x,g.x,g.y),lower(c.y,g.z),c.z);
            float far=length(d);
            if(far>0) touch(b,d/far,b.radius-far,p);
        }
        f4 t=b.turn;
        f3 w=.5f*b.spin.xyz();
        b.turn=normalize(t+f4(t.w*w+cross(w,t.xyz()),-dot(w,t.xyz())));
        *ball=b;
    }
};

struct BallPlace {
    Jelly* q;const Ball* b;
    GPU void operator()(uint i) const {
        const Ball& o=*b;
        Jelly& s=q[o.first+i];
        f3 d=turned(o.turn)*s.rest.xyz()*o.scale,w=o.spin.xyz();
        s.x.xyz(o.center.xyz()+d);
        s.v.xyz(o.v.xyz()+cross(w,d));
        s.C={{0,w.z,-w.y},{-w.z,0,w.x},{w.y,-w.x,0}};
    }
};
