#pragma once
#include "base.h"

struct KnotClear {
    f4* mean;f4* force;
    GPU void operator()(uint i) const {
        mean[i]=f4(0);
        force[i]=f4(0);
    }
};

struct KnotGather {
    Params p;const Jelly* q;const Tie* ties;f4* mean;const Rigid* rigid;
    GPU void operator()(uint i) const {
        const Tie& t=ties[i];
        f3 d,x=q[i].x.xyz()-rigid[t.grid.w].anchor.xyz();
        uint o=knotAt(t,d);
        m3 W=weights(d);
        for(uint c=0;c<9;c++) {
            float k=W[c%3].y*W[c/3].z*q[i].v.w;
            for(uint a=0;a<3;a++) {
                f4& n=mean[o+a+t.grid.y*(c%3+t.grid.z*(c/3))];
                f3 e=x*(k*W[a].x);
                add(&n.x,e.x);
                add(&n.y,e.y);
                add(&n.z,e.z);
            }
        }
    }
};

struct JellyStress {
    Params p;Jelly* q;const Tie* ties;const f4* mean;const float* mass;f4* force;const Rigid* rigid;
    GPU void operator()(uint i) const {
        const Tie& t=ties[i];
        if(t.grid.w==p.ball) return;
        f3 d,at(0);
        uint o=knotAt(t,d);
        m3 W=weights(d),G(d-.5f,-2.f*d,d+.5f),F=diagonal(0);
        for(uint c=0;c<27;c++) {
            u3 a(c%3,c/3%3,c/9);
            uint n=o+a.x+t.grid.y*(a.y+t.grid.z*a.z);
            f3 X=mean[n].xyz()/mass[n];
            f3 w(W[a.x].x,W[a.y].y,W[a.z].z);
            f3 g(G[a.x].x*w.y*w.z,w.x*G[a.y].y*w.z,w.x*w.y*G[a.z].z);
            at+=X*(w.x*w.y*w.z);
            F=F+m3(X*g.x,X*g.y,X*g.z);
        }
        f4 r=q[i].turn;
        m3 R=turned(r);
        F=(F+R*t.at.w)*t.inv;
        for(int k=0;k<4;k++) {
            f3 w=(cross(R[0],F[0])+cross(R[1],F[1])+cross(R[2],F[2]))/(fabsf(dot(R[0],F[0])+dot(R[1],F[1])+dot(R[2],F[2]))+1e-6f);
            float a=length(w);
            if(a<1e-6f) break;
            f3 u=w*(sinf(.5f*a)/a);
            float c=cosf(.5f*a);
            r=normalize(f4(c*r.xyz()+r.w*u+cross(u,r.xyz()),c*r.w-dot(u,r.xyz())));
            R=turned(r);
        }
        q[i].turn=r;
        m3 E=F-R;
        float strain=dot(E[0],E[0])+dot(E[1],E[1])+dot(E[2],E[2]);
        m3 co(cross(F[1],F[2]),cross(F[2],F[0]),cross(F[0],F[1]));
        float J=dot(F[0],co[0]);
        float squash=clamp(J,.3f,1.f);
        m3 P=(2.f*p.mu*(1.f+lower(4.f*strain,4.f))*E+p.lambda*(logf(squash)/squash+clamp(J-1.f,0.f,2.f))*co)*transpose(t.inv)*q[i].x.w;
        f3 e=q[i].x.xyz()-rigid[t.grid.w].anchor.xyz()-at-F*t.gap.xyz();
        Rigid g=rigid[t.grid.w];
        f3 v=q[i].v.xyz();
        q[i].v.xyz(v-(.002f*e+p.calm*p.dt*(v-g.v.xyz()-cross(g.spin.xyz(),q[i].x.xyz()-g.center.xyz()))));
        for(uint c=0;c<27;c++) {
            u3 a(c%3,c/3%3,c/9);
            f4& n=force[o+a.x+t.grid.y*(a.y+t.grid.z*a.z)];
            f3 w(W[a.x].x,W[a.y].y,W[a.z].z);
            f3 f=-(P*f3(G[a.x].x*w.y*w.z,w.x*G[a.y].y*w.z,w.x*w.y*G[a.z].z));
            add(&n.x,f.x);
            add(&n.y,f.y);
            add(&n.z,f.z);
        }
    }
};
