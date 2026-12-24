#pragma once
#include "base.h"

struct Births {
    Params p;Water* w;const Motion* m;const float* phi;uint* count;Birth* out;f4 rate;uint cap;
    GPU void operator()(uint i) const {
        float rho=density(m[i]);
        f3 x=position(w[i]),v=velocity(m[i])/p.dt*p.dx;
        float speed=length(v)/p.pace;
        float r=random(i^(p.seed*2654435761u)).x;
        float type=0,strength=0;
        if(rho<.13f) {
            if(w[i].x>>31) return;
            w[i].x|=0x80000000u;
            add(count+1,1u);
            if(r>rate.x||speed<.6f) return;
            type=1;
        } else {
            float d=phi[fieldId(clamp(toI(rint(x*p.fine)),i3(0),toI(p.field)-1),p)]/p.fine;
            if(d<-3.f) return;
            m3 C=unpackC(m[i])*(1.f/(p.dt*p.pace));
            float shear=sqrtf(dot(C[0],C[0])+dot(C[1],C[1])+dot(C[2],C[2]));
            strength=shear*p.dx;
            float a=saturate((shear*p.dx-rate.z)/rate.z)*saturate((speed-.7f)*.6f);
            if(r>a*rate.y) return;
        }
        uint k=add(count,1u);
        if(k<cap) out[k]={f4(x,type),f4(v,strength)};
    }
};

struct Preview {
    Params p;const float* phi;View v;uint* out;
    GPU void operator()(uint i) const {
        float ux=(float(i%v.w)+.5f-.5f*float(v.w))/float(v.h);
        float uy=-(float(i/v.w)+.5f-.5f*float(v.h))/float(v.h);
        f3 d=normalize(v.front.xyz()+ux*v.right.xyz()+uy*v.up.xyz());
        f3 lo=toF(p.lo)*p.fine,hi=toF(p.hi)*p.fine;
        f3 A=(lo-v.eye.xyz())/d,B=(hi-v.eye.xyz())/d;
        float t0=upper(0.f,most(lower(A,B))),t1=least(upper(A,B));
        f3 col=.93f;
        for(float t=t0;t<t1;) {
            float s=sampleField(phi,v.eye.xyz()+t*d,p);
            if(s<.02f) {
                f3 x=v.eye.xyz()+t*d,n=0;
                for(int a=0;a<3;a++) {f3 e=0;e[a]=1;n[a]=sampleField(phi,x+e,p)-sampleField(phi,x-e,p);}
                n=normalize(n);
                if(t==t0) n=f3(0,0,1);
                f3 r=d-2.f*dot(n,d)*n;
                float f=.03f+.97f*powf(1.f-saturate(-dot(n,d)),5.f);
                col=mix(f3(.04f,.22f,.28f)*(.5f+.5f*n.y),mix(f3(.5f,.6f,.7f),f3(1),smoothstep(-.1f,.6f,r.y)),f)
                    +powf(saturate(dot(r,normalize(f3(.4f,.7f,-.4f)))),200.f);
                break;
            }
            t+=upper(.15f,s*.9f);
        }
        uint r=uint(saturate(sqrtf(col.x))*255.f);
        uint g=uint(saturate(sqrtf(col.y))*255.f);
        uint b=uint(saturate(sqrtf(col.z))*255.f);
        out[i]=r|g<<8|b<<16|255u<<24;
    }
};
