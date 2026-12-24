#pragma once
#include "base.h"

struct Sum {int w,x,y,z;};

struct ClearField {
    i4* sum;
    GPU void operator()(uint i) const {sum[i]={0,0,0,0};}
};

GPU void deposit(f3 base,const Params& p,Sum* sum) {
    f3 at=base/p.fine;
    float R=p.support*p.fine,r=p.support;
    float ramp=rampDistance(at,p),ground=at.y-float(p.lo.y);
    f2 side=sides(at,p);
    for(int k=0;k<8;k++) {
        f3 x=at;
        bool skip=false;
        if(k&1) {
            if(x.x-side.x<r) x.x=2.f*side.x-x.x;
            else if(side.y-x.x<r) x.x=2.f*side.y-x.x;
            else skip=true;
        }
        if(k&2) {
            if(ramp<ground&&ramp<r) x-=2.f*ramp*rampNormal(p);
            else if(ground<r) x.y-=2.f*ground;
            else skip=true;
        }
        if(k&4) {
            if(x.z-float(p.lo.z)<r) x.z=2.f*float(p.lo.z)-x.z;
            else if(float(p.hi.z)-x.z<r) x.z=2.f*float(p.hi.z)-x.z;
            else skip=true;
        }
        x*=p.fine;
        if(skip) continue;
        i3 from=toI(ceil(x-R)),to=toI(floor(x+R));
        for(int c=from.z;c<=to.z;c++) for(int b=from.y;b<=to.y;b++) for(int a=from.x;a<=to.x;a++) {
            i3 n={a,b,c};
            f3 d=x-toF(n);
            float q=1.f-dot(d,d)/(R*R);
            if(q<=0||a<0||b<0||c<0||a>=int(p.field.x)||b>=int(p.field.y)||c>=int(p.field.z)) continue;
            q*=q*q;
            i3 v=toI(rint(d*q*sumUnit));
            Sum& s=sum[fieldId(n,p)];
            add(&s.w,int(rintf(q*sumUnit)));
            add(&s.x,v.x);
            add(&s.y,v.y);
            add(&s.z,v.z);
        }
    }
}

struct Splat {
    Params p;const Water* w;const Motion* m;Sum* sum;
    GPU void operator()(uint i) const {
        if(density(m[i])>=.1f) deposit(position(w[i])*p.fine,p,sum);
    }
};

struct SplatJelly {
    Params p;const Jelly* q;Sum* sum;
    GPU void operator()(uint i) const {
        if(q[i].rest.w<-1.05f) deposit(q[i].x.xyz()*p.fine,p,sum);
    }
};

struct Level {
    Params p;const i4* sum;float* phi;
    GPU void operator()(uint i) const {
        i4 s=sum[i];
        float R=p.support*p.fine;
        float x=s.x>0?length(f3(float(s.y),float(s.z),float(s.w)))/(float(s.x)*R):1.f;
        phi[i]=R*lower(.59f*x+1.089f*sqrtf(x)-.672f,.526f);
    }
};
