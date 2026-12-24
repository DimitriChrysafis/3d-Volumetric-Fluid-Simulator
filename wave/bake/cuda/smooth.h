#pragma once
#include "base.h"

struct Blur {
    Params p;const float* src;const float* raw;float* dst;
    GPU void operator()(uint i) const {
        i3 c=fieldCell(i,p),top=toI(p.field)-1;
        float sum=0;
        for(int z=-1;z<=1;z++) for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++) {
            float w=float((x?1:2)*(y?1:2)*(z?1:2));
            sum+=w*src[fieldId(clamp(c+i3(x,y,z),i3(0),top),p)];
        }
        float a=raw[i],limit=.143f*p.support*p.fine;
        if(fabsf(a)<limit) {
            float low=1.f;
            for(int k=0;k<3;k++) {
                i3 e(0);e[k]=1;
                low=lower(low,lower(raw[fieldId(clamp(c-e,i3(0),top),p)],raw[fieldId(clamp(c+e,i3(0),top),p)]));
            }
            a-=.5f*(a+limit)*smoothstep(-limit,0.f,low);
        }
        dst[i]=lower(sum/64.f-.017f,a<0?.6f*a:1000.f);
    }
};

struct Extend {
    Params p;const float* src;float* dst;
    GPU void operator()(uint i) const {
        f3 x=toF(fieldCell(i,p))/p.fine;
        f3 q=inward(x,.1f,p);
        float d=lower(q.y-float(p.lo.y),rampDistance(q,p));
        dst[i]=(q.x==x.x&&q.y==x.y&&q.z==x.z?src[i]:sampleField(src,q*p.fine,p))+.3f*saturate(1.4f-d);
    }
};

struct Nearest {
    Params p;const float* src;float* dst;
    GPU void operator()(uint i) const {
        i3 c=fieldCell(i,p),top=toI(p.field)-1;
        float a=src[i];
        f3 g(0);
        for(int k=0;k<3;k++) {
            i3 e(0);e[k]=1;
            float u=src[fieldId(clamp(c-e,i3(0),top),p)],v=src[fieldId(clamp(c+e,i3(0),top),p)];
            if((u<0)!=(a<0)) g[k]=fabsf(a-u);
            if((v<0)!=(a<0)) g[k]=upper(g[k],fabsf(a-v));
        }
        float s=length(g);
        dst[i]=s>0?a/s:a<0?-1000.f:1000.f;
    }
};

struct Eikonal {
    Params p;const float* phi;const float* src;float* dst;
    GPU void operator()(uint i) const {
        float a=src[i];
        i3 c=fieldCell(i,p),top=toI(p.field)-1;
        bool in=phi[i]<0;
        f3 m(0);
        bool edge=false;
        for(int k=0;k<3;k++) {
            i3 e(0);e[k]=1;
            uint u=fieldId(clamp(c-e,i3(0),top),p),v=fieldId(clamp(c+e,i3(0),top),p);
            edge=edge||(phi[u]<0)!=in||(phi[v]<0)!=in;
            m[k]=lower((phi[u]<0)==in?fabsf(src[u]):1000.f,(phi[v]<0)==in?fabsf(src[v]):1000.f);
        }
        if(edge) {dst[i]=a;return;}
        if(m.x>m.y) {float t=m.x;m.x=m.y;m.y=t;}
        if(m.y>m.z) {float t=m.y;m.y=m.z;m.z=t;}
        if(m.x>m.y) {float t=m.x;m.x=m.y;m.y=t;}
        float d=m.x+1.f;
        if(d>m.y) {
            d=.5f*(m.x+m.y+sqrtf(upper(0.f,2.f-(m.x-m.y)*(m.x-m.y))));
            if(d>m.z) {
                float s=m.x+m.y+m.z;
                d=(s+sqrtf(upper(0.f,s*s-3.f*(dot(m,m)-1.f))))/3.f;
            }
        }
        d=lower(d,fabsf(a));
        dst[i]=in?-d:d;
    }
};

struct Polish {
    Params p;const float* src;float* dst;
    GPU void operator()(uint i) const {
        i3 c=fieldCell(i,p),top=toI(p.field)-1;
        float a=clamp(src[i],-16.f,16.f);
        if(fabsf(a)>7.f) {dst[i]=a;return;}
        float sum=0;
        for(int z=-1;z<=1;z++) for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++) {
            float w=float((x?1:2)*(y?1:2)*(z?1:2));
            sum+=w*clamp(src[fieldId(clamp(c+i3(x,y,z),i3(0),top),p)],-16.f,16.f);
        }
        dst[i]=clamp(sum/64.f,a-.2f,a+(a<0?lower(.2f,-.25f*a):.2f));
    }
};
