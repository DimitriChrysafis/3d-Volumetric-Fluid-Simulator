#pragma once
#include "base.h"
#include "scene.h"
#include <future>
#include <stdexcept>
#include <vector>

struct Look {float inside,x,y,z,tested,pad[3];};

struct PackLook {
    Params p;const Jelly* q;const float* packs;uint first,body;float* out;
    GPU void operator()(uint i) const {
        uint k=first+7*i;
        if(k>=p.jelly) return;
        const size_t hop[3]={p.packs.w,size_t(p.packs.w)*p.packs.x,size_t(p.packs.w)*p.packs.x*p.packs.y};
        f3 g=q[k].x.xyz()*p.pack+1.5f;
        const float* n=packs+size_t(g.x+.5f)*hop[0]+size_t(g.y+.5f)*hop[1]+size_t(g.z+.5f)*hop[2];
        uint w=p.packs.w-1;
        add(out,n[w]-n[body]);
        for(int a=0;a<3;a++) {
            const float* lo=n-hop[a],*hi=n+hop[a];
            add(out+1+a,(lo[w]-lo[body])-(hi[w]-hi[body]));
        }
        add(out+4,1.f);
    }
};

inline uint makeJobs(const Params& p,uint* counts,std::vector<Job>& jobs,std::vector<uint8_t>& mark) {
    const size_t blocks=size_t(p.blocks.x)*p.blocks.y*p.blocks.z;
    mark.assign(blocks,0);
    jobs.clear();
    uint at=0;
    for(size_t b=0;b<blocks;b++) {
        uint n=counts[b];
        counts[b]=at;
        if(!n) continue;
        uint x=uint(b%p.blocks.x),y=uint(b/p.blocks.x%p.blocks.y),z=uint(b/(size_t(p.blocks.x)*p.blocks.y));
        uint split=(n+1535)/1536;
        for(uint s=0;s<split;s++) {
            if(jobs.size()>=blocks*2) throw std::runtime_error("Too many jobs");
            jobs.push_back({at+uint(size_t(n)*s/split),at+uint(size_t(n)*(s+1)/split),x|(y<<10)|(z<<20),0});
        }
        for(int k=upper(0,int(z)-1);k<=lower(int(p.blocks.z)-1,int(z)+1);k++)
            for(int j=upper(0,int(y)-1);j<=lower(int(p.blocks.y)-1,int(y)+1);j++)
                for(int i=upper(0,int(x)-1);i<=lower(int(p.blocks.x)-1,int(x)+1);i++)
                    mark[size_t(i)+p.blocks.x*(size_t(j)+p.blocks.y*size_t(k))]=1;
        at+=n;
    }
    return uint(jobs.size());
}

inline uint makeWide(const Params& p,const Jelly* q,std::vector<uint8_t>& mark,std::vector<uint>& wide) {
    const size_t blocks=size_t(p.blocks.x)*p.blocks.y*p.blocks.z;
    for(uint i=0;i<p.jelly;i++) {
        i3 n=toI(floor(q[i].x.xyz()+.5f))>>2;
        size_t b=size_t(n.x)+p.blocks.x*(size_t(n.y)+p.blocks.y*size_t(n.z));
        if(mark[b]!=2) {
            for(int k=upper(0,n.z-1);k<=lower(int(p.blocks.z)-1,n.z+1);k++)
                for(int j=upper(0,n.y-1);j<=lower(int(p.blocks.y)-1,n.y+1);j++)
                    for(int l=upper(0,n.x-1);l<=lower(int(p.blocks.x)-1,n.x+1);l++)
                        mark[size_t(l)+p.blocks.x*(size_t(j)+p.blocks.y*size_t(k))]=1;
            mark[b]=2;
        }
    }
    wide.clear();
    for(size_t b=0;b<blocks;b++) if(mark[b]) wide.push_back(uint(b));
    return uint(wide.size());
}

inline void moveBodies(World& w,float t,Jelly* q,const Look* looks,Rigid* rigid) {
    const auto& p=w.p;
    const auto& o=w.o;
    const auto& bodies=w.scene.bodies;
    const auto& gates=w.scene.gates;
    std::vector<std::future<void>> moving;
    for(size_t i=0;i<bodies.size();i++) moving.push_back(std::async(std::launch::async,[&,i] {
        const auto& b=bodies[i];
        auto& r=rigid[i];
        r.anchor=q[b.first].x;
        f3 x(0),v(0),spin(0);
        float m=0;
        for(uint k=b.first;k<b.end;k+=7) {
            float wt=q[k].v.w;
            m+=wt;
            x+=wt*(q[k].x.xyz()-r.anchor.xyz());
            v+=wt*q[k].v.xyz();
        }
        x=x/m+r.anchor.xyz();
        v/=m;
        if(i!=p.ball&&b.start<=t&&o.hold>0) {
            f3 mx(0),mr(0);
            float all=0;
            for(uint k=b.first;k<b.end;k++) {
                float wt=q[k].v.w;
                all+=wt;
                mx+=wt*(q[k].x.xyz()-r.anchor.xyz());
                mr+=wt*q[k].rest.xyz();
            }
            mx=mx/all+r.anchor.xyz();
            mr/=all;
            m3 A(f3(0),f3(0),f3(0));
            for(uint k=b.first;k<b.end;k+=7) {
                f3 d=q[k].v.w*(q[k].x.xyz()-mx),e=q[k].rest.xyz()-mr;
                for(int a=0;a<3;a++) A[a]+=d*e[a];
            }
            for(int n=0;n<8;n++) {
                m3 M=turned(w.turn[i]);
                f3 om(0);
                float f=0;
                for(int a=0;a<3;a++) {om+=cross(M[a],A[a]);f+=dot(M[a],A[a]);}
                om/=fabsf(f)+1e-6f;
                float a=length(om);
                if(a<1e-6f) break;
                float h=.5f*lower(a,.5f);
                f3 u=(om/a)*sinf(h);
                float c=cosf(h);
                f4 q0=w.turn[i];
                w.turn[i]=normalize(f4(c*q0.xyz()+q0.w*u+cross(u,q0.xyz()),c*q0.w-dot(u,q0.xyz())));
            }
            const m3 M=turned(w.turn[i])*(b.size/o.dx);
            const float pull=o.hold*o.hold*p.dt*p.dt*o.every;
            for(uint k=b.first;k<b.end;k++) q[k].v.xyz(q[k].v.xyz()-pull*(q[k].x.xyz()-mx-M*(q[k].rest.xyz()-mr)));
        }
        if(i!=p.ball&&b.start>0&&b.start<=t&&!gates.empty()&&t<gates[0].start) {
            float low=1e9f;
            for(uint k=b.first;k<b.end;k++)
                low=lower(low,lower(q[k].x.y-float(p.lo.y),(q[k].x.y-float(p.lo.y)-p.rampS*(q[k].x.x-p.rampX))/sqrtf(1+p.rampS*p.rampS)));
            if(low>1.5f) w.fall[i]=upper(0.f,-v.y);
            else if(v.y>0&&w.fall[i]>0) {
                float more=lower(o.bounce*w.fall[i]-v.y,.15f*o.bounce*w.fall[i]);
                if(more<=0) w.fall[i]=0;
                else {
                    for(uint k=b.first;k<b.end;k++) q[k].v.y+=more;
                    v.y+=more;
                }
            }
        }
        const Look& L=looks[i];
        f3 away={L.x,L.y,L.z};
        float speed=o.part*clamp(4*(L.inside/upper(L.tested,1.f)-.08f),0.f,1.f)*p.dt/o.dx;
        r.part=i==p.ball?f4(0):f4(away*(speed/upper(length(away),1e-6f)),0);
        m3 I(f3(0),f3(0),f3(0));
        for(uint k=b.first;k<b.end;k+=7) {
            f3 d=q[k].x.xyz()-x;
            float wt=q[k].v.w;
            spin+=wt*cross(d,q[k].v.xyz()-v);
            for(int a=0;a<3;a++) {I[a]-=wt*d[a]*d;I[a][a]+=wt*dot(d,d);}
        }
        r.center=f4(x,0);
        r.v=f4(v,0);
        r.spin=f4(inverse(I)*spin,0);
    }));
    for(auto& m:moving) m.get();
}
