#pragma once
#include "scene.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

struct Start {
    std::vector<Water> water;
    std::vector<Motion> motion;
    std::vector<Jelly> jelly;
    std::vector<Tie> ties;
    std::vector<float> mass;
    size_t knots,packed;
    Ball ball;
};

inline Start makeStart(World& w) {
    auto& o=w.o;
    auto& scene=w.scene;
    auto& p=w.p;
    auto& bodies=scene.bodies;
    const int wall=w.wall,sn=160;
    const float half_=w.half;
    const size_t cube=size_t(sn)*sn*sn;

    std::ifstream in(o.shapes,std::ios::binary|std::ios::ate);
    if(!in) throw std::runtime_error("Missing shapes");
    std::streamoff bytes=in.tellg();
    if(bytes<=0||bytes%4!=0) throw std::runtime_error("Missing shapes");
    std::vector<float> sdf(size_t(bytes)/4);
    in.seekg(0);
    if(!in.read((char*)sdf.data(),bytes)) throw std::runtime_error("Missing shapes");
    for(auto& b:bodies) if(b.shape<0||size_t(b.shape+1)*cube>sdf.size()) throw std::runtime_error("Missing shapes");

    auto toRest=[&](const Body& b,f3 x) {
        float c=cosf(b.yaw),s=sinf(b.yaw);
        x=(x-b.at)/b.size;
        return f3(c*x.x-s*x.z,x.y,s*x.x+c*x.z);
    };
    auto fromRest=[&](const Body& b,f3 x) {
        float c=cosf(b.yaw),s=sinf(b.yaw);
        return f3(c*x.x+s*x.z,x.y,-s*x.x+c*x.z)*b.size+b.at;
    };
    auto shape=[&](int id,f3 r) {
        f3 g=(r+half_)/(2*half_)*float(sn)-.5f;
        if(least(g)<0||most(g)>sn-1.01f) return 1.f;
        i3 b=toI(g);
        f3 f=g-toF(b);
        float s=0;
        for(int k=0;k<8;k++) {
            int i=k&1,j=k>>1&1,l=k>>2;
            s+=(i?f.x:1-f.x)*(j?f.y:1-f.y)*(l?f.z:1-f.z)*sdf[id*cube+b.x+i+sn*(b.y+j+sn*(b.z+l))];
        }
        return s;
    };
    for(auto& b:bodies) if(b.start==0&&b.at.y==0) {
        int low=sn;
        for(size_t i=0;i<cube;i++) if(sdf[b.shape*cube+i]<0) low=std::min(low,int(i/sn%sn));
        b.at.y=b.size*(half_-(low-.5f)/sn*2*half_)+1.5f*o.dx;
    }

    const float side=o.dx/cbrtf(o.ppc);
    const i3 lattice={int(std::lround(w.tank.x/side)),int(w.tank.y/side),int(std::lround(w.tank.z/side))};
    const float clear=.35f*o.dx;
    auto wet=[&](f3 x) {
        if(x.y>=scene.level(x)||x.x<scene.home+.1f*side||x.y<scene.rampS*(x.x-scene.rampX)+.1f*side) return false;
        for(auto& g:scene.gates) if(x.x>g.from-.1f*side&&x.x<g.to+.1f*side) return false;
        for(auto& b:bodies) if(b.start==0&&shape(b.shape,toRest(b,x))*b.size<=clear) return false;
        return true;
    };

    std::vector<std::vector<Water>> parts(lattice.z);
    {
#ifdef __CUDACC__
        int threads=int(std::max(1u,std::thread::hardware_concurrency()));
#else
        int threads=2;
#endif
        std::atomic<int> next(0);
        std::vector<std::thread> pool;
        auto work=[&] {
            for(int k;(k=next.fetch_add(1))<lattice.z;) {
                std::mt19937 rng(uint(k*7919+17));
                auto draw=[&]{return fmaf(.54f,float(rng())/4294967296.f,-.27f);};
                for(int j=0;j<lattice.y;j++) for(int i=0;i<lattice.x;i++) {
                    float rx=draw(),ry=draw(),rz=draw();
                    f3 x=f3(i+.5f+rx,j+.5f+ry,k+.5f+rz)*side;
                    float top=scene.level(x);
                    x.y-=w.gravity/(o.sound*o.sound)*x.y*(top-.5f*x.y);
                    if(!wet(x)) continue;
                    float J=1-w.gravity*(top-x.y)/(o.sound*o.sound);
                    f3 c=(x/o.dx+float(wall))*fixedPos;
                    parts[k].push_back({uint(c.x),uint(c.y),uint(c.z),J});
                }
            }
        };
        for(int t=1;t<threads;t++) pool.emplace_back(work);
        work();
        for(auto& t:pool) t.join();
    }

    Start out={};
    size_t count=0;
    for(auto& a:parts) count+=a.size();
    p.water=uint(count);
    out.water.resize(count);
    {
        size_t at=0;
        for(auto& a:parts) {
            if(!a.empty()) {memcpy(out.water.data()+at,a.data(),a.size()*sizeof(Water));at+=a.size();}
            std::vector<Water>().swap(a);
        }
    }
    std::vector<std::vector<Water>>().swap(parts);

    for(auto& b:bodies) {
        b.first=uint(out.jelly.size());
        float r=b.size*half_;
        for(float z=-r;z<r;z+=side) for(float y=-r;y<r;y+=side) for(float x=-r;x<r;x+=side) {
            f3 q=f3(x,y,z)/b.size;
            float d=shape(b.shape,q);
            if(d>0) continue;
            Jelly s={};
            f3 at=fromRest(b,q);
            if(least(lower(at,w.tank-at))<0) throw std::runtime_error("A body starts outside the tank");
            s.x=f4(at/o.dx+float(wall),b.stiff);
            s.v=f4(b.v*p.dt/o.dx,b.weight);
            s.turn=f4(0,sinf(b.yaw/2),0,cosf(b.yaw/2));
            s.rest=f4(q,d*b.size/o.dx);
            out.jelly.push_back(s);
        }
        b.end=uint(out.jelly.size());
        if(b.weight>1||b.first==b.end) continue;
        std::vector<float> height;
        height.reserve(b.end-b.first);
        for(uint i=b.first;i<b.end;i++) height.push_back(out.jelly[i].rest.y);
        auto keel=height.begin()+height.size()*(b.shape==2?15:18)/100;
        std::nth_element(height.begin(),keel,height.end());
        for(uint i=b.first;i<b.end;i++) if(out.jelly[i].rest.y<*keel) out.jelly[i].v.w=1.5f;
    }
    wake(w,0);
    std::vector<float>().swap(sdf);

    const float knot=1.5f;
    out.ties.resize(out.jelly.size());
    std::vector<f4> still;
    for(size_t k=0;k<bodies.size();k++) {
        auto& b=bodies[k];
        const float r=b.size*half_/o.dx;
        const uint n=uint(ceilf(2*r/knot))+5,base=uint(still.size());
        still.resize(base+size_t(n)*n*n,f4(0));
        auto cells=[&](uint i){return out.jelly[i].rest.xyz()*b.size/o.dx;};
        auto visit=[&](uint i,auto f) {
            f3 d;
            uint o0=knotAt(out.ties[i],d);
            m3 W=weights(d),G={d-.5f,-2.f*d,d+.5f};
            for(uint m=0;m<27;m++) {
                uint x=m%3,y=m/3%3,z=m/9;
                f(still[size_t(o0)+x+size_t(n)*(y+size_t(n)*z)],W[x].x*W[y].y*W[z].z,slope(m,W,G));
            }
        };
        for(uint i=b.first;i<b.end;i++) {
            f3 c=cells(i);
            out.ties[i].at=f4((c+r)/knot+2.f,.15f);
            out.ties[i].grid={base,n,n,uint(k)};
            visit(i,[&](f4& v,float wt,f3){v+=f4(c,1.f)*(wt*out.jelly[i].v.w);});
        }
        for(uint i=b.first;i<b.end;i++) {
            m3 D=diagonal(.15f);
            f3 mean(0);
            visit(i,[&](f4& v,float wt,f3 g){
                f3 x=v.xyz()/v.w;
                mean+=x*wt;
                for(int a=0;a<3;a++) D[a]+=x*g[a];
            });
            out.ties[i].inv=inverse(D);
            out.ties[i].gap=f4(cells(i)-mean,0);
        }
    }
    out.knots=std::max<size_t>(still.size(),1);
    out.mass.assign(out.knots,0.f);
    for(size_t i=0;i<still.size();i++) out.mass[i]=still[i].w;
    std::vector<f4>().swap(still);
    out.packed=(size_t(p.packs.x)*p.packs.y*p.packs.z*p.packs.w+3)/4;
    p.ball=~0u;
    for(size_t i=0;i<bodies.size();i++) if(bodies[i].shape==3) {
        auto& b=bodies[i];
        p.ball=uint(i);
        out.ball={f4(b.at/o.dx+float(wall),0),f4(b.v*p.dt/o.dx,0),f4(0),f4(0,sinf(b.yaw/2),0,cosf(b.yaw/2)),
            .5f*b.size/o.dx,b.size/o.dx,float(b.end-b.first),b.first};
    }

    Motion m0={};
    m0.c[4]=0x3c000000u;
    out.motion.assign(count,m0);
    return out;
}
