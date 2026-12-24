#include "device.h"
#include "sort.h"
#include "p2g.h"
#include "solve.h"
#include "g2p.h"
#include "knots.h"
#include "packs.h"
#include "jelly.h"
#include "ball.h"
#include "field.h"
#include "smooth.h"
#include "bricks.h"
#include "births.h"
#include "scene.h"
#include "start.h"
#include "bodies.h"
#include "save.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>

using Clock=std::chrono::steady_clock;

template<class T> struct Pinned {
    T* p=nullptr;
    size_t size=0;
    Pinned()=default;
    explicit Pinned(size_t n):size(std::max<size_t>(n,1)) {
#ifdef __CUDACC__
        check(cudaMallocHost((void**)&p,size*sizeof(T)));
#else
        p=(T*)aligned_alloc(64,(size*sizeof(T)+63)/64*64);
        if(!p) throw std::runtime_error("Allocation failed");
#endif
        memset((void*)p,0,size*sizeof(T));
    }
    ~Pinned() {
        if(!p) return;
#ifdef __CUDACC__
        cudaFreeHost(p);
#else
        free(p);
#endif
    }
    Pinned(const Pinned&)=delete;
    Pinned& operator=(const Pinned&)=delete;
};

template<class T> Buffer<T> makeBuf(size_t n,size_t& mem) {
    Buffer<T> b=alloc<T>(n);
    mem+=b.size*sizeof(T);
    return b;
}

struct Sample {
    const Water* w;const Motion* m;f2* out;
    GPU void operator()(uint i) const {
        size_t k=size_t(i)*101;
        f3 v=velocity(m[k]);
        out[i]={sqrtf(dot(v,v)),w[k].J};
    }
};

int main(int argc,char** argv) {
    World w=makeWorld(parse(argc,argv));
    auto& o=w.o;
    auto& p=w.p;
    auto& bodies=w.scene.bodies;

    Start init=makeStart(w);
    const size_t count=p.water,jellyCount=init.jelly.size(),knots=std::max<size_t>(init.knots,1),packed=init.packed;
    const size_t cells=size_t(p.cells.x)*p.cells.y*p.cells.z,blocks=cells/64;
    const size_t voxels=size_t(p.field.x)*p.field.y*p.field.z,bricks=voxels/512;
    const uint maxBricks=uint(std::min<size_t>(bricks,140000)),maxBirths=400000;
    const uint pw=1600,ph=900;

    Writer out(w);
    int first=o.resume?loadState(w,out,init.water.data(),init.motion.data(),init.jelly.data(),jellyCount,init.ball):0;

    size_t mem=0;
    Buffer<Water> pos[2]={makeBuf<Water>(count,mem),makeBuf<Water>(count,mem)};
    Buffer<Motion> motion[2]={makeBuf<Motion>(count,mem),makeBuf<Motion>(count,mem)};
    Buffer<Jelly> jelly=makeBuf<Jelly>(jellyCount,mem);
    Buffer<Tie> ties=makeBuf<Tie>(jellyCount,mem);
    Buffer<f4> mean=makeBuf<f4>(knots,mem),force=makeBuf<f4>(knots,mem);
    Buffer<float> mass=makeBuf<float>(knots,mem);
    Buffer<Rigid> rigid=makeBuf<Rigid>(bodies.size(),mem);
    Buffer<f4> packs=makeBuf<f4>(packed,mem);
    Buffer<Ball> ball=makeBuf<Ball>(1,mem);
    Buffer<f4> sums=makeBuf<f4>(2,mem);
    Buffer<Look> looks=makeBuf<Look>(bodies.size(),mem);
    Buffer<uint8_t> grid=makeBuf<uint8_t>(std::max(cells*32,voxels*16),mem);
    Buffer<uint> counts=makeBuf<uint>(blocks,mem),wide=makeBuf<uint>(blocks,mem);
    Buffer<Job> jobs=makeBuf<Job>(blocks*2,mem);
    Buffer<float> phi0=makeBuf<float>(voxels,mem),phi1=makeBuf<float>(voxels,mem),phi2=makeBuf<float>(voxels,mem);
    Buffer<uint> picked=makeBuf<uint>(4,mem),ids=makeBuf<uint>(bricks,mem);
    Buffer<signed char> sign=makeBuf<signed char>(bricks,mem);
    Buffer<int16_t> coeff=makeBuf<int16_t>(o.save?size_t(maxBricks)*512:1,mem);
    Buffer<i4> low=makeBuf<i4>(o.save?bricks:1,mem);
    Buffer<uint> bornCount=makeBuf<uint>(4,mem);
    Buffer<Birth> born=makeBuf<Birth>(maxBirths,mem);
    Buffer<uint> image=makeBuf<uint>(o.preview?size_t(pw)*ph:1,mem);
    const size_t samples=(count+100)/101;
    Buffer<f2> stats=makeBuf<f2>(samples,mem);

    Pinned<uint> hCounts(blocks),hWide(blocks);
    Pinned<Job> hJobs(blocks*2);
    Pinned<Jelly> hJelly(jellyCount);
    Pinned<Look> hLooks(bodies.size());
    Pinned<Rigid> hRigid(bodies.size());
    std::vector<Job> vJobs;
    std::vector<uint8_t> mark(blocks);
    std::vector<uint> vWide;
    vJobs.reserve(blocks*2);
    vWide.reserve(blocks);

    std::vector<signed char> hSign(o.save?bricks:0);
    std::vector<i4> hLow(o.save?bricks:0);
    std::vector<Birth> hBorn(o.save?maxBirths:0);
    std::vector<uint> hIds(o.save?maxBricks:0);
    std::vector<int16_t> hCoeff(o.save?size_t(maxBricks)*512:0);
    std::vector<f2> hStats(samples);

    if(count) {
        put(pos[0],init.water.data(),count);
        put(motion[0],init.motion.data(),count);
    }
    if(jellyCount) {
        memcpy((void*)hJelly.p,init.jelly.data(),jellyCount*sizeof(Jelly));
        put(jelly,hJelly.p,jellyCount);
        put(ties,init.ties.data(),jellyCount);
    }
    if(!init.mass.empty()) put(mass,init.mass.data(),init.mass.size());
    put(ball,&init.ball,1);
    init={};

    printf("water %zu jelly %zu cells %ux%ux%u field %ux%ux%u steps/frame %d dt %.3g cfl %.3f memory %.2f GB\n",
        count,jellyCount,p.cells.x,p.cells.y,p.cells.z,p.field.x,p.field.y,p.field.z,w.per,p.dt,p.cfl,mem/1e9);
    fflush(stdout);

    int cur=0;
    uint nJobs=0,nWide=0;
    auto count_=[&] {
        zero(counts);
        each(p.water,CountBlocks{p,pos[cur].gpu,counts.gpu});
    };
    auto sort=[&](float t) {
        if(!bodies.empty()) {
            zero(looks);
            for(size_t i=0;i<bodies.size();i++) {
                uint end=std::min(bodies[i].end,p.jelly);
                if(end>bodies[i].first)
                    each((end-bodies[i].first+6)/7,PackLook{p,jelly.gpu,(const float*)packs.gpu,bodies[i].first,uint(i),&looks.gpu[i].inside});
            }
            get(looks,hLooks.p,bodies.size());
        }
        get(counts,hCounts.p,blocks);
        if(p.jelly) get(jelly,hJelly.p,p.jelly);
        auto moving=std::async(std::launch::async,[&] {moveBodies(w,t,hJelly.p,hLooks.p,hRigid.p);});
        nJobs=makeJobs(p,hCounts.p,vJobs,mark);
        if(nJobs>blocks*2) throw std::runtime_error("Too many jobs");
        nWide=makeWide(p,hJelly.p,mark,vWide);
        moving.get();
        if(nWide>blocks) throw std::runtime_error("Too many wide blocks");
        put(counts,hCounts.p,blocks);
        if(nJobs) {
            memcpy((void*)hJobs.p,vJobs.data(),nJobs*sizeof(Job));
            put(jobs,hJobs.p,nJobs);
        }
        if(nWide) {
            memcpy((void*)hWide.p,vWide.data(),nWide*sizeof(uint));
            put(wide,hWide.p,nWide);
        }
        uint activeJelly=p.jelly;
        for(auto& b:bodies) if(b.start<=t) activeJelly=std::max(activeJelly,b.end);
        if(activeJelly) put(jelly,hJelly.p,activeJelly);
        if(!bodies.empty()) put(rigid,hRigid.p,bodies.size());
        each(p.water,Scatter{p,pos[cur].gpu,motion[cur].gpu,pos[1-cur].gpu,motion[1-cur].gpu,counts.gpu});
        cur=1-cur;
    };

    std::map<std::string,double> times;
    Clock::time_point t0;
    auto lap=[&](const char* name) {
        if(!o.profile) return;
        settle();
        auto now=Clock::now();
        double dt=std::chrono::duration<double>(now-t0).count();
        times[name]=times.count(name)?std::min(times[name],dt):dt;
        t0=now;
    };
    auto step=[&] {
        if(o.profile) {settle();t0=Clock::now();}
        groups(nWide,ClearBlocks{(Speed*)grid.gpu,wide.gpu});
        lap("clear");
        groups(nJobs,P2G{p,pos[cur].gpu,motion[cur].gpu,(Node*)grid.gpu,jobs.gpu});
        if(p.jelly) {
            each(knots,KnotClear{mean.gpu,force.gpu});
            each(p.jelly,KnotGather{p,jelly.gpu,ties.gpu,mean.gpu,rigid.gpu});
            each(p.jelly,JellyStress{p,jelly.gpu,ties.gpu,mean.gpu,mass.gpu,force.gpu,rigid.gpu});
            each(packed,PackClear{packs.gpu});
            each(p.jelly,PackJelly{p,jelly.gpu,ties.gpu,(float*)packs.gpu});
            each(p.jelly,JellyP2G{p,jelly.gpu,(Node*)grid.gpu,ties.gpu,force.gpu,mass.gpu,(const float*)packs.gpu});
        }
        lap("p2g");
        groups(nWide,Solve{p,(Speed*)grid.gpu,wide.gpu});
        lap("solve");
        groups(nJobs,G2P{p,pos[cur].gpu,motion[cur].gpu,(const Speed*)grid.gpu,jobs.gpu,(const float*)packs.gpu});
        if(p.jelly) each(p.jelly,JellyG2P{p,jelly.gpu,(const Speed*)grid.gpu,ties.gpu,rigid.gpu});
        if(p.ball<bodies.size()&&p.jelly>=bodies[p.ball].end) {
            const uint n=bodies[p.ball].end-bodies[p.ball].first;
            groups((n+4095)/4096,BallSum{jelly.gpu,ball.gpu,(float*)sums.gpu,n});
            each(1,BallMove{p,ball.gpu,sums.gpu});
            each(n,BallPlace{jelly.gpu,ball.gpu});
        }
        lap("g2p");
    };

    const float dctStep=.03125f;
    auto surface=[&](int frame) {
        zero(picked);
        zero(bornCount);
        each(voxels,ClearField{(i4*)grid.gpu});
        each(p.water,Splat{p,pos[cur].gpu,motion[cur].gpu,(Sum*)grid.gpu});
        if(p.jelly) each(p.jelly,SplatJelly{p,jelly.gpu,(Sum*)grid.gpu});
        each(voxels,Level{p,(const i4*)grid.gpu,phi0.gpu});
        each(voxels,Blur{p,phi0.gpu,phi0.gpu,phi1.gpu});
        each(voxels,Blur{p,phi1.gpu,phi0.gpu,phi2.gpu});
        each(voxels,Blur{p,phi2.gpu,phi0.gpu,phi1.gpu});
        each(voxels,Extend{p,phi1.gpu,phi0.gpu});
        Buffer<float> phi=phi0,c=phi1,d=phi2;
        each(voxels,Nearest{p,phi.gpu,c.gpu});
        for(int i=0;i<14;i++) {each(voxels,Eikonal{p,phi.gpu,c.gpu,d.gpu});std::swap(c,d);}
        each(voxels,Polish{p,c.gpu,d.gpu});
        Buffer<float> done=d;
        groups(bricks,PickBricks{p,done.gpu,picked.gpu,ids.gpu,sign.gpu});
        float scale=powf(.03f/o.dx,-3)*8;
        f4 rate={std::min(o.spray*scale,1.f),o.foam*scale,o.shear,0};
        p.seed=uint(frame+1);
        each(p.water,Births{p,pos[cur].gpu,motion[cur].gpu,done.gpu,bornCount.gpu,born.gpu,rate,maxBirths});
        if(o.preview&&frame%o.preview==0) {
            View v={};
            f3 c0={p.field.x*.52f,p.field.y*.3f,p.field.z*.5f};
            f3 e=c0+f3(-.12f,.34f,-1.05f)*float(p.field.x)*1.12f;
            f3 f=normalize(c0-e),r=normalize(cross(f3(0,1,0),f)),u=cross(f,r);
            v.eye=f4(e,0);v.front=f4(f,0);
            v.right=f4(r*.62f,0);v.up=f4(u*.62f,0);v.w=pw;v.h=ph;
            each(size_t(pw)*ph,Preview{p,done.gpu,v,image.gpu});
        }
        if(o.save) {
            each(bricks*flowLanes,ClearField{(i4*)grid.gpu});
            each(p.water,Coarse{p,pos[cur].gpu,motion[cur].gpu,(Sum*)grid.gpu});
            each(bricks,ReduceFlow{(const i4*)grid.gpu,low.gpu});
        }
        count_();
        uint nb=0;
        get(picked,&nb,1);
        if(nb>maxBricks) throw std::runtime_error("Too many surface bricks "+std::to_string(nb));
        if(o.save&&nb) groups(nb,Dct{p,done.gpu,ids.gpu,coeff.gpu,dctStep});
        if(o.preview&&frame%o.preview==0) {
            std::vector<uint> px(size_t(pw)*ph);
            get(image,px.data(),px.size());
            char name[64];
            snprintf(name,64,"/p%04d.ppm",frame);
            std::ofstream ppm(o.dir+name,std::ios::binary);
            ppm<<"P6 "<<pw<<" "<<ph<<" 255\n";
            auto src=(const uint8_t*)px.data();
            std::vector<uint8_t> rgb(size_t(pw)*ph*3);
            for(size_t i=0;i<size_t(pw)*ph;i++) memcpy(&rgb[i*3],src+i*4,3);
            ppm.write((const char*)rgb.data(),rgb.size());
        }
        return nb;
    };

    auto start=Clock::now();
    const int frames=int(lround(o.seconds*o.fps));
    count_();
    for(int frame=first;frame<=frames;frame++) {
        if(frame) {
            const int every=o.every;
            wake(w,(frame-1)/o.fps);
            for(int s=0;s<w.per;s++) {
                float t=(frame-1)/o.fps+s*p.dt;
                pad(w,t);
                place(w,t);
                if(s%every==0) sort(t);
                step();
                if((s+1)%every==0&&s+1<w.per) count_();
            }
        }
        pad(w,frame/o.fps);
        place(w,frame/o.fps);
        uint nb=surface(frame);
        uint bc[2]={};
        if(o.save||frame%30==0||frame<3) get(bornCount,bc,2);
        if(o.save) {
            uint births=std::min(bc[0],maxBirths);
            get(sign,hSign.data(),bricks);
            get(low,hLow.data(),bricks);
            if(births) get(born,hBorn.data(),births);
            if(p.jelly) get(jelly,hJelly.p,p.jelly);
            if(nb) {
                get(ids,hIds.data(),nb);
                get(coeff,hCoeff.data(),size_t(nb)*512);
            }
            out.save(w,Frame{nb,births,hSign.data(),hLow.data(),hBorn.data(),hJelly.p,hIds.data(),hCoeff.data()});
        }
        if(frame%30==0||frame<3) {
            if(samples) {
                each(samples,Sample{pos[cur].gpu,motion[cur].gpu,stats.gpu});
                get(stats,hStats.data(),samples);
            }
            double e=0,top=0,J=0;
            for(size_t i=0;i<samples;i++) {
                float v=hStats[i].x*o.dx/p.dt;
                if(!std::isfinite(v)) throw std::runtime_error("Not finite");
                e+=double(v)*v;top=std::max(top,double(v));J+=hStats[i].y;
            }
            size_t denom=std::max<size_t>(count/101,1);
            printf("t %.2f wall %.0fs rms %.2f max %.1f J %.4f bricks %u born %u isolated %u jobs %u wide %u\n",frame/o.fps,
                std::chrono::duration<double>(Clock::now()-start).count(),sqrt(e/denom),top,J/denom,nb,bc[0],bc[1],nJobs,nWide);
            fflush(stdout);
        }
        if(o.save&&o.checkpoint&&frame&&frame%o.checkpoint==0) {
            std::vector<Water> hw(count);
            std::vector<Motion> hm(count);
            if(count) {
                get(pos[cur],hw.data(),count);
                get(motion[cur],hm.data(),count);
            }
            if(jellyCount) get(jelly,hJelly.p,jellyCount);
            Ball hb={};
            get(ball,&hb,1);
            saveState(w,out,frame+1,hw.data(),hm.data(),hJelly.p,jellyCount,hb);
        }
    }
    out.drain(0);
    for(auto& [name,t]:times) printf("%s %.3f ms, %.2f G/s\n",name.c_str(),t*1e3,count/t/1e9);
}
