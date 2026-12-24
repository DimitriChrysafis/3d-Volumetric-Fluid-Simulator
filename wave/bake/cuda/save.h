#pragma once
#include "base.h"
#include "scene.h"
#include <zlib.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct Frame {
    uint nb,births;
    const signed char* sign;
    const i4* low;
    const Birth* born;
    const Jelly* jelly;
    const uint* ids;
    const int16_t* coeff;
};

inline const std::array<int,512>& dctOrder() {
    static const auto order=[]{
        std::array<int,512> o;
        for(int i=0;i<512;i++) o[i]=i;
        std::stable_sort(o.begin(),o.end(),[](int a,int b){
            auto k=[](int i){return (i&7)+(i>>3&7)+(i>>6);};
            return k(a)<k(b);
        });
        return o;
    }();
    return order;
}

inline void writeMeta(const World& w) {
    const auto& o=w.o;
    const auto& p=w.p;
    const auto& s=w.scene;
    const uint jellyCount=s.bodies.empty()?0u:s.bodies.back().end;
    const std::string path=o.dir+"/meta.json",tmp=path+".new";
    {
        std::ofstream meta(tmp,std::ios::trunc);
        meta<<"{\"field\":["<<p.field.x<<","<<p.field.y<<","<<p.field.z<<"],\"dx\":"<<o.dx<<",\"voxel\":"<<o.dx/o.fine<<",\"lo\":"<<w.wall*o.dx
            <<",\"tank\":["<<w.tank.x<<","<<w.tank.y<<","<<w.tank.z<<"],\"glass\":"<<s.glass<<",\"ramp\":["<<s.rampX<<","<<s.rampS<<"],\"fps\":"<<o.fps<<",\"half\":"<<w.half
            <<",\"water\":"<<p.water<<",\"gravity\":"<<w.gravity<<",\"jelly\":"<<jellyCount<<",\"substeps\":"<<w.per<<",\"step\":0.03125,\"cells\":["<<p.cells.x<<","<<p.cells.y<<","<<p.cells.z<<"],\"bodies\":[";
        for(size_t i=0;i<s.bodies.size();i++) {
            const auto& b=s.bodies[i];
            meta<<(i?",":"")<<"{\"shape\":"<<b.shape<<",\"size\":"<<b.size<<",\"yaw\":"<<b.yaw<<",\"start\":"<<b.start
                <<",\"at\":["<<b.at.x<<","<<b.at.y<<","<<b.at.z<<"],\"v\":["<<b.v.x<<","<<b.v.y<<","<<b.v.z<<"],\"color\":["<<b.color.x<<","<<b.color.y<<","<<b.color.z<<"]}";
        }
        meta<<"],\"plate\":"<<s.plate<<",\"gates\":[";
        for(size_t i=0;i<s.gates.size();i++) {
            const auto& g=s.gates[i];
            meta<<(i?",":"")<<"{\"from\":"<<g.from<<",\"to\":"<<g.to<<",\"top\":"<<g.top<<",\"start\":"<<g.start<<",\"time\":"<<g.time<<"}";
        }
        meta<<"]}\n";
        meta.flush();
        meta.close();
        if(!meta) {
            std::error_code ec;
            std::filesystem::remove(tmp,ec);
            throw std::runtime_error("Write failed");
        }
    }
    std::filesystem::rename(tmp,path);
}

struct Writer {
    size_t offset=0;
    std::ofstream file,index;
    std::deque<std::future<std::vector<uint8_t>>> writing;

    Writer(const World& w) {
        if(!w.o.dir.empty()) std::filesystem::create_directories(w.o.dir);
        if(w.o.save&&!w.o.resume) {
            for(auto name:{"/state","/frames.txt","/frames.raw"})
                if(std::filesystem::exists(w.o.dir+name)) throw std::runtime_error("Folder already holds a run");
            open(w,std::ios::trunc);
        }
    }

    void open(const World& w,std::ios::openmode mode) {
        if(file.is_open()) file.close();
        if(index.is_open()) index.close();
        file.open(w.o.dir+"/frames.raw",std::ios::binary|mode);
        index.open(w.o.dir+"/frames.txt",mode);
        if(!file||!index) throw std::runtime_error("Open failed");
        writeMeta(w);
    }

    void drain(size_t keep) {
        while(writing.size()>keep) {
            auto fut=std::move(writing.front());
            writing.pop_front();
            auto data=fut.get();
            file.write((const char*)data.data(),std::streamsize(data.size()));
            if(!file.flush()) throw std::runtime_error("Write failed");
            index<<offset<<" "<<data.size()<<std::endl;
            if(!index) throw std::runtime_error("Write failed");
            offset+=data.size();
        }
        if(!keep&&file.is_open()&&!file.flush()) throw std::runtime_error("Write failed");
    }

    void save(const World& w,const Frame& f) {
        if(!w.o.save) return;
        if(!file.is_open()) open(w,std::ios::app);
        const auto& o=w.o;
        const auto& p=w.p;
        const auto& bodies=w.scene.bodies;
        const size_t bricks=size_t(p.field.x)*p.field.y*p.field.z/512;
        const int L=12;
        std::vector<uint8_t> raw;
        auto put=[&](const void* d,size_t n){if(n) raw.insert(raw.end(),(const uint8_t*)d,(const uint8_t*)d+n);};
        raw.reserve(1030ull*f.nb+bricks*7+size_t(f.births)*32+100000);
        uint head[5]={f.nb,f.births,uint(bricks),uint(L),uint(bodies.size())};
        put(head,20);
        float pad=(p.pad-float(w.wall))*o.dx;
        put(&pad,4);
        put(f.sign,bricks);
        std::vector<int16_t> v(bricks*3);
        for(size_t i=0;i<bricks;i++) if(f.low[i].x>0) {
            const int u[3]={f.low[i].y,f.low[i].z,f.low[i].w};
            for(int a=0;a<3;a++)
                v[i*3+a]=int16_t(std::clamp(std::lroundf(float(u[a])/f.low[i].x/32.f/p.dt*o.dx*1000),-32767l,32767l));
        }
        put(v.data(),v.size()*2);
        put(f.born,size_t(f.births)*sizeof(Birth));
        for(const auto& b:bodies) {
            const Jelly* q=f.jelly;
            const float count=float(b.end-b.first);
            f3 mx(0),mr(0);
            for(uint i=b.first;i<b.end;i++) {mx+=q[i].x.xyz()-q[b.first].x.xyz();mr+=q[i].rest.xyz();}
            mx=mx/count+q[b.first].x.xyz();mr/=count;
            m3 P(f3(0),f3(0),f3(0)),Q(f3(0),f3(0),f3(0));
            for(uint i=b.first;i<b.end;i++) {
                f3 x=q[i].x.xyz()-mx,r=q[i].rest.xyz()-mr;
                for(int a=0;a<3;a++) {P[a]+=x*r[a];Q[a]+=r*r[a];}
            }
            m3 A=P*inverse(Q),I=inverse(A);
            std::vector<f4> node(L*L*L,f4(0));
            for(uint i=b.first;i<b.end;i++) {
                f3 xi=I*(q[i].x.xyz()-mx)+mr,e=q[i].rest.xyz()-xi;
                if(length(e)>.3f) continue;
                f3 g=(xi+f3(w.half))/(2*w.half)*float(L-1);
                g=::clamp(g,f3(0),f3(L-1.001f));
                i3 n=toI(g);
                f3 u=g-toF(n);
                for(int k=0;k<8;k++) {
                    int x=k&1,y=k>>1&1,z=k>>2;
                    float wt=(x?u.x:1-u.x)*(y?u.y:1-u.y)*(z?u.z:1-u.z);
                    node[n.x+x+L*(n.y+y+L*(n.z+z))]+=f4(e,1)*wt;
                }
            }
            std::vector<uint8_t> set(node.size());
            for(size_t i=0;i<node.size();i++) if(node[i].w>1) {node[i]=f4(node[i].xyz()/node[i].w,1);set[i]=1;} else node[i]=f4(0);
            for(int pass=0;pass<40;pass++) {
                auto old=node;
                for(int z=0;z<L;z++) for(int y=0;y<L;y++) for(int x=0;x<L;x++) {
                    size_t i=x+L*(y+L*z);
                    if(set[i]) continue;
                    f4 sum(0);
                    auto tap=[&](int a,int d,int c) {
                        if(a>=0&&d>=0&&c>=0&&a<L&&d<L&&c<L&&old[a+L*(d+L*c)].w>0) sum+=f4(old[a+L*(d+L*c)].xyz(),1);
                    };
                    tap(x-1,y,z);tap(x+1,y,z);tap(x,y-1,z);tap(x,y+1,z);tap(x,y,z-1);tap(x,y,z+1);
                    if(sum.w>0) node[i]=f4(sum.xyz()/sum.w,1);
                }
            }
            f3 c=(mx-f3(float(w.wall)))*o.dx;
            float pose[15];
            for(int a=0;a<3;a++) {for(int d=0;d<3;d++) pose[a*3+d]=A[a][d]*o.dx;pose[9+a]=c[a];pose[12+a]=mr[a];}
            put(pose,60);
            std::vector<int16_t> e(node.size()*3);
            for(size_t i=0;i<node.size();i++) {
                f3 d=node[i].xyz();
                for(int a=0;a<3;a++) e[i*3+a]=int16_t(std::lroundf(::clamp(d[a],-1.f,1.f)*20000));
            }
            put(e.data(),e.size()*2);
        }
        std::vector<std::pair<uint,uint>> keys(f.nb);
        for(uint i=0;i<f.nb;i++) keys[i]={f.ids[i],i};
        std::sort(keys.begin(),keys.end());
        std::vector<uint> list(f.nb);
        for(uint i=0;i<f.nb;i++) list[i]=keys[i].first;
        put(list.data(),size_t(f.nb)*4);
        std::vector<int16_t> c(size_t(f.nb)*512);
        if(f.nb) memcpy(c.data(),f.coeff,c.size()*2);
#ifdef __CUDACC__
        const size_t keep=std::min<size_t>(std::max<size_t>(std::thread::hardware_concurrency()/2,1),8);
#else
        const size_t keep=0;
#endif
        drain(keep);
        writing.push_back(std::async(std::launch::async,[raw=std::move(raw),keys=std::move(keys),c=std::move(c)]() mutable {
            const auto& order=dctOrder();
            const size_t n=keys.size(),at=raw.size();
            raw.resize(at+n*1024);
            uint8_t* dst=raw.data()+at;
            for(int k=0;k<512;k++) for(size_t i=0;i<n;i++) {
                int16_t val=c[size_t(keys[i].second)*512+order[k]];
                memcpy(dst,&val,2);
                dst+=2;
            }
            uLongf size=compressBound(uLong(raw.size()));
            std::vector<uint8_t> out(size+8);
            uint64_t full=raw.size();
            memcpy(out.data(),&full,8);
            if(compress2(out.data()+8,&size,raw.data(),uLong(raw.size()),2)!=Z_OK) throw std::runtime_error("zlib failed");
            out.resize(size+8);
            return out;
        }));
    }
};

template<class P,class F> inline void chunked(P p,size_t n,F f) {
    constexpr size_t step=size_t(1)<<30;
    for(size_t at=0;at<n;at+=step) f(p+at,std::min(n-at,step));
}

inline void saveState(World& w,Writer& out,int first,const Water* water,const Motion* motion,const Jelly* jelly,size_t jellyCount,const Ball& ball) {
    out.drain(0);
    if(out.file.is_open()&&!out.file.flush()) throw std::runtime_error("Write failed");
    if(out.index.is_open()&&!out.index.flush()) throw std::runtime_error("Write failed");
    const std::string path=w.o.dir+"/state",tmp=path+".new";
    {
        std::ofstream f(tmp,std::ios::binary|std::ios::trunc);
        auto write=[&](const void* d,size_t n){chunked((const char*)d,n,[&](const char* p,size_t m){f.write(p,std::streamsize(m));});};
        write(&first,sizeof first);
        write(&out.offset,sizeof out.offset);
        write(w.fall.data(),w.fall.size()*sizeof(float));
        write(w.turn.data(),w.turn.size()*sizeof(f4));
        write(water,size_t(w.p.water)*sizeof(Water));
        write(motion,size_t(w.p.water)*sizeof(Motion));
        write(jelly,jellyCount*sizeof(Jelly));
        write(&ball,sizeof(Ball));
        f.flush();
        f.close();
        if(!f) {
            std::error_code ec;
            std::filesystem::remove(tmp,ec);
            throw std::runtime_error("Checkpoint failed");
        }
    }
    std::filesystem::rename(tmp,path);
}

inline int loadState(World& w,Writer& out,Water* water,Motion* motion,Jelly* jelly,size_t jellyCount,Ball& ball) {
    const std::string path=w.o.dir+"/state";
    out.drain(0);
    if(out.file.is_open()) out.file.close();
    if(out.index.is_open()) out.index.close();
    int first=0;
    size_t offset=0;
    w.fall.resize(w.scene.bodies.size());
    w.turn.resize(w.scene.bodies.size());
    std::ifstream in(path,std::ios::binary);
    auto read=[&](void* d,size_t n){chunked((char*)d,n,[&](char* p,size_t m){in.read(p,std::streamsize(m));});};
    read(&first,sizeof first);
    read(&offset,sizeof offset);
    read(w.fall.data(),w.fall.size()*sizeof(float));
    read(w.turn.data(),w.turn.size()*sizeof(f4));
    read(water,size_t(w.p.water)*sizeof(Water));
    read(motion,size_t(w.p.water)*sizeof(Motion));
    read(jelly,jellyCount*sizeof(Jelly));
    read(&ball,sizeof(Ball));
    const std::string rawPath=w.o.dir+"/frames.raw",txtPath=w.o.dir+"/frames.txt",txtTmp=txtPath+".new";
    std::ifstream old(txtPath);
    std::ostringstream text;
    size_t end=0,got=0;
    if(first>=0) {
        for(size_t at,n;got<size_t(first)&&old>>at>>n&&at==end;got++) {text<<at<<" "<<n<<"\n";end+=n;}
    }
    std::error_code ec;
    const auto rawSize=std::filesystem::file_size(rawPath,ec);
    if(!in||in.peek()!=EOF||first<0||got!=size_t(first)||end!=offset||ec||offset>rawSize) throw std::runtime_error("Bad checkpoint");
    old.close();
    if(!w.o.save) return first;
    std::filesystem::resize_file(rawPath,offset);
    {
        std::ofstream t(txtTmp,std::ios::trunc);
        t<<text.str();
        t.flush();
        t.close();
        if(!t) {
            std::filesystem::remove(txtTmp,ec);
            throw std::runtime_error("Write failed");
        }
    }
    std::filesystem::rename(txtTmp,txtPath);
    std::filesystem::remove(path+".new",ec);
    out.offset=offset;
    out.open(w,std::ios::app);
    return first;
}
