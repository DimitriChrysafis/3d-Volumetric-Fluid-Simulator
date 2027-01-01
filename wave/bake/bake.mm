#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <zlib.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "shared.h"

using namespace std;
using simd::float3;using simd::float4;using simd::int3;using simd::float3x3;
using Buffer=id<MTLBuffer>;
using Clock=chrono::steady_clock;

struct Slice {
    Buffer b;
    size_t offset;
    Slice(Buffer b,size_t offset=0):b(b),offset(offset){}
    Slice at(size_t n) const {return Slice(b,offset+n);}
    void* data() const {return (uint8_t*)b.contents+offset;}
};
struct Job { unsigned start,end,block,pad; };
struct Body { int shape; float size,yaw,start,stiff,weight; float3 at,v,color; unsigned first,end; };
struct Gate { float from,to,top,start,time,low,high; };
struct Scene {
    float3 tank;
    float glass,home,plate,rampX,rampS;
    function<float(float3)> level;
    function<float(float)> paddle;
    vector<Gate> gates;
    vector<Body> bodies;
    float pace=1;
};

struct Options {
    string dir="out",shapes,scene="waves";
    float dx=.05f,seconds=56,fps=30,ppc=8,fine=.8f,flip=.98f,cfl=.5f,sound=32,relax=.02f,support=1.9f;
    float young=450000,calm=.8f,shove=250,part=1.5f,own=.004f,bounce=.42f,hold=8,foam=.02f,spray=.12f,shear=.12f;
    int save=1,every=14,checkpoint=0,resume=0;
};

int main(int argc,char** argv) { @autoreleasepool {
    Options o;
    map<string,float*> numbers={{"dx",&o.dx},{"seconds",&o.seconds},{"fps",&o.fps},{"ppc",&o.ppc},{"fine",&o.fine},{"flip",&o.flip},
        {"cfl",&o.cfl},{"sound",&o.sound},{"relax",&o.relax},{"support",&o.support},{"young",&o.young},{"calm",&o.calm},{"shove",&o.shove},{"part",&o.part},{"own",&o.own},{"bounce",&o.bounce},{"hold",&o.hold},
        {"foam",&o.foam},{"spray",&o.spray},{"shear",&o.shear}};
    for(int i=1;i<argc;i++) {
        string a=argv[i];
        auto n=a.find('=');
        string k=a.substr(0,n),v=a.substr(n+1);
        if(k=="dir") o.dir=v;
        else if(k=="shapes") o.shapes=v;
        else if(k=="scene") o.scene=v;
        else if(k=="save") o.save=stoi(v);
        else if(k=="every") o.every=stoi(v);
        else if(k=="checkpoint") o.checkpoint=stoi(v);
        else if(k=="resume") o.resume=stoi(v);
        else if(numbers.count(k)) *numbers[k]=stof(v);
        else throw runtime_error("Unknown option "+k);
    }
    filesystem::create_directories(o.dir);

    const int wall=4,tile=1000;
    auto ease=[](float x){x=clamp(x,0.f,1.f);return x*x*x*(10-15*x+6*x*x);};
    const float3 orange={.92f,.20f,.07f},green={.05f,.36f,.17f},yellow={.95f,.52f,.03f},purple={.42f,.10f,.55f};
    Scene waves={
        .tank={16.f,5.f,6.f},.glass=5.f,.home=1.5f,.plate=3.3f,.rampX=10.6f,.rampS=.23f,
        .level=[](float3 x) {
            float front=4.4f+.17f*sinf(2.1f*x.z+.5f)+.06f*sinf(5.7f*x.z+1.3f)+.02f*sinf(13.f*x.z+4*x.y)+.05f*sinf(1.9f*x.y+x.z);
            return x.x<front?2.9f:.42f+.012f*sinf(2.3f*x.x+1.1f*x.z)+.007f*sinf(5.1f*x.x-3.7f*x.z);
        },
        .paddle=[&](float t) {
            auto train=[&](float a,float b,float size,float period) {
                return size*ease((t-a)/2)*ease((b-t)/2)*sinf(2*M_PI*(t-a)/period);
            };
            return 1.5f+train(11.5f,22,.4f,2.3f)+train(26.5f,40,.62f,2.8f)
                -1.2f*ease((t-42.3f)/2.8f)+2.2f*ease((t-45.1f)/1.5f)-1.f*ease((t-48)/5.f);
        },
        .gates={},
        .bodies={
            {0,1.6f,-.5f,0,1,.35f,{6.5f,0,2.1f},{},orange,0,0},
            {1,3.6f,1.15f,0,1.5f,.525f,{9.2f,0,4.1f},{},green,0,0},
            {2,1.5f,-1.9f,0,.5f,.175f,{8.7f,0,1.5f},{},yellow,0,0},
            {2,.8f,.7f,14.f,.5f,.175f,{7.2f,4.3f,3.9f},{.4f,-3.f,0},yellow,0,0},
            {2,.7f,2.4f,14.6f,.5f,.175f,{9.4f,4.3f,2.2f},{0,-3.f,.4f},yellow,0,0},
            {2,.75f,-1.f,15.3f,.5f,.175f,{5.6f,4.3f,1.6f},{.3f,-3.f,.3f},yellow,0,0},
            {0,1.3f,2.2f,25.f,1,.35f,{8.2f,4.1f,3.2f},{0,-5.f,0},purple,0,0},
        },
    };
    Scene dam={
        .tank={27.f,14.f,7.f},.glass=10.5f,.home=0,.plate=0,.rampX=15.5f,.rampS=.4f,
        .level=[](float3 x) {return x.x<3.5f?6.6f:x.x<8.4f?5.3f:x.x>20.4f?8.f:0.f;},
        .paddle=[](float){return 0.f;},
        .gates={{8.2f,8.55f,5.8f,3.f,.5f,3.65f,8.2f},{3.3f,3.65f,7.f,14.f,.5f,0,3.3f},{20.2f,20.55f,8.4f,27.f,.5f,20.55f,27}},
        .bodies={
            {2,1.3f,.4f,0,.5f,.175f,{5.9f,5.4f,3.2f},{},yellow,0,0},
            {2,1.1f,-2.2f,0,.5f,.175f,{23.6f,8.1f,2.6f},{},yellow,0,0},
            {2,1.2f,1.9f,0,.5f,.175f,{1.6f,6.7f,4.2f},{},yellow,0,0},
            {1,6.2f,.12f,.85f,1.6f,.45f,{13.8f,11.4f,2.45f},{0,-19.f,0},green,0,0},
            {3,1.6f,.6f,.95f,1,1.4f,{12.7f,12.2f,5.7f},{0,-26.f,0},{.04f,.26f,.75f},0,0},
            {0,2.5f,-.5f,1.05f,.35f,.35f,{10.5f,11.9f,5.1f},{0,-20.f,0},orange,0,0},
        },
        .pace=2,
    };
    if(o.scene!="waves"&&o.scene!="dam") throw runtime_error("Unknown scene "+o.scene);
    Scene& scene=o.scene=="dam"?dam:waves;
    const float3 tank=simd::round(scene.tank/o.dx)*o.dx;
    const float home=scene.home,rampX=scene.rampX,rampS=scene.rampS;
    auto& paddle=scene.paddle;
    auto& level=scene.level;
    auto& bodies=scene.bodies;
    auto& gates=scene.gates;
    const float pace=scene.pace,gravity=9.81f*pace*pace;
    o.sound*=pace;o.part*=pace;o.hold*=pace;o.calm*=pace;o.own/=pace;
    o.young*=pace*pace;o.shove*=pace*pace;

    Params p={};
    for(int a=0;a<3;a++) {
        p.lo[a]=wall;
        p.hi[a]=wall+(unsigned)lround(tank[a]/o.dx);
        p.cells[a]=(p.hi[a]+wall+1+7)/8*8;
        p.blocks[a]=p.cells[a]/4;
        p.field[a]=(unsigned)ceil(p.cells[a]*o.fine/8)*8;
    }
    if(p.hi.x>=1024) throw runtime_error("Tank too long for this dx");
    p.pad=wall+home/o.dx;p.rampX=wall+rampX/o.dx;p.rampS=rampS;p.fastest=3.f/o.every;
    p.dx=o.dx;p.fine=o.fine;p.flip=o.flip;p.relax=o.relax;p.support=o.support;p.calm=o.calm;
    p.pace=pace;p.gates=(unsigned)gates.size();
    for(auto& g:gates) {g.from=roundf(g.from/o.dx)*o.dx;g.to=roundf(g.to/o.dx)*o.dx;}
    const int per=ceil(1/o.fps/(o.cfl*o.dx/o.sound));
    p.dt=1/o.fps/per;
    p.cfl=o.sound*p.dt/o.dx;
    p.gravity=gravity*p.dt*p.dt/o.dx;
    p.rho=1/o.ppc;
    float nu=.3f,mu=o.young/(2*(1+nu)),la=o.young*nu/((1+nu)*(1-2*nu)),nd=p.dt*p.dt/(o.dx*o.dx*1000);
    p.mu=mu*nd;p.lambda=la*nd;

    p.pack=1/clamp(.08f/o.dx,1.5f,2.5f);
    for(int a=0;a<3;a++) p.packs[a]=(unsigned)ceil(p.cells[a]*p.pack)+4;
    p.packs.w=(unsigned)bodies.size()+2;
    p.own=expf(-p.dt/o.own);
    p.shove=o.shove*p.dt*p.dt/(o.dx*o.dx)*p.pack;

    const int sn=160;
    const float half_=.62f;
    const size_t cube=sn*sn*sn;
    vector<float> sdf(filesystem::file_size(o.shapes)/4);
    if(!ifstream(o.shapes,ios::binary).read((char*)sdf.data(),sdf.size()*4)) throw runtime_error("Missing shapes");
    auto toRest=[&](const Body& b,float3 x) {
        float c=cosf(b.yaw),s=sinf(b.yaw);
        x=(x-b.at)/b.size;
        return simd_make_float3(c*x.x-s*x.z,x.y,s*x.x+c*x.z);
    };
    auto fromRest=[&](const Body& b,float3 x) {
        float c=cosf(b.yaw),s=sinf(b.yaw);
        return simd_make_float3(c*x.x+s*x.z,x.y,-s*x.x+c*x.z)*b.size+b.at;
    };
    auto shape=[&](int id,float3 r) {
        float3 g=(r+half_)/(2*half_)*sn-.5f;
        if(simd_reduce_min(g)<0||simd_reduce_max(g)>sn-1.01f) return 1.f;
        int3 b=simd_int(g);
        float3 f=g-simd_float(b);
        float s=0;
        for(int k=0;k<8;k++) {
            int i=k&1,j=k>>1&1,l=k>>2;
            s+=(i?f.x:1-f.x)*(j?f.y:1-f.y)*(l?f.z:1-f.z)*sdf[id*cube+b.x+i+sn*(b.y+j+sn*(b.z+l))];
        }
        return s;
    };
    for(auto& b:bodies) if(b.start==0&&b.at.y==0) {
        int low=sn;
        for(size_t i=0;i<cube;i++) if(sdf[b.shape*cube+i]<0) low=min(low,(int)(i/sn%sn));
        b.at.y=b.size*(half_-(low-.5f)/sn*2*half_)+1.5f*o.dx;
    }

    auto device=MTLCreateSystemDefaultDevice();
    NSError* error=nil;
    auto path=filesystem::path(argv[0]).parent_path()/"default.metallib";
    auto lib=[device newLibraryWithURL:[NSURL fileURLWithPath:@(path.c_str())] error:&error];
    if(!lib) throw runtime_error(error.localizedDescription.UTF8String);
    map<string,id<MTLComputePipelineState>> pipes;
    for(NSString* name in lib.functionNames) {
        pipes[name.UTF8String]=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        if(!pipes[name.UTF8String]) throw runtime_error(error.localizedDescription.UTF8String);
    }
    auto queue=[device newCommandQueue];
    auto alloc=[&](size_t n) {
        Buffer b=[device newBufferWithLength:max<size_t>(n,16) options:MTLResourceStorageModeShared];
        if(!b) throw runtime_error("Allocation failed");
        return b;
    };

    const float side=o.dx/cbrtf(o.ppc);
    const int3 lattice={(int)lround(tank.x/side),(int)(tank.y/side),(int)lround(tank.z/side)};
    const float clear=.35f*o.dx;
    auto wet=[&](float3 x) {
        if(x.y>=level(x)||x.x<home+.1f*side||x.y<rampS*(x.x-rampX)+.1f*side) return false;
        for(auto& g:gates) if(x.x>g.from-.1f*side&&x.x<g.to+.1f*side) return false;
        for(auto& b:bodies) if(b.start==0&&shape(b.shape,toRest(b,x))*b.size<=clear) return false;
        return true;
    };
    const int cores=thread::hardware_concurrency();
    vector<vector<Water>> parts(o.resume?0:lattice.z);
    vector<size_t> sizes(lattice.z);
    {
        vector<thread> pool_;
        atomic<int> next=0;
        for(int t=0;t<cores;t++) pool_.emplace_back([&]{
            for(int k;(k=next++)<lattice.z;) {
                size_t n=0;
                mt19937 rng(k*7919+17);
                uniform_real_distribution<float> r(-.27f,.27f);
                for(int j=0;j<lattice.y;j++) for(int i=0;i<lattice.x;i++) {
                    float3 x=simd_make_float3(i+.5f+r(rng),j+.5f+r(rng),k+.5f+r(rng))*side;
                    float top=level(x);
                    x.y-=gravity/(o.sound*o.sound)*x.y*(top-.5f*x.y);
                    if(!wet(x)) continue;
                    if(o.resume) {n++;continue;}
                    float J=1-gravity*(top-x.y)/(o.sound*o.sound);
                    float3 c=(x/o.dx+wall)*2097152.f;
                    parts[k].push_back({(unsigned)c.x,(unsigned)c.y,(unsigned)c.z,J});
                }
                sizes[k]=o.resume?n:parts[k].size();
            }
        });
        for(auto& t:pool_) t.join();
    }
    size_t count=0;
    for(auto n:sizes) count+=n;
    p.water=(unsigned)count;
    static_assert(sizeof(Water)==16&&sizeof(Motion)==16&&sizeof(simd_uint4)==16);
    const size_t stream=count*16;
    const size_t cells=(size_t)p.cells.x*p.cells.y*p.cells.z,blocks=cells/64;
    const size_t voxels=(size_t)p.field.x*p.field.y*p.field.z,bricks=voxels/512;
    const size_t gridBytes=max({cells*32,voxels*20,stream+((count*4+255)&~size_t(255))});
    Buffer arena=alloc(stream+gridBytes);
    Slice pos=arena,perm(arena,stream),tmp(arena,gridBytes),grid(arena,stream);
    size_t at=0;
    for(auto& a:parts) if(!a.empty()) {
        memcpy((Water*)pos.data()+at,a.data(),a.size()*sizeof(Water));
        at+=a.size();
    }
    vector<vector<Water>>().swap(parts);
    vector<Jelly> body;
    for(auto& b:bodies) {
        b.first=(unsigned)body.size();
        float r=b.size*half_;
        for(float z=-r;z<r;z+=side) for(float y=-r;y<r;y+=side) for(float x=-r;x<r;x+=side) {
            float3 q=simd_make_float3(x,y,z)/b.size;
            float d=shape(b.shape,q);
            if(d>0) continue;
            Jelly s={};
            float3 at=fromRest(b,q);
            if(simd_reduce_min(simd_min(at,tank-at))<0) throw runtime_error("A body starts outside the tank");
            s.x=simd_make_float4(at/o.dx+wall,b.stiff);
            s.v=simd_make_float4(b.v*p.dt/o.dx,b.weight);
            s.turn=simd_make_float4(0,sinf(b.yaw/2),0,cosf(b.yaw/2));
            s.rest=simd_make_float4(q,d*b.size/o.dx);
            body.push_back(s);
        }
        b.end=(unsigned)body.size();
        if(b.weight>1) continue;
        vector<float> height;
        height.reserve(b.end-b.first);
        for(unsigned i=b.first;i<b.end;i++) height.push_back(body[i].rest.y);
        auto keel=height.begin()+height.size()*(b.shape==2?15:18)/100;
        nth_element(height.begin(),keel,height.end());
        for(unsigned i=b.first;i<b.end;i++) if(body[i].rest.y<*keel) body[i].v.w=1.5f;
    }
    auto place=[&](float t) {
        auto top=[&](const Gate& g,float t){return g.top*(1-ease((t-g.start)/g.time));};
        for(size_t i=0;i<gates.size();i++) {
            auto& g=gates[i];
            p.gate[i]=simd_make_float4(wall+g.from/o.dx,wall+g.to/o.dx,wall+top(g,t)/o.dx,(top(g,t+p.dt)-top(g,t))/o.dx);
            p.lake[i]=simd_make_float4(wall+g.low/o.dx,wall+g.high/o.dx,t<g.start?expf(-1.5f*pace*p.dt):1,0);
        }
    };
    auto wake=[&](float t){p.jelly=0;for(auto& b:bodies) if(b.start<=t+1e-4f) p.jelly=b.end;};
    wake(0);

    vector<float>().swap(sdf);
    const size_t jellyCount=body.size();
    Buffer jelly=alloc(jellyCount*sizeof(Jelly));
    if(jellyCount) memcpy(jelly.contents,body.data(),jelly.length);
    vector<Jelly>().swap(body);
    auto seed=(const Jelly*)jelly.contents;
    const float knot=1.5f;
    Buffer ties=alloc(jellyCount*sizeof(Tie));
    auto tie=(Tie*)ties.contents;
    vector<float4> still;
    for(size_t k=0;k<bodies.size();k++) {
        auto& b=bodies[k];
        const float r=b.size*half_/o.dx;
        const unsigned n=(unsigned)ceil(2*r/knot)+5,base=(unsigned)still.size();
        still.resize(base+(size_t)n*n*n);
        auto each=[&](unsigned i,auto f) {
            float3 g=tie[i].at.xyz,c=simd::floor(g+.5f),d=g-c;
            float3 w[3]={.5f*(.5f-d)*(.5f-d),.75f-d*d,.5f*(.5f+d)*(.5f+d)},s[3]={d-.5f,-2*d,d+.5f};
            for(int m=0;m<27;m++) {
                int x=m%3,y=m/3%3,z=m/9;
                f(still[base+(size_t)c.x-1+x+n*((size_t)c.y-1+y+n*((size_t)c.z-1+z))],w[x].x*w[y].y*w[z].z,
                    simd_make_float3(s[x].x*w[y].y*w[z].z,w[x].x*s[y].y*w[z].z,w[x].x*w[y].y*s[z].z));
            }
        };
        auto cells=[&](unsigned i){return seed[i].rest.xyz*b.size/o.dx;};
        for(unsigned i=b.first;i<b.end;i++) {
            tie[i].at=simd_make_float4((cells(i)+r)/knot+2,.15f);
            tie[i].grid=simd_make_uint4(base,n,n,(unsigned)k);
            each(i,[&](float4& v,float w,float3){v+=simd_make_float4(cells(i),1)*(w*seed[i].v.w);});
        }
        for(unsigned i=b.first;i<b.end;i++) {
            float3x3 D=simd_diagonal_matrix(simd_make_float3(.15f,.15f,.15f));
            float3 mean=0;
            each(i,[&](float4& v,float w,float3 g){float3 x=v.xyz/v.w;mean+=x*w;for(int a=0;a<3;a++) D.columns[a]+=x*g[a];});
            tie[i].inv=simd_inverse(D);
            tie[i].gap=simd_make_float4(cells(i)-mean,0);
        }
    }
    const size_t knots=max<size_t>(still.size(),1);
    Buffer mass=alloc(knots*4),rigid=alloc(bodies.size()*sizeof(Rigid));
    const size_t packed=((size_t)p.packs.x*p.packs.y*p.packs.z*p.packs.w+3)/4;
    Buffer ball=alloc(sizeof(Ball)),sums=alloc(32);
    memset(sums.contents,0,32);
    p.ball=~0u;
    for(auto& b:bodies) if(b.shape==3) {
        p.ball=(unsigned)(&b-&bodies[0]);
        *(Ball*)ball.contents={.center=simd_make_float4(b.at/o.dx+wall,0),.v=simd_make_float4(b.v*p.dt/o.dx,0),.turn=seed[b.first].turn,
            .radius=.5f*b.size/o.dx,.scale=b.size/o.dx,.mass=float(b.end-b.first),.first=b.first};
    }
    for(size_t i=0;i<still.size();i++) ((float*)mass.contents)[i]=still[i].w;
    vector<float4>().swap(still);
    Slice motion=alloc(stream),affine=alloc(stream);
    if(!o.resume) {
        auto m=(Motion*)motion.data();
        for(size_t i=0;i<count;i++) m[i]={0,0,0,0x3c000000};
        memset(affine.data(),0,stream);
    }
    Buffer counts=alloc(blocks*4),spare=alloc(blocks*4),jobs=alloc(blocks*16*2),wide=alloc(blocks*4);
    Buffer picked=alloc(16),ids=alloc(bricks*4),sign=alloc(bricks);
    const unsigned maxBricks=(unsigned)min<size_t>(bricks,140000),maxBirths=400000;
    static_assert(flowLanes*16<=512*2);
    Buffer packs=alloc(packed*16),bornCount=alloc(16);
    const size_t stride=(knots*16+255)&~size_t(255);
    const unsigned bornCap=o.save?maxBirths:0;
    Buffer born=alloc(max(2*stride,bornCap*sizeof(Birth)));
    Slice mean=born,force(born,stride);

    printf("water %zu jelly %zu cells %ux%ux%u field %ux%ux%u steps/frame %d dt %.3g cfl %.3f memory %.2f GB\n",count,jellyCount,
        p.cells.x,p.cells.y,p.cells.z,p.field.x,p.field.y,p.field.z,per,p.dt,p.cfl,device.currentAllocatedSize/1e9);
    fflush(stdout);

    bool hasPacks=false;
    unsigned nJobs=0,nWide=0;
    id<MTLCommandBuffer> cmd=nil;
    id<MTLComputeCommandEncoder> enc=nil;
    auto begin=[&]{cmd=[queue commandBuffer];enc=[cmd computeCommandEncoder];};
    auto finish=[&](bool wait) {
        [enc endEncoding];
        [cmd commit];
        if(wait) {
            [cmd waitUntilCompleted];
            if(cmd.status!=MTLCommandBufferStatusCompleted) throw runtime_error(cmd.error.localizedDescription.UTF8String);
        }
        enc=nil;
    };
    auto bind=[&](const char* name,initializer_list<Slice> buffers,bool params=true) {
        [enc setComputePipelineState:pipes.at(name)];
        int i=0;
        if(params) [enc setBytes:&p length:sizeof p atIndex:i++];
        for(const auto& s:buffers) [enc setBuffer:s.b offset:s.offset atIndex:i++];
        return i;
    };
    auto run=[&](size_t n,unsigned w=256){[enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(w,1,1)];};

    auto count_=[&] {
        swap(counts,spare);
        memset(counts.contents,0,counts.length);
        bind("countBlocks",{pos,counts});run(p.water);
    };
    vector<float> fall(bodies.size());
    vector<simd_quatf> turn;
    for(auto& b:bodies) turn.push_back(simd_quaternion(b.yaw,simd_make_float3(0,1,0)));
    auto sort=[&](float t) {
        auto c=(unsigned*)counts.contents;
        auto job=(Job*)jobs.contents;
        vector<uint8_t> mark(blocks);
        nJobs=0;
        unsigned at=0;
        auto spread=[&](int x,int y,int z) {
            for(int k=max(0,z-1);k<=min<int>(p.blocks.z-1,z+1);k++) for(int j=max(0,y-1);j<=min<int>(p.blocks.y-1,y+1);j++)
                for(int i=max(0,x-1);i<=min<int>(p.blocks.x-1,x+1);i++) mark[i+p.blocks.x*(j+p.blocks.y*k)]=1;
        };
        for(size_t b=0;b<blocks;b++) {
            unsigned n=c[b];
            c[b]=at;
            if(!n) continue;
            unsigned x=b%p.blocks.x,y=b/p.blocks.x%p.blocks.y,z=(unsigned)(b/(p.blocks.x*p.blocks.y));
            unsigned split=(n+maxJob-1)/maxJob;
            for(unsigned s=0;s<split;s++) {
                if(nJobs>=blocks*2) throw runtime_error("Too many jobs");
                job[nJobs++]={at+(unsigned)((size_t)n*s/split),at+(unsigned)((size_t)n*(s+1)/split),x|y<<10|z<<20,0};
            }
            spread(x,y,z);
            at+=n;
        }
        auto q=(Jelly*)jelly.contents;
        auto pack=(float*)packs.contents;
        const size_t hop[3]={p.packs.w,(size_t)p.packs.w*p.packs.x,(size_t)p.packs.w*p.packs.x*p.packs.y};
        for(size_t i=0;i<bodies.size();i++) {
            auto& b=bodies[i];
            auto& r=((Rigid*)rigid.contents)[i];
            r.anchor=q[b.first].x;
            float3 x=0,v=0,spin=0;
            float m=0,inside=0;
            float3 away=0;
            unsigned tested=0;
            for(unsigned k=b.first;k<b.end;k+=7) {float w=q[k].v.w;m+=w;x+=w*(q[k].x.xyz-r.anchor.xyz);v+=w*q[k].v.xyz;}
            x=x/m+r.anchor.xyz;v/=m;
            if(hasPacks) for(unsigned k=b.first;k<min(b.end,p.jelly);k+=7) {
                float3 g=q[k].x.xyz*p.pack+1.5f;
                float* n=pack+(size_t)(g.x+.5f)*hop[0]+(size_t)(g.y+.5f)*hop[1]+(size_t)(g.z+.5f)*hop[2];
                auto other=[&](const float* a){return a[p.packs.w-1]-a[i];};
                inside+=other(n);tested++;
                for(int a=0;a<3;a++) away[a]+=other(n-hop[a])-other(n+hop[a]);
            }
            if(i!=p.ball&&b.start<=t&&o.hold>0) {
                float3 mx=0,mr=0;
                float all=0;
                for(unsigned k=b.first;k<b.end;k++) {float w=q[k].v.w;all+=w;mx+=w*(q[k].x.xyz-r.anchor.xyz);mr+=w*q[k].rest.xyz;}
                mx=mx/all+r.anchor.xyz;mr/=all;
                float3x3 A={};
                for(unsigned k=b.first;k<b.end;k+=7) {
                    float3 d=q[k].v.w*(q[k].x.xyz-mx),e=q[k].rest.xyz-mr;
                    for(int a=0;a<3;a++) A.columns[a]+=d*e[a];
                }
                for(int n=0;n<8;n++) {
                    float3x3 M=simd_matrix3x3(turn[i]);
                    float3 w=0;
                    float f=0;
                    for(int a=0;a<3;a++) {w+=simd_cross(M.columns[a],A.columns[a]);f+=simd_dot(M.columns[a],A.columns[a]);}
                    w/=fabsf(f)+1e-6f;
                    float a=simd_length(w);
                    if(a<1e-6f) break;
                    turn[i]=simd_normalize(simd_mul(simd_quaternion(min(a,.5f),w/a),turn[i]));
                }
                const float3x3 M=simd_mul(simd_matrix3x3(turn[i]),simd_diagonal_matrix(simd_make_float3(1,1,1)*(b.size/o.dx)));
                const float pull=o.hold*o.hold*p.dt*p.dt*o.every;
                for(unsigned k=b.first;k<b.end;k++) q[k].v.xyz-=pull*(q[k].x.xyz-mx-simd_mul(M,q[k].rest.xyz-mr));
            }
            if(i!=p.ball&&b.start>0&&b.start<=t&&!gates.empty()&&t<gates[0].start) {
                float low=1e9f;
                for(unsigned k=b.first;k<b.end;k++) low=min(low,min(q[k].x.y-p.lo.y,(q[k].x.y-p.lo.y-p.rampS*(q[k].x.x-p.rampX))/sqrtf(1+p.rampS*p.rampS)));
                if(low>1.5f) fall[i]=max(0.f,-v.y);
                else if(v.y>0&&fall[i]>0) {
                    float more=min(o.bounce*fall[i]-v.y,.15f*o.bounce*fall[i]);
                    if(more<=0) fall[i]=0;
                    else {
                        for(unsigned k=b.first;k<b.end;k++) q[k].v.y+=more;
                        v.y+=more;
                    }
                }
            }
            float speed=o.part*clamp(4*(inside/max(tested,1u)-.08f),0.f,1.f)*p.dt/o.dx;
            r.part=i==p.ball?simd_float4{}:simd_make_float4(away*(speed/max(simd_length(away),1e-6f)),0);
            float3x3 I={};
            for(unsigned k=b.first;k<b.end;k+=7) {
                float3 d=q[k].x.xyz-x;
                float w=q[k].v.w;
                spin+=w*simd_cross(d,q[k].v.xyz-v);
                for(int a=0;a<3;a++) {I.columns[a]-=w*d[a]*d;I.columns[a][a]+=w*simd_length_squared(d);}
            }
            r.center=simd_make_float4(x,0);r.v=simd_make_float4(v,0);r.spin=simd_make_float4(simd_mul(simd_inverse(I),spin),0);
        }
        for(unsigned i=0;i<p.jelly;i++) {
            int3 n=simd_int(simd::floor(q[i].x.xyz+.5f))>>2;
            size_t b=n.x+p.blocks.x*(n.y+p.blocks.y*n.z);
            if(mark[b]!=2) {spread(n.x,n.y,n.z);mark[b]=2;}
        }
        auto l=(unsigned*)wide.contents;
        nWide=0;
        for(size_t b=0;b<blocks;b++) if(mark[b]) l[nWide++]=(unsigned)b;
        begin();
        bool forward=tmp.offset!=0;
        Slice& first=forward?affine:pos;
        bind("makeOrder",{pos,perm,counts,first,tmp});run(p.water);
        swap(first,tmp);
        auto reorder=[&](Slice& src) {
            bind("reorder",{perm,src,tmp},false);run(p.water);
            swap(src,tmp);
        };
        reorder(motion);
        reorder(forward?pos:affine);
        grid.offset=forward?0:stream;
    };
    auto step=[&] {
        const auto T=MTLSizeMake(256,1,1),B=MTLSizeMake(64,1,1);
        bind("clearBlocks",{grid,wide},false);
        [enc dispatchThreadgroups:MTLSizeMake(nWide,1,1) threadsPerThreadgroup:B];
        bind("p2g",{pos,motion,grid,jobs,affine});
        [enc dispatchThreadgroups:MTLSizeMake(nJobs,1,1) threadsPerThreadgroup:T];
        if(p.jelly) {
            bind("knotClear",{mean,force},false);run(knots);
            bind("knotGather",{jelly,ties,mean,rigid},false);run(p.jelly);
            bind("jellyStress",{jelly,ties,mean,mass,force,rigid});run(p.jelly);
            bind("packClear",{packs},false);run(packed);
            bind("packJelly",{jelly,ties,packs});run(p.jelly);
            bind("jellyP2G",{jelly,grid,ties,force,mass,packs});run(p.jelly);
        }
        hasPacks=p.jelly>0;
        bind("solve",{grid,wide});
        [enc dispatchThreadgroups:MTLSizeMake(nWide,1,1) threadsPerThreadgroup:B];
        bind("g2p",{pos,motion,grid,jobs,packs,affine});
        [enc setThreadgroupMemoryLength:tile*16 atIndex:0];
        [enc setThreadgroupMemoryLength:tile*8 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(nJobs,1,1) threadsPerThreadgroup:T];
        if(p.jelly) {bind("jellyG2P",{jelly,grid,ties,rigid});run(p.jelly);}
        if(p.ball<bodies.size()&&p.jelly>=bodies[p.ball].end) {
            const unsigned n=bodies[p.ball].end-bodies[p.ball].first;
            bind("ballSum",{jelly,ball,sums},false);run(n);
            bind("ballMove",{ball,sums});run(1,1);
            bind("ballPlace",{jelly,ball},false);run(n);
        }
    };

    const string state=o.dir+"/state";
    size_t offset=0;
    int first=0;
    auto pieces=[&](bool load,auto each) {
        each((char*)&first,sizeof first);
        each((char*)&offset,sizeof offset);
        each((char*)fall.data(),fall.size()*sizeof(float));
        each((char*)turn.data(),turn.size()*sizeof(simd_quatf));
        auto transfer=[&](Slice b,size_t bytes){
            for(size_t at=0;at<bytes;at+=1<<30) each((char*)b.data()+at,min<size_t>(bytes-at,1<<30));
        };
        transfer(pos,stream);
        struct Saved {float vx,vy,vz;unsigned c[5];};
        static_assert(sizeof(Saved)==32);
        auto m=(Motion*)motion.data();
        auto c=(simd_uint4*)affine.data();
        vector<Saved> buffer(16384);
        for(size_t at=0;at<count;at+=buffer.size()) {
            size_t n=min(buffer.size(),count-at);
            if(load) each((char*)buffer.data(),n*sizeof(Saved));
            for(size_t i=0;i<n;i++){
                auto& v=m[at+i];
                auto& a=c[at+i];
                auto& s=buffer[i];
                if(load) {
                    v={s.vx,s.vy,s.vz,s.c[4]};
                    memcpy(&a,s.c,16);
                } else {
                    s={v.vx,v.vy,v.vz,{a.x,a.y,a.z,a.w,v.c4}};
                }
            }
            if(!load) each((char*)buffer.data(),n*sizeof(Saved));
        }
        transfer(jelly,jelly.length);
        transfer(ball,ball.length);
    };
    if(o.resume) {
        ifstream in(state,ios::binary);
        pieces(true,[&](char* d,size_t n){in.read(d,n);});
        ifstream old(o.dir+"/frames.txt");
        ostringstream text;
        size_t end=0;
        for(size_t i=0,at,n;i<(size_t)first&&old>>at>>n&&at==end;i++) {text<<at<<" "<<n<<"\n";end+=n;}
        if(!in||in.peek()!=EOF||end!=offset||offset>filesystem::file_size(o.dir+"/frames.raw")) throw runtime_error("Bad checkpoint");
        old.close();
        filesystem::resize_file(o.dir+"/frames.raw",offset);
        ofstream(o.dir+"/frames.txt")<<text.str();
    } else filesystem::remove(state);
    ofstream file;
    ofstream index;
    if(o.save) {
        const auto more=o.resume?ios::app:ios::trunc;
        file.open(o.dir+"/frames.raw",ios::binary|more);
        index.open(o.dir+"/frames.txt",more);
        ofstream meta(o.dir+"/meta.json");
        meta<<"{\"field\":["<<p.field.x<<","<<p.field.y<<","<<p.field.z<<"],\"dx\":"<<o.dx<<",\"voxel\":"<<o.dx/o.fine<<",\"lo\":"<<wall*o.dx
            <<",\"tank\":["<<tank.x<<","<<tank.y<<","<<tank.z<<"],\"glass\":"<<scene.glass<<",\"ramp\":["<<rampX<<","<<rampS<<"],\"fps\":"<<o.fps<<",\"half\":"<<half_
            <<",\"water\":"<<count<<",\"gravity\":"<<gravity<<",\"jelly\":"<<jellyCount<<",\"substeps\":"<<per<<",\"step\":0.03125,\"cells\":["<<p.cells.x<<","<<p.cells.y<<","<<p.cells.z<<"],\"bodies\":[";
        for(auto& b:bodies) meta<<(&b==&bodies[0]?"":",")<<"{\"shape\":"<<b.shape<<",\"size\":"<<b.size<<",\"yaw\":"<<b.yaw<<",\"start\":"<<b.start
            <<",\"at\":["<<b.at.x<<","<<b.at.y<<","<<b.at.z<<"],\"v\":["<<b.v.x<<","<<b.v.y<<","<<b.v.z<<"],\"color\":["<<b.color.x<<","<<b.color.y<<","<<b.color.z<<"]}";
        meta<<"],\"plate\":"<<scene.plate<<",\"gates\":[";
        for(auto& g:gates) meta<<(&g==&gates[0]?"":",")<<"{\"from\":"<<g.from<<",\"to\":"<<g.to<<",\"top\":"<<g.top<<",\"start\":"<<g.start<<",\"time\":"<<g.time<<"}";
        meta<<"]}\n";
    }
    deque<future<vector<uint8_t>>> writing;
    auto drain=[&](size_t keep) {
        while(writing.size()>keep||(!writing.empty()&&writing.front().wait_for(chrono::seconds(0))==future_status::ready)) {
            auto data=writing.front().get();
            writing.pop_front();
            file.write((char*)data.data(),data.size());
            if(!file) throw runtime_error("Write failed");
            index<<offset<<" "<<data.size()<<endl;
            offset+=data.size();
        }
    };

    const int frames=(int)lround(o.seconds*o.fps);
    const float dctStep=.03125f;
    auto surface=[&](int frame) {
        Slice f0=grid.at(voxels*16),f1=grid.at(voxels*4),f2=grid.at(voxels*8);
        auto pick=(unsigned*)picked.contents;
        pick[0]=0;pick[1]=1;pick[2]=1;
        memset(bornCount.contents,0,16);
        begin();
        bind("clearField",{grid},false);run(voxels);
        bind("splat",{pos,motion,grid});run(p.water);
        if(p.jelly) {bind("splatJelly",{jelly,grid});run(p.jelly);}
        bind("level",{grid,f0});run(voxels);
        finish(false);
        begin();
        bind("blur",{f0,f0,f1});run(voxels);
        bind("blur",{f1,f0,f2});run(voxels);
        bind("blur",{f2,f0,f1});run(voxels);
        bind("extend",{f1,f0});run(voxels);
        Slice phi=f0,c=f1,d=f2;
        bind("nearest",{phi,c});run(voxels);
        for(int i=0;i<14;i++) {bind("eikonal",{phi,c,d});run(voxels);swap(c,d);}
        bind("polish",{c,d});run(voxels);
        Slice done=d;
        finish(false);
        begin();
        bind("pickBricks",{done,picked,ids,sign});
        [enc setThreadgroupMemoryLength:16 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(p.field.x/8,p.field.y/8,p.field.z/8) threadsPerThreadgroup:MTLSizeMake(8,8,8)];
        float4 rate=simd_make_float4(o.spray,o.foam,o.shear,0)*simd_make_float4(powf(.03f/o.dx,-3)*8,powf(.03f/o.dx,-3)*8,1,1);
        rate.x=min(rate.x,1.f);
        p.seed=frame+1;
        int n=bind("births",{pos,motion,done,bornCount,born});
        [enc setBytes:&rate length:16 atIndex:n];
        [enc setBytes:&bornCap length:4 atIndex:n+1];
        [enc setBuffer:affine.b offset:affine.offset atIndex:n+2];
        run(p.water);
        if(o.save) {
            bind("clearField",{grid},false);run(bricks*flowLanes);
            bind("coarse",{pos,motion,grid});run(p.water);
            bind("reduceFlow",{grid,grid.at(voxels*2)},false);run(bricks);
            n=bind("dct",{done,ids,grid});
            [enc setBytes:&dctStep length:4 atIndex:n];
            [enc setThreadgroupMemoryLength:2048 atIndex:0];
            [enc dispatchThreadgroupsWithIndirectBuffer:picked indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(512,1,1)];
        }
        if(frame<frames) count_();
        finish(true);
        unsigned nb=pick[0];
        if(nb>maxBricks) throw runtime_error("Too many surface bricks "+to_string(nb));
        return nb;
    };

    vector<int> order(512);
    for(int i=0;i<512;i++) order[i]=i;
    stable_sort(order.begin(),order.end(),[](int a,int b){
        auto k=[](int i){return (i&7)+(i>>3&7)+(i>>6);};
        return k(a)<k(b);
    });
    const int L=12;
    auto save=[&](unsigned nb) {
        drain(cores/2);
        unsigned births=min(((unsigned*)bornCount.contents)[0],maxBirths);
        vector<uint8_t> raw;
        auto put=[&](const void* d,size_t n){raw.insert(raw.end(),(const uint8_t*)d,(const uint8_t*)d+n);};
        raw.reserve(24+1028ull*nb+bricks*7+births*sizeof(Birth)+bodies.size()*(60+6*L*L*L));
        unsigned head[5]={nb,births,(unsigned)bricks,(unsigned)L,(unsigned)bodies.size()};
        put(head,20);
        float pad=(p.pad-wall)*o.dx;
        put(&pad,4);
        put(sign.contents,bricks);
        auto s=(int*)grid.at(voxels*2).data();
        vector<int16_t> v(bricks*3);
        for(size_t i=0;i<bricks;i++) if(s[i*4]>0) for(int a=0;a<3;a++)
            v[i*3+a]=(int16_t)clamp(lroundf(float(s[i*4+1+a])/s[i*4]/32.f/p.dt*o.dx*1000),-32767l,32767l);
        put(v.data(),v.size()*2);
        put(born.contents,births*sizeof(Birth));
        const size_t bytes=60+6*L*L*L,base=raw.size();
        raw.resize(base+bytes*bodies.size());
        auto data=raw.data()+base;
        auto q=(Jelly*)jelly.contents;
        auto poses=[&](size_t index) {
            const auto& b=bodies[index];
            const float count=b.end-b.first;
            float3 mx=0,mr=0;
            for(unsigned i=b.first;i<b.end;i++) {mx+=q[i].x.xyz-q[b.first].x.xyz;mr+=q[i].rest.xyz;}
            mx=mx/count+q[b.first].x.xyz;mr/=count;
            float3x3 P={},Q={};
            for(unsigned i=b.first;i<b.end;i++) {
                float3 x=q[i].x.xyz-mx,r=q[i].rest.xyz-mr;
                for(int a=0;a<3;a++) {P.columns[a]+=x*r[a];Q.columns[a]+=r*r[a];}
            }
            float3x3 A=simd_mul(P,simd_inverse(Q)),I=simd_inverse(A);
            vector<float4> node(L*L*L);
            for(unsigned i=b.first;i<b.end;i++) {
                float3 xi=simd_mul(I,q[i].x.xyz-mx)+mr,e=q[i].rest.xyz-xi;
                if(simd_length(e)>.3f) continue;
                float3 g=(xi+half_)/(2*half_)*(L-1);
                g=simd_clamp(g,simd_make_float3(0,0,0),simd_make_float3(L-1.001f,L-1.001f,L-1.001f));
                int3 n=simd_int(g);
                float3 f=g-simd_float(n);
                for(int k=0;k<8;k++) {
                    int x=k&1,y=k>>1&1,z=k>>2;
                    float w=(x?f.x:1-f.x)*(y?f.y:1-f.y)*(z?f.z:1-f.z);
                    node[n.x+x+L*(n.y+y+L*(n.z+z))]+=simd_make_float4(e,1)*w;
                }
            }
            vector<bool> set(node.size());
            for(size_t i=0;i<node.size();i++) if(node[i].w>1) {node[i]/=node[i].w;set[i]=true;} else node[i]=0;
            auto old=node;
            for(int pass=0;pass<40;pass++) {
                old.swap(node);
                for(int z=0;z<L;z++) for(int y=0;y<L;y++) for(int x=0;x<L;x++) {
                    size_t i=x+L*(y+L*z);
                    if(set[i]) continue;
                    float4 sum=0;
                    auto add=[&](int a,int b,int c){
                        if(a>=0&&b>=0&&c>=0&&a<L&&b<L&&c<L&&old[a+L*(b+L*c)].w>0) sum+=simd_make_float4(old[a+L*(b+L*c)].xyz,1);
                    };
                    add(x-1,y,z);add(x+1,y,z);add(x,y-1,z);add(x,y+1,z);add(x,y,z-1);add(x,y,z+1);
                    node[i]=sum.w>0?sum/sum.w:old[i];
                }
            }
            float3 c=(mx-wall)*o.dx;
            float pose[15];
            for(int a=0;a<3;a++) {for(int b=0;b<3;b++) pose[a*3+b]=A.columns[a][b]*o.dx;pose[9+a]=c[a];pose[12+a]=mr[a];}
            memcpy(data+index*bytes,pose,60);
            vector<int16_t> e(node.size()*3);
            for(size_t i=0;i<node.size();i++) for(int a=0;a<3;a++) e[i*3+a]=(int16_t)lroundf(clamp(node[i][a],-1.f,1.f)*20000);
            memcpy(data+index*bytes+60,e.data(),e.size()*2);
        };
        dispatch_apply(bodies.size(),DISPATCH_APPLY_AUTO,^(size_t i){poses(i);});
        auto id=(unsigned*)ids.contents;
        vector<pair<unsigned,unsigned>> keys(nb);
        for(unsigned i=0;i<nb;i++) keys[i]={id[i],i};
        std::sort(keys.begin(),keys.end());
        vector<unsigned> list(nb);
        for(unsigned i=0;i<nb;i++) list[i]=keys[i].first;
        put(list.data(),nb*4ull);
        auto src=(const int16_t*)grid.data();
        vector<int16_t> c(src,src+nb*512ull);
        writing.push_back(async(launch::async,[raw=std::move(raw),keys=std::move(keys),c=std::move(c),&order]() mutable {
            size_t n=keys.size(),at=raw.size();
            raw.resize(at+n*1024);
            constexpr size_t tile=64;
            for(size_t i=0;i<n;i+=tile) {
                size_t count=min(tile,n-i);
                for(int k=0;k<512;k++) {
                    int16_t row[tile];
                    for(size_t j=0;j<count;j++) row[j]=c[keys[i+j].second*512ull+order[k]];
                    memcpy(raw.data()+at+2*(k*n+i),row,2*count);
                }
            }
            vector<int16_t>().swap(c);
            uLongf size=compressBound(raw.size());
            vector<uint8_t> out(size+8);
            uint64_t full=raw.size();
            memcpy(out.data(),&full,8);
            if(compress2(out.data()+8,&size,raw.data(),raw.size(),2)!=Z_OK) throw runtime_error("zlib failed");
            out.resize(size+8);
            return out;
        }));
    };

    auto start=Clock::now();
    const int batch=max(1,min(12,(int)(6.6e8/count)));
    if(first&&first<=frames) {begin();count_();finish(true);}
    for(int frame=first;frame<=frames;frame++) @autoreleasepool {
        if(frame) {
            const int every=o.every;
            wake((frame-1)/o.fps);
            for(int s=0;s<per;s++) {
                float t=(frame-1)/o.fps+s*p.dt,now=paddle(t);
                p.pad=wall+now/o.dx;
                p.padV=(paddle(t+p.dt)-now)/o.dx;
                place(t);
                if(s%every==0) {sort(t);}
                else if(s%batch==0) begin();
                step();
                if((s+1)%every==0||s+1==per) {
                    if(s+1<per) count_();
                    finish(s+1<per);
                }
                else if((s+1)%batch==0) finish(false);
            }
        }
        p.pad=wall+paddle(frame/o.fps)/o.dx;
        place(frame/o.fps);
        unsigned nb=surface(frame);
        if(o.save) save(nb);
        if(frame%30==0||frame<3) {
            auto w=(Water*)pos.data();auto m=(Motion*)motion.data();
            double e=0,top=0,J=0;
            for(size_t i=0;i<p.water;i+=101) {
                float v=sqrtf(m[i].vx*m[i].vx+m[i].vy*m[i].vy+m[i].vz*m[i].vz)*o.dx/p.dt;
                if(!isfinite(v)) throw runtime_error("Not finite");
                e+=v*v;top=max(top,(double)v);J+=w[i].J;
            }
            auto b=(unsigned*)bornCount.contents;
            printf("t %.2f wall %.0fs rms %.2f max %.1f J %.4f bricks %u born %u isolated %u jobs %u wide %u\n",frame/o.fps,
                chrono::duration<double>(Clock::now()-start).count(),sqrt(e/(p.water/101)),top,J/(p.water/101),nb,b[0],b[1],nJobs,nWide);
            fflush(stdout);
        }
        if(o.save&&o.checkpoint&&frame&&frame%o.checkpoint==0) {
            drain(0);
            if(!file.flush()) throw runtime_error("Write failed");
            first=frame+1;
            ofstream out(state+".new",ios::binary);
            pieces(false,[&](char* d,size_t n){out.write(d,n);});
            out.close();
            if(!out) throw runtime_error("Checkpoint failed");
            filesystem::rename(state+".new",state);
        }
    }
    drain(0);
} }
