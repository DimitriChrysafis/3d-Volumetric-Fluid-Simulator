#pragma once
#include "base.h"
#include <filesystem>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct Options {
    std::string dir="out",shapes,scene="waves";
    float dx=.05f,seconds=56,fps=30,ppc=8,fine=.8f,flip=.98f,cfl=.5f,sound=32,relax=.02f,support=1.9f;
    float young=450000,calm=.8f,shove=250,part=1.5f,own=.004f,bounce=.42f,hold=8,foam=.02f,spray=.12f,shear=.12f;
    int preview=0,save=1,profile=0,every=14,checkpoint=0,resume=0;
};

inline Options parse(int argc,char** argv) {
    Options o;
    std::map<std::string,float*> numbers={
        {"dx",&o.dx},{"seconds",&o.seconds},{"fps",&o.fps},{"ppc",&o.ppc},{"fine",&o.fine},{"flip",&o.flip},
        {"cfl",&o.cfl},{"sound",&o.sound},{"relax",&o.relax},{"support",&o.support},{"young",&o.young},{"calm",&o.calm},
        {"shove",&o.shove},{"part",&o.part},{"own",&o.own},{"bounce",&o.bounce},{"hold",&o.hold},
        {"foam",&o.foam},{"spray",&o.spray},{"shear",&o.shear}
    };
    for(int i=1;i<argc;i++) {
        std::string a=argv[i];
        auto n=a.find('=');
        if(n==std::string::npos) throw std::runtime_error("Unknown option "+a);
        std::string k=a.substr(0,n),v=a.substr(n+1);
        if(k=="dir") o.dir=v;
        else if(k=="shapes") o.shapes=v;
        else if(k=="scene") o.scene=v;
        else if(k=="preview") o.preview=std::stoi(v);
        else if(k=="save") o.save=std::stoi(v);
        else if(k=="profile") o.profile=std::stoi(v);
        else if(k=="every") o.every=std::stoi(v);
        else if(k=="checkpoint") o.checkpoint=std::stoi(v);
        else if(k=="resume") o.resume=std::stoi(v);
        else if(numbers.count(k)) *numbers[k]=std::stof(v);
        else throw std::runtime_error("Unknown option "+k);
    }
    if(o.every<1||!(o.dx>0&&o.fps>0&&o.ppc>0&&o.fine>0)) throw std::runtime_error("Bad option");
    return o;
}

struct Body {int shape;float size,yaw,start,stiff,weight;f3 at,v,color;uint first,end;};
struct Gate {float from,to,top,start,time,low,high;};
struct Scene {
    f3 tank;
    float glass,home,plate,rampX,rampS;
    std::function<float(f3)> level;
    std::function<float(float)> paddle;
    std::vector<Gate> gates;
    std::vector<Body> bodies;
    float pace=1;
};

struct World {
    Options o;
    Scene scene;
    Params p={};
    f3 tank={0,0,0};
    float gravity=0;
    int per=0;
    int wall=4;
    float half=.62f;
    std::vector<float> fall;
    std::vector<f4> turn;
};

inline float ease(float x) {
    x=::clamp(x,0.f,1.f);
    return x*x*x*(10-15*x+6*x*x);
}

inline World makeWorld(const Options& in) {
    World w;
    w.o=in;
    auto& o=w.o;
    const f3 orange={.92f,.20f,.07f},green={.05f,.36f,.17f},yellow={.95f,.52f,.03f},purple={.42f,.10f,.55f};
    Scene waves={
        .tank={16.f,5.f,6.f},.glass=5.f,.home=1.5f,.plate=3.3f,.rampX=10.6f,.rampS=.23f,
        .level=[](f3 x) {
            float front=4.4f+.17f*sinf(2.1f*x.z+.5f)+.06f*sinf(5.7f*x.z+1.3f)+.02f*sinf(13.f*x.z+4*x.y)+.05f*sinf(1.9f*x.y+x.z);
            return x.x<front?2.9f:.42f+.012f*sinf(2.3f*x.x+1.1f*x.z)+.007f*sinf(5.1f*x.x-3.7f*x.z);
        },
        .paddle=[](float t) {
            auto train=[t](float a,float b,float size,float period) {
                return size*ease((t-a)/2)*ease((b-t)/2)*sinf(float(2*3.14159265358979323846*(t-a)/period));
            };
            return 1.5f+train(11.5f,22,.4f,2.3f)+train(26.5f,40,.62f,2.8f)
                -1.2f*ease((t-42.3f)/2.8f)+2.2f*ease((t-45.1f)/1.5f)-1.f*ease((t-48)/5.f);
        },
        .gates={},
        .bodies={
            {0,1.6f,-.5f,0,1,.35f,{6.5f,0,2.1f},{0,0,0},orange,0,0},
            {1,3.6f,1.15f,0,1.5f,.525f,{9.2f,0,4.1f},{0,0,0},green,0,0},
            {2,1.5f,-1.9f,0,.5f,.175f,{8.7f,0,1.5f},{0,0,0},yellow,0,0},
            {2,.8f,.7f,14.f,.5f,.175f,{7.2f,4.3f,3.9f},{.4f,-3.f,0},yellow,0,0},
            {2,.7f,2.4f,14.6f,.5f,.175f,{9.4f,4.3f,2.2f},{0,-3.f,.4f},yellow,0,0},
            {2,.75f,-1.f,15.3f,.5f,.175f,{5.6f,4.3f,1.6f},{.3f,-3.f,.3f},yellow,0,0},
            {0,1.3f,2.2f,25.f,1,.35f,{8.2f,4.1f,3.2f},{0,-5.f,0},purple,0,0},
        },
        .pace=1,
    };
    Scene dam={
        .tank={27.f,14.f,7.f},.glass=10.5f,.home=0,.plate=0,.rampX=15.5f,.rampS=.4f,
        .level=[](f3 x) {return x.x<3.5f?6.6f:x.x<8.4f?5.3f:x.x>20.4f?8.f:0.f;},
        .paddle=[](float) {return 0.f;},
        .gates={{8.2f,8.55f,5.8f,3.f,.5f,3.65f,8.2f},{3.3f,3.65f,7.f,14.f,.5f,0,3.3f},{20.2f,20.55f,8.4f,27.f,.5f,20.55f,27}},
        .bodies={
            {2,1.3f,.4f,0,.5f,.175f,{5.9f,5.4f,3.2f},{0,0,0},yellow,0,0},
            {2,1.1f,-2.2f,0,.5f,.175f,{23.6f,8.1f,2.6f},{0,0,0},yellow,0,0},
            {2,1.2f,1.9f,0,.5f,.175f,{1.6f,6.7f,4.2f},{0,0,0},yellow,0,0},
            {1,6.2f,.12f,.85f,1.6f,.45f,{13.8f,11.4f,2.45f},{0,-19.f,0},green,0,0},
            {3,1.6f,.6f,.95f,1,1.4f,{12.7f,12.2f,5.7f},{0,-26.f,0},{.04f,.26f,.75f},0,0},
            {0,2.5f,-.5f,1.05f,.35f,.35f,{10.5f,11.9f,5.1f},{0,-20.f,0},orange,0,0},
        },
        .pace=2,
    };
    if(o.scene!="waves"&&o.scene!="dam") throw std::runtime_error("Unknown scene "+o.scene);
    w.scene=o.scene=="dam"?std::move(dam):std::move(waves);
    auto& scene=w.scene;
    w.tank=f3(roundf(scene.tank.x/o.dx),roundf(scene.tank.y/o.dx),roundf(scene.tank.z/o.dx))*o.dx;
    const float pace=scene.pace;
    w.gravity=9.81f*pace*pace;
    o.sound*=pace;o.part*=pace;o.hold*=pace;o.calm*=pace;o.own/=pace;
    o.young*=pace*pace;o.shove*=pace*pace;

    w.p={};
    Params& p=w.p;
    for(int a=0;a<3;a++) {
        p.lo[a]=uint(w.wall);
        p.hi[a]=uint(w.wall)+uint(std::lround(w.tank[a]/o.dx));
        p.cells[a]=(p.hi[a]+uint(w.wall)+1+7)/8*8;
        p.blocks[a]=p.cells[a]/4;
        p.field[a]=uint(ceilf(p.cells[a]*o.fine/8))*8;
    }
    if(p.hi.x>=1024) throw std::runtime_error("Tank too long for this dx");
    if((o.save||o.preview)&&!o.dir.empty()) std::filesystem::create_directories(o.dir);
    p.pad=w.wall+scene.home/o.dx;p.rampX=w.wall+scene.rampX/o.dx;p.rampS=scene.rampS;p.fastest=3.f/o.every;
    p.dx=o.dx;p.cfl=o.cfl;p.fine=o.fine;p.flip=o.flip;p.relax=o.relax;p.support=o.support;p.calm=o.calm;
    p.pace=pace;p.gates=uint(scene.gates.size());
    for(auto& g:scene.gates) {g.from=roundf(g.from/o.dx)*o.dx;g.to=roundf(g.to/o.dx)*o.dx;}
    w.per=int(ceilf(1/o.fps/(o.cfl*o.dx/o.sound)));
    p.dt=1/o.fps/w.per;
    p.cfl=o.sound*p.dt/o.dx;
    p.gravity=w.gravity*p.dt*p.dt/o.dx;
    p.rho=1/o.ppc;
    float nu=.3f,mu=o.young/(2*(1+nu)),la=o.young*nu/((1+nu)*(1-2*nu)),nd=p.dt*p.dt/(o.dx*o.dx*1000);
    p.mu=mu*nd;p.lambda=la*nd;

    p.pack=1/::clamp(.08f/o.dx,1.5f,2.5f);
    p.packs={uint(ceilf(p.cells.x*p.pack))+4,uint(ceilf(p.cells.y*p.pack))+4,uint(ceilf(p.cells.z*p.pack))+4,uint(scene.bodies.size())+2};
    p.own=expf(-p.dt/o.own);
    p.shove=o.shove*p.dt*p.dt/(o.dx*o.dx)*p.pack;

    w.fall.assign(scene.bodies.size(),0);
    w.turn.reserve(scene.bodies.size());
    for(auto& b:scene.bodies) w.turn.push_back({0,sinf(b.yaw/2),0,cosf(b.yaw/2)});
    return w;
}

inline void place(World& w,float t) {
    auto top=[](const Gate& g,float u){return g.top*(1-ease((u-g.start)/g.time));};
    for(size_t i=0;i<w.scene.gates.size();i++) {
        auto& g=w.scene.gates[i];
        w.p.gate[i]={w.wall+g.from/w.o.dx,w.wall+g.to/w.o.dx,w.wall+top(g,t)/w.o.dx,(top(g,t+w.p.dt)-top(g,t))/w.o.dx};
        w.p.lake[i]={w.wall+g.low/w.o.dx,w.wall+g.high/w.o.dx,t<g.start?expf(-1.5f*w.scene.pace*w.p.dt):1,0};
    }
}

inline void wake(World& w,float t) {
    w.p.jelly=0;
    for(auto& b:w.scene.bodies) if(b.start<=t+1e-4f) w.p.jelly=b.end;
}

inline void pad(World& w,float t) {
    float now=w.scene.paddle(t);
    w.p.pad=w.wall+now/w.o.dx;
    w.p.padV=(w.scene.paddle(t+w.p.dt)-now)/w.o.dx;
}
