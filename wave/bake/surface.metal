#include "common.metal.h"

struct Sum { atomic_int w,x,y,z; };
constant float sumUnit=65536.f;

inline uint fieldId(int3 c,constant Params& p){return c.x+p.field.x*(c.y+p.field.y*c.z);}
inline int3 fieldCell(uint i,constant Params& p){return int3(i%p.field.x,i/p.field.x%p.field.y,i/(p.field.x*p.field.y));}
inline float density(device const Motion& m){return as_type<half2>(m.c[4]).y;}
inline float3 velocity(device const Motion& m){return float3(m.vx,m.vy,m.vz);}

kernel void clearField(device int4* sum [[buffer(0)]],uint i [[thread_position_in_grid]]){sum[i]=0;}

inline void deposit(float3 base,constant Params& p,device Sum* sum){
    float3 at=base/p.fine;
    float R=p.support*p.fine,r=p.support;
    float ramp=rampDistance(at,p),ground=at.y-float(p.lo.y);
    float2 side=sides(at,p);
    for(int k=0;k<8;k++){
        float3 x=at;
        bool skip=false;
        if(k&1){
            if(x.x-side.x<r) x.x=2.f*side.x-x.x;
            else if(side.y-x.x<r) x.x=2.f*side.y-x.x;
            else skip=true;
        }
        if(k&2){
            if(ramp<ground&&ramp<r) x-=2.f*ramp*rampNormal(p);
            else if(ground<r) x.y-=2.f*ground;
            else skip=true;
        }
        if(k&4){
            if(x.z-float(p.lo.z)<r) x.z=2.f*float(p.lo.z)-x.z;
            else if(float(p.hi.z)-x.z<r) x.z=2.f*float(p.hi.z)-x.z;
            else skip=true;
        }
        x*=p.fine;
        if(skip) continue;
        int3 from=int3(ceil(x-R)),to=int3(floor(x+R));
        for(int c=from.z;c<=to.z;c++) for(int b=from.y;b<=to.y;b++) for(int a=from.x;a<=to.x;a++){
            int3 n=int3(a,b,c);
            float3 d=x-float3(n);
            float q=1.f-dot(d,d)/(R*R);
            if(q<=0||any(n<0)||any(n>=int3(p.field))) continue;
            q*=q*q;
            int4 v=int4(rint(float4(q,d*q)*sumUnit));
            device Sum& s=sum[fieldId(n,p)];
            atomic_fetch_add_explicit(&s.w,v.x,memory_order_relaxed);
            atomic_fetch_add_explicit(&s.x,v.y,memory_order_relaxed);
            atomic_fetch_add_explicit(&s.y,v.z,memory_order_relaxed);
            atomic_fetch_add_explicit(&s.z,v.w,memory_order_relaxed);
        }
    }
}
kernel void splat(constant Params& p [[buffer(0)]],device const Water* w [[buffer(1)]],
                  device const Motion* m [[buffer(2)]],device Sum* sum [[buffer(3)]],
                  uint i [[thread_position_in_grid]]){
    if(density(m[i])>=.1f) deposit(position(w[i])*p.fine,p,sum);
}
kernel void splatJelly(constant Params& p [[buffer(0)]],device const Jelly* q [[buffer(1)]],
                       device Sum* sum [[buffer(2)]],uint i [[thread_position_in_grid]]){
    if(q[i].rest.w<-1.05f) deposit(q[i].x.xyz*p.fine,p,sum);
}
kernel void level(constant Params& p [[buffer(0)]],device const int4* sum [[buffer(1)]],
                  device float* phi [[buffer(2)]],uint i [[thread_position_in_grid]]){
    int4 s=sum[i];
    float R=p.support*p.fine;
    float x=s.x>0?length(float3(s.yzw))/(float(s.x)*R):1.f;
    phi[i]=R*min(.59f*x+1.089f*sqrt(x)-.672f,.526f);
}
kernel void blur(constant Params& p [[buffer(0)]],device const float* src [[buffer(1)]],
                 device const float* raw [[buffer(2)]],device float* dst [[buffer(3)]],
                 uint i [[thread_position_in_grid]]){
    int3 c=fieldCell(i,p),top=int3(p.field)-1;
    float sum=0;
    for(int z=-1;z<=1;z++) for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
        float w=float((2-abs(x))*(2-abs(y))*(2-abs(z)));
        sum+=w*src[fieldId(clamp(c+int3(x,y,z),0,top),p)];
    }
    float a=raw[i],limit=.143f*p.support*p.fine;
    if(abs(a)<limit){
        float low=1.f;
        for(int k=0;k<3;k++){
            int3 e=0;e[k]=1;
            low=min(low,min(raw[fieldId(max(c-e,0),p)],raw[fieldId(min(c+e,top),p)]));
        }
        a-=.5f*(a+limit)*smoothstep(-limit,0.f,low);
    }
    dst[i]=min(sum/64.f-.017f,a<0?.6f*a:1000.f);
}
inline float sampleField(device const float* phi,float3 x,constant Params& p){
    x=clamp(x,float3(0),float3(p.field)-1.01f);
    int3 b=int3(x);float3 f=x-float3(b);
    float s=0;
    for(int k=0;k<8;k++){
        int3 o=int3(k&1,k>>1&1,k>>2);
        float3 a=mix(1.f-f,f,float3(o));
        s+=a.x*a.y*a.z*phi[fieldId(b+o,p)];
    }
    return s;
}
kernel void extend(constant Params& p [[buffer(0)]],device const float* src [[buffer(1)]],
                   device float* dst [[buffer(2)]],uint i [[thread_position_in_grid]]){
    float3 x=float3(fieldCell(i,p))/p.fine;
    float3 q=inward(x,.1f,p);
    float d=min(q.y-float(p.lo.y),rampDistance(q,p));
    dst[i]=(all(q==x)?src[i]:sampleField(src,q*p.fine,p))+.3f*saturate(1.4f-d);
}
kernel void nearest(constant Params& p [[buffer(0)]],device const float* src [[buffer(1)]],
                    device float* dst [[buffer(2)]],uint i [[thread_position_in_grid]]){
    int3 c=fieldCell(i,p),top=int3(p.field)-1;
    float a=src[i];
    float3 g=0;
    for(int k=0;k<3;k++){
        int3 e=0;e[k]=1;
        float u=src[fieldId(max(c-e,0),p)],v=src[fieldId(min(c+e,top),p)];
        if((u<0)!=(a<0)) g[k]=abs(a-u);
        if((v<0)!=(a<0)) g[k]=max(g[k],abs(a-v));
    }
    float s=length(g);
    dst[i]=s>0?a/s:a<0?-1000.f:1000.f;
}
kernel void eikonal(constant Params& p [[buffer(0)]],device const float* phi [[buffer(1)]],
                    device const float* src [[buffer(2)]],device float* dst [[buffer(3)]],
                    uint i [[thread_position_in_grid]]){
    float a=src[i];
    int3 c=fieldCell(i,p),top=int3(p.field)-1;
    bool in=phi[i]<0;
    float3 m;
    bool edge=false;
    for(int k=0;k<3;k++){
        int3 e=0;e[k]=1;
        uint u=fieldId(max(c-e,0),p),v=fieldId(min(c+e,top),p);
        edge=edge||(phi[u]<0)!=in||(phi[v]<0)!=in;
        m[k]=min((phi[u]<0)==in?abs(src[u]):1000.f,(phi[v]<0)==in?abs(src[v]):1000.f);
    }
    if(edge){dst[i]=a;return;}
    if(m.x>m.y) m.xy=m.yx;
    if(m.y>m.z) m.yz=m.zy;
    if(m.x>m.y) m.xy=m.yx;
    float d=m.x+1.f;
    if(d>m.y){
        d=.5f*(m.x+m.y+sqrt(max(0.f,2.f-(m.x-m.y)*(m.x-m.y))));
        if(d>m.z){
            float s=m.x+m.y+m.z;
            d=(s+sqrt(max(0.f,s*s-3.f*(dot(m,m)-1.f))))/3.f;
        }
    }
    d=min(d,abs(a));
    dst[i]=in?-d:d;
}
kernel void polish(constant Params& p [[buffer(0)]],device const float* src [[buffer(1)]],
                   device float* dst [[buffer(2)]],uint i [[thread_position_in_grid]]){
    int3 c=fieldCell(i,p),top=int3(p.field)-1;
    float a=clamp(src[i],-16.f,16.f);
    if(abs(a)>7.f){dst[i]=a;return;}
    float sum=0;
    for(int z=-1;z<=1;z++) for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
        float w=float((2-abs(x))*(2-abs(y))*(2-abs(z)));
        sum+=w*clamp(src[fieldId(clamp(c+int3(x,y,z),0,top),p)],-16.f,16.f);
    }
    dst[i]=clamp(sum/64.f,a-.2f,a+(a<0?min(.2f,-.25f*a):.2f));
}
kernel void pickBricks(constant Params& p [[buffer(0)]],device const float* src [[buffer(1)]],
                       device atomic_uint* count [[buffer(2)]],device uint* ids [[buffer(3)]],
                       device char* sign [[buffer(4)]],
                       uint3 g [[threadgroup_position_in_grid]],uint3 n [[threadgroups_per_grid]],
                       uint3 l [[thread_position_in_threadgroup]],uint j [[thread_index_in_threadgroup]]){
    threadgroup atomic_int low;
    threadgroup atomic_int sum;
    if(j==0){atomic_store_explicit(&low,1000000,memory_order_relaxed);atomic_store_explicit(&sum,0,memory_order_relaxed);}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int3 c=int3(g*8+l);
    float a=src[fieldId(c,p)];
    atomic_fetch_min_explicit(&low,int(abs(a)*1000.f),memory_order_relaxed);
    atomic_fetch_add_explicit(&sum,a<0?-1:1,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(j==0){
        uint id=g.x+n.x*(g.y+n.y*g.z);
        bool near=atomic_load_explicit(&low,memory_order_relaxed)<2600;
        sign[id]=near?0:atomic_load_explicit(&sum,memory_order_relaxed)<0?-1:1;
        if(near) ids[atomic_fetch_add_explicit(count,1u,memory_order_relaxed)]=id;
    }
}
kernel void dct(constant Params& p [[buffer(0)]],device const float* src [[buffer(1)]],
                device const uint* ids [[buffer(2)]],device short* out [[buffer(3)]],
                constant float& step [[buffer(4)]],
                threadgroup float* a [[threadgroup(0)]],
                uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    int3 n=int3(p.field)/8;
    uint id=ids[g];
    int3 b=8*int3(id%n.x,id/n.x%n.y,id/(n.x*n.y));
    int3 l=int3(j&7,j>>3&7,j>>6);
    a[j]=clamp(src[fieldId(b+l,p)],-8.f,8.f);
    for(int k=0;k<3;k++){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int stride=k==0?1:k==1?8:64,u=l[k];
        float s=0;
        for(int x=0;x<8;x++) s+=a[int(j)+(x-u)*stride]*cos(M_PI_F/8.f*(float(x)+.5f)*float(u));
        s*=u==0?.35355339f:.5f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a[j]=s;
    }
    out[g*512+j]=short(clamp(rint(a[j]/step),-32767.f,32767.f));
}
kernel void reduceFlow(device const int4* sum [[buffer(0)]],device int4* low [[buffer(1)]],
                       uint i [[thread_position_in_grid]]){
    int4 v=0;
    for(uint k=0;k<flowLanes;k++) v+=sum[i*flowLanes+k];
    low[i]=v;
}
kernel void coarse(constant Params& p [[buffer(0)]],device const Water* w [[buffer(1)]],
                   device const Motion* m [[buffer(2)]],device Sum* sum [[buffer(3)]],
                   uint i [[thread_position_in_grid]]){
    if(density(m[i])<.13f) return;
    int3 n=int3(p.field)/8;
    float3 x=position(w[i])*p.fine/8.f-.5f;
    int3 b=int3(floor(x));
    float3 f=x-float3(b),v=velocity(m[i]);
    for(int k=0;k<8;k++){
        int3 o=int3(k&1,k>>1&1,k>>2),c=b+o;
        if(any(c<0)||any(c>=n)) continue;
        float3 a=mix(1.f-f,f,float3(o));
        int4 q=int4(rint(float4(1,v*32.f)*(a.x*a.y*a.z*4096.f)));
        device Sum& s=sum[flowLanes*(c.x+n.x*(c.y+n.y*c.z))+i%flowLanes];
        atomic_fetch_add_explicit(&s.w,q.x,memory_order_relaxed);
        atomic_fetch_add_explicit(&s.x,q.y,memory_order_relaxed);
        atomic_fetch_add_explicit(&s.y,q.z,memory_order_relaxed);
        atomic_fetch_add_explicit(&s.z,q.w,memory_order_relaxed);
    }
}
kernel void births(constant Params& p [[buffer(0)]],device Water* w [[buffer(1)]],
                   device const Motion* m [[buffer(2)]],device const float* phi [[buffer(3)]],
                   device atomic_uint* count [[buffer(4)]],device Birth* out [[buffer(5)]],
                   constant float4& rate [[buffer(6)]],constant uint& cap [[buffer(7)]],
                   uint i [[thread_position_in_grid]]){
    float rho=density(m[i]);
    float3 x=position(w[i]),v=velocity(m[i])/p.dt*p.dx;
    float speed=length(v)/p.pace;
    float r=random(i^p.seed*2654435761u).x;
    float type=0,strength=0;
    if(rho<.13f){
        if(w[i].x>>31) return;
        w[i].x|=0x80000000u;
        atomic_fetch_add_explicit(count+1,1u,memory_order_relaxed);
        if(r>rate.x||speed<.6f) return;
        type=1;
    }else{
        float d=phi[fieldId(clamp(int3(rint(x*p.fine)),0,int3(p.field)-1),p)]/p.fine;
        if(d<-3.f) return;
        float3x3 C=unpackC(m[i])*(1.f/(p.dt*p.pace));
        float shear=sqrt(dot(C[0],C[0])+dot(C[1],C[1])+dot(C[2],C[2]));
        strength=shear*p.dx;
        float a=saturate((shear*p.dx-rate.z)/rate.z)*saturate((speed-.7f)*.6f);
        if(r>a*rate.y) return;
    }
    uint k=atomic_fetch_add_explicit(count,1u,memory_order_relaxed);
    if(k<cap) out[k]={float4(x,type),float4(v,strength)};
}
struct View { float4 eye,right,up,front; uint w,h; };
kernel void preview(constant Params& p [[buffer(0)]],device const float* phi [[buffer(1)]],
                    constant View& v [[buffer(2)]],device uchar4* out [[buffer(3)]],
                    uint i [[thread_position_in_grid]]){
    float2 uv=(float2(i%v.w,i/v.w)+.5f-.5f*float2(v.w,v.h))/float(v.h)*float2(1,-1);
    float3 d=normalize(v.front.xyz+uv.x*v.right.xyz+uv.y*v.up.xyz);
    float3 lo=float3(p.lo)*p.fine,hi=float3(p.hi)*p.fine;
    float3 A=(lo-v.eye.xyz)/d,B=(hi-v.eye.xyz)/d;
    float t0=max(0.f,max(min(A.x,B.x),max(min(A.y,B.y),min(A.z,B.z)))),t1=min(max(A.x,B.x),min(max(A.y,B.y),max(A.z,B.z)));
    float3 col=.93f;
    for(float t=t0;t<t1;){
        float s=sampleField(phi,v.eye.xyz+t*d,p);
        if(s<.02f){
            float3 x=v.eye.xyz+t*d,n;
            for(int a=0;a<3;a++){float3 e=0;e[a]=1;n[a]=sampleField(phi,x+e,p)-sampleField(phi,x-e,p);}
            n=normalize(n);
            if(t==t0) n=float3(0,0,1);
            float3 r=reflect(d,n);
            float f=.03f+.97f*pow(1.f-saturate(-dot(n,d)),5.f);
            col=mix(float3(.04,.22,.28)*(.5f+.5f*n.y),mix(float3(.5,.6,.7),float3(1),smoothstep(-.1f,.6f,r.y)),f)+pow(saturate(dot(r,normalize(float3(.4,.7,-.4)))),200.f);
            break;
        }
        t+=max(.15f,s*.9f);
    }
    out[i]=uchar4(uchar3(saturate(sqrt(col))*255.f),255);
}
