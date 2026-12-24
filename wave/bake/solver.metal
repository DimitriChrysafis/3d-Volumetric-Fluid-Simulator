#include "common.metal.h"

kernel void countBlocks(constant Params& p [[buffer(0)]],device const Water* w [[buffer(1)]],
                        device atomic_uint* counts [[buffer(2)]],uint i [[thread_position_in_grid]]){
    int3 n=int3(floor(position(w[i])+.5f));
    atomic_fetch_add_explicit(counts+blockId(n>>2,p),1u,memory_order_relaxed);
}
kernel void scatter(constant Params& p [[buffer(0)]],device const Water* w [[buffer(1)]],
                    device const Motion* m [[buffer(2)]],device Water* w2 [[buffer(3)]],device Motion* m2 [[buffer(4)]],
                    device atomic_uint* cursor [[buffer(5)]],uint i [[thread_position_in_grid]]){
    int3 n=int3(floor(position(w[i])+.5f));
    uint k=atomic_fetch_add_explicit(cursor+blockId(n>>2,p),1u,memory_order_relaxed);
    w2[k]=w[i];
    m2[k]=m[i];
}
kernel void clearBlocks(device Speed* grid [[buffer(0)]],device const uint* list [[buffer(1)]],
                        uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    device Speed& s=grid[list[g]*64+j];
    s.v=0;
    s.dv=0;
}
kernel void p2g(constant Params& p [[buffer(0)]],device const Water* w [[buffer(1)]],
                device const Motion* m [[buffer(2)]],
                device Node* grid [[buffer(3)]],device const uint4* active [[buffer(4)]],
                threadgroup atomic_int* tg [[threadgroup(0)]],
                uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]],
                uint n [[threads_per_threadgroup]]){
    uint4 job=active[g];
    int3 o=int3(job.z&1023,(job.z>>10)&1023,job.z>>20)*4-margin;
    for(uint i=j;i<uint(7*S3);i+=n) atomic_store_explicit(tg+i,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mass=p.rho*unit;
    for(uint i=job.x+j;i<job.y;i+=n){
        float3 x=position(w[i]);
        int3 b=int3(floor(x+.5f));
        float3 d=x-float3(b);
        float3x3 W=weights(d);
        float3x3 C=unpackC(m[i]);
        float3 v=float3(m[i].vx,m[i].vy,m[i].vz);
        float J=w[i].J;
        float f=4.f*p.cfl*p.cfl*(1.f-J);
        int3 l=b-1-o;
        bool inside=all(l>=0)&&all(l<=S-3);
        for(int z=0;z<3;z++) for(int y=0;y<3;y++) for(int X=0;X<3;X++){
            float3 e=float3(X-1,y-1,z-1)-d;
            float k=mass*W[X].x*W[y].y*W[z].z;
            int4 q=int4(rint(float4(v+C*e,1)*k));
            int3 r=int3(rint(e*(f*k)));
            if(inside){
                int h=(l.x+X)+S*((l.y+y)+S*(l.z+z));
                atomic_fetch_add_explicit(tg+h,q.x,memory_order_relaxed);
                atomic_fetch_add_explicit(tg+h+1*S3,q.y,memory_order_relaxed);
                atomic_fetch_add_explicit(tg+h+2*S3,q.z,memory_order_relaxed);
                atomic_fetch_add_explicit(tg+h+3*S3,q.w,memory_order_relaxed);
                if(f>0){
                    atomic_fetch_add_explicit(tg+h+4*S3,r.x,memory_order_relaxed);
                    atomic_fetch_add_explicit(tg+h+5*S3,r.y,memory_order_relaxed);
                    atomic_fetch_add_explicit(tg+h+6*S3,r.z,memory_order_relaxed);
                }
            }else{
                device Node& a=grid[cellId(b+int3(X,y,z)-1,p)];
                atomic_fetch_add_explicit(&a.x,q.x,memory_order_relaxed);
                atomic_fetch_add_explicit(&a.y,q.y,memory_order_relaxed);
                atomic_fetch_add_explicit(&a.z,q.z,memory_order_relaxed);
                atomic_fetch_add_explicit(&a.m,q.w,memory_order_relaxed);
                atomic_fetch_add_explicit(&a.fx,r.x,memory_order_relaxed);
                atomic_fetch_add_explicit(&a.fy,r.y,memory_order_relaxed);
                atomic_fetch_add_explicit(&a.fz,r.z,memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint h=j;h<uint(S3);h+=n){
        int q=atomic_load_explicit(tg+h+3*S3,memory_order_relaxed);
        if(!q) continue;
        int3 c=o+int3(h%S,h/S%S,h/(S*S));
        if(any(c<0)||any(c>=int3(p.cells))) continue;
        device Node& a=grid[cellId(c,p)];
        atomic_fetch_add_explicit(&a.x,atomic_load_explicit(tg+h,memory_order_relaxed),memory_order_relaxed);
        atomic_fetch_add_explicit(&a.y,atomic_load_explicit(tg+h+1*S3,memory_order_relaxed),memory_order_relaxed);
        atomic_fetch_add_explicit(&a.z,atomic_load_explicit(tg+h+2*S3,memory_order_relaxed),memory_order_relaxed);
        atomic_fetch_add_explicit(&a.m,q,memory_order_relaxed);
        atomic_fetch_add_explicit(&a.fx,atomic_load_explicit(tg+h+4*S3,memory_order_relaxed),memory_order_relaxed);
        atomic_fetch_add_explicit(&a.fy,atomic_load_explicit(tg+h+5*S3,memory_order_relaxed),memory_order_relaxed);
        atomic_fetch_add_explicit(&a.fz,atomic_load_explicit(tg+h+6*S3,memory_order_relaxed),memory_order_relaxed);
    }
}
struct Knot { atomic_float x,y,z,pad; };
inline uint knotAt(device const Tie& t,thread float3& d){
    float3 b=floor(t.at.xyz+.5f);
    d=t.at.xyz-b;
    uint3 n=uint3(b)-1;
    return t.grid.x+n.x+t.grid.y*(n.y+t.grid.z*n.z);
}
inline float3x3 turned(float4 q){
    float3 a=q.xyz*q.w,b=q.xyz*q.yzx;
    float3 s=q.xyz*q.xyz;
    return float3x3(float3(1-2*(s.y+s.z),2*(b.x+a.z),2*(b.z-a.y)),float3(2*(b.x-a.z),1-2*(s.x+s.z),2*(b.y+a.x)),float3(2*(b.z+a.y),2*(b.y-a.x),1-2*(s.x+s.y)));
}
kernel void knotClear(device float4* mean [[buffer(0)]],device float4* force [[buffer(1)]],uint i [[thread_position_in_grid]]){
    mean[i]=0;
    force[i]=0;
}
kernel void knotGather(constant Params& p [[buffer(0)]],device const Jelly* q [[buffer(1)]],device const Tie* ties [[buffer(2)]],
                       device Knot* mean [[buffer(3)]],device const Rigid* rigid [[buffer(4)]],uint i [[thread_position_in_grid]]){
    device const Tie& t=ties[i];
    float3 d,x=q[i].x.xyz-rigid[t.grid.w].anchor.xyz;
    uint o=knotAt(t,d);
    float3x3 W=weights(d);
    for(uint c=0;c<9;c++){
        float k=W[c%3].y*W[c/3].z*q[i].v.w;
        for(uint a=0;a<3;a++){
            device Knot& n=mean[o+a+t.grid.y*(c%3+t.grid.z*(c/3))];
            float3 e=x*(k*W[a].x);
            atomic_fetch_add_explicit(&n.x,e.x,memory_order_relaxed);
            atomic_fetch_add_explicit(&n.y,e.y,memory_order_relaxed);
            atomic_fetch_add_explicit(&n.z,e.z,memory_order_relaxed);
        }
    }
}
kernel void jellyStress(constant Params& p [[buffer(0)]],device Jelly* q [[buffer(1)]],device const Tie* ties [[buffer(2)]],
                        device const float4* mean [[buffer(3)]],device const float* mass [[buffer(4)]],device Knot* force [[buffer(5)]],
                        device const Rigid* rigid [[buffer(6)]],uint i [[thread_position_in_grid]]){
    device const Tie& t=ties[i];
    if(t.grid.w==p.ball) return;
    float3 d,at=0;
    uint o=knotAt(t,d);
    float3x3 W=weights(d),G=float3x3(d-.5f,-2.f*d,d+.5f),F=float3x3(0.f);
    for(uint c=0;c<27;c++){
        uint3 a=uint3(c%3,c/3%3,c/9);
        uint n=o+a.x+t.grid.y*(a.y+t.grid.z*a.z);
        float3 X=mean[n].xyz/mass[n];
        float3 w=float3(W[a.x].x,W[a.y].y,W[a.z].z);
        float3 g=float3(G[a.x].x*w.y*w.z,w.x*G[a.y].y*w.z,w.x*w.y*G[a.z].z);
        at+=X*(w.x*w.y*w.z);
        F+=float3x3(X*g.x,X*g.y,X*g.z);
    }
    float4 r=q[i].turn;
    float3x3 R=turned(r);
    F=(F+R*t.at.w)*t.inv;
    for(int k=0;k<4;k++){
        float3 w=(cross(R[0],F[0])+cross(R[1],F[1])+cross(R[2],F[2]))/(abs(dot(R[0],F[0])+dot(R[1],F[1])+dot(R[2],F[2]))+1e-6f);
        float a=length(w);
        if(a<1e-6f) break;
        float3 u=w*(sin(.5f*a)/a);
        float c=cos(.5f*a);
        r=normalize(float4(c*r.xyz+r.w*u+cross(u,r.xyz),c*r.w-dot(u,r.xyz)));
        R=turned(r);
    }
    q[i].turn=r;
    float3x3 E=F-R;
    float strain=dot(E[0],E[0])+dot(E[1],E[1])+dot(E[2],E[2]);
    float3x3 co=float3x3(cross(F[1],F[2]),cross(F[2],F[0]),cross(F[0],F[1]));
    float J=dot(F[0],co[0]);
    float squash=clamp(J,.3f,1.f);
    float3x3 P=(2.f*p.mu*(1.f+min(4.f*strain,4.f))*E+p.lambda*(log(squash)/squash+clamp(J-1.f,0.f,2.f))*co)*transpose(t.inv)*q[i].x.w;
    float3 e=q[i].x.xyz-rigid[t.grid.w].anchor.xyz-at-F*t.gap.xyz;
    Rigid g=rigid[t.grid.w];
    float3 v=q[i].v.xyz;
    q[i].v.xyz-=.002f*e+p.calm*p.dt*(v-g.v.xyz-cross(g.spin.xyz,q[i].x.xyz-g.center.xyz));
    for(uint c=0;c<27;c++){
        uint3 a=uint3(c%3,c/3%3,c/9);
        device Knot& n=force[o+a.x+t.grid.y*(a.y+t.grid.z*a.z)];
        float3 w=float3(W[a.x].x,W[a.y].y,W[a.z].z);
        float3 f=-(P*float3(G[a.x].x*w.y*w.z,w.x*G[a.y].y*w.z,w.x*w.y*G[a.z].z));
        atomic_fetch_add_explicit(&n.x,f.x,memory_order_relaxed);
        atomic_fetch_add_explicit(&n.y,f.y,memory_order_relaxed);
        atomic_fetch_add_explicit(&n.z,f.z,memory_order_relaxed);
    }
}
inline uint packAt(float3 x,constant Params& p,thread float3x3& W,thread float3x3& G){
    float3 g=x*p.pack+1.5f,b=floor(g+.5f),d=g-b;
    W=weights(d);
    G=float3x3(d-.5f,-2.f*d,d+.5f);
    uint3 n=uint3(b)-1;
    return p.packs.w*(n.x+p.packs.x*(n.y+p.packs.y*n.z));
}
inline uint packStep(uint c,constant Params& p){return p.packs.w*(c%3+p.packs.x*(c/3%3+p.packs.y*(c/9)));}
inline float3 slope(uint c,thread const float3x3& W,thread const float3x3& G){
    uint3 a=uint3(c%3,c/3%3,c/9);
    return float3(G[a.x].x*W[a.y].y*W[a.z].z,W[a.x].x*G[a.y].y*W[a.z].z,W[a.x].x*W[a.y].y*G[a.z].z);
}
kernel void packClear(device float4* packs [[buffer(0)]],uint i [[thread_position_in_grid]]){packs[i]=0;}
kernel void packJelly(constant Params& p [[buffer(0)]],device const Jelly* q [[buffer(1)]],device const Tie* ties [[buffer(2)]],
                      device atomic_float* packs [[buffer(3)]],uint i [[thread_position_in_grid]]){
    float3x3 W,G;
    uint o=packAt(q[i].x.xyz,p,W,G),k=ties[i].grid.w;
    float m=p.rho*p.pack*p.pack*p.pack;
    for(uint c=0;c<27;c++){
        float w=m*W[c%3].x*W[c/3%3].y*W[c/9].z;
        uint n=o+packStep(c,p);
        atomic_fetch_add_explicit(packs+n+k,w,memory_order_relaxed);
        atomic_fetch_add_explicit(packs+n+p.packs.w-2,w*(1.f-q[i].v.w),memory_order_relaxed);
        atomic_fetch_add_explicit(packs+n+p.packs.w-1,w,memory_order_relaxed);
    }
}
kernel void jellyP2G(constant Params& p [[buffer(0)]],device Jelly* q [[buffer(1)]],device Node* grid [[buffer(2)]],
                     device const Tie* ties [[buffer(3)]],device const float4* force [[buffer(4)]],device const float* mass [[buffer(5)]],
                     device const float* packs [[buffer(6)]],uint i [[thread_position_in_grid]]){
    device const Tie& t=ties[i];
    float3 d,push=0;
    uint o=knotAt(t,d);
    float3x3 W=weights(d);
    for(uint c=0;c<27;c++){
        uint3 a=uint3(c%3,c/3%3,c/9);
        uint n=o+a.x+t.grid.y*(a.y+t.grid.z*a.z);
        push+=force[n].xyz*(W[a.x].x*W[a.y].y*W[a.z].z/mass[n]);
    }
    Jelly s=q[i];
    float3x3 G;
    o=packAt(s.x.xyz,p,W,G);
    float3 away=0;
    for(uint c=0;c<27;c++){
        uint n=o+packStep(c,p);
        away+=(packs[n+p.packs.w-1]-packs[n+t.grid.w])*slope(c,W,G);
    }
    s.v.xyz+=push-p.shove*(t.grid.w==p.ball?.35f/s.v.w:1.f)*away;
    q[i].v=s.v;
    int3 b=int3(floor(s.x.xyz+.5f));
    d=s.x.xyz-float3(b);
    W=weights(d);
    float heavy=unit*p.rho*s.v.w;
    for(int z=0;z<3;z++) for(int y=0;y<3;y++) for(int x=0;x<3;x++){
        float3 e=float3(x-1,y-1,z-1)-d;
        int4 a=int4(rint(float4(s.v.xyz+s.C*e,1)*(W[x].x*W[y].y*W[z].z*heavy)));
        device Node& n=grid[cellId(b+int3(x,y,z)-1,p)];
        atomic_fetch_add_explicit(&n.x,a.x,memory_order_relaxed);
        atomic_fetch_add_explicit(&n.y,a.y,memory_order_relaxed);
        atomic_fetch_add_explicit(&n.z,a.z,memory_order_relaxed);
        atomic_fetch_add_explicit(&n.m,a.w,memory_order_relaxed);
    }
}
kernel void solve(constant Params& p [[buffer(0)]],device Speed* grid [[buffer(1)]],
                  device const uint* list [[buffer(2)]],
                  uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]]){
    uint b=list[g];
    device Speed& s=grid[b*64+j];
    int4 q=as_type<int4>(s.v);
    if(q.w<=0){s.v=0;s.dv=0;return;}
    int3 f=as_type<int4>(s.dv).xyz;
    int3 c=4*int3(b%p.blocks.x,b/p.blocks.x%p.blocks.y,b/(p.blocks.x*p.blocks.y))+int3(j&3,(j>>2)&3,j>>4);
    float3 old=float3(q.xyz)/float(q.w);
    float3 v=old+float3(f)/float(q.w);
    v.y-=p.gravity;
    int3 lo=int3(p.lo),hi=int3(p.hi);
    for(int a=0;a<3;a++){
        if(c[a]<=lo[a]) v[a]=max(v[a],0.f);
        if(c[a]>=hi[a]) v[a]=min(v[a],0.f);
    }
    if(float(c.x)<=p.pad) v.x=max(v.x,p.padV);
    if(rampDistance(float3(c),p)<=.5f){
        float3 n=rampNormal(p);
        v-=min(0.f,dot(v,n))*n;
    }
    for(uint i=0;i<p.gates;i++){
        float4 h=p.gate[i];
        float3 e=float3(float(c.x)-h.x,h.y-float(c.x),h.z-float(c.y));
        if(h.z<=float(p.lo.y)||any(e<0)) continue;
        if(all(e>.5f)) v=float3(0,h.w,0);
        else if(e.z<min(e.x,e.y)) v.y=max(v.y,h.w);
        else v.x=e.x<e.y?min(v.x,0.f):max(v.x,0.f);
    }
    float s2=dot(v,v);
    if(s2>p.fastest*p.fastest) v*=p.fastest*rsqrt(s2);
    s.v=float4(v,float(q.w)/unit);
    s.dv=float4(clamp(v-old,-60.f,60.f),0);
}
inline float covered(float k){
    if(k>=1.5f) return 1.f;
    if(k>.5f) return 1.f-(1.5f-k)*(1.5f-k)*(1.5f-k)/6.f;
    if(k>-.5f) return .5f+.75f*k-k*k*k/3.f;
    return k>-1.5f?(1.5f+k)*(1.5f+k)*(1.5f+k)/6.f:0.f;
}
inline void contain(thread float3& x,constant Params& p){x=inward(x,.02f,p);}
kernel void g2p(constant Params& p [[buffer(0)]],device Water* w [[buffer(1)]],
                device Motion* m [[buffer(2)]],
                device const Speed* grid [[buffer(3)]],device const uint4* active [[buffer(4)]],
                device const float* packs [[buffer(5)]],threadgroup float4* tv [[threadgroup(0)]],threadgroup half4* td [[threadgroup(1)]],
                uint g [[threadgroup_position_in_grid]],uint j [[thread_index_in_threadgroup]],
                uint n [[threads_per_threadgroup]]){
    uint4 job=active[g];
    const int3 o=int3(job.z&1023,(job.z>>10)&1023,job.z>>20)*4-margin;
    for(uint h=j;h<uint(S3);h+=n){
        int3 c=o+int3(h%S,h/S%S,h/(S*S));
        float4 v=0;
        half4 d=0;
        if(all(c>=0)&&all(c<int3(p.cells))){
            Speed s=grid[cellId(c,p)];
            v=s.v;d=half4(s.dv*1024.f);
        }
        tv[h]=v;td[h]=d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=job.x+j;i<job.y;i+=n){
        float3 x=position(w[i]);
        int3 b=int3(floor(x+.5f));
        float3 d=x-float3(b);
        float3x3 W=weights(d);
        float4 sum=0;
        float3 dv=0;
        float3x3 C=float3x3(0.f);
        int3 l=b-1-o;
        if(all(l>=0)&&all(l<=S-3)){
            int base=l.x+S*(l.y+S*l.z);
            for(int z=0;z<3;z++){
                float4 pv=0,pc=0;
                float3 pd=0,cx=0;
                for(int y=0;y<3;y++){
                    int h=base+S*(y+S*z);
                    float4 a=tv[h]*W[0].x,e=tv[h+1]*W[1].x,f=tv[h+2]*W[2].x;
                    float3 q=float3(td[h].xyz)*W[0].x+float3(td[h+1].xyz)*W[1].x+float3(td[h+2].xyz)*W[2].x;
                    float4 row=a+e+f;
                    float k=W[y].y;
                    pv+=row*k;
                    pd+=q*k;
                    cx+=(f.xyz-a.xyz)*k;
                    pc+=row*(k*float(y-1));
                }
                float k=W[z].z;
                sum+=pv*k;
                dv+=pd*k;
                C[0]+=cx*k;
                C[1]+=pc.xyz*k;
                C[2]+=pv.xyz*(k*float(z-1));
            }
            dv*=1.f/1024.f;
        }else{
            for(int z=0;z<3;z++) for(int y=0;y<3;y++) for(int X=0;X<3;X++){
                float k=W[X].x*W[y].y*W[z].z;
                Speed s=grid[cellId(b+int3(X,y,z)-1,p)];
                float3 u=s.v.xyz*k;
                sum+=s.v*k;
                dv+=s.dv.xyz*k;
                C[0]+=u*float(X-1);C[1]+=u*float(y-1);C[2]+=u*float(z-1);
            }
        }
        float3 v=sum.xyz;
        float hollow=0;
        if(p.jelly){
            float3x3 Q,G;
            uint a=packAt(x,p,Q,G)+p.packs.w-1;
            if(packs[a+packStep(13,p)]>.3f){
                float full=0;
                for(uint c=0;c<27;c++){
                    float k=packs[a+packStep(c,p)];
                    float near=Q[c%3].x*Q[c/3%3].y*Q[c/9].z;
                    full+=k*near;
                    hollow+=packs[a-1+packStep(c,p)]*near;
                }
                hollow*=smoothstep(.2f,.5f,full);
            }
        }
        for(int k=0;k<3;k++) C[k]=4.f*(C[k]-v*d[k]);
        sum.w+=hollow;
        float rho=sum.w;
        float2 side=sides(x,p);
        float3 low=float3(side.x,p.lo.y+max(0.f,p.rampS*(x.x-p.rampX)),p.lo.z),high=float3(side.y,p.hi.y,p.hi.z);
        float relax=p.relax;
        if(any(min(x-low,high-x)<3.f)){
            relax=0;
            float3 full=0;
            for(int k=0;k<3;k++) for(int a=0;a<3;a++) full[a]+=W[k][a]*covered(min(b[a]+k-1-low[a],high[a]-(b[a]+k-1)));
            rho/=max(full.x*full.y*full.z,.1f);
        }
        float J=w[i].J*(1.f+C[0].x+C[1].y+C[2].z);
        if(relax>0||sum.w*J>1.05f) J=mix(J,1.f/max(relax>0?rho:sum.w,1.f),p.relax);
        float3 old=float3(m[i].vx,m[i].vy,m[i].vz);
        x+=v;
        contain(x,p);
        w[i]={uint(x.x*fixedPos)|(rho<.4f?w[i].x&0x80000000u:0u),uint(x.y*fixedPos),uint(x.z*fixedPos),clamp(J,.6f,1.f)};
        v=mix(v,old+dv,p.flip);
        for(uint k=0;k<p.gates;k++) if(rho>.8f&&x.x>p.lake[k].x&&x.x<p.lake[k].y) v*=p.lake[k].z;
        float s2=dot(v,v);
        if(s2>p.fastest*p.fastest) v*=p.fastest*rsqrt(s2);
        m[i].vx=v.x;m[i].vy=v.y;m[i].vz=v.z;
        packC(C,rho,m[i]);
    }
}
kernel void jellyG2P(constant Params& p [[buffer(0)]],device Jelly* q [[buffer(1)]],
                     device const Speed* grid [[buffer(2)]],device const Tie* ties [[buffer(3)]],
                     device const Rigid* rigid [[buffer(4)]],uint i [[thread_position_in_grid]]){
    Jelly s=q[i];
    float3 at=s.x.xyz;
    int3 b=int3(floor(at+.5f));
    float3 d=at-float3(b);
    float3x3 W=weights(d);
    float3 v=0,own=s.v.xyz;
    float3x3 C=float3x3(0.f);
    for(int z=0;z<3;z++) for(int y=0;y<3;y++) for(int x=0;x<3;x++){
        Speed n=grid[cellId(b+int3(x,y,z)-1,p)];
        float w=W[x].x*W[y].y*W[z].z;
        float3 u=n.v.xyz*w;
        own+=n.dv.xyz*w;
        float3 e=4.f*(float3(x-1,y-1,z-1)-d);
        v+=u;
        C[0]+=u*e.x;C[1]+=u*e.y;C[2]+=u*e.z;
    }
    v=mix(v,own,p.own);
    float fast=dot(v,v);
    if(fast>p.fastest*p.fastest) v*=p.fastest*rsqrt(fast);
    if(ties[i].grid.w==p.ball) {q[i].v.xyz=v;return;}
    float3 up=at.y-float(p.lo.y)<1.5f?float3(0,1,0):rampNormal(p);
    if(min(at.y-float(p.lo.y),rampDistance(at,p))<1.5f) v=mix(dot(v,up)*up,v,1.f-.2f*(1.f-p.own));
    at+=v+rigid[ties[i].grid.w].part.xyz;
    contain(at,p);
    s.x.xyz=at;
    s.v.xyz=v;s.C=C;
    q[i]=s;
}
kernel void ballSum(device const Jelly* q [[buffer(0)]],device const Ball& b [[buffer(1)]],device atomic_float* sum [[buffer(2)]],
                    uint i [[thread_position_in_grid]]){
    Jelly s=q[b.first+i];
    float3 d=s.x.xyz-b.center.xyz,e=s.v.xyz-b.v.xyz-cross(b.spin.xyz,d);
    float3 a=simd_sum(e),t=simd_sum(cross(d,e));
    if(!simd_is_first()) return;
    for(int k=0;k<3;k++){
        atomic_fetch_add_explicit(sum+k,a[k],memory_order_relaxed);
        atomic_fetch_add_explicit(sum+4+k,t[k],memory_order_relaxed);
    }
}
inline void touch(thread Ball& b,float3 n,float deep,constant Params& p){
    if(deep<=0) return;
    b.center.xyz+=deep*n;
    float hit=-dot(b.v.xyz,n);
    if(hit<=0) return;
    float push=hit*(hit>30.f*p.gravity?1.25f:1.f);
    b.v.xyz+=push*n;
    float3 r=-b.radius*n,u=b.v.xyz+cross(b.spin.xyz,r);
    u-=dot(u,n)*n;
    float s=length(u);
    if(s<1e-9f) return;
    float3 j=-min(.25f*push,s*2.f/7.f)/s*u;
    b.v.xyz+=j;
    b.spin.xyz+=cross(r,j)/(.4f*b.radius*b.radius);
}
kernel void ballMove(constant Params& p [[buffer(0)]],device Ball& ball [[buffer(1)]],device float4* sum [[buffer(2)]],uint i [[thread_position_in_grid]]){
    Ball b=ball;
    b.v.xyz+=sum[0].xyz/b.mass;
    b.spin.xyz+=sum[1].xyz/(b.mass*.4f*b.radius*b.radius);
    sum[0]=0;sum[1]=0;
    b.center.xyz+=b.v.xyz;
    float3 c=b.center.xyz;
    for(int a=0;a<3;a++){
        float3 n=0;n[a]=1;
        touch(b,n,p.lo[a]+b.radius-c[a],p);
        touch(b,-n,c[a]+b.radius-p.hi[a],p);
    }
    touch(b,rampNormal(p),b.radius-rampDistance(b.center.xyz,p),p);
    for(uint k=0;k<p.gates;k++){
        float4 g=p.gate[k];
        if(g.z<=float(p.lo.y)) continue;
        c=b.center.xyz;
        float3 d=c-float3(clamp(c.x,g.x,g.y),min(c.y,g.z),c.z);
        float far=length(d);
        if(far>0) touch(b,d/far,b.radius-far,p);
    }
    float4 t=b.turn;
    float3 w=.5f*b.spin.xyz;
    b.turn=normalize(t+float4(t.w*w+cross(w,t.xyz),-dot(w,t.xyz)));
    ball=b;
}
kernel void ballPlace(device Jelly* q [[buffer(0)]],device const Ball& b [[buffer(1)]],uint i [[thread_position_in_grid]]){
    device Jelly& s=q[b.first+i];
    float3 d=turned(b.turn)*s.rest.xyz*b.scale,w=b.spin.xyz;
    s.x.xyz=b.center.xyz+d;
    s.v.xyz=b.v.xyz+cross(w,d);
    s.C=float3x3(float3(0,w.z,-w.y),float3(-w.z,0,w.x),float3(w.y,-w.x,0));
}
