#pragma once
#include "base.h"

FN float covered(float k) {
    if(k>=1.5f) return 1.f;
    if(k>.5f) return 1.f-(1.5f-k)*(1.5f-k)*(1.5f-k)/6.f;
    if(k>-.5f) return .5f+.75f*k-k*k*k/3.f;
    return k>-1.5f?(1.5f+k)*(1.5f+k)*(1.5f+k)/6.f:0.f;
}

struct G2P {
    static constexpr uint lanes=256;
    struct Local {f4 v[S3];h4 d[S3];};
    Params p;Water* w;Motion* m;const Speed* grid;const Job* active;const float* packs;
    template<class L> GPU void operator()(uint g,Local& t,L each) const {
        const Job job=active[g];
        const i3 o=i3(int(job.block&1023),int((job.block>>10)&1023),int(job.block>>20))*4-margin;
        each([&](uint j) {
            for(uint h=j;h<uint(S3);h+=lanes) {
                i3 c=o+i3(int(h%S),int(h/S%S),int(h/(S*S)));
                f4 v=0;
                h4 d={0,0,0,0};
                if(least(c)>=0&&c.x<int(p.cells.x)&&c.y<int(p.cells.y)&&c.z<int(p.cells.z)) {
                    Speed s=grid[cellId(c,p)];
                    f4 u=s.dv*1024.f;
                    v=s.v;
                    d={toHalf(u.x),toHalf(u.y),toHalf(u.z),toHalf(u.w)};
                }
                t.v[h]=v;t.d[h]=d;
            }
        });
        each([&](uint j) {
            for(uint i=job.start+j;i<job.end;i+=lanes) {
                f3 x=position(w[i]);
                i3 b=toI(floor(x+.5f));
                f3 d=x-toF(b);
                m3 W=weights(d);
                f4 sum=0;
                f3 dv=0;
                m3 C=diagonal(0);
                i3 l=b-1-o;
                if(least(l)>=0&&most(l)<=S-3) {
                    int base=l.x+S*(l.y+S*l.z);
                    for(int z=0;z<3;z++) {
                        f4 pv=0,pc=0;
                        f3 pd=0,cx=0;
                        for(int y=0;y<3;y++) {
                            int h=base+S*(y+S*z);
                            f4 a=t.v[h]*W[0].x,e=t.v[h+1]*W[1].x,f=t.v[h+2]*W[2].x;
                            h4 d0=t.d[h],d1=t.d[h+1],d2=t.d[h+2];
                            f3 q=f3(full(d0.x),full(d0.y),full(d0.z))*W[0].x+f3(full(d1.x),full(d1.y),full(d1.z))*W[1].x+f3(full(d2.x),full(d2.y),full(d2.z))*W[2].x;
                            f4 row=a+e+f;
                            float k=W[y].y;
                            pv+=row*k;
                            pd+=q*k;
                            cx+=(f.xyz()-a.xyz())*k;
                            pc+=row*(k*float(y-1));
                        }
                        float k=W[z].z;
                        sum+=pv*k;
                        dv+=pd*k;
                        C[0]+=cx*k;
                        C[1]+=pc.xyz()*k;
                        C[2]+=pv.xyz()*(k*float(z-1));
                    }
                    dv*=1.f/1024.f;
                } else {
                    for(int z=0;z<3;z++) for(int y=0;y<3;y++) for(int X=0;X<3;X++) {
                        float k=W[X].x*W[y].y*W[z].z;
                        Speed s=grid[cellId(b+i3(X,y,z)-1,p)];
                        f3 u=s.v.xyz()*k;
                        sum+=s.v*k;
                        dv+=s.dv.xyz()*k;
                        C[0]+=u*float(X-1);C[1]+=u*float(y-1);C[2]+=u*float(z-1);
                    }
                }
                f3 v=sum.xyz();
                float hollow=0;
                if(p.jelly) {
                    m3 Q,G;
                    uint a=packAt(x,p,Q,G)+p.packs.w-1;
                    if(packs[a+packStep(13,p)]>.3f) {
                        float total=0;
                        for(uint c=0;c<27;c++) {
                            float k=packs[a+packStep(c,p)];
                            float near=Q[c%3].x*Q[c/3%3].y*Q[c/9].z;
                            total+=k*near;
                            hollow+=packs[a-1+packStep(c,p)]*near;
                        }
                        hollow*=smoothstep(.2f,.5f,total);
                    }
                }
                for(int k=0;k<3;k++) C[k]=4.f*(C[k]-v*d[k]);
                sum.w+=hollow;
                float rho=sum.w;
                f2 side=sides(x,p);
                f3 low={side.x,float(p.lo.y)+upper(0.f,p.rampS*(x.x-p.rampX)),float(p.lo.z)},high={side.y,float(p.hi.y),float(p.hi.z)};
                float relax=p.relax;
                if(least(lower(x-low,high-x))<3.f) {
                    relax=0;
                    f3 cov=0;
                    for(int k=0;k<3;k++) for(int a=0;a<3;a++) cov[a]+=W[k][a]*covered(lower(float(b[a]+k-1)-low[a],high[a]-float(b[a]+k-1)));
                    rho/=upper(cov.x*cov.y*cov.z,.1f);
                }
                float J=w[i].J*(1.f+C[0].x+C[1].y+C[2].z);
                if(relax>0||sum.w*J>1.05f) J=mix(J,1.f/upper(relax>0?rho:sum.w,1.f),p.relax);
                f3 old=velocity(m[i]);
                x+=v;
                x=inward(x,.02f,p);
                w[i]={uint(x.x*fixedPos)|(rho<.4f?w[i].x&0x80000000u:0u),uint(x.y*fixedPos),uint(x.z*fixedPos),clamp(J,.6f,1.f)};
                v=mix(v,old+dv,p.flip);
                for(uint k=0;k<p.gates;k++) if(rho>.8f&&x.x>p.lake[k].x&&x.x<p.lake[k].y) v*=p.lake[k].z;
                float s2=dot(v,v);
                if(s2>p.fastest*p.fastest) v*=p.fastest/sqrtf(s2);
                m[i].vx=v.x;m[i].vy=v.y;m[i].vz=v.z;
                packC(C,rho,m[i]);
            }
        });
    }
};
