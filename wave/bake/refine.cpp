#include <cmath>

extern "C" void refine(int n,int count,int rounds,float penalty,const float* basis,const float* src,float* q) {
    for(int i=0;i<n;i++,src+=512,q+=count) {
        float e[512],w[512],d[512];
        for(int j=0;j<512;j++) {
            float s=src[j]*src[j];
            e[j]=-src[j];
            w[j]=1.f/(1.f+.5f*s*s);
        }
        int end=0;
        for(int k=0;k<count;k++) if(q[k]) {
            end=k+1;
            auto b=basis+512*k;
            for(int j=0;j<512;j++) e[j]+=q[k]*b[j];
        }
        int last=count-1,ready=0;
        for(int r=0;r<rounds&&last>=0;r++) for(int k=0;k<count;k++) {
            auto b=basis+512*k;
            float price=k<4?0.f:k<10?.5f:k<20?3:k<35?4:6;
            float g=0;
            if(k==ready) {
                if(k>=end&&(k==10||k==35)) {
                    float energy=0;
                    for(int j=0;j<512;j++) energy+=e[j]*e[j]/w[j];
                    if(energy<.99f*penalty*price) {
                        if(last>=k) last=-1;
                        break;
                    }
                }
                ready++;
                d[k]=0;
                for(int j=0;j<512;j++) {
                    if(!k) e[j]*=w[j];
                    d[k]+=w[j]*b[j]*b[j];
                    g+=e[j]*b[j];
                }
            } else for(int j=0;j<512;j++) g+=e[j]*b[j];
            float v=q[k]-g/d[k];
            float a=std::nearbyint(v);
            if(d[k]*a*(2*v-a)<penalty*price) a=0;
            if(a==q[k]) {
                if(k==last) {last=-1; break;}
                continue;
            }
            for(int j=0;j<512;j++) e[j]+=(a-q[k])*w[j]*b[j];
            q[k]=a;
            last=k;
        }
    }
}
