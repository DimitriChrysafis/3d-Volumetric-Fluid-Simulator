#pragma once
#include "base.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

template<class T> struct Buffer {
    T* gpu=nullptr;
    size_t size=0;
};

#ifdef __CUDACC__
inline void check(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
template<class T> Buffer<T> alloc(size_t n) {
    Buffer<T> b;
    b.size=std::max<size_t>(n,1);
    check(cudaMalloc(&b.gpu,b.size*sizeof(T)));
    check(cudaMemset(b.gpu,0,b.size*sizeof(T)));
    return b;
}
template<class T> void put(Buffer<T> b,const T* v,size_t n,size_t at=0) {check(cudaMemcpy(b.gpu+at,v,n*sizeof(T),cudaMemcpyHostToDevice));}
template<class T> void get(Buffer<T> b,T* v,size_t n,size_t at=0) {check(cudaMemcpy(v,b.gpu+at,n*sizeof(T),cudaMemcpyDeviceToHost));}
template<class T> void zero(Buffer<T> b) {check(cudaMemset(b.gpu,0,b.size*sizeof(T)));}
inline void settle() {check(cudaDeviceSynchronize());}

template<class K> __global__ void eachKernel(K k,uint n) {
    const uint i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) k(i);
}
template<class K> void each(size_t n,const K& k) {
    if(!n) return;
    eachKernel<K><<<uint((n+255)/256),256>>>(k,uint(n));
    check(cudaGetLastError());
}
struct Lanes {
    template<class F> __device__ void operator()(F f) const {f(uint(threadIdx.x));__syncthreads();}
};
template<class K> __global__ void groupKernel(K k) {
    __shared__ typename K::Local local;
    k(uint(blockIdx.x),local,Lanes{});
}
template<class K> void groups(size_t n,const K& k) {
    if(!n) return;
    groupKernel<K><<<uint(n),K::lanes>>>(k);
    check(cudaGetLastError());
}
#else
#include <atomic>
#include <memory>
#include <thread>
template<class T> Buffer<T> alloc(size_t n) {
    Buffer<T> b;
    b.size=std::max<size_t>(n,1);
    b.gpu=(T*)aligned_alloc(64,(b.size*sizeof(T)+63)/64*64);
    if(!b.gpu) throw std::runtime_error("Allocation failed");
    memset((void*)b.gpu,0,b.size*sizeof(T));
    return b;
}
template<class T> void put(Buffer<T> b,const T* v,size_t n,size_t at=0) {memcpy((void*)(b.gpu+at),v,n*sizeof(T));}
template<class T> void get(Buffer<T> b,T* v,size_t n,size_t at=0) {memcpy((void*)v,b.gpu+at,n*sizeof(T));}
template<class T> void zero(Buffer<T> b) {memset((void*)b.gpu,0,b.size*sizeof(T));}
inline void settle() {}

inline int cpuThreads=2;
template<class F> void parallel(size_t n,size_t grain,F f) {
    std::atomic<size_t> next=0;
    std::vector<std::thread> pool;
    auto work=[&]{for(size_t a;(a=next.fetch_add(grain))<n;) f(a,std::min(n,a+grain));};
    for(int t=1;t<cpuThreads;t++) pool.emplace_back(work);
    work();
    for(auto& t:pool) t.join();
}
template<class K> void each(size_t n,const K& k) {
    parallel(n,4096,[&](size_t a,size_t b){for(size_t i=a;i<b;i++) k(uint(i));});
}
template<uint N> struct Lanes {
    template<class F> void operator()(F f) const {for(uint j=0;j<N;j++) f(j);}
};
template<class K> void groups(size_t n,const K& k) {
    parallel(n,1,[&](size_t a,size_t b){
        auto local=std::make_unique<typename K::Local>();
        for(size_t g=a;g<b;g++) k(uint(g),*local,Lanes<K::lanes>{});
    });
}
#endif
