// SPDX-License-Identifier: ISC
// V38.2: exact width-7 high-limb INT8 dot with sparse signed residual repair.
// No FP8/FP16 estimate, CRT radius, or uncertified approximation is used.
#include "scan_common.cuh"

template<int WARPS> __global__ void ada_scan38_sparse7(
 const uint8_t* a,const uint8_t* b,const uint8_t* ha,const uint8_t* hb,
 const SparseMeta* am,const SparseMeta* bm,const ExpPlanes* ap,const ExpPlanes* bp,
 int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int C=4;
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,warp=threadIdx.x>>5;
    int tile=blockIdx.x*WARPS+warp,nt=n/32,total=(m/16)*nt;
    if(tile>=total)return;
    int r=(tile/nt)*16,c=(tile%nt)*32,ng=k/32;
    uint32_t prev[C][4]={};
    for(int s=0;s<ng;++s){
        AFrag af=adj_a8(ha+size_t(r+g)*k+32*s+4*t,k);
#pragma unroll
        for(int j=0;j<C;++j){
            BFrag bf=adj_b8(hb+size_t(c+8*j+g)*k+32*s+4*t);
            int32_t high[4]={};adj_mma8(af,bf,high);
#pragma unroll
            for(int q=0;q<4;++q){
                int row=r+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
                size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
                const uint8_t* ar=a+size_t(row)*k+32*s;
                const uint8_t* br=b+size_t(col)*k+32*s;
                int64_t raw=sparse_restore(ar,br,am[ai],bm[bi],high[q]);
                prev[j][q]=plane_replay(ar,br,ap[ai],bp[bi],prev[j][q],raw);
            }
        }
    }
    uint32_t p[4][4];
#pragma unroll
    for(int j=0;j<4;++j)for(int q=0;q<4;++q)p[j][q]=prev[j][q];
    finish30(p,r/16,c/32,n,m,key,bound,count,hits,digests);
}
const void* scan_lookup_38(const char* name){
    if(!std::strcmp(name,"sparse_encode<7>"))return reinterpret_cast<const void*>(sparse_encode<7>);
    if(!std::strcmp(name,"ada_scan38_sparse7<4>"))return reinterpret_cast<const void*>(ada_scan38_sparse7<4>);
    return nullptr;
}
