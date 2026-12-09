// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v69_b.h"

__global__ void xplane69_b_pack(const uint8_t* raw,uint8_t* encoded,const uint64_t* lut,int windows){
    // One 64-row × K32 B block per CTA, no overrun in the production geometry.
    __shared__ uint64_t weights[256];
    weights[threadIdx.x]=lut[threadIdx.x];
    __syncthreads();
    const int s=blockIdx.x%windows,c=blockIdx.x/windows;
#pragma unroll
    for(int j=0;j<2;++j){
        const int q=threadIdx.x+256*j;
        const int r=q/8,k=4*(q&7);
        const uint32_t x=factor_load4(raw+size_t(c*64+r)*windows*32+s*32+k);
        const uint64_t a=weights[v69::byte(x,0)],b=weights[v69::byte(x,1)],
                       f=weights[v69::byte(x,2)],d=weights[v69::byte(x,3)];
#pragma unroll
        for(int p=0;p<5;++p)
            *reinterpret_cast<uint32_t*>(encoded+v69::coeff(c,windows,s,p,r,k))=v69::pack4(a,b,f,d,p);
    }
}

__device__ __forceinline__ void v69_copy16(uint8_t* dst,const uint8_t* src){
    const uint32_t sd=uint32_t(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sd),"l"(src):"memory");
}
template<int AR,int ROWS> __device__ __forceinline__ void xplane69_b_stage(
    uint8_t (&enc)[5][ROWS][32],uint8_t (&raw)[ROWS][32],
    const uint8_t* encoded,const uint8_t* b,int cb,int k,int windows,int s){
    static_assert(AR==64&&ROWS==128);
    const int t=threadIdx.x;
#pragma unroll
    for(int j=0;j<3;++j){
        const int i=t+256*j;
        if(i<v69::chunks){
            const int p=v69::dma_plane(i),r=v69::dma_row(i),x=v69::dma_byte(i);
            v69_copy16(&enc[p][AR+r][x],encoded+v69::coeff(cb,windows,s,p,r,x));
        }
    }
    if(t<128){
        const int r=t/2,x=16*(t&1);
        v69_copy16(&raw[AR+r][x],b+size_t(cb*64+r)*k+s*32+x);
    }
    // Combined with xplane64_stage<false> on this thread; only one group/window.
    asm volatile("cp.async.commit_group;":::"memory");
}
