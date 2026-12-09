// SPDX-License-Identifier: ISC
#pragma once
// Exact old staging masks, using one 32-bit load for four original FP8 codes.
HD inline uint32_t xplane64_part(uint32_t x,int p,int part){
    uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
    uint32_t ex=(x>>3)&0x0f0f0f0fu;
    const uint32_t en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;
    ex|=(~en)&nz;
    const uint32_t mask=p==4?nz:((ex>>p)&nz&0x01010101u);
    return ((mask*0x01020408u)>>24)<<(4*part);
}
HD inline size_t xplane64_at(int tile,int windows,int window,int plane,int row){
    return ((size_t(tile)*windows+window)*5+plane)*64+row;
}

__global__ void xplane64_pack(const uint8_t* original,uint32_t* planes,int rows,int windows){
    const int part=threadIdx.x&7;
    const int chunk=(blockIdx.x*blockDim.x+threadIdx.x)>>3;
    // Calls are restricted to 64-row tiles and 4096 K. The launch's 32
    // rows per CTA exactly divides both production shapes (no partial warp).
    if(chunk>=rows*windows)return;
    const int window=chunk%windows;
    const int row=chunk/windows;
    const uint32_t x=factor_load4(original+size_t(chunk)*32+4*part);
#pragma unroll
    for(int p=0;p<5;++p){
        uint32_t mask=xplane64_part(x,p,part);
        mask|=__shfl_xor_sync(0xffffffffu,mask,4,8);
        mask|=__shfl_xor_sync(0xffffffffu,mask,2,8);
        mask|=__shfl_xor_sync(0xffffffffu,mask,1,8);
        if(!part)planes[xplane64_at(row/64,windows,window,p,row%64)]=mask;
    }
}
template<bool COMMIT=true> __device__ __forceinline__ void xplane64_stage(uint32_t (*dst)[128],const uint8_t* a,const uint8_t* b,
        int rblock,int cblock,int windows,int window){
    if(threadIdx.x<160){
        const int p=threadIdx.x/32,lane=threadIdx.x%32;
        const uint32_t* base=reinterpret_cast<const uint32_t*>(lane<16?a:b);
        const size_t off=xplane64_at(lane<16?rblock:cblock,windows,window,p,(lane&15)*4);
        const uint32_t shared_addr=uint32_t(__cvta_generic_to_shared(&dst[p][lane*4]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(shared_addr),"l"(base+off):"memory");
    }
    if constexpr(COMMIT)asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ void xplane64_wait(){
    asm volatile("cp.async.wait_group 0;":::"memory");
}
__device__ __forceinline__ ExpPlanes xplane64_get(const uint32_t (*src)[128],int row){
    ExpPlanes e;
#pragma unroll
    for(int p=0;p<4;++p)e.b[p]=src[p][row];
    e.nz=src[4][row];
    return e;
}
