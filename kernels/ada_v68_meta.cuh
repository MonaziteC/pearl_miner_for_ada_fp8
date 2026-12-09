// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v68_meta.h"
__global__ void xplane68_pack(const uint8_t* original,uint32_t* out,int rows,int windows){
    const int part=threadIdx.x&7;
    const int chunk=(blockIdx.x*blockDim.x+threadIdx.x)>>3;
    if(chunk>=rows*windows)return;
    const int s=chunk%windows,row=chunk/windows;
    const uint32_t raw=factor_load4(original+size_t(chunk)*32+4*part);
#pragma unroll
    for(int p=0;p<5;++p){
        uint32_t z=xplane64_part(raw,p,part);
        z|=__shfl_xor_sync(0xffffffffu,z,4,8);
        z|=__shfl_xor_sync(0xffffffffu,z,2,8);
        z|=__shfl_xor_sync(0xffffffffu,z,1,8);
        if(!part){
            const size_t i=p==4?v68_nz_word(row/64,windows,s,row%64)
                :v68_record_word(row/64,windows,s,row%64,p);
            out[i]=z;
        }
    }
}

template<bool COMMIT=true> __device__ __forceinline__ void xplane68_stage(uint32_t* dst,const uint8_t* a,const uint8_t* b,
    int rb,int cb,int windows,int s){
    const int t=threadIdx.x;
    if(t<160){
        const int row=t<128?t:(t-128)*4;
        const bool ar=row<64;
        const uint32_t* src=reinterpret_cast<const uint32_t*>(ar?a:b);
        const int tile=ar?rb:cb;
        const size_t i=t<128?v68_record_word(tile,windows,s,row&63,0)
                            :v68_nz_word(tile,windows,s,row&63);
        const uint32_t sd=uint32_t(__cvta_generic_to_shared(dst+(t<128?4*row:512+row)));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sd),"l"(src+i):"memory");
    }
    if constexpr(COMMIT)asm volatile("cp.async.commit_group;":::"memory");
}

__device__ __forceinline__ ExpPlanes xplane68_get(const uint32_t* src,int row){
    ExpPlanes meta;
    const uint32_t sd=uint32_t(__cvta_generic_to_shared(src+4*row));
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(meta.b[0]),"=r"(meta.b[1]),"=r"(meta.b[2]),"=r"(meta.b[3])
        : "r"(sd) : "memory");
    meta.nz=src[512+row];
    return meta;
}
