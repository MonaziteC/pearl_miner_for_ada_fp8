// SPDX-License-Identifier: ISC
#pragma once
#include "ada_v66_prefetch.h"
__device__ __forceinline__ void v66_copy_a(uint8_t* dst,const uint8_t* a,int r0,int k,int s){
    // Two aligned chunks per A row. Every CTA participant executes the commit.
    if(threadIdx.x<v66::issuers){
        const int t=threadIdx.x;
        const auto from=a+size_t(r0+v66::row(t))*k+s*32+v66::half(t);
        const auto to=static_cast<uint32_t>(__cvta_generic_to_shared(dst+v66::offset(t)));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(to),"l"(from):"memory");
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ void v66_wait_a(){
    asm volatile("cp.async.wait_group 0;":::"memory");
}
