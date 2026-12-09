// SPDX-License-Identifier: ISC
#pragma once
#include <cstddef>
#include <cstdint>
namespace v69 {
constexpr int rows=64, kgroup=32, planes=5, chunks=640;
constexpr size_t coeff_bytes=size_t(10240)*4096*planes;
#ifdef __CUDACC__
#define V69_HD __host__ __device__
#else
#define V69_HD
#endif
V69_HD constexpr size_t coeff(int tile,int windows,int s,int p,int row,int k){
    return ((((size_t(tile)*windows+s)*planes+p)*rows+row)*kgroup+k);
}
V69_HD constexpr int dma_plane(int job){return job/128;}
V69_HD constexpr int dma_row(int job){return (job%128)/2;}
V69_HD constexpr int dma_byte(int job){return (job&1)*16;}
V69_HD constexpr unsigned byte(unsigned v,unsigned pos){return (v>>(8*pos))&255u;}
V69_HD constexpr uint32_t pack4(uint64_t a,uint64_t b,uint64_t c,uint64_t d,int p){
    const unsigned x=8*p;
    return uint32_t((a>>x)&255u)|(uint32_t((b>>x)&255u)<<8)
        |(uint32_t((c>>x)&255u)<<16)|(uint32_t((d>>x)&255u)<<24);
}
#undef V69_HD
}
