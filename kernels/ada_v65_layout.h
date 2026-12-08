// SPDX-License-Identifier: ISC
#pragma once
#include <cstddef>
#include <cstdint>
namespace v65{
constexpr int m=1600,n=10240,k=4096,rtiles=m/16,cols=n/32,half_n=n/2,half_cols=cols/2;
constexpr int tiles=rtiles*cols, half_tiles=tiles/2;
constexpr size_t strip_a=16*k,strip_b=32*k, sample_bytes=strip_a+strip_b;
static_assert(m%64==0&&half_n%64==0&&half_n*2==n&&half_cols*2==cols);
constexpr size_t b_mask_offset(int slab){return size_t(slab)*half_n*(k/32)*5;}
constexpr int global_tile(int slab,int local){return (local/half_cols)*cols+slab*half_cols+local%half_cols;}
constexpr int packed_tile(int slab,int local){return ((local/half_cols)<<16)|(slab*half_cols+local%half_cols);}
constexpr bool valid_local_hit(uint32_t hit){return (hit>>16)<rtiles&&(hit&65535u)<half_cols;}
constexpr uint32_t global_hit(int slab,uint32_t hit){return (hit&0xffff0000u)|((hit&65535u)+slab*half_cols);}
constexpr int row(int tile){return tile/cols;}
constexpr int column(int tile){return tile%cols;}
}
