// SPDX-License-Identifier: ISC
#pragma once
#include <cstddef>
#include <cstdint>

// Per 64-row/K32 tile: row-major four exp masks, then 64 nonzero masks.
// Same byte count as V64's five horizontal planes. V68 changes no FP8 bits.
#ifdef __CUDACC__
#define V68_HD __host__ __device__
#else
#define V68_HD
#endif
V68_HD constexpr size_t v68_record_word(int block,int windows,int s,int row,int exp){
    return (size_t(block)*windows+s)*320u + size_t(row)*4u + size_t(exp);
}
V68_HD constexpr size_t v68_nz_word(int block,int windows,int s,int row){
    return (size_t(block)*windows+s)*320u + 256u + size_t(row);
}

#undef V68_HD
