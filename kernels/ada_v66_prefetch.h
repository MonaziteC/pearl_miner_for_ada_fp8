// SPDX-License-Identifier: ISC
#pragma once
#ifdef __CUDACC__
#define ADA_V66_HD __host__ __device__
#else
#define ADA_V66_HD
#endif
namespace v66 {
constexpr int rows=32, sample_bytes=32, copy_bytes=16, issuers=rows*sample_bytes/copy_bytes;
constexpr int bank_bytes=rows*sample_bytes;
constexpr int shared_max=30208;
ADA_V66_HD constexpr int row(int t){return t/2;}
ADA_V66_HD constexpr int half(int t){return (t%2)*copy_bytes;}
ADA_V66_HD constexpr int offset(int t){return row(t)*sample_bytes+half(t);}
ADA_V66_HD constexpr int bank(int window){return window&1;}
ADA_V66_HD constexpr bool next(int window,int windows){return window+1<windows;}
static_assert(bank_bytes==1024&&issuers==64&&offset(63)+copy_bytes==bank_bytes,"V66 fixed ingress geometry");
}
#undef ADA_V66_HD
