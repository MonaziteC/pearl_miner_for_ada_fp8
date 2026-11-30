// SPDX-License-Identifier: ISC
// Alpha 0.1: offline only, finite E4M3, zero carry-in, K divisible by 32.
// B200 arithmetic specification: pearl fp8-scheme, zk-pow/src/v4/api/utils.rs.
// Host BLAKE3 compression adapted from this repository's kernels/f780.cu.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <stdexcept>
#include <algorithm>
#include <memory>
#include <map>
#include <cmath>
#include <iostream>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif

#define HD __host__ __device__
struct Term { uint32_t sig; int exp; bool neg; };
HD inline Term product(uint8_t a, uint8_t b) {
    int ea=(a>>3)&15, eb=(b>>3)&15;
    unsigned sa=(a&7)+(ea?8:0), sb=(b&7)+(eb?8:0);
    return { (sa*sb)<<17, (ea?ea:1)+(eb?eb:1)-14, bool((a^b)&128) };
}
HD inline Term carry(uint32_t u) {
    int e=(u>>23)&255;
    return {(u&0x7fffff)|(e?0x800000u:0u), (e?e:1)-127, bool(u>>31)};
}
HD inline int bits(uint32_t x) {
#ifdef __CUDA_ARCH__
    return 32-__clz(x);
#else
    int n=0; while(x){++n;x>>=1;} return n;
#endif
}
HD inline int64_t aligned(Term t,int anchor) {
    int d=anchor-t.exp;
    if(!t.sig || d>=32) return 0;
    uint32_t s=(t.sig<<2)>>d;
    return t.neg?-int64_t(s):int64_t(s);
}
// The protocol uses the unnormalized product exponent and truncates EACH term.
// Its 26-bit window is normalized before conversion to FP32 toward zero.
HD inline uint32_t group(const uint8_t* a,const uint8_t* b,uint32_t prev) {
    Term c=carry(prev);
    int anchor=c.sig?c.exp:-139;
    for(int i=0;i<32;++i){Term p=product(a[i],b[i]); if(p.sig&&p.exp>anchor)anchor=p.exp;}
    int64_t sum=aligned(c,anchor);
    for(int i=0;i<32;++i)sum+=aligned(product(a[i],b[i]),anchor);
    if(!sum)return 0;
    uint32_t sign=sum<0?0x80000000u:0;
    uint32_t s=uint32_t(sum<0?-sum:sum);
    int w=bits(s), e=anchor+w-26;
    s=w>26?s>>(w-26):s<<(26-w);
    if(e< -126){int d=-126-e;s=d>=32?0:s>>d;e=-126;}
    s>>=2;
    if(!s)return sign;
    unsigned ef=unsigned(e+127-((s&0x800000u)?0:1));
    return sign|((ef&255u)<<23)|(s&0x7fffffu);
}
HD inline uint32_t dot(const uint8_t* a,const uint8_t* b,int k){
    uint32_t c=0;for(int s=0;s<k;s+=32)c=group(a+s,b+s,c);
    return (c&0x7fffffffu)?c:0u;
}
__global__ void exact_kernel(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k,int stride){
    int id=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(id<m*n)out[id]=dot(a+size_t(id/n)*stride,b+size_t(id%n)*stride,k);
}
__device__ inline uint32_t load4(const uint8_t* p){
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
__global__ void native_kernel(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x, g=lane>>2,t=lane&3;
    int r=(blockIdx.x/(n/8))*16, col=(blockIdx.x%(n/8))*8;
    const uint8_t* a0=a+size_t(r+g)*stride;
    const uint8_t* a1=a+size_t(r+g+8)*stride;
    const uint8_t* b0=b+size_t(col+g)*stride;
    float c0=0,c1=0,c2=0,c3=0;
    for(int s=0;s<k;s+=32){
        int p=s+4*t;
        uint32_t x0=load4(a0+p),x1=load4(a1+p),x2=load4(a0+p+16),x3=load4(a1+p+16);
        uint32_t y0=load4(b0+p),y1=load4(b0+p+16);
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3):"r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(y0),"r"(y1));
    }
    int i=(r+g)*n+col+2*t;
    out[i]=__float_as_uint(c0);out[i+1]=__float_as_uint(c1);
    out[i+8*n]=__float_as_uint(c2);out[i+8*n+1]=__float_as_uint(c3);
}

// E4M3 finite codes are exactly representable in binary16. Preconvert outside timing.
static uint16_t half_bits(uint8_t x){
    unsigned sign=(x&128u)<<8,e=(x>>3)&15,m=x&7;
    if(e)return uint16_t(sign|((e+8)<<10)|(m<<7));
    if(!m)return uint16_t(sign);
    if(m==1)return uint16_t(sign|(6<<10));
    if(m<4)return uint16_t(sign|(7<<10)|((m-2)<<9));
    return uint16_t(sign|(8<<10)|((m-4)<<8));
}
__device__ inline uint32_t half2bits(const uint16_t* p){
    return uint32_t(p[0])|(uint32_t(p[1])<<16);
}
__device__ inline void mma_half(float* c,const uint16_t* a0,const uint16_t* a1,const uint16_t* b0,int p){
    uint32_t x0=half2bits(a0+p),x1=half2bits(a1+p),x2=half2bits(a0+p+8),x3=half2bits(a1+p+8);
    uint32_t y0=half2bits(b0+p),y1=half2bits(b0+p+8);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(y0),"r"(y1));
}
template<bool RESET> __global__ void half_kernel(const uint16_t* a,const uint16_t* b,uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=(tile/(n/8))*16,col=(tile%(n/8))*8;
    const uint16_t* a0=a+size_t(r+g)*stride;
    const uint16_t* a1=a+size_t(r+g+8)*stride;
    const uint16_t* b0=b+size_t(col+g)*stride;
    float c[4]={};
    for(int s=0;s<k;s+=32){
        if(RESET){
            float z[4]={};
            mma_half(z,a0,a1,b0,s+2*t);
            mma_half(z,a0,a1,b0,s+16+2*t);
#pragma unroll
            for(int q=0;q<4;++q)c[q]=__fadd_rz(c[q],z[q]);
        }else{
            mma_half(c,a0,a1,b0,s+2*t);
            mma_half(c,a0,a1,b0,s+16+2*t);
        }
    }
    int i=(r+g)*n+col+2*t;
    out[i]=__float_as_uint(c[0]);out[i+1]=__float_as_uint(c[1]);
    out[i+8*n]=__float_as_uint(c[2]);out[i+8*n+1]=__float_as_uint(c[3]);
}
// Exact alternative: one warp per output, one lane per product. Integer reduction
// is wide enough to preserve the signed sum before normalization.
__global__ void warp_exact_kernel(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x&31,id=blockIdx.x*4+threadIdx.x/32;
    if(id>=m*n)return;
    const uint8_t* ar=a+size_t(id/n)*stride;
    const uint8_t* br=b+size_t(id%n)*stride;
    uint32_t prev=0;
    for(int s=0;s<k;s+=32){
        Term t=product(ar[s+lane],br[s+lane]),c=carry(prev);
        int anchor=__reduce_max_sync(0xffffffffu,t.sig?t.exp:-139);
        if(c.sig&&c.exp>anchor)anchor=c.exp;
        long long sum=aligned(t,anchor)+(lane==0?aligned(c,anchor):0);
        for(int off=16;off;off>>=1)sum+=__shfl_down_sync(0xffffffffu,sum,off);
        if(lane==0){
            if(!sum)prev=0;
            else{
                uint32_t sign=sum<0?0x80000000u:0;
                uint32_t sig=uint32_t(sum<0?-sum:sum);
                if(!sig)prev=sign;
                else{
                    int w=bits(sig),e=anchor+w-26;
                    sig=w>26?sig>>(w-26):sig<<(26-w);
                    if(e< -126){int d=-126-e;sig=d>=32?0:sig>>d;e=-126;}
                    sig>>=2;
                    prev=sig?sign|((unsigned(e+127-((sig&0x800000u)?0:1))&255u)<<23)|(sig&0x7fffffu):sign;
                }
            }
        }
        prev=__shfl_sync(0xffffffffu,prev,0);
    }
    if(!lane)out[id]=(prev&0x7fffffffu)?prev:0u;
}


// Every finite E4M3 value is an integer times 2^-9. Three signed
// radix-128 digits cover its entire range (max magnitude 229376).
HD inline int fixed_fp8(uint8_t x){
    int e=(x>>3)&15, m=(x&7)+(e?8:0);
    int mag=m<<((e?e:1)-1);
    return (x&128)?-mag:mag;
}
HD inline uint32_t finish_window(int64_t sum,int anchor){
    if(!sum)return 0;
    uint32_t sign=sum<0?0x80000000u:0;
    uint32_t sig=uint32_t(sum<0?-sum:sum);
    if(!sig)return sign;
    int w=bits(sig),e=anchor+w-26;
    sig=w>26?sig>>(w-26):sig<<(26-w);
    if(e< -126){int d=-126-e;sig=d>=32?0:sig>>d;e=-126;}
    sig>>=2;
    if(!sig)return sign;
    return sign|((unsigned(e+127-((sig&0x800000u)?0:1))&255u)<<23)|(sig&0x7fffffu);
}
// Raw exact integer dot uses units 2^-18; B200 alignment grid is
// 2^(anchor-25). Subtract SIGNED discarded residues BEFORE scaling.
// Merely shifting the dot sum is not equivalent to per-term truncation.
HD inline uint32_t replay_raw(const uint8_t* a,const uint8_t* b,uint32_t prev,int64_t raw){
    Term c=carry(prev);
    int anchor=c.sig?c.exp:-139;
    for(int i=0;i<32;++i){Term t=product(a[i],b[i]);if(t.sig&&t.exp>anchor)anchor=t.exp;}
    if(anchor==-139)return 0;
    int sh=anchor-7;
    int64_t sum=0;
    if(sh>0){
        // With finite E4M3 and the bounded K in this experiment sh is <= 21.
        uint64_t mask=(uint64_t(1)<<sh)-1;
        int64_t residues=0;
        for(int i=0;i<32;++i){
            Term t=product(a[i],b[i]);
            int pos=t.exp+12; // fixed product = (sig >> 17) * 2^(exp + 12)
            if(t.sig&&pos<sh){
                uint64_t v=(uint64_t(t.sig>>17)<<pos)&mask;
                residues+=t.neg?-int64_t(v):int64_t(v);
            }
        }
        sum=(raw-residues)/int64_t(uint64_t(1)<<sh);
    }else{
        sum=raw*int64_t(uint64_t(1)<<(-sh));
    }
    return finish_window(sum+aligned(c,anchor),anchor);
}
HD inline uint32_t split_dot_cpu(const uint8_t* a,const uint8_t* b,int k){
    uint32_t c=0;
    for(int s=0;s<k;s+=32){
        int64_t raw=0;
        for(int i=0;i<32;++i)raw+=int64_t(fixed_fp8(a[s+i]))*fixed_fp8(b[s+i]);
        c=replay_raw(a+s,b+s,c,raw);
    }
    return (c&0x7fffffffu)?c:0u;
}
static std::vector<uint8_t> digits(const std::vector<uint8_t>& in){
    std::vector<uint8_t> out(in.size()*3);
    for(size_t i=0;i<in.size();++i){
        int v=fixed_fp8(in[i]),mag=v<0?-v:v;
        for(int d=0;d<3;++d){
            int x=(mag>>(7*d))&127;
            out[size_t(d)*in.size()+i]=uint8_t(v<0?-x:x);
        }
    }
    return out;
}
__global__ void int8_split_kernel(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
                                  uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=(tile/(n/8))*16,col=(tile%(n/8))*8;
    uint32_t prev[4]={};
    for(int s=0;s<k;s+=32){
        uint32_t af[3][4],bf[3][2];
#pragma unroll
        for(int d=0;d<3;++d){
            const uint8_t* a0=ad+(size_t(d)*m+r+g)*stride+s+4*t;
            const uint8_t* a1=a0+8*stride;
            const uint8_t* b0=bd+(size_t(d)*n+col+g)*stride+s+4*t;
            af[d][0]=load4(a0);af[d][1]=load4(a1);af[d][2]=load4(a0+16);af[d][3]=load4(a1+16);
            bf[d][0]=load4(b0);bf[d][1]=load4(b0+16);
        }
        int64_t raw[4]={};
#pragma unroll
        for(int i=0;i<3;++i){
#pragma unroll
            for(int j=0;j<3;++j){
                int32_t d0=0,d1=0,d2=0,d3=0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3)
                : "r"(af[i][0]),"r"(af[i][1]),"r"(af[i][2]),"r"(af[i][3]),"r"(bf[j][0]),"r"(bf[j][1]));
                const int64_t weight=int64_t(1)<<(7*(i+j));
                raw[0]+=int64_t(d0)*weight;raw[1]+=int64_t(d1)*weight;
                raw[2]+=int64_t(d2)*weight;raw[3]+=int64_t(d3)*weight;
            }
        }
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),c=col+2*t+(q&1);
            prev[q]=replay_raw(a+size_t(row)*stride+s,b+size_t(c)*stride+s,prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}


// Radix 64 covers all finite E4M3 fixed-point integers in three digits.
// Same-sign digits have magnitude <=63, so pair sums fit signed INT8.
// Three diagonal products and three pair-sum products reconstruct all
// cross terms without the original nine MMA instructions.
static std::vector<uint8_t> digits6(const std::vector<uint8_t>& in){
    std::vector<uint8_t> out(in.size()*6);
    for(size_t i=0;i<in.size();++i){
        int v=fixed_fp8(in[i]),mag=v<0?-v:v,sign=v<0?-1:1;
        int d[3]={sign*(mag&63),sign*((mag>>6)&63),sign*((mag>>12)&63)};
        const int q[6]={d[0],d[1],d[2],d[0]+d[1],d[0]+d[2],d[1]+d[2]};
        for(int j=0;j<6;++j)out[size_t(j)*in.size()+i]=uint8_t(q[j]);
    }
    return out;
}
HD inline int64_t weight6(int j){
    // P01 - P0 - P1, P02 - P0 - P2, P12 - P1 - P2.
    const int64_t w[6]={1-64-4096,4096-64-262144,16777216-4096-262144,64,4096,262144};
    return w[j];
}
static bool check6_cpu(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,int m,int n,int k){
    auto ad=digits6(a),bd=digits6(b);
    auto signed_byte=[](uint8_t v){return int(v)-(v>=128?256:0);};
    for(int r=0;r<m;++r)for(int c=0;c<n;++c)for(int s=0;s<k;s+=32){
        int64_t raw=0,split=0;
        for(int i=0;i<32;++i)raw+=int64_t(fixed_fp8(a[r*k+s+i]))*fixed_fp8(b[c*k+s+i]);
        for(int j=0;j<6;++j){
            int32_t d=0;
            for(int i=0;i<32;++i)d+=signed_byte(ad[size_t(j)*a.size()+r*k+s+i])*signed_byte(bd[size_t(j)*b.size()+c*k+s+i]);
            split+=int64_t(d)*weight6(j);
        }
        if(raw!=split)return false;
    }
    return true;
}
__global__ void int8_six_kernel(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
                                uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=(tile/(n/8))*16,col=(tile%(n/8))*8;
    uint32_t prev[4]={};
    for(int s=0;s<k;s+=32){
        int64_t raw[4]={};
#pragma unroll
        for(int j=0;j<6;++j){
            const uint8_t* a0=ad+(size_t(j)*m+r+g)*stride+s+4*t;
            const uint8_t* a1=a0+8*stride;
            const uint8_t* b0=bd+(size_t(j)*n+col+g)*stride+s+4*t;
            uint32_t x0=load4(a0),x1=load4(a1),x2=load4(a0+16),x3=load4(a1+16);
            uint32_t y0=load4(b0),y1=load4(b0+16);
            int32_t d0=0,d1=0,d2=0,d3=0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3)
                : "r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(y0),"r"(y1));
            const int64_t w=weight6(j);
            raw[0]+=int64_t(d0)*w;raw[1]+=int64_t(d1)*w;raw[2]+=int64_t(d2)*w;raw[3]+=int64_t(d3)*w;
        }
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),c=col+2*t+(q&1);
            prev[q]=replay_raw(a+size_t(row)*stride+s,b+size_t(c)*stride+s,prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}
// S lanes cooperate per output; retain products in registers between anchor
// search and alignment. The tested matrix sizes have complete warps.
template<int S> __global__ void subgroup_exact_kernel(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k,int stride){
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const int id=tid/S,lane=threadIdx.x&(S-1);
    const bool valid=id<m*n;
    const uint8_t* ar=a+size_t(valid?id/n:0)*stride;
    const uint8_t* br=b+size_t(valid?id%n:0)*stride;
    uint32_t prev=0;
    for(int s=0;s<k;s+=32){
        Term c=carry(prev),v[32/S];
        int anchor=c.sig?c.exp:-139;
#pragma unroll
        for(int i=0;i<32/S;++i){
            v[i]=product(ar[s+i*S+lane],br[s+i*S+lane]);
            if(v[i].sig&&v[i].exp>anchor)anchor=v[i].exp;
        }
#pragma unroll
        for(int d=S/2;d;d>>=1){
            int x=__shfl_xor_sync(0xffffffffu,anchor,d,S);
            anchor=anchor>x?anchor:x;
        }
        long long sum=lane==0?aligned(c,anchor):0;
#pragma unroll
        for(int i=0;i<32/S;++i)sum+=aligned(v[i],anchor);
#pragma unroll
        for(int d=S/2;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d,S);
        prev=finish_window(sum,anchor);
    }
    if(valid&&lane==0)out[id]=(prev&0x7fffffffu)?prev:0u;
}


// Unsigned positive and negative partials fit uint32 independently:
// 32*(225<<19) + (0xffffff<<2) = 3841982460 < 2^32.
// Thus no signed overflow or loss of information. Reduce both channels,
// determine sign from the larger, then normalize exactly as B200.
__device__ __forceinline__ uint32_t magnitude_aligned(Term t,int anchor){
    int d=anchor-t.exp;
    return (!t.sig||d>=32)?0u:((t.sig<<2)>>d);
}
template<int S> __global__ void subgroup_u32_kernel(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k,int stride){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,id=tid/S,lane=threadIdx.x&(S-1);
    bool valid=id<m*n;
    const uint8_t* ar=a+size_t(valid?id/n:0)*stride;
    const uint8_t* br=b+size_t(valid?id%n:0)*stride;
    uint32_t prev=0;
    for(int s=0;s<k;s+=32){
        Term c=carry(prev),v[32/S];
        int anchor=c.sig?c.exp:-139;
#pragma unroll
        for(int i=0;i<32/S;++i){
            v[i]=product(ar[s+i*S+lane],br[s+i*S+lane]);
            if(v[i].sig&&v[i].exp>anchor)anchor=v[i].exp;
        }
#pragma unroll
        for(int d=S/2;d;d>>=1){
            int x=__shfl_xor_sync(0xffffffffu,anchor,d,S);
            anchor=anchor>x?anchor:x;
        }
        uint32_t cm=lane==0?magnitude_aligned(c,anchor):0u;
        uint32_t pos=c.neg?0u:cm,neg=c.neg?cm:0u;
#pragma unroll
        for(int i=0;i<32/S;++i){
            uint32_t x=magnitude_aligned(v[i],anchor);
            pos+=v[i].neg?0u:x;neg+=v[i].neg?x:0u;
        }
#pragma unroll
        for(int d=S/2;d;d>>=1){
            pos+=__shfl_xor_sync(0xffffffffu,pos,d,S);
            neg+=__shfl_xor_sync(0xffffffffu,neg,d,S);
        }
        uint32_t mag=pos>=neg?pos-neg:neg-pos;
        if(!mag){prev=0;continue;}
        uint32_t sign=pos<neg?0x80000000u:0u;
        int w=bits(mag),e=anchor+w-26;
        mag=w>26?mag>>(w-26):mag<<(26-w);
        if(e< -126){int d=-126-e;mag=d>=32?0:mag>>d;e=-126;}
        mag>>=2;
        prev=mag?sign|((unsigned(e+127-((mag&0x800000u)?0:1))&255u)<<23)|(mag&0x7fffffu):sign;
    }
    if(valid&&!lane)out[id]=(prev&0x7fffffffu)?prev:0u;
}

#include "fast_exact.cuh"
#include "packed_exact.cuh"
#include "plane_exact.cuh"
#include "adaptive_exact.cuh"
#include "factor_exact.cuh"
#include "crt_exact.cuh"
#include "sparse_high.cuh"
#include "adjacent_exact.cuh"
#include "pipeline_exact.cuh"
#include "toom_exact.cuh"
#include "layout_exact.cuh"
#include "target80_exact.cuh"

// ---- BLAKE3 single-block keyed compression ----
HD inline uint32_t rotr(uint32_t x, int n) { return ((x >> n) | (x << (32 - n))); }
HD inline void G(uint32_t *s, int a, int b, int c, int d, uint32_t mx, uint32_t my) {
  s[a] = s[a] + s[b] + mx; s[d] = rotr(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];      s[b] = rotr(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + my; s[d] = rotr(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];      s[b] = rotr(s[b] ^ s[c], 7);
}
HD inline void blake3_keyed64(const uint32_t *key, uint32_t *m, uint32_t *out) {
  const uint32_t IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
  uint32_t s[16];
  for (int i = 0; i < 8; ++i) s[i] = key[i];
  s[8] = IV[0]; s[9] = IV[1]; s[10] = IV[2]; s[11] = IV[3];
  s[12] = 0; s[13] = 0; s[14] = 64; s[15] = 1 | 2 | 8 | 16;  // CHUNK_START|CHUNK_END|ROOT|KEYED_HASH
  constexpr int P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  for (int r = 0; r < 7; ++r) {
    G(s, 0, 4, 8, 12, m[0], m[1]); G(s, 1, 5, 9, 13, m[2], m[3]);
    G(s, 2, 6, 10, 14, m[4], m[5]); G(s, 3, 7, 11, 15, m[6], m[7]);
    G(s, 0, 5, 10, 15, m[8], m[9]); G(s, 1, 6, 11, 12, m[10], m[11]);
    G(s, 2, 7, 8, 13, m[12], m[13]); G(s, 3, 4, 9, 14, m[14], m[15]);
    if (r < 6) {
      uint32_t t[16];
      for (int i = 0; i < 16; ++i) t[i] = m[P[i]];
      for (int i = 0; i < 16; ++i) m[i] = t[i];
    }
  }
  for (int i = 0; i < 8; ++i) out[i] = s[i] ^ s[i + 8];
}


static std::vector<uint8_t> read(const std::string& path,size_t expected){
    std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open "+path);
    std::vector<uint8_t> v(expected);f.read(reinterpret_cast<char*>(v.data()),expected);
    if(size_t(f.gcount())!=expected||f.peek()!=EOF)throw std::runtime_error("incorrect fixture length "+path+" expected="+std::to_string(expected)+" read="+std::to_string(f.gcount()));
    return v;
}
static uint32_t le(const uint8_t* p){
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
static size_t tickets(const std::vector<uint32_t>& out,const std::vector<uint8_t>& key,const std::vector<uint8_t>& want,int m,int n){
    uint32_t k[8];for(int i=0;i<8;++i)k[i]=le(key.data()+4*i);
    size_t bad=0;
    for(int tr=0;tr<m/16;++tr)for(int tc=0;tc<n/32;++tc){
        uint32_t msg[16]={},d[8];
        for(int r=0;r<16;++r)for(int c=0;c<32;++c){
            uint32_t x=msg[r]*0x9e3779b1u+out[(tr*16+r)*n+tc*32+c];msg[r]=(x<<13)|(x>>19);
        }
        blake3_keyed64(k,msg,d);
        size_t off=(tr*(n/32)+tc)*32;bool ok=true;
        for(int j=0;j<8;++j)ok=ok&&(d[j]==le(want.data()+off+4*j));
        bad+=!ok;
    }
    return bad;
}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buffer{
    T* p=nullptr;explicit Buffer(size_t n){ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Buffer(){if(p)cudaFree(p);} Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
struct Timer{
    cudaEvent_t a{},b{};Timer(){ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));}
    ~Timer(){cudaEventDestroy(a);cudaEventDestroy(b);}
};
static size_t compare(const std::vector<uint32_t>& got,const std::vector<uint32_t>& ref,const char* name,int dev,int k,int n){
    size_t bad=0;for(size_t i=0;i<ref.size();++i)if(got[i]!=ref[i]){
        if(bad==0)std::printf("[FIRST_DIFF] device=%d backend=%s K=%d row=%zu col=%zu expected=%08x got=%08x\n",dev,name,k,i/n,i%n,ref[i],got[i]);++bad;
    }return bad;
}

// All 0.6 candidates are checked before timing; the FP16 integer-limb path
// is a candidate rather than a proven hardware guarantee.
struct FastResult { double best_exact=0,best_native=0,best_candidate_e2e=0,best_kernel=0,best_crt_candidate=0; bool ok=true; };
static FastResult fast_suite(int dev,int major,const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,
    const std::vector<uint32_t>& ref,const std::vector<uint8_t>* key,const std::vector<uint8_t>* want,
    int m,int n,int k,const char* shape,bool bench,bool* eligible,bool focused=false){
    auto lut=make_prod_lut();
    auto d9a=digits(a),d9b=digits(b),d6a=digits6(a),d6b=digits6(b);
    auto h_a=half512(a),h_b=half512(b);
    Buffer<uint8_t> da(a.size()),db(b.size()),a9(d9a.size()),b9(d9b.size()),a6(d6a.size()),b6(d6b.size());
    Buffer<uint16_t> dlut(lut.size()),ha(h_a.size()),hb(h_b.size());
    Buffer<uint32_t> out(size_t(m)*n);
    auto pu=packed_table(false),ps=packed_table(true);
    std::vector<uint32_t> pw(pu.begin(),pu.end()),sw(ps.begin(),ps.end());
    Buffer<uint16_t> dpu(pu.size()),dps(ps.size());
    Buffer<uint32_t> dpw(pw.size()),dsw(sw.size());
    Buffer<uint8_t> dae(a.size()),dam(a.size()),dbe(b.size()),dbm(b.size());
    ck(cudaMemcpy(dpu.p,pu.data(),pu.size()*2,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dps.p,ps.data(),ps.size()*2,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dpw.p,pw.data(),pw.size()*4,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dsw.p,sw.data(),sw.size()*4,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(da.p,a.data(),a.size(),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p,b.data(),b.size(),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(a9.p,d9a.data(),d9a.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(b9.p,d9b.data(),d9b.size(),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(a6.p,d6a.data(),d6a.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(b6.p,d6b.data(),d6b.size(),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(ha.p,h_a.data(),h_a.size()*2,cudaMemcpyHostToDevice));ck(cudaMemcpy(hb.p,h_b.data(),h_b.size()*2,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dlut.p,lut.data(),lut.size()*2,cudaMemcpyHostToDevice));
    auto prep=[&](){
        predecode_kernel<<<(int(a.size())+255)/256,256>>>(da.p,dae.p,dam.p,int(a.size()));
        predecode_kernel<<<(int(b.size())+255)/256,256>>>(db.p,dbe.p,dbm.p,int(b.size()));
        ck(cudaGetLastError());
    };
    prep();ck(cudaDeviceSynchronize());
    int ng=k/32;
    Buffer<ExpPlanes> dpa(a.size()/32),dpb(b.size()/32);
    Buffer<int64_t> rawbuf(size_t(m)*n*ng);
    Buffer<uint32_t> rawbad(1);
    auto au=aligned_table(false),asign=aligned_table(true);
    Buffer<uint32_t> dau(au.size()),das(asign.size());
    ck(cudaMemcpy(dau.p,au.data(),au.size()*4,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(das.p,asign.data(),asign.size()*4,cudaMemcpyHostToDevice));
    auto plane_prep=[&](){
        encode_planes_kernel<<<(int(a.size())+127)/128,128>>>(da.p,dpa.p,int(a.size()/32));
        encode_planes_kernel<<<(int(b.size())+127)/128,128>>>(db.p,dpb.p,int(b.size()/32));
        ck(cudaGetLastError());
    };
    auto limb_prep=[&](){
        encode_half512_kernel<<<(int(a.size())+255)/256,256>>>(da.p,ha.p,int(a.size()));
        encode_half512_kernel<<<(int(b.size())+255)/256,256>>>(db.p,hb.p,int(b.size()));
        ck(cudaGetLastError());
    };
    auto raw_launch=[&](){
        plane_raw512_kernel<<<(((m/16)*(n/8)*ng)+3)/4,128>>>(ha.p,hb.p,rawbuf.p,m,n,k);
        ck(cudaGetLastError());
    };
    Buffer<uint8_t> ada(a.size()*7),adb(b.size()*7);
    Buffer<GroupMeta> dma(a.size()/32),dmb(b.size()/32);
    auto adapt_prep=[&](){
        adaptive_encode<<<(int(a.size())+127)/128,128>>>(da.p,ada.p,dpa.p,dma.p,int(a.size()));
        adaptive_encode<<<(int(b.size())+127)/128,128>>>(db.p,adb.p,dpb.p,dmb.p,int(b.size()));
        ck(cudaGetLastError());
    };
    Buffer<uint32_t> cma(a.size()/32),cmb(b.size()/32);
    Buffer<uint16_t> fha(4*a.size()),fhb(4*b.size());
    Buffer<int> tma((m/16)*ng),tmb((n/8)*ng);
    auto factor_meta_prep=[&](){
        factor_pack_kernel<<<(int(a.size())+255)/256,256>>>(da.p,dma.p,cma.p,fha.p,int(a.size()));
        factor_pack_kernel<<<(int(b.size())+255)/256,256>>>(db.p,dmb.p,cmb.p,fhb.p,int(b.size()));
        factor_tile_max<16><<<((m/16)*ng+127)/128,128>>>(dma.p,tma.p,m,ng);
        factor_tile_max<8><<<((n/8)*ng+127)/128,128>>>(dmb.p,tmb.p,n,ng);
        ck(cudaGetLastError());
    };
    auto factor_prep=[&](){adapt_prep();factor_meta_prep();};
    Buffer<uint8_t> cra(a.size()*6),crb(b.size()*6);
    Buffer<uint16_t> cha(a.size()),chb(b.size());
    Buffer<int> crma(a.size()/32),crmb(b.size()/32),crta((m/16)*ng),crtb((n/8)*ng);
    Buffer<unsigned long long> crstats(3);
    auto crt_prep=[&](){
        crt_encode<<<(int(a.size())+127)/128,128>>>(da.p,cra.p,cha.p,dpa.p,crma.p,int(a.size()));
        crt_encode<<<(int(b.size())+127)/128,128>>>(db.p,crb.p,chb.p,dpb.p,crmb.p,int(b.size()));
        crt_tile_max<16><<<((m/16)*ng+127)/128,128>>>(crma.p,crta.p,m,ng);
        crt_tile_max<8><<<((n/8)*ng+127)/128,128>>>(crmb.p,crtb.p,n,ng);
        ck(cudaGetLastError());
    };
    Buffer<uint8_t> sha7(a.size()),shb7(b.size());
    Buffer<uint16_t> sha9(a.size()),shb9(b.size()),sha10(a.size()),shb10(b.size());
    Buffer<SparseMeta> sma7(a.size()/32),smb7(b.size()/32),sma9(a.size()/32),smb9(b.size()/32),sma10(a.size()/32),smb10(b.size()/32);
    auto crt2_prep=[&](){
        crt2_encode<<<(int(a.size())+127)/128,128>>>(da.p,cra.p,cha.p,dpa.p,int(a.size()));
        crt2_encode<<<(int(b.size())+127)/128,128>>>(db.p,crb.p,chb.p,dpb.p,int(b.size()));
        ck(cudaGetLastError());
    };
    auto sparse7_prep=[&](){
        sparse_encode<7><<<(int(a.size())+127)/128,128>>>(da.p,sha7.p,sha9.p,sma7.p,dpa.p,int(a.size()));
        sparse_encode<7><<<(int(b.size())+127)/128,128>>>(db.p,shb7.p,shb9.p,smb7.p,dpb.p,int(b.size()));
        ck(cudaGetLastError());
    };
    auto sparse9_prep=[&](){
        sparse_encode<9><<<(int(a.size())+127)/128,128>>>(da.p,sha7.p,sha9.p,sma9.p,dpa.p,int(a.size()));
        sparse_encode<9><<<(int(b.size())+127)/128,128>>>(db.p,shb7.p,shb9.p,smb9.p,dpb.p,int(b.size()));
        ck(cudaGetLastError());
    };
    auto sparse10_prep=[&](){
        sparse_encode<10><<<(int(a.size())+127)/128,128>>>(da.p,sha7.p,sha10.p,sma10.p,dpa.p,int(a.size()));
        sparse_encode<10><<<(int(b.size())+127)/128,128>>>(db.p,shb7.p,shb10.p,smb10.p,dpb.p,int(b.size()));
        ck(cudaGetLastError());
    };
    Buffer<uint8_t> aja(a.size()*2),ajb(b.size()*2),ajfa(a.size()*2),ajfb(b.size()*2);
    Buffer<uint16_t> ajha(a.size()),ajhb(b.size());
    Buffer<int> ajas(a.size()/32),ajbs(b.size()/32),ajfs(a.size()/32),ajgs(b.size()/32);
    auto adj_prep=[&](){
        adjacent_encode<false><<<(int(a.size())+127)/128,128>>>(da.p,aja.p,ajha.p,dpa.p,ajas.p,int(a.size()));
        adjacent_encode<false><<<(int(b.size())+127)/128,128>>>(db.p,ajb.p,ajhb.p,dpb.p,ajbs.p,int(b.size()));ck(cudaGetLastError());
    };
    auto adj_factor_prep=[&](){
        adjacent_encode<true><<<(int(a.size())+127)/128,128>>>(da.p,ajfa.p,ajha.p,dpa.p,ajfs.p,int(a.size()));
        adjacent_encode<true><<<(int(b.size())+127)/128,128>>>(db.p,ajfb.p,ajhb.p,dpb.p,ajgs.p,int(b.size()));ck(cudaGetLastError());
    };
    auto radix_prep=[&](){
        encode_radix64_planes<<<(int(a.size())+127)/128,128>>>(da.p,a6.p,dpa.p,int(a.size()));
        encode_radix64_planes<<<(int(b.size())+127)/128,128>>>(db.p,b6.p,dpb.p,int(b.size()));ck(cudaGetLastError());
    };
    auto t64=toom_table14<64>(),t80=toom_table14<80>();
    Buffer<uint8_t> lt64(t64.size()),lt80(t80.size());
    ck(cudaMemcpy(lt64.p,t64.data(),t64.size(),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(lt80.p,t80.data(),t80.size(),cudaMemcpyHostToDevice));
    Buffer<uint8_t> t64ra(a.size()*5),t64rb(b.size()*5);
    auto t64r_prep=[&](){
        encode14<5,false><<<(int(a.size())+127)/128,128>>>(da.p,lt64.p,t64ra.p,dpa.p,m,k);
        encode14<5,false><<<(int(b.size())+127)/128,128>>>(db.p,lt64.p,t64rb.p,dpb.p,n,k);ck(cudaGetLastError());
    };
    t64r_prep();
    Buffer<uint8_t> t64ga(a.size()*5),t64gb(b.size()*5);
    auto t64g_prep=[&](){
        encode14<5,true><<<(int(a.size())+127)/128,128>>>(da.p,lt64.p,t64ga.p,dpa.p,m,k);
        encode14<5,true><<<(int(b.size())+127)/128,128>>>(db.p,lt64.p,t64gb.p,dpb.p,n,k);ck(cudaGetLastError());
    };
    t64g_prep();
    Buffer<uint8_t> t80ra(a.size()*5),t80rb(b.size()*5);
    auto t80r_prep=[&](){
        encode14<5,false><<<(int(a.size())+127)/128,128>>>(da.p,lt80.p,t80ra.p,dpa.p,m,k);
        encode14<5,false><<<(int(b.size())+127)/128,128>>>(db.p,lt80.p,t80rb.p,dpb.p,n,k);ck(cudaGetLastError());
    };
    t80r_prep();
    Buffer<uint8_t> t80ga(a.size()*5),t80gb(b.size()*5);
    auto t80g_prep=[&](){
        encode14<5,true><<<(int(a.size())+127)/128,128>>>(da.p,lt80.p,t80ga.p,dpa.p,m,k);
        encode14<5,true><<<(int(b.size())+127)/128,128>>>(db.p,lt80.p,t80gb.p,dpb.p,n,k);ck(cudaGetLastError());
    };
    t80g_prep();
    Buffer<uint8_t> r64ga(a.size()*6),r64gb(b.size()*6);
    auto r64g_prep=[&](){
        encode14<6,true><<<(int(a.size())+127)/128,128>>>(da.p,lt64.p,r64ga.p,dpa.p,m,k);
        encode14<6,true><<<(int(b.size())+127)/128,128>>>(db.p,lt64.p,r64gb.p,dpb.p,n,k);ck(cudaGetLastError());
    };
    r64g_prep();
    auto t128=toom_table14<128>();Buffer<uint8_t> lt128(t128.size());
    ck(cudaMemcpy(lt128.p,t128.data(),t128.size(),cudaMemcpyHostToDevice));
    Buffer<Meta15> m15a(a.size()/32),m15b(b.size()/32);
    Buffer<uint8_t> l64_0a(a.size()*5),l64_0b(b.size()*5);
    auto l64_0_prep=[&](){
        encode15<5,0,16><<<(int(a.size())+127)/128,128>>>(da.p,lt64.p,l64_0a.p,m15a.p,m,k);
        encode15<5,0,8><<<(int(b.size())+127)/128,128>>>(db.p,lt64.p,l64_0b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l64_0_prep();
    Buffer<uint8_t> l64_1a(a.size()*5),l64_1b(b.size()*5);
    auto l64_1_prep=[&](){
        encode15<5,1,16><<<(int(a.size())+127)/128,128>>>(da.p,lt64.p,l64_1a.p,m15a.p,m,k);
        encode15<5,1,8><<<(int(b.size())+127)/128,128>>>(db.p,lt64.p,l64_1b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l64_1_prep();
    Buffer<uint8_t> l64_2a(a.size()*5),l64_2b(b.size()*5);
    auto l64_2_prep=[&](){
        encode15<5,2,16><<<(int(a.size())+127)/128,128>>>(da.p,lt64.p,l64_2a.p,m15a.p,m,k);
        encode15<5,2,8><<<(int(b.size())+127)/128,128>>>(db.p,lt64.p,l64_2b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l64_2_prep();
    Buffer<uint8_t> l80_0a(a.size()*5),l80_0b(b.size()*5);
    auto l80_0_prep=[&](){
        encode15<5,0,16><<<(int(a.size())+127)/128,128>>>(da.p,lt80.p,l80_0a.p,m15a.p,m,k);
        encode15<5,0,8><<<(int(b.size())+127)/128,128>>>(db.p,lt80.p,l80_0b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l80_0_prep();
    Buffer<uint8_t> l80_1a(a.size()*5),l80_1b(b.size()*5);
    auto l80_1_prep=[&](){
        encode15<5,1,16><<<(int(a.size())+127)/128,128>>>(da.p,lt80.p,l80_1a.p,m15a.p,m,k);
        encode15<5,1,8><<<(int(b.size())+127)/128,128>>>(db.p,lt80.p,l80_1b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l80_1_prep();
    Buffer<uint8_t> l80_2a(a.size()*5),l80_2b(b.size()*5);
    auto l80_2_prep=[&](){
        encode15<5,2,16><<<(int(a.size())+127)/128,128>>>(da.p,lt80.p,l80_2a.p,m15a.p,m,k);
        encode15<5,2,8><<<(int(b.size())+127)/128,128>>>(db.p,lt80.p,l80_2b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l80_2_prep();
    Buffer<uint8_t> l128_0a(a.size()*5),l128_0b(b.size()*5);
    auto l128_0_prep=[&](){
        encode15<5,0,16><<<(int(a.size())+127)/128,128>>>(da.p,lt128.p,l128_0a.p,m15a.p,m,k);
        encode15<5,0,8><<<(int(b.size())+127)/128,128>>>(db.p,lt128.p,l128_0b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l128_0_prep();
    Buffer<uint8_t> l128_1a(a.size()*5),l128_1b(b.size()*5);
    auto l128_1_prep=[&](){
        encode15<5,1,16><<<(int(a.size())+127)/128,128>>>(da.p,lt128.p,l128_1a.p,m15a.p,m,k);
        encode15<5,1,8><<<(int(b.size())+127)/128,128>>>(db.p,lt128.p,l128_1b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l128_1_prep();
    Buffer<uint8_t> l128_2a(a.size()*5),l128_2b(b.size()*5);
    auto l128_2_prep=[&](){
        encode15<5,2,16><<<(int(a.size())+127)/128,128>>>(da.p,lt128.p,l128_2a.p,m15a.p,m,k);
        encode15<5,2,8><<<(int(b.size())+127)/128,128>>>(db.p,lt128.p,l128_2b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l128_2_prep();
    Buffer<uint8_t> l0_2a(a.size()*6),l0_2b(b.size()*6);
    auto l0_2_prep=[&](){
        encode15<6,2,16><<<(int(a.size())+127)/128,128>>>(da.p,lt64.p,l0_2a.p,m15a.p,m,k);
        encode15<6,2,8><<<(int(b.size())+127)/128,128>>>(db.p,lt64.p,l0_2b.p,m15b.p,n,k);ck(cudaGetLastError());
    };
    l0_2_prep();
    auto pt1024=pair_table16<1024>();Buffer<Pair16> pl1024(pt1024.size());ck(cudaMemcpy(pl1024.p,pt1024.data(),pt1024.size()*sizeof(Pair16),cudaMemcpyHostToDevice));
    Buffer<uint8_t> p1024_1a(a.size()*3),p1024_1b(b.size()*3);Buffer<Meta16> p1024_1ma(a.size()/32),p1024_1mb(b.size()/32);
    auto p1024_1_prep=[&](){
        pair_encode16<1,16><<<(int(a.size())+127)/128,128>>>(da.p,pl1024.p,p1024_1a.p,p1024_1ma.p,m,k);
        pair_encode16<1,8><<<(int(b.size())+127)/128,128>>>(db.p,pl1024.p,p1024_1b.p,p1024_1mb.p,n,k);ck(cudaGetLastError());
    };p1024_1_prep();
    Buffer<uint8_t> p1024_2a(a.size()*3),p1024_2b(b.size()*3);Buffer<Meta16> p1024_2ma(a.size()/32),p1024_2mb(b.size()/32);
    auto p1024_2_prep=[&](){
        pair_encode16<2,16><<<(int(a.size())+127)/128,128>>>(da.p,pl1024.p,p1024_2a.p,p1024_2ma.p,m,k);
        pair_encode16<2,8><<<(int(b.size())+127)/128,128>>>(db.p,pl1024.p,p1024_2b.p,p1024_2mb.p,n,k);ck(cudaGetLastError());
    };p1024_2_prep();
    auto pt2048=pair_table16<2048>();Buffer<Pair16> pl2048(pt2048.size());ck(cudaMemcpy(pl2048.p,pt2048.data(),pt2048.size()*sizeof(Pair16),cudaMemcpyHostToDevice));
    Buffer<uint8_t> p2048_1a(a.size()*3),p2048_1b(b.size()*3);Buffer<Meta16> p2048_1ma(a.size()/32),p2048_1mb(b.size()/32);
    auto p2048_1_prep=[&](){
        pair_encode16<1,16><<<(int(a.size())+127)/128,128>>>(da.p,pl2048.p,p2048_1a.p,p2048_1ma.p,m,k);
        pair_encode16<1,8><<<(int(b.size())+127)/128,128>>>(db.p,pl2048.p,p2048_1b.p,p2048_1mb.p,n,k);ck(cudaGetLastError());
    };p2048_1_prep();
    Buffer<uint8_t> p2048_2a(a.size()*3),p2048_2b(b.size()*3);Buffer<Meta16> p2048_2ma(a.size()/32),p2048_2mb(b.size()/32);
    auto p2048_2_prep=[&](){
        pair_encode16<2,16><<<(int(a.size())+127)/128,128>>>(da.p,pl2048.p,p2048_2a.p,p2048_2ma.p,m,k);
        pair_encode16<2,8><<<(int(b.size())+127)/128,128>>>(db.p,pl2048.p,p2048_2b.p,p2048_2mb.p,n,k);ck(cudaGetLastError());
    };p2048_2_prep();
    auto pt4096=pair_table16<4096>();Buffer<Pair16> pl4096(pt4096.size());ck(cudaMemcpy(pl4096.p,pt4096.data(),pt4096.size()*sizeof(Pair16),cudaMemcpyHostToDevice));
    Buffer<uint8_t> p4096_1a(a.size()*3),p4096_1b(b.size()*3);Buffer<Meta16> p4096_1ma(a.size()/32),p4096_1mb(b.size()/32);
    auto p4096_1_prep=[&](){
        pair_encode16<1,16><<<(int(a.size())+127)/128,128>>>(da.p,pl4096.p,p4096_1a.p,p4096_1ma.p,m,k);
        pair_encode16<1,8><<<(int(b.size())+127)/128,128>>>(db.p,pl4096.p,p4096_1b.p,p4096_1mb.p,n,k);ck(cudaGetLastError());
    };p4096_1_prep();
    Buffer<uint8_t> p4096_2a(a.size()*3),p4096_2b(b.size()*3);Buffer<Meta16> p4096_2ma(a.size()/32),p4096_2mb(b.size()/32);
    auto p4096_2_prep=[&](){
        pair_encode16<2,16><<<(int(a.size())+127)/128,128>>>(da.p,pl4096.p,p4096_2a.p,p4096_2ma.p,m,k);
        pair_encode16<2,8><<<(int(b.size())+127)/128,128>>>(db.p,pl4096.p,p4096_2b.p,p4096_2mb.p,n,k);ck(cudaGetLastError());
    };p4096_2_prep();
    adj_prep();adj_factor_prep();radix_prep();
    sparse7_prep();sparse9_prep();sparse10_prep();crt_prep();
    factor_prep();limb_prep();raw_launch();
    ck(cudaMemset(rawbad.p,0,4));
    int total=m*n*ng,step=std::max(1,total/32768),checks=(total-1)/step+1;
    check_raw512_kernel<<<(checks+127)/128,128>>>(da.p,db.p,rawbuf.p,rawbad.p,m,n,k,checks,step);
    ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    uint32_t rbad=0;ck(cudaMemcpy(&rbad,rawbad.p,4,cudaMemcpyDeviceToHost));
    std::printf("[RAW512_GATE] device=%d shape=%s checked=%d groups=%d mismatch=%u status=%s\n",dev,shape,checks,total,rbad,rbad?"FAIL":"PASS");
    const char* names[]={"NATIVE_FP8","NATIVE_TILED","SUBGROUP4_EXACT","SUBGROUP4_U32",
        "FAST2_DIRECT","FAST4_DIRECT","FAST8_DIRECT","FAST4_LUT","FAST4_256","FAST4_TILE","FAST4_TILE_LUT",
        "INT8_FAST9","INT8_FAST6","FP16_RADIX512",
        "PACK2_U16","PACK4_U16","PACK8_U16","PACK4_S16","PACK4_U32","PACK4_S32","PACK4_SHARED","PACK2_256","SIMD2","SIMD4","SIMD8","SIMD4_E2E",
        "PLANE2_PACK","PLANE4_PACK","PLANE8_PACK","PLANE2_ALIGN","PLANE4_ALIGN","PLANE4_SIGNED","PLANE4_ALIGN_E2E",
        "PLANE_FP16_FUSED","PLANE_FP16_FUSED_E2E","PLANE_INT8_FUSED","PLANE_FP16_STAGED","PLANE_FP16_STAGED_E2E",
        "ADAPT6_BOUNDS","ADAPT_AUTO","ADAPT_AUTO_BOUNDS","ADAPT_AUTO_8W","ADAPT_AUTO_E2E","BOUND_INT8","BOUND_FP16","BOUND_FP16_E2E","BOUND_INT8_E2E",
        "ASYM_INT8","ASYM_INT8_WARP","ASYM_INT8_8W","ASYM_INT8_OLD_REPLAY","ASYM_INT8_E2E",
        "FACT_HALF_SPLIT","FACT_HALF_AUTO","FACT_HALF_RELAX","FACT_HALF_8W","FACT_HALF_E2E","FACT_HALF_RELAX_E2E",
        "FACT_DP4A6","FACT_DP4A_AUTO","FACT_DP4A_256","FACT_DP4A_E2E",
        "CRT6","CRT_ADAPT","CRT_ADAPT_8W","CRT_ADAPT_E2E","CRT_FP16_MOD2","CRT_FP16_MOD3","CRT_FP16_MOD3_E2E","CRT_NATIVE_FP8_MOD4","CRT_NATIVE_FP8_MOD4_E2E",
        "CRT_FP16_MOD2_E2E","CRT_FP16_MOD2_8W","CRT_FP16_MOD2_2W","CRT_FP16_MOD2_LEAN_E2E",
        "SPARSE_INT8_7","SPARSE_INT8_7_E2E","SPARSE_INT8_7_8W","SPARSE_FP16_9","SPARSE_FP16_9_E2E","SPARSE_FP16_10","SPARSE_FP16_10_E2E",
        "ADJ255256","ADJ255256_E2E","ADJ255256_8W","ADJ255256_16x16","ADJ255256_32x8","ADJ255256_32x16","ADJ255256_16x16_E2E","ADJ255256_32x8_E2E","ADJ255256_CHAIN","ADJ_FACTOR2","ADJ_FACTOR2_E2E","ADJ_FACTOR1","ADJ_FACTOR1_E2E","ADJ_FACTOR2_16x16","FUSE7","FUSE7_E2E","FUSE7_8W","FUSE7_16x16","FUSE7_32x8","FUSE7_32x16","FUSE7_16x16_E2E","FUSE7_32x8_E2E","TILE7_16x16","TILE7_32x8","FUSE9","FUSE9_E2E","FUSE10","FUSE10_E2E","FUSE10_16x16","FUSE10_32x8","FUSE10_16x16_E2E",
        "R64_DIRECT","R64_DIRECT_FAST","R64_DIRECT_FAST_E2E","R64_32x8","R64_32x8_E2E","R64_16x16_E2E","R64_32x16_E2E","R64_PIPE_SERIAL","R64_PIPE2","R64_PIPE2_E2E","R64_PIPE4_E2E","R64_PIPE_32x8_E2E","R64_PIPE_16x16_E2E","ADJ_DIRECT_FAST","ADJ_DIRECT_32x8_E2E","ADJ_DIRECT_32x8_8W_E2E","ADJ_PIPE_SERIAL","ADJ_PIPE2","ADJ_PIPE2_E2E","ADJ_PIPE4_E2E","ADJ_PIPE_32x8_E2E","ADJ_PIPE_16x16_E2E","H512_DIRECT_32x8_E2E","H512_PIPE2_E2E","H512_PIPE_32x8_E2E",
        "TOOM64_16x8","TOOM64_16x8_E2E","TOOM64_32x8","TOOM64_32x8_E2E","TOOM64_32x8_2W_E2E","TOOM64_32x8_8W_E2E","TOOM64_16x16_E2E","TOOM64_32x16_E2E","TOOM64_WIDE_32x8_E2E","TOOM64_PAIR_16x8_E2E","TOOM64_PAIR_32x8_E2E","TOOM64_G_16x8_E2E","TOOM64_G_32x8_E2E","TOOM64_G_32x8_2W_E2E","TOOM64_G_32x8_8W_E2E","TOOM64_G_16x16_E2E","TOOM64_G_32x16_E2E","TOOM64_G_PAIR_32x8_E2E","TOOM80_32x8_E2E","TOOM80_16x8_E2E","TOOM80_G_32x8_E2E","TOOM80_G_16x8_E2E","R64_G_16x8_E2E","R64_G_32x8_E2E","R64_G_32x8_2W_E2E","R64_G_32x8_8W_E2E","R64_G_16x16_E2E","R64_G_32x16_E2E","R64_G_WIDE_32x8_E2E","R64_G_PAIR_32x8_E2E",
        "CLEAN64_G_16x8_E2E","CLEAN64_G_32x8_E2E","CLEAN64_G_32x8_8W_E2E","CLEAN80_G_32x8_E2E","CLEAN80_G_16x8_E2E","SLAB64_16x8_E2E","SLAB64_32x8_E2E","SLAB80_32x8_E2E","TILE64_16x8_E2E","TILE64_32x8_E2E","TILE64_32x8_2W_E2E","TILE64_32x8_8W_E2E","TILE64_16x16_E2E","TILE64_32x16_E2E","TILE80_16x8_E2E","TILE80_32x8_E2E","TILE80_32x8_8W_E2E","TILE80_32x8_COL_E2E","TILE80_32x8_GROUP4_E2E","TILE80_32x8_BOUNDS_E2E","TILE80_16x8_BOUNDS_E2E","TILE80_32x8_MAD_E2E","TILE80_32x8_BOUNDS_MAD_E2E","TOOM128_G_32x8_E2E","TOOM128_SLAB_32x8_E2E","TOOM128_TILE_32x8_E2E","TOOM128_TILE_32x8_8W_E2E","TOOM128_TILE_16x8_E2E","R64_TILE_32x8_E2E","R64_TILE_32x8_MAD_E2E","R64_TILE_16x8_E2E","TILE80_32x8_KERNEL",
        "PAIR1024_SLAB_16x8_4W_E2E","PAIR1024_SLAB_32x8_4W_E2E","PAIR1024_TILE_16x8_4W_E2E","PAIR1024_TILE_32x8_4W_E2E","PAIR1024_TILE_32x8_8W_E2E","PAIR1024_SLAB_16x8_4W_DENSE_E2E","PAIR1024_TILE_32x8_4W_DENSE_E2E","PAIR2048_SLAB_16x8_4W_E2E","PAIR2048_SLAB_32x8_4W_E2E","PAIR2048_TILE_16x8_4W_E2E","PAIR2048_TILE_32x8_4W_E2E","PAIR2048_TILE_32x8_8W_E2E","PAIR2048_SLAB_16x8_4W_DENSE_E2E","PAIR2048_TILE_32x8_4W_DENSE_E2E","PAIR4096_SLAB_16x8_4W_E2E","PAIR4096_SLAB_32x8_4W_E2E","PAIR4096_TILE_16x8_4W_E2E","PAIR4096_TILE_32x8_4W_E2E","PAIR4096_TILE_32x8_8W_E2E","PAIR4096_SLAB_16x8_4W_DENSE_E2E","PAIR4096_TILE_32x8_4W_DENSE_E2E"};
    std::vector<uint32_t> got(ref.size());
    Timer timer;FastResult res;
    for(int t=0;t<221;++t){
        if(focused&&t<168&&t!=0&&t!=1&&t!=14&&t!=15&&t!=117&&t!=150&&t!=152&&t!=158&&t!=159&&t!=163&&t!=166)continue;
        unsigned long long* check_ptr=nullptr;
        auto launch=[&](){
            switch(t){
                case 0:native_kernel<<<(m/16)*(n/8),32>>>(da.p,db.p,out.p,m,n,k,k);break;
                case 1:native_tiled_kernel<<<((m/32)*(n/16)+3)/4,128>>>(da.p,db.p,out.p,m,n,k,k);break;
                case 2:subgroup_exact_kernel<4><<<(m*n*4+127)/128,128>>>(da.p,db.p,out.p,m,n,k,k);break;
                case 3:subgroup_u32_kernel<4><<<(m*n*4+127)/128,128>>>(da.p,db.p,out.p,m,n,k,k);break;
                case 4:fast_exact_kernel<2,128,false,false><<<(m*n*2+127)/128,128>>>(da.p,db.p,dlut.p,out.p,m,n,k,k);break;
                case 5:fast_exact_kernel<4,128,false,false><<<(m*n*4+127)/128,128>>>(da.p,db.p,dlut.p,out.p,m,n,k,k);break;
                case 6:fast_exact_kernel<8,128,false,false><<<(m*n*8+127)/128,128>>>(da.p,db.p,dlut.p,out.p,m,n,k,k);break;
                case 7:fast_exact_kernel<4,128,true,false><<<(m*n*4+127)/128,128>>>(da.p,db.p,dlut.p,out.p,m,n,k,k);break;
                case 8:fast_exact_kernel<4,256,false,false><<<(m*n*4+255)/256,256>>>(da.p,db.p,dlut.p,out.p,m,n,k,k);break;
                case 9:fast_exact_kernel<4,128,false,true><<<((m+3)/4)*((n+7)/8),128,12*k>>>(da.p,db.p,dlut.p,out.p,m,n,k,k);break;
                case 10:fast_exact_kernel<4,128,true,true><<<((m+3)/4)*((n+7)/8),128,12*k>>>(da.p,db.p,dlut.p,out.p,m,n,k,k);break;
                case 11:int8_fast9_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,a9.p,b9.p,out.p,m,n,k,k);break;
                case 12:int8_fast6_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,a6.p,b6.p,out.p,m,n,k,k);break;
                case 13:half512_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ha.p,hb.p,out.p,m,n,k,k);break;
                case 14:packed_lut_kernel<2,128,false,false,false><<<(m*n*2+127)/128,128>>>(da.p,db.p,dpu.p,dpw.p,out.p,m,n,k);break;
                case 15:packed_lut_kernel<4,128,false,false,false><<<(m*n*4+127)/128,128>>>(da.p,db.p,dpu.p,dpw.p,out.p,m,n,k);break;
                case 16:packed_lut_kernel<8,128,false,false,false><<<(m*n*8+127)/128,128>>>(da.p,db.p,dpu.p,dpw.p,out.p,m,n,k);break;
                case 17:packed_lut_kernel<4,128,true,false,false><<<(m*n*4+127)/128,128>>>(da.p,db.p,dps.p,dsw.p,out.p,m,n,k);break;
                case 18:packed_lut_kernel<4,128,false,true,false><<<(m*n*4+127)/128,128>>>(da.p,db.p,dpu.p,dpw.p,out.p,m,n,k);break;
                case 19:packed_lut_kernel<4,128,true,true,false><<<(m*n*4+127)/128,128>>>(da.p,db.p,dps.p,dsw.p,out.p,m,n,k);break;
                case 20:packed_lut_kernel<4,128,false,false,true><<<(m*n*4+127)/128,128>>>(da.p,db.p,dpu.p,dpw.p,out.p,m,n,k);break;
                case 21:packed_lut_kernel<2,256,false,false,false><<<(m*n*2+255)/256,256>>>(da.p,db.p,dpu.p,dpw.p,out.p,m,n,k);break;
                case 22:packed_simd_kernel<2,128><<<(m*n*2+127)/128,128>>>(dae.p,dbe.p,dam.p,dbm.p,out.p,m,n,k);break;
                case 23:packed_simd_kernel<4,128><<<(m*n*4+127)/128,128>>>(dae.p,dbe.p,dam.p,dbm.p,out.p,m,n,k);break;
                case 24:packed_simd_kernel<8,128><<<(m*n*8+127)/128,128>>>(dae.p,dbe.p,dam.p,dbm.p,out.p,m,n,k);break;
                case 25:prep();packed_simd_kernel<4,128><<<(m*n*4+127)/128,128>>>(dae.p,dbe.p,dam.p,dbm.p,out.p,m,n,k);break;
                case 26:plane_direct_kernel<2,false,false><<<(m*n*2+127)/128,128>>>(da.p,db.p,dpa.p,dpb.p,dpu.p,dau.p,out.p,m,n,k);break;
                case 27:plane_direct_kernel<4,false,false><<<(m*n*4+127)/128,128>>>(da.p,db.p,dpa.p,dpb.p,dpu.p,dau.p,out.p,m,n,k);break;
                case 28:plane_direct_kernel<8,false,false><<<(m*n*8+127)/128,128>>>(da.p,db.p,dpa.p,dpb.p,dpu.p,dau.p,out.p,m,n,k);break;
                case 29:plane_direct_kernel<2,true,false><<<(m*n*2+127)/128,128>>>(da.p,db.p,dpa.p,dpb.p,dpu.p,dau.p,out.p,m,n,k);break;
                case 30:plane_direct_kernel<4,true,false><<<(m*n*4+127)/128,128>>>(da.p,db.p,dpa.p,dpb.p,dpu.p,dau.p,out.p,m,n,k);break;
                case 31:plane_direct_kernel<4,true,true><<<(m*n*4+127)/128,128>>>(da.p,db.p,dpa.p,dpb.p,dpu.p,das.p,out.p,m,n,k);break;
                case 32:plane_prep();plane_direct_kernel<4,true,false><<<(m*n*4+127)/128,128>>>(da.p,db.p,dpa.p,dpb.p,dpu.p,dau.p,out.p,m,n,k);break;
                case 33:plane_half512_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,k);break;
                case 34:plane_prep();limb_prep();plane_half512_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,k);break;
                case 35:plane_int8_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,a9.p,b9.p,dpa.p,dpb.p,out.p,m,n,k,k);break;
                case 36:raw_launch();plane_replay_kernel<<<(m*n+127)/128,128>>>(da.p,db.p,dpa.p,dpb.p,rawbuf.p,out.p,m,n,k);break;
                case 37:plane_prep();limb_prep();raw_launch();plane_replay_kernel<<<(m*n+127)/128,128>>>(da.p,db.p,dpa.p,dpb.p,rawbuf.p,out.p,m,n,k);break;
                case 38:adaptive_int8_kernel<4,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,dma.p,dmb.p,out.p,m,n,k);break;
                case 39:adaptive_int8_kernel<4,true,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,dma.p,dmb.p,out.p,m,n,k);break;
                case 40:adaptive_int8_kernel<4,true,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,dma.p,dmb.p,out.p,m,n,k);break;
                case 41:adaptive_int8_kernel<8,true,true><<<((m/16)*(n/8)+7)/8,256>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,dma.p,dmb.p,out.p,m,n,k);break;
                case 42:adapt_prep();adaptive_int8_kernel<4,true,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,dma.p,dmb.p,out.p,m,n,k);break;
                case 43:bounded_int8_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,a9.p,b9.p,dpa.p,dpb.p,dma.p,dmb.p,out.p,m,n,k,k);break;
                case 44:bounded_half512_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ha.p,hb.p,dpa.p,dpb.p,dma.p,dmb.p,out.p,m,n,k,k);break;
                case 45:adapt_prep();limb_prep();bounded_half512_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ha.p,hb.p,dpa.p,dpb.p,dma.p,dmb.p,out.p,m,n,k,k);break;
                case 46:adapt_prep();bounded_int8_kernel<<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,a9.p,b9.p,dpa.p,dpb.p,dma.p,dmb.p,out.p,m,n,k,k);break;
                case 47:asym_int8_kernel<4,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 48:asym_int8_kernel<4,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 49:asym_int8_kernel<8,false,false><<<((m/16)*(n/8)+7)/8,256>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 50:asym_int8_kernel<4,true,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 51:factor_prep();asym_int8_kernel<4,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 52:factor_half_kernel<4,0,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,fha.p,fhb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 53:factor_half_kernel<4,0,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,fha.p,fhb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 54:factor_half_kernel<4,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,fha.p,fhb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 55:factor_half_kernel<8,0,true><<<((m/16)*(n/8)+7)/8,256>>>(da.p,db.p,fha.p,fhb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 56:factor_prep();factor_half_kernel<4,0,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,fha.p,fhb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 57:factor_prep();factor_half_kernel<4,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,fha.p,fhb.p,dpa.p,dpb.p,cma.p,cmb.p,tma.p,tmb.p,out.p,m,n,k);break;
                case 58:factor_dp4a_kernel<128,false><<<(m*n+127)/128,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,cma.p,cmb.p,out.p,m,n,k);break;
                case 59:factor_dp4a_kernel<128,true><<<(m*n+127)/128,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,cma.p,cmb.p,out.p,m,n,k);break;
                case 60:factor_dp4a_kernel<256,true><<<(m*n+255)/256,256>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,cma.p,cmb.p,out.p,m,n,k);break;
                case 61:factor_prep();factor_dp4a_kernel<128,true><<<(m*n+127)/128,128>>>(da.p,db.p,ada.p,adb.p,dpa.p,dpb.p,cma.p,cmb.p,out.p,m,n,k);break;
                case 62:crt_kernel<4,0><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 63:crt_kernel<4,1><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 64:crt_kernel<8,1><<<((m/16)*(n/8)+7)/8,256>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 65:crt_prep();crt_kernel<4,1><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 66:crt_kernel<4,2><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 67:crt_kernel<4,3><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 68:crt_prep();crt_kernel<4,3><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 69:crt_kernel<4,4><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 70:crt_prep();crt_kernel<4,4><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 71:crt_prep();crt_kernel<4,2><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 72:crt_kernel<8,2><<<((m/16)*(n/8)+7)/8,256>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 73:crt_kernel<2,2><<<((m/16)*(n/8)+1)/2,64>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 74:crt2_prep();crt_kernel<4,2><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,cra.p,crb.p,cha.p,chb.p,dpa.p,dpb.p,crta.p,crtb.p,out.p,m,n,k,check_ptr);break;
                case 75:sparse_high_kernel<4,7><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 76:sparse7_prep();sparse_high_kernel<4,7><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 77:sparse_high_kernel<8,7><<<((m/16)*(n/8)+7)/8,256>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 78:sparse_high_kernel<4,9><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma9.p,smb9.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 79:sparse9_prep();sparse_high_kernel<4,9><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma9.p,smb9.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 80:sparse_high_kernel<4,10><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha10.p,shb10.p,sma10.p,smb10.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 81:sparse10_prep();sparse_high_kernel<4,10><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha10.p,shb10.p,sma10.p,smb10.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 82:adjacent_kernel<4,1,1,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajas.p,ajbs.p,out.p,m,n,k,check_ptr);break;
                case 83:adj_prep();adjacent_kernel<4,1,1,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajas.p,ajbs.p,out.p,m,n,k,check_ptr);break;
                case 84:adjacent_kernel<8,1,1,false,false,false><<<((m/16)*(n/8)+7)/8,256>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajas.p,ajbs.p,out.p,m,n,k,check_ptr);break;
                case 85:adjacent_kernel<4,1,2,false,false,false><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajas.p,ajbs.p,out.p,m,n,k,check_ptr);break;
                case 86:adjacent_kernel<4,2,1,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajas.p,ajbs.p,out.p,m,n,k,check_ptr);break;
                case 87:adjacent_kernel<4,2,2,false,false,false><<<((m/32)*(n/16)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajas.p,ajbs.p,out.p,m,n,k,check_ptr);break;
                case 88:adj_prep();adjacent_kernel<4,1,2,false,false,false><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajas.p,ajbs.p,out.p,m,n,k,check_ptr);break;
                case 89:adj_prep();adjacent_kernel<4,2,1,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajas.p,ajbs.p,out.p,m,n,k,check_ptr);break;
                case 90:adjacent_kernel<4,1,1,false,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajas.p,ajbs.p,out.p,m,n,k,check_ptr);break;
                case 91:adjacent_kernel<4,1,1,true,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ajfa.p,ajfb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajfs.p,ajgs.p,out.p,m,n,k,check_ptr);break;
                case 92:adj_factor_prep();adjacent_kernel<4,1,1,true,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ajfa.p,ajfb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajfs.p,ajgs.p,out.p,m,n,k,check_ptr);break;
                case 93:adjacent_kernel<4,1,1,true,true,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ajfa.p,ajfb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajfs.p,ajgs.p,out.p,m,n,k,check_ptr);break;
                case 94:adj_factor_prep();adjacent_kernel<4,1,1,true,true,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,ajfa.p,ajfb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajfs.p,ajgs.p,out.p,m,n,k,check_ptr);break;
                case 95:adjacent_kernel<4,1,2,true,false,false><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,ajfa.p,ajfb.p,ajha.p,ajhb.p,dpa.p,dpb.p,ajfs.p,ajgs.p,out.p,m,n,k,check_ptr);break;
                case 96:tiled_sparse_kernel<4,7,1,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 97:sparse7_prep();tiled_sparse_kernel<4,7,1,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 98:tiled_sparse_kernel<8,7,1,1,true><<<((m/16)*(n/8)+7)/8,256>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 99:tiled_sparse_kernel<4,7,1,2,true><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 100:tiled_sparse_kernel<4,7,2,1,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 101:tiled_sparse_kernel<4,7,2,2,true><<<((m/32)*(n/16)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 102:sparse7_prep();tiled_sparse_kernel<4,7,1,2,true><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 103:sparse7_prep();tiled_sparse_kernel<4,7,2,1,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 104:tiled_sparse_kernel<4,7,1,2,false><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 105:tiled_sparse_kernel<4,7,2,1,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma7.p,smb7.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 106:tiled_sparse_kernel<4,9,1,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma9.p,smb9.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 107:sparse9_prep();tiled_sparse_kernel<4,9,1,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha9.p,shb9.p,sma9.p,smb9.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 108:tiled_sparse_kernel<4,10,1,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha10.p,shb10.p,sma10.p,smb10.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 109:sparse10_prep();tiled_sparse_kernel<4,10,1,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha10.p,shb10.p,sma10.p,smb10.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 110:tiled_sparse_kernel<4,10,1,2,true><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha10.p,shb10.p,sma10.p,smb10.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 111:tiled_sparse_kernel<4,10,2,1,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha10.p,shb10.p,sma10.p,smb10.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 112:sparse10_prep();tiled_sparse_kernel<4,10,1,2,true><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,sha7.p,shb7.p,sha10.p,shb10.p,sma10.p,smb10.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 113:direct13_kernel<4,0,1,1,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 114:direct13_kernel<4,0,1,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 115:radix_prep();direct13_kernel<4,0,1,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 116:direct13_kernel<4,0,2,1,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 117:radix_prep();direct13_kernel<4,0,2,1,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 118:radix_prep();direct13_kernel<4,0,1,2,true><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 119:radix_prep();direct13_kernel<4,0,2,2,true><<<((m/32)*(n/16)+3)/4,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 120:pipe13_kernel<2,0,1,1,true,true><<<((m/16)*(n/8)+1)/2,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 121:pipe13_kernel<2,0,1,1,true,false><<<((m/16)*(n/8)+1)/2,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 122:radix_prep();pipe13_kernel<2,0,1,1,true,false><<<((m/16)*(n/8)+1)/2,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 123:radix_prep();pipe13_kernel<4,0,1,1,true,false><<<((m/16)*(n/8)+3)/4,256>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 124:radix_prep();pipe13_kernel<2,0,2,1,true,false><<<((m/32)*(n/8)+1)/2,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 125:radix_prep();pipe13_kernel<2,0,1,2,true,false><<<((m/16)*(n/16)+1)/2,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 126:direct13_kernel<4,1,1,1,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 127:adj_prep();direct13_kernel<4,1,2,1,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 128:adj_prep();direct13_kernel<8,1,2,1,true><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 129:pipe13_kernel<2,1,1,1,true,true><<<((m/16)*(n/8)+1)/2,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 130:pipe13_kernel<2,1,1,1,true,false><<<((m/16)*(n/8)+1)/2,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 131:adj_prep();pipe13_kernel<2,1,1,1,true,false><<<((m/16)*(n/8)+1)/2,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 132:adj_prep();pipe13_kernel<4,1,1,1,true,false><<<((m/16)*(n/8)+3)/4,256>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 133:adj_prep();pipe13_kernel<2,1,2,1,true,false><<<((m/32)*(n/8)+1)/2,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 134:adj_prep();pipe13_kernel<2,1,1,2,true,false><<<((m/16)*(n/16)+1)/2,128>>>(da.p,db.p,aja.p,ajb.p,ajha.p,ajhb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 135:plane_prep();limb_prep();direct13_kernel<4,2,2,1,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 136:plane_prep();limb_prep();pipe13_kernel<2,2,1,1,true,false><<<((m/16)*(n/8)+1)/2,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 137:plane_prep();limb_prep();pipe13_kernel<2,2,2,1,true,false><<<((m/32)*(n/8)+1)/2,128>>>(da.p,db.p,a6.p,b6.p,ha.p,hb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 138:if(check_ptr)resource14(toom14_kernel<4,64,1,1,false,false,false>,128,dev,shape,names[t]);toom14_kernel<4,64,1,1,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 139:if(check_ptr)resource14(toom14_kernel<4,64,1,1,false,false,false>,128,dev,shape,names[t]);t64r_prep();toom14_kernel<4,64,1,1,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 140:if(check_ptr)resource14(toom14_kernel<4,64,2,1,false,false,false>,128,dev,shape,names[t]);toom14_kernel<4,64,2,1,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 141:if(check_ptr)resource14(toom14_kernel<4,64,2,1,false,false,false>,128,dev,shape,names[t]);t64r_prep();toom14_kernel<4,64,2,1,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 142:if(check_ptr)resource14(toom14_kernel<2,64,2,1,false,false,false>,64,dev,shape,names[t]);t64r_prep();toom14_kernel<2,64,2,1,false,false,false><<<((m/32)*(n/8)+1)/2,64>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 143:if(check_ptr)resource14(toom14_kernel<8,64,2,1,false,false,false>,256,dev,shape,names[t]);t64r_prep();toom14_kernel<8,64,2,1,false,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 144:if(check_ptr)resource14(toom14_kernel<4,64,1,2,false,false,false>,128,dev,shape,names[t]);t64r_prep();toom14_kernel<4,64,1,2,false,false,false><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 145:if(check_ptr)resource14(toom14_kernel<4,64,2,2,false,false,false>,128,dev,shape,names[t]);t64r_prep();toom14_kernel<4,64,2,2,false,false,false><<<((m/32)*(n/16)+3)/4,128>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 146:if(check_ptr)resource14(toom14_kernel<4,64,2,1,false,true,false>,128,dev,shape,names[t]);t64r_prep();toom14_kernel<4,64,2,1,false,true,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 147:if(check_ptr)resource14(toom14_kernel<4,64,1,1,false,false,true>,128,dev,shape,names[t]);t64r_prep();toom14_kernel<4,64,1,1,false,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 148:if(check_ptr)resource14(toom14_kernel<4,64,2,1,false,false,true>,128,dev,shape,names[t]);t64r_prep();toom14_kernel<4,64,2,1,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,t64ra.p,t64rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 149:if(check_ptr)resource14(toom14_kernel<4,64,1,1,true,false,false>,128,dev,shape,names[t]);t64g_prep();toom14_kernel<4,64,1,1,true,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,t64ga.p,t64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 150:if(check_ptr)resource14(toom14_kernel<4,64,2,1,true,false,false>,128,dev,shape,names[t]);t64g_prep();toom14_kernel<4,64,2,1,true,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,t64ga.p,t64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 151:if(check_ptr)resource14(toom14_kernel<2,64,2,1,true,false,false>,64,dev,shape,names[t]);t64g_prep();toom14_kernel<2,64,2,1,true,false,false><<<((m/32)*(n/8)+1)/2,64>>>(da.p,db.p,t64ga.p,t64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 152:if(check_ptr)resource14(toom14_kernel<8,64,2,1,true,false,false>,256,dev,shape,names[t]);t64g_prep();toom14_kernel<8,64,2,1,true,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,t64ga.p,t64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 153:if(check_ptr)resource14(toom14_kernel<4,64,1,2,true,false,false>,128,dev,shape,names[t]);t64g_prep();toom14_kernel<4,64,1,2,true,false,false><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,t64ga.p,t64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 154:if(check_ptr)resource14(toom14_kernel<4,64,2,2,true,false,false>,128,dev,shape,names[t]);t64g_prep();toom14_kernel<4,64,2,2,true,false,false><<<((m/32)*(n/16)+3)/4,128>>>(da.p,db.p,t64ga.p,t64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 155:if(check_ptr)resource14(toom14_kernel<4,64,2,1,true,false,true>,128,dev,shape,names[t]);t64g_prep();toom14_kernel<4,64,2,1,true,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,t64ga.p,t64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 156:if(check_ptr)resource14(toom14_kernel<4,80,2,1,false,false,false>,128,dev,shape,names[t]);t80r_prep();toom14_kernel<4,80,2,1,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,t80ra.p,t80rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 157:if(check_ptr)resource14(toom14_kernel<4,80,1,1,false,false,false>,128,dev,shape,names[t]);t80r_prep();toom14_kernel<4,80,1,1,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,t80ra.p,t80rb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 158:if(check_ptr)resource14(toom14_kernel<4,80,2,1,true,false,false>,128,dev,shape,names[t]);t80g_prep();toom14_kernel<4,80,2,1,true,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,t80ga.p,t80gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 159:if(check_ptr)resource14(toom14_kernel<4,80,1,1,true,false,false>,128,dev,shape,names[t]);t80g_prep();toom14_kernel<4,80,1,1,true,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,t80ga.p,t80gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 160:if(check_ptr)resource14(toom14_kernel<4,0,1,1,true,false,false>,128,dev,shape,names[t]);r64g_prep();toom14_kernel<4,0,1,1,true,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,r64ga.p,r64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 161:if(check_ptr)resource14(toom14_kernel<4,0,2,1,true,false,false>,128,dev,shape,names[t]);r64g_prep();toom14_kernel<4,0,2,1,true,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,r64ga.p,r64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 162:if(check_ptr)resource14(toom14_kernel<2,0,2,1,true,false,false>,64,dev,shape,names[t]);r64g_prep();toom14_kernel<2,0,2,1,true,false,false><<<((m/32)*(n/8)+1)/2,64>>>(da.p,db.p,r64ga.p,r64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 163:if(check_ptr)resource14(toom14_kernel<8,0,2,1,true,false,false>,256,dev,shape,names[t]);r64g_prep();toom14_kernel<8,0,2,1,true,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,r64ga.p,r64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 164:if(check_ptr)resource14(toom14_kernel<4,0,1,2,true,false,false>,128,dev,shape,names[t]);r64g_prep();toom14_kernel<4,0,1,2,true,false,false><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,r64ga.p,r64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 165:if(check_ptr)resource14(toom14_kernel<4,0,2,2,true,false,false>,128,dev,shape,names[t]);r64g_prep();toom14_kernel<4,0,2,2,true,false,false><<<((m/32)*(n/16)+3)/4,128>>>(da.p,db.p,r64ga.p,r64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 166:if(check_ptr)resource14(toom14_kernel<4,0,2,1,true,true,false>,128,dev,shape,names[t]);r64g_prep();toom14_kernel<4,0,2,1,true,true,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,r64ga.p,r64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 167:if(check_ptr)resource14(toom14_kernel<4,0,2,1,true,false,true>,128,dev,shape,names[t]);r64g_prep();toom14_kernel<4,0,2,1,true,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,r64ga.p,r64gb.p,dpa.p,dpb.p,out.p,m,n,k,check_ptr);break;
                case 168:l64_0_prep();if(check_ptr){resource14(kernel15<4,64,1,1,0,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,64,1,1,0,0,false,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l64_0a.p,l64_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,64,1,1,0,0,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l64_0a.p,l64_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 169:l64_0_prep();if(check_ptr){resource14(kernel15<4,64,2,1,0,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,64,2,1,0,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l64_0a.p,l64_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,64,2,1,0,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l64_0a.p,l64_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 170:l64_0_prep();if(check_ptr){resource14(kernel15<8,64,2,1,0,0,false,false,false>,256,dev,shape,names[t]);kernel15<8,64,2,1,0,0,false,false,true><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,l64_0a.p,l64_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<8,64,2,1,0,0,false,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,l64_0a.p,l64_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 171:l80_0_prep();if(check_ptr){resource14(kernel15<4,80,2,1,0,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,80,2,1,0,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_0a.p,l80_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,2,1,0,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_0a.p,l80_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 172:l80_0_prep();if(check_ptr){resource14(kernel15<4,80,1,1,0,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,80,1,1,0,0,false,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l80_0a.p,l80_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,1,1,0,0,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l80_0a.p,l80_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 173:l64_1_prep();if(check_ptr){resource14(kernel15<4,64,1,1,1,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,64,1,1,1,0,false,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l64_1a.p,l64_1b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,64,1,1,1,0,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l64_1a.p,l64_1b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 174:l64_1_prep();if(check_ptr){resource14(kernel15<4,64,2,1,1,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,64,2,1,1,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l64_1a.p,l64_1b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,64,2,1,1,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l64_1a.p,l64_1b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 175:l80_1_prep();if(check_ptr){resource14(kernel15<4,80,2,1,1,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,80,2,1,1,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_1a.p,l80_1b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,2,1,1,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_1a.p,l80_1b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 176:l64_2_prep();if(check_ptr){resource14(kernel15<4,64,1,1,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,64,1,1,2,0,false,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,64,1,1,2,0,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 177:l64_2_prep();if(check_ptr){resource14(kernel15<4,64,2,1,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,64,2,1,2,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,64,2,1,2,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 178:l64_2_prep();if(check_ptr){resource14(kernel15<2,64,2,1,2,0,false,false,false>,64,dev,shape,names[t]);kernel15<2,64,2,1,2,0,false,false,true><<<((m/32)*(n/8)+1)/2,64>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<2,64,2,1,2,0,false,false,false><<<((m/32)*(n/8)+1)/2,64>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 179:l64_2_prep();if(check_ptr){resource14(kernel15<8,64,2,1,2,0,false,false,false>,256,dev,shape,names[t]);kernel15<8,64,2,1,2,0,false,false,true><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<8,64,2,1,2,0,false,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 180:l64_2_prep();if(check_ptr){resource14(kernel15<4,64,1,2,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,64,1,2,2,0,false,false,true><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,64,1,2,2,0,false,false,false><<<((m/16)*(n/16)+3)/4,128>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 181:l64_2_prep();if(check_ptr){resource14(kernel15<4,64,2,2,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,64,2,2,2,0,false,false,true><<<((m/32)*(n/16)+3)/4,128>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,64,2,2,2,0,false,false,false><<<((m/32)*(n/16)+3)/4,128>>>(da.p,db.p,l64_2a.p,l64_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 182:l80_2_prep();if(check_ptr){resource14(kernel15<4,80,1,1,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,80,1,1,2,0,false,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,1,1,2,0,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 183:l80_2_prep();if(check_ptr){resource14(kernel15<4,80,2,1,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,80,2,1,2,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,2,1,2,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 184:l80_2_prep();if(check_ptr){resource14(kernel15<8,80,2,1,2,0,false,false,false>,256,dev,shape,names[t]);kernel15<8,80,2,1,2,0,false,false,true><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<8,80,2,1,2,0,false,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 185:l80_2_prep();if(check_ptr){resource14(kernel15<4,80,2,1,2,1,false,false,false>,128,dev,shape,names[t]);kernel15<4,80,2,1,2,1,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,2,1,2,1,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 186:l80_2_prep();if(check_ptr){resource14(kernel15<4,80,2,1,2,2,false,false,false>,128,dev,shape,names[t]);kernel15<4,80,2,1,2,2,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,2,1,2,2,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 187:l80_2_prep();if(check_ptr){resource14(kernel15<4,80,2,1,2,0,true,false,false>,128,dev,shape,names[t]);kernel15<4,80,2,1,2,0,true,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,2,1,2,0,true,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 188:l80_2_prep();if(check_ptr){resource14(kernel15<4,80,1,1,2,0,true,false,false>,128,dev,shape,names[t]);kernel15<4,80,1,1,2,0,true,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,1,1,2,0,true,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 189:l80_2_prep();if(check_ptr){resource14(kernel15<4,80,2,1,2,0,false,true,false>,128,dev,shape,names[t]);kernel15<4,80,2,1,2,0,false,true,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,2,1,2,0,false,true,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 190:l80_2_prep();if(check_ptr){resource14(kernel15<4,80,2,1,2,0,true,true,false>,128,dev,shape,names[t]);kernel15<4,80,2,1,2,0,true,true,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,2,1,2,0,true,true,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 191:l128_0_prep();if(check_ptr){resource14(kernel15<4,128,2,1,0,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,128,2,1,0,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l128_0a.p,l128_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,128,2,1,0,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l128_0a.p,l128_0b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 192:l128_1_prep();if(check_ptr){resource14(kernel15<4,128,2,1,1,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,128,2,1,1,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l128_1a.p,l128_1b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,128,2,1,1,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l128_1a.p,l128_1b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 193:l128_2_prep();if(check_ptr){resource14(kernel15<4,128,2,1,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,128,2,1,2,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l128_2a.p,l128_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,128,2,1,2,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l128_2a.p,l128_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 194:l128_2_prep();if(check_ptr){resource14(kernel15<8,128,2,1,2,0,false,false,false>,256,dev,shape,names[t]);kernel15<8,128,2,1,2,0,false,false,true><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,l128_2a.p,l128_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<8,128,2,1,2,0,false,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,l128_2a.p,l128_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 195:l128_2_prep();if(check_ptr){resource14(kernel15<4,128,1,1,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,128,1,1,2,0,false,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l128_2a.p,l128_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,128,1,1,2,0,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l128_2a.p,l128_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 196:l0_2_prep();if(check_ptr){resource14(kernel15<4,0,2,1,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,0,2,1,2,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l0_2a.p,l0_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,0,2,1,2,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l0_2a.p,l0_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 197:l0_2_prep();if(check_ptr){resource14(kernel15<4,0,2,1,2,0,false,true,false>,128,dev,shape,names[t]);kernel15<4,0,2,1,2,0,false,true,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l0_2a.p,l0_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,0,2,1,2,0,false,true,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l0_2a.p,l0_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 198:l0_2_prep();if(check_ptr){resource14(kernel15<4,0,1,1,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,0,1,1,2,0,false,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l0_2a.p,l0_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,0,1,1,2,0,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l0_2a.p,l0_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 199:if(check_ptr){resource14(kernel15<4,80,2,1,2,0,false,false,false>,128,dev,shape,names[t]);kernel15<4,80,2,1,2,0,false,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);}kernel15<4,80,2,1,2,0,false,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,l80_2a.p,l80_2b.p,m15a.p,m15b.p,out.p,m,n,k,check_ptr);break;
                case 200:p1024_1_prep();if(check_ptr){resource14(pair16_kernel<4,1024,1,1,1,false,false>,128,dev,shape,names[t]);pair16_kernel<4,1024,1,1,1,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_1a.p,p1024_1b.p,pl1024.p,p1024_1ma.p,p1024_1mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,1024,1,1,1,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_1a.p,p1024_1b.p,pl1024.p,p1024_1ma.p,p1024_1mb.p,out.p,m,n,k,check_ptr);break;
                case 201:p1024_1_prep();if(check_ptr){resource14(pair16_kernel<4,1024,2,1,1,false,false>,128,dev,shape,names[t]);pair16_kernel<4,1024,2,1,1,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_1a.p,p1024_1b.p,pl1024.p,p1024_1ma.p,p1024_1mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,1024,2,1,1,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_1a.p,p1024_1b.p,pl1024.p,p1024_1ma.p,p1024_1mb.p,out.p,m,n,k,check_ptr);break;
                case 202:p1024_2_prep();if(check_ptr){resource14(pair16_kernel<4,1024,1,1,2,false,false>,128,dev,shape,names[t]);pair16_kernel<4,1024,1,1,2,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_2a.p,p1024_2b.p,pl1024.p,p1024_2ma.p,p1024_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,1024,1,1,2,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_2a.p,p1024_2b.p,pl1024.p,p1024_2ma.p,p1024_2mb.p,out.p,m,n,k,check_ptr);break;
                case 203:p1024_2_prep();if(check_ptr){resource14(pair16_kernel<4,1024,2,1,2,false,false>,128,dev,shape,names[t]);pair16_kernel<4,1024,2,1,2,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_2a.p,p1024_2b.p,pl1024.p,p1024_2ma.p,p1024_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,1024,2,1,2,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_2a.p,p1024_2b.p,pl1024.p,p1024_2ma.p,p1024_2mb.p,out.p,m,n,k,check_ptr);break;
                case 204:p1024_2_prep();if(check_ptr){resource14(pair16_kernel<8,1024,2,1,2,false,false>,256,dev,shape,names[t]);pair16_kernel<8,1024,2,1,2,false,true><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,p1024_2a.p,p1024_2b.p,pl1024.p,p1024_2ma.p,p1024_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<8,1024,2,1,2,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,p1024_2a.p,p1024_2b.p,pl1024.p,p1024_2ma.p,p1024_2mb.p,out.p,m,n,k,check_ptr);break;
                case 205:p1024_1_prep();if(check_ptr){resource14(pair16_kernel<4,1024,1,1,1,true,false>,128,dev,shape,names[t]);pair16_kernel<4,1024,1,1,1,true,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_1a.p,p1024_1b.p,pl1024.p,p1024_1ma.p,p1024_1mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,1024,1,1,1,true,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_1a.p,p1024_1b.p,pl1024.p,p1024_1ma.p,p1024_1mb.p,out.p,m,n,k,check_ptr);break;
                case 206:p1024_2_prep();if(check_ptr){resource14(pair16_kernel<4,1024,2,1,2,true,false>,128,dev,shape,names[t]);pair16_kernel<4,1024,2,1,2,true,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_2a.p,p1024_2b.p,pl1024.p,p1024_2ma.p,p1024_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,1024,2,1,2,true,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p1024_2a.p,p1024_2b.p,pl1024.p,p1024_2ma.p,p1024_2mb.p,out.p,m,n,k,check_ptr);break;
                case 207:p2048_1_prep();if(check_ptr){resource14(pair16_kernel<4,2048,1,1,1,false,false>,128,dev,shape,names[t]);pair16_kernel<4,2048,1,1,1,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_1a.p,p2048_1b.p,pl2048.p,p2048_1ma.p,p2048_1mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,2048,1,1,1,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_1a.p,p2048_1b.p,pl2048.p,p2048_1ma.p,p2048_1mb.p,out.p,m,n,k,check_ptr);break;
                case 208:p2048_1_prep();if(check_ptr){resource14(pair16_kernel<4,2048,2,1,1,false,false>,128,dev,shape,names[t]);pair16_kernel<4,2048,2,1,1,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_1a.p,p2048_1b.p,pl2048.p,p2048_1ma.p,p2048_1mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,2048,2,1,1,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_1a.p,p2048_1b.p,pl2048.p,p2048_1ma.p,p2048_1mb.p,out.p,m,n,k,check_ptr);break;
                case 209:p2048_2_prep();if(check_ptr){resource14(pair16_kernel<4,2048,1,1,2,false,false>,128,dev,shape,names[t]);pair16_kernel<4,2048,1,1,2,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_2a.p,p2048_2b.p,pl2048.p,p2048_2ma.p,p2048_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,2048,1,1,2,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_2a.p,p2048_2b.p,pl2048.p,p2048_2ma.p,p2048_2mb.p,out.p,m,n,k,check_ptr);break;
                case 210:p2048_2_prep();if(check_ptr){resource14(pair16_kernel<4,2048,2,1,2,false,false>,128,dev,shape,names[t]);pair16_kernel<4,2048,2,1,2,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_2a.p,p2048_2b.p,pl2048.p,p2048_2ma.p,p2048_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,2048,2,1,2,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_2a.p,p2048_2b.p,pl2048.p,p2048_2ma.p,p2048_2mb.p,out.p,m,n,k,check_ptr);break;
                case 211:p2048_2_prep();if(check_ptr){resource14(pair16_kernel<8,2048,2,1,2,false,false>,256,dev,shape,names[t]);pair16_kernel<8,2048,2,1,2,false,true><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,p2048_2a.p,p2048_2b.p,pl2048.p,p2048_2ma.p,p2048_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<8,2048,2,1,2,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,p2048_2a.p,p2048_2b.p,pl2048.p,p2048_2ma.p,p2048_2mb.p,out.p,m,n,k,check_ptr);break;
                case 212:p2048_1_prep();if(check_ptr){resource14(pair16_kernel<4,2048,1,1,1,true,false>,128,dev,shape,names[t]);pair16_kernel<4,2048,1,1,1,true,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_1a.p,p2048_1b.p,pl2048.p,p2048_1ma.p,p2048_1mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,2048,1,1,1,true,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_1a.p,p2048_1b.p,pl2048.p,p2048_1ma.p,p2048_1mb.p,out.p,m,n,k,check_ptr);break;
                case 213:p2048_2_prep();if(check_ptr){resource14(pair16_kernel<4,2048,2,1,2,true,false>,128,dev,shape,names[t]);pair16_kernel<4,2048,2,1,2,true,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_2a.p,p2048_2b.p,pl2048.p,p2048_2ma.p,p2048_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,2048,2,1,2,true,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p2048_2a.p,p2048_2b.p,pl2048.p,p2048_2ma.p,p2048_2mb.p,out.p,m,n,k,check_ptr);break;
                case 214:p4096_1_prep();if(check_ptr){resource14(pair16_kernel<4,4096,1,1,1,false,false>,128,dev,shape,names[t]);pair16_kernel<4,4096,1,1,1,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_1a.p,p4096_1b.p,pl4096.p,p4096_1ma.p,p4096_1mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,4096,1,1,1,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_1a.p,p4096_1b.p,pl4096.p,p4096_1ma.p,p4096_1mb.p,out.p,m,n,k,check_ptr);break;
                case 215:p4096_1_prep();if(check_ptr){resource14(pair16_kernel<4,4096,2,1,1,false,false>,128,dev,shape,names[t]);pair16_kernel<4,4096,2,1,1,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_1a.p,p4096_1b.p,pl4096.p,p4096_1ma.p,p4096_1mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,4096,2,1,1,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_1a.p,p4096_1b.p,pl4096.p,p4096_1ma.p,p4096_1mb.p,out.p,m,n,k,check_ptr);break;
                case 216:p4096_2_prep();if(check_ptr){resource14(pair16_kernel<4,4096,1,1,2,false,false>,128,dev,shape,names[t]);pair16_kernel<4,4096,1,1,2,false,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_2a.p,p4096_2b.p,pl4096.p,p4096_2ma.p,p4096_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,4096,1,1,2,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_2a.p,p4096_2b.p,pl4096.p,p4096_2ma.p,p4096_2mb.p,out.p,m,n,k,check_ptr);break;
                case 217:p4096_2_prep();if(check_ptr){resource14(pair16_kernel<4,4096,2,1,2,false,false>,128,dev,shape,names[t]);pair16_kernel<4,4096,2,1,2,false,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_2a.p,p4096_2b.p,pl4096.p,p4096_2ma.p,p4096_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,4096,2,1,2,false,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_2a.p,p4096_2b.p,pl4096.p,p4096_2ma.p,p4096_2mb.p,out.p,m,n,k,check_ptr);break;
                case 218:p4096_2_prep();if(check_ptr){resource14(pair16_kernel<8,4096,2,1,2,false,false>,256,dev,shape,names[t]);pair16_kernel<8,4096,2,1,2,false,true><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,p4096_2a.p,p4096_2b.p,pl4096.p,p4096_2ma.p,p4096_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<8,4096,2,1,2,false,false><<<((m/32)*(n/8)+7)/8,256>>>(da.p,db.p,p4096_2a.p,p4096_2b.p,pl4096.p,p4096_2ma.p,p4096_2mb.p,out.p,m,n,k,check_ptr);break;
                case 219:p4096_1_prep();if(check_ptr){resource14(pair16_kernel<4,4096,1,1,1,true,false>,128,dev,shape,names[t]);pair16_kernel<4,4096,1,1,1,true,true><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_1a.p,p4096_1b.p,pl4096.p,p4096_1ma.p,p4096_1mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,4096,1,1,1,true,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_1a.p,p4096_1b.p,pl4096.p,p4096_1ma.p,p4096_1mb.p,out.p,m,n,k,check_ptr);break;
                case 220:p4096_2_prep();if(check_ptr){resource14(pair16_kernel<4,4096,2,1,2,true,false>,128,dev,shape,names[t]);pair16_kernel<4,4096,2,1,2,true,true><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_2a.p,p4096_2b.p,pl4096.p,p4096_2ma.p,p4096_2mb.p,out.p,m,n,k,check_ptr);}pair16_kernel<4,4096,2,1,2,true,false><<<((m/32)*(n/8)+3)/4,128>>>(da.p,db.p,p4096_2a.p,p4096_2b.p,pl4096.p,p4096_2ma.p,p4096_2mb.p,out.p,m,n,k,check_ptr);break;
            }
            ck(cudaGetLastError());
        };
        unsigned long long cr[3]={};
        if(t>=62){ck(cudaMemset(crstats.p,0,3*sizeof(unsigned long long)));check_ptr=crstats.p;}
        launch();ck(cudaDeviceSynchronize());ck(cudaMemcpy(got.data(),out.p,got.size()*4,cudaMemcpyDeviceToHost));
        if(t>=62){
            ck(cudaMemcpy(cr,crstats.p,sizeof(cr),cudaMemcpyDeviceToHost));check_ptr=nullptr;
            std::printf("[%s] device=%d shape=%s backend=%s checked=%llu mismatch=%llu max_est_error=%llu status=%s\n",t>=200?"PAIR16_RAW_GATE":t>=168?"LAYOUT15_RAW_GATE":t>=138?"TOOM14_RAW_GATE":t>=113?"PIPE13_RAW_GATE":t>=96?"FUSED_RAW_GATE":t>=82?"ADJ_RAW_GATE":t>=75?"SPARSE_RAW_GATE":"CRT_RAW_GATE",dev,shape,names[t],cr[1],cr[0],cr[2],cr[0]?"FAIL":"PASS");
        }
        size_t bad=compare(got,ref,names[t],dev,k,n);
        size_t tb=key&&want?tickets(got,*key,*want,m,n):0;
        bool exact=t>=2;
        bool candidate=t==13||(t>=33&&t<=37&&t!=35)||t==44||t==45||(t>=52&&t<=57)||(t>=66&&t<=74)||(t>=78&&t<138&&!(t==96||t==97||t==98||t==99||t==100||t==101||t==102||t==103||t==104||t==105||t==113||t==114||t==115||t==116||t==117||t==118||t==119||t==120||t==121||t==122||t==123||t==124||t==125));
        bool required=(exact&&!candidate)||(!exact&&major==12);
        if(candidate&&t>=33&&rbad)eligible[t]=false;
        if(bad||tb||cr[0]){eligible[t]=false;if(required)res.ok=false;}
        double speed=0;
        bool time_this=bench&&(t>=168||t==139||t==141||t==143||t==149||t==150||t==154||t==158||t==159||t==161||t==163||t==166||t==113||t==114||t==115||t==116||t==117||t==118||t==119||t==123||t==127||t==74||t==71||t==72||t==73||t==76||t==87||t==86||t==89||t==83||t==97||t==0||t==1||t==2||t==7||t==14||t==15||t==33||t==34||t==35||t==40||t==42||t==49||t==51||t==53||t==56||t==61||t==65||t==66||t==68||t==70);
        if(time_this){
            auto timed=[&](int reps){
                ck(cudaEventRecord(timer.a));for(int i=0;i<reps;++i)launch();
                ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
                float ms=0;ck(cudaEventElapsedTime(&ms,timer.a,timer.b));return ms/reps;
            };
            for(int i=0;i<4;++i)launch();ck(cudaDeviceSynchronize());
            float cal=timed(4);int reps=std::max(4,std::min(1000,int(60.0f/std::max(cal,0.0001f))));
            float ts[3]={timed(reps),timed(reps),timed(reps)};std::sort(ts,ts+3);
            speed=double(m)*n*k/(double(ts[1])*1e9);
            std::printf("[FAST_TIMING] device=%d shape=%s backend=%s reps=%d min_ms=%.6f median_ms=%.6f max_ms=%.6f\n",dev,shape,names[t],reps,ts[0],ts[1],ts[2]);
            if(!exact&&(!bad||major==8))res.best_native=std::max(res.best_native,speed);
            // The unproven FP16 hardware candidate is reported but excluded from the exact performance gate.
            if(exact&&!candidate&&(t<22||t==25||t==32||t==42||t==51||t==61||t==65||t==76||t==97||t==102||t==103||t==115||t==117||t==118||t==119||t==122||t==123||t==124||t==125||t==139||t==141||t==142||t==143||t==144||t==145||t==146||t==147||t==148||t==149||t==150||t==151||t==152||t==153||t==154||t==155||t==156||t==157||t==158||t==159||t==160||t==161||t==162||t==163||t==164||t==165||t==166||t==167||t==168||t==169||t==170||t==171||t==172||t==173||t==174||t==175||t==176||t==177||t==178||t==179||t==180||t==181||t==182||t==183||t==184||t==185||t==186||t==187||t==188||t==189||t==190||t==191||t==192||t==193||t==194||t==195||t==196||t==197||t==198||t>=200)&&eligible[t]&&!bad&&!tb)res.best_exact=std::max(res.best_exact,speed);
            if((t==34||t==37||t==45||t==56||t==57||t==79||t==81||t==107||t==109||t==112||t==135||t==136||t==137)&&eligible[t]&&!bad&&!tb&&!rbad)res.best_candidate_e2e=std::max(res.best_candidate_e2e,speed);
            if(exact&&eligible[t]&&!bad&&!tb&&!candidate)res.best_kernel=std::max(res.best_kernel,speed);
            if((t==68||t==70||t==71||t==74||t==83||t==88||t==89||t==92||t==127||t==128||t==131||t==132||t==133||t==134)&&eligible[t]&&!bad&&!tb&&!cr[0])res.best_crt_candidate=std::max(res.best_crt_candidate,speed);
        }
        std::printf("[FAST] device=%d shape=%s backend=%s M=%d N=%d K=%d match=%zu/%zu mismatch=%zu tickets_bad=%zu tickets_checked=%d TMAC_s=%.6f status=%s\n",
          dev,shape,names[t],m,n,k,got.size()-bad,got.size(),bad,tb,key&&want?80:0,speed,(bad||tb||cr[0])?(required?"FAIL":"DIAGNOSTIC_MISMATCH"):(candidate?"CANDIDATE_PASS":"PASS"));
    }
    if(bench&&res.best_native>0){
        double ratio=res.best_exact/res.best_native;
        std::printf("[TARGET] device=%d shape=%s exact_TMAC_s=%.6f native_TMAC_s=%.6f ratio=%.6f goal=0.80 status=%s\n",
          dev,shape,res.best_exact,res.best_native,ratio,ratio>=0.8?"MET":"NOT_MET");
    }
    if(bench&&res.best_native>0)std::printf("[CANDIDATE_TARGET] device=%d shape=%s FP16_E2E_TMAC_s=%.6f ratio=%.6f (not mandatory exact gate)\n",dev,shape,res.best_candidate_e2e,res.best_candidate_e2e/res.best_native);
    if(bench&&res.best_native>0)std::printf("[KERNEL_TARGET] device=%d shape=%s best_exact_kernel_TMAC_s=%.6f ratio=%.6f (prep may be excluded)\n",dev,shape,res.best_kernel,res.best_kernel/res.best_native);
    if(bench&&res.best_native>0)std::printf("[CRT_CANDIDATE_TARGET] device=%d shape=%s E2E_TMAC_s=%.6f ratio=%.6f (uncertified approximate high bits)\n",dev,shape,res.best_crt_candidate,res.best_crt_candidate/res.best_native);
    if(bench&&(std::string(shape)=="scale16x"||std::string(shape)=="wide_independent4096"||std::string(shape)=="independent4096_perf")){
        Buffer<int64_t> ro(size_t(m)*n);
        auto raw_run=[&](){
            raw16_kernel<4,64,1,1,1,0,false,false,false><<<((m/16)*(n/8)+3)/4,128>>>(da.p,db.p,l64_1a.p,l64_1b.p,m15a.p,m15b.p,ro.p,m,n,k,nullptr);
            ck(cudaGetLastError());
        };
        raw_run();ck(cudaDeviceSynchronize());
        std::vector<int64_t> rv(size_t(m)*n);ck(cudaMemcpy(rv.data(),ro.p,rv.size()*8,cudaMemcpyDeviceToHost));
        size_t bad=0,checked=0;
        for(size_t id=0;id<rv.size();id+=std::max(size_t(1),rv.size()/256)){
            int r=int(id/n),c=int(id%n);int64_t v=0;
            for(int s=0;s<k;s+=32)v+=fixed_dot32(a.data()+size_t(r)*k+s,b.data()+size_t(c)*k+s);
            bad+=v!=rv[id];++checked;
        }
        ck(cudaEventRecord(timer.a));for(int i=0;i<50;++i)raw_run();ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
        float ms=0;ck(cudaEventElapsedTime(&ms,timer.a,timer.b));ms/=50;
        std::printf("[RAW_ONLY16] device=%d shape=%s backend=TOOM64_SLAB_16x8 checked=%zu mismatch=%zu ms=%.6f TMAC_s=%.6f (no replay or encoding; diagnostic only)\n",dev,shape,checked,bad,ms,double(m)*n*k/(double(ms)*1e9));
        if(bad)res.ok=false;
    }
    return res;
}

static bool native_cross16(int dev,const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const std::vector<uint32_t>& ref,
 int m,int n,int k,const char* shape,const std::vector<uint8_t>* key=nullptr,const std::vector<uint8_t>* want=nullptr){
    Buffer<uint8_t> da(a.size()),db(b.size());Buffer<uint32_t> out(ref.size());
    ck(cudaMemcpy(da.p,a.data(),a.size(),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(db.p,b.data(),b.size(),cudaMemcpyHostToDevice));
    native_kernel<<<(m/16)*(n/8),32>>>(da.p,db.p,out.p,m,n,k,k);
    ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    std::vector<uint32_t> got(ref.size());ck(cudaMemcpy(got.data(),out.p,got.size()*4,cudaMemcpyDeviceToHost));
    size_t bad=compare(got,ref,"NATIVE_FP8_CROSS",dev,k,n),tb=key&&want?tickets(got,*key,*want,m,n):0;
    std::printf("[CROSS16] device=%d shape=%s match=%zu/%zu mismatch=%zu tickets_bad=%zu tickets_checked=%d status=%s\n",dev,shape,got.size()-bad,got.size(),bad,tb,key&&want?80:0,(bad||tb)?"FAIL":"PASS");
    return !bad&&!tb;
}

#include "../v4bridge/gpu_replay.cuh"
#ifdef PEARL_SCAN21
#include "../../kernels/ada_v4_scan.cuh"
#endif


#ifdef PEARL_SCAN21
static int noise_loop25(int dev){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    const int maxm=2560,n=4096;bool native=prop.major==12;
    Buffer<uint8_t> a(maxm*32),b(n*32),ad(maxm*32*5),bd(n*32*5),lut(256*5);
    Buffer<Meta15> am(maxm),bm(n);Buffer<uint32_t> out(size_t(maxm)*n);
    auto table=toom_table14<64>();ck(cudaMemcpy(lut.p,table.data(),table.size(),cudaMemcpyHostToDevice));
    std::vector<uint8_t> ea(maxm*32),fb(n*32),last_f;
    std::vector<uint32_t> host(size_t(maxm)*n);
    for(;;){
        uint32_t m=0;if(std::fread(&m,4,1,stdin)!=1){if(std::feof(stdin))return 0;throw std::runtime_error("noise header");}
        if(!m)return 0;
        if(m>uint32_t(maxm)||m%16)throw std::runtime_error("noise shape");
        if(std::fread(ea.data(),1,m*32,stdin)!=m*32||std::fread(fb.data(),1,n*32,stdin)!=n*32)throw std::runtime_error("noise input truncated");
        ck(cudaMemcpy(a.p,ea.data(),m*32,cudaMemcpyHostToDevice));
        bool cached=last_f==fb;
        if(!cached){ck(cudaMemcpy(b.p,fb.data(),n*32,cudaMemcpyHostToDevice));last_f=fb;}
        if(native){
            native_kernel<<<(m/16)*(n/8),32>>>(a.p,b.p,out.p,m,n,32,32);
        }else{
            encode15<5,2,16><<<(m*32+127)/128,128>>>(a.p,lut.p,ad.p,am.p,m,32);
            if(!cached)encode15<5,2,8><<<(n*32+127)/128,128>>>(b.p,lut.p,bd.p,bm.p,n,32);
            kernel15<4,64,1,1,2,0,true,true,false><<<((m/16)*(n/8)+3)/4,128>>>(a.p,b.p,ad.p,bd.p,am.p,bm.p,out.p,m,n,32,nullptr);
        }
        ck(cudaGetLastError());ck(cudaMemcpy(host.data(),out.p,size_t(m)*n*4,cudaMemcpyDeviceToHost));
        // Deterministic exact reference spot check on each noise matrix.
        for(int i=0;i<64;++i){size_t z=size_t(i)*(size_t(m)*n-1)/63;uint32_t ref=dot(ea.data()+z/n*32,fb.data()+z%n*32,32),got=host[z];if((got&0x7fffffffu)==0)got=0;if(got!=ref)throw std::runtime_error("GPU noise exact sample mismatch");}
        if(std::fwrite(host.data(),4,size_t(m)*n,stdout)!=size_t(m)*n||std::fflush(stdout))throw std::runtime_error("noise output failed");
        std::fprintf(stderr,"[NOISE25_GPU] device=%d rows=%u cols=%d cached_F=%d exact_samples=64 PASS\n",dev,m,n,int(cached));
    }
}
__host__ __device__ inline uint8_t encode_fp8_host26(uint32_t u){
    uint32_t bits=u&0x7fffffffu,sign=(u>>24)&128;int e=int(bits>>23)-127;uint32_t mag;
    if(e< -6){
#ifdef __CUDA_ARCH__
        mag=__float2uint_rn(__uint_as_float(bits)*512.0f);
#else
        float v;std::memcpy(&v,&bits,4);mag=uint32_t(std::nearbyint(v*512.0f));
#endif
    }else{
        uint32_t exp=e+7,mant=(bits&0x7fffff)>>20,rem=bits&0xfffff;
        if(rem>0x80000u||(rem==0x80000u&&(mant&1))){if(++mant==8){mant=0;++exp;}}
        mag=(exp>15||(exp==15&&mant>=7))?126:((exp<<3)|mant);
    }return uint8_t(sign|mag);
}
__global__ void quant26(const uint8_t* raw,const uint32_t* row,const uint32_t* noise,uint8_t* out,int m,int n){
    size_t g=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(g>=size_t(m)*n/4)return;
    size_t i=g*4,r=i/n;float a=__uint_as_float(row[r*3]),b=__uint_as_float(row[r*3+1]);uint32_t meta=row[r*3+2];
    float z[4];uint8_t q[4];
#pragma unroll
    for(int j=0;j<4;++j){z[j]=__fmaf_rn(b,__uint_as_float(noise[i+j]),__fmul_rn(a,float(int8_t(raw[i+j]))));q[j]=encode_fp8_host26(__float_as_uint(z[j]));}
    bool coin=((__float_as_uint(z[0])>>8)&127)<112;
#pragma unroll
    for(int j=0;j<4;++j)out[i+j]=(coin&&(q[j]&127)<(meta&255))?uint8_t((q[j]&128)|((meta>>8)<<3)|(q[j]&7)|1):q[j];
}
__global__ void quant_samples27(const uint8_t* q,uint8_t* samples,size_t cells){
    int i=threadIdx.x;if(i<64){size_t at=(size_t(i/4)*(cells/4-1)/15)*4+i%4;samples[i]=q[at];}
}
static int gpu_loop26(int dev){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    const int maxm=10240,n=4096;bool native=prop.major==12;
    Buffer<uint8_t> a(maxm*32),b(n*32),ad(maxm*32*5),bd(n*32*5),lut(256*5);
    Buffer<uint8_t> raw(size_t(maxm)*n),quant(size_t(maxm)*n);Buffer<uint32_t> rows(size_t(maxm)*3);
    Buffer<Meta15> am(maxm),bm(n);Buffer<uint32_t> out(size_t(maxm)*n);
    auto table=toom_table14<64>();ck(cudaMemcpy(lut.p,table.data(),table.size(),cudaMemcpyHostToDevice));
    std::vector<uint8_t> ea(maxm*32),fb(n*32),last_f;
    std::vector<uint8_t> hr(size_t(maxm)*n),hq(size_t(maxm)*n);std::vector<uint32_t> meta(size_t(maxm)*3);
    std::string mode="AUTO";char cmd[32768];
    std::map<unsigned,ResidentJob27> jobs;
    std::shared_ptr<Buffer<uint8_t>> current_b;
    Buffer<uint8_t> qsample(64);
    std::fprintf(stderr,"[GPU_CONTEXT26] device=%d single_context=1\n",dev);
    while(std::fgets(cmd,sizeof(cmd),stdin)){
        std::string line(cmd);while(!line.empty()&&(line.back()=='\n'||line.back()=='\r'))line.pop_back();
        if(line=="STOP")return 0;
        if(line.rfind("F ",0)==0){
            unsigned seq=std::stoul(line.substr(2));auto& j=jobs.at(seq);
            if(!j.a||!current_b)throw std::runtime_error("job operands missing");
            j.b=current_b;std::fputc(0xa7,stdout);continue;
        }
        if(line.rfind("B ",0)==0){
            unsigned count=std::stoul(line.substr(2));if(!count||count>8)throw std::runtime_error("bad batch count");
            std::vector<std::pair<unsigned,std::string>> batch;
            for(unsigned i=0;i<count;++i){
                if(!std::fgets(cmd,sizeof(cmd),stdin))throw std::runtime_error("truncated scan batch");
                std::string arg(cmd);while(!arg.empty()&&(arg.back()=='\n'||arg.back()=='\r'))arg.pop_back();
                auto sep=arg.find(' ');if(sep==std::string::npos)throw std::runtime_error("batch frame");
                batch.emplace_back(std::stoul(arg.substr(0,sep)),arg.substr(sep+1));
            }
            std::printf("[GPU_BATCH28] device=%d independent_jobs=%u\n",dev,count);
            if(mode=="AUTO"){
                if(batch.size()!=1)throw std::runtime_error("calibration batch size");
                auto& item=batch[0];int rc=production_scan21(item.second,false,item.second,dev,mode,&jobs.at(item.first));if(rc)return rc;
                std::ifstream in(item.second+"/worker-stats.txt");if(!(in>>mode))throw std::runtime_error("worker stats missing");
            }else{
                int rc=queue_batch28(batch,jobs,dev,mode);if(rc)return rc;
            }
            for(auto& item:batch)jobs.erase(item.first);
            std::printf("[GPU_DONE25] %s\n",mode.c_str());continue;
        }
        unsigned m=0,seq=0,cal=0;
        if(std::sscanf(line.c_str(),"Q %u %u %u",&m,&seq,&cal)!=3)throw std::runtime_error("bad GPU27 command");
        size_t cells=size_t(m)*n;
        if(!m||m>uint32_t(maxm)||m%16)throw std::runtime_error("noise shape");
        if(std::fread(ea.data(),1,m*32,stdin)!=m*32||std::fread(fb.data(),1,n*32,stdin)!=n*32)throw std::runtime_error("noise input truncated");
        if(std::fread(hr.data(),1,cells,stdin)!=cells||std::fread(meta.data(),4,m*3,stdin)!=m*3)throw std::runtime_error("quant input truncated");
        ck(cudaMemcpy(raw.p,hr.data(),cells,cudaMemcpyHostToDevice));ck(cudaMemcpy(rows.p,meta.data(),m*12,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(a.p,ea.data(),m*32,cudaMemcpyHostToDevice));
        bool cached=last_f==fb;
        if(!cached){ck(cudaMemcpy(b.p,fb.data(),n*32,cudaMemcpyHostToDevice));last_f=fb;}
        if(native){
            native_kernel<<<(m/16)*(n/8),32>>>(a.p,b.p,out.p,m,n,32,32);
        }else{
            encode15<5,2,16><<<(m*32+127)/128,128>>>(a.p,lut.p,ad.p,am.p,m,32);
            if(!cached)encode15<5,2,8><<<(n*32+127)/128,128>>>(b.p,lut.p,bd.p,bm.p,n,32);
            kernel15<4,64,1,1,2,0,true,true,false><<<((m/16)*(n/8)+3)/4,128>>>(a.p,b.p,ad.p,bd.p,am.p,bm.p,out.p,m,n,32,nullptr);
        }
        ck(cudaGetLastError());quant26<<<(cells/4+255)/256,256>>>(raw.p,rows.p,out.p,quant.p,m,n);ck(cudaGetLastError());
        auto store=std::make_shared<Buffer<uint8_t>>(cells);
        ck(cudaMemcpyAsync(store->p,quant.p,cells,cudaMemcpyDeviceToDevice));
        quant_samples27<<<1,64>>>(store->p,qsample.p,cells);ck(cudaGetLastError());
        uint8_t check[64];ck(cudaMemcpy(check,qsample.p,64,cudaMemcpyDeviceToHost));
        if(cal)ck(cudaMemcpy(hq.data(),store->p,cells,cudaMemcpyDeviceToHost));
        if(m==1600){if(jobs.count(seq))throw std::runtime_error("duplicate A");jobs[seq].a=store;}
        else if(m==10240){current_b=store;}
        else throw std::runtime_error("unexpected operand size");
        // Check 64 cells against independent scalar exact noise and host FP8 rounding.
        for(int z=0;z<16;++z){
            size_t i=(size_t(z)*(cells/4-1)/15)*4,r=i/n;float av,bv;std::memcpy(&av,&meta[r*3],4);std::memcpy(&bv,&meta[r*3+1],4);
            float f[4];for(int j=0;j<4;++j){uint32_t u=dot(ea.data()+r*32,fb.data()+((i+j)%n)*32,32);float v;std::memcpy(&v,&u,4);f[j]=std::fma(bv,v,av*float(int8_t(hr[i+j])));}
            uint32_t cb;std::memcpy(&cb,&f[0],4);bool coin=((cb>>8)&127)<112;
            for(int j=0;j<4;++j){uint32_t u;std::memcpy(&u,&f[j],4);uint8_t q=encode_fp8_host26(u);uint32_t mt=meta[r*3+2];
                uint8_t want=(coin&&(q&127)<(mt&255))?uint8_t((q&128)|((mt>>8)<<3)|(q&7)|1):q;
                if(want!=check[z*4+j])throw std::runtime_error("GPU quant26 exact sample mismatch");}
        }
        if(cal){if(std::fwrite(hq.data(),1,cells,stdout)!=cells)throw std::runtime_error("quant calibration output failed");}else if(std::fputc(0xa7,stdout)==EOF)throw std::runtime_error("quant ack failed");if(std::fflush(stdout))throw std::runtime_error("quant flush failed");
        std::fprintf(stderr,"[QUANT26_GPU] device=%d rows=%u cols=%d cached_F=%d exact_cells=64 PASS\n",dev,m,n,int(cached));
    }return 0;
}

#endif

int main(int argc,char** argv){
 std::setvbuf(stdout,nullptr,_IONBF,0);std::setvbuf(stderr,nullptr,_IONBF,0);
 try{
#ifdef PEARL_SCAN21
    if(argc==3&&std::string(argv[1])=="--gpu-loop26")return gpu_loop26(std::stoi(argv[2]));
    if(argc==3&&std::string(argv[1])=="--noise-loop25")return noise_loop25(std::stoi(argv[2]));
    if(argc==3&&std::string(argv[1])=="--scan-loop25"){
        int dev=std::stoi(argv[2]);std::string dir,mode="AUTO";
        while(std::getline(std::cin,dir)&&!dir.empty()){
            int rc=production_scan21(dir,false,dir,dev,mode);
            if(rc)return rc;
            std::ifstream in(dir+"/worker-stats.txt");if(!(in>>mode))throw std::runtime_error("worker stats missing");
            std::printf("[GPU_DONE25] %s\n",mode.c_str());
        }
        return 0;
    }
    if(argc==2&&std::string(argv[1])=="--list-gpus"){int dc=0;ck(cudaGetDeviceCount(&dc));for(int i=0;i<dc;++i){cudaDeviceProp d{};ck(cudaGetDeviceProperties(&d,i));if((d.major==8&&d.minor==9)||(d.major==12&&d.minor==0))std::printf("GPU23 ordinal=%d name=%s sm=%d%d\n",i,d.name,d.major,d.minor);}return 0;}
    if(argc==6&&std::string(argv[1])=="--scan-worker")return production_scan21(argv[2],false,argv[3],std::stoi(argv[4]),argv[5]);
    if(argc==4&&std::string(argv[1])=="--scan")return production_scan21(argv[2],false,argv[3]);
    if(argc==3&&std::string(argv[1])=="--scan-cpu")return production_scan21(argv[2],true,"");
#endif
    if((argc==3||argc==4)&&std::string(argv[1])=="--v4-jobs")return v4_bench(argv[2],false,argc==4?argv[3]:argv[2]);
    if(argc==3&&std::string(argv[1])=="--v4-cpu")return v4_bench(argv[2],true);
    bool cpu_only=false,legacy=false;std::string dir="testdata/fp8";
    for(int i=1;i<argc;++i){std::string arg=argv[i];if(arg=="--cpu-only")cpu_only=true;else if(arg=="--legacy")legacy=true;else if(arg=="--fixture"&&i+1<argc)dir=argv[++i];else throw std::runtime_error("usage: fp8-probe [--cpu-only] [--legacy] [--fixture DIR]");}
    constexpr int M=160,N=256,K=1024;
    auto a=read(dir+"/a.bin",M*K),b=read(dir+"/b.bin",N*K),key=read(dir+"/jkey.bin",32),want=read(dir+"/tickets.bin",80*32);
    for(auto* v:{&a,&b})for(uint8_t x:*v)if((x&127)==127)throw std::runtime_error("nonfinite FP8 input");
    std::printf("[VERSION] alpha=0.16 scope=offline-only fixture=1dd75a52 M=%d N=%d K=%d\n",M,N,K);
    const int ks[]={32,128,1024}; std::vector<uint32_t> ref[3];
    for(int z=0;z<3;++z){
        int k=ks[z];ref[z].resize(M*N);auto t=std::chrono::steady_clock::now();
        for(int r=0;r<M;++r)for(int c=0;c<N;++c)ref[z][r*N+c]=dot(a.data()+r*K,b.data()+c*K,k);
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        std::printf("[CPU] K=%d cells=%d ms=%.3f\n",k,M*N,ms);
    }
    size_t tb=tickets(ref[2],key,want,M,N);
    std::printf("[GATE] CPU_B200 fixture_tickets=%zu/80 %s\n",80-tb,tb?"FAIL":"PASS");
    if(tb)return 2;
    // Independent algebraic replay vs the original per-product reference.
    size_t split_bad=0;
    for(int z=0;z<3;++z)for(int r=0;r<M;++r)for(int c=0;c<N;++c)
        split_bad+=split_dot_cpu(a.data()+r*K,b.data()+c*K,ks[z])!=ref[z][r*N+c];
    std::printf("[GATE] CPU_SPLIT_FIXTURE match=%zu/%d %s\n",size_t(3*M*N)-split_bad,3*M*N,split_bad?"FAIL":"PASS");
    if(split_bad)return 4;
    // Deterministic adversarial finite codes: include signed zero, subnormals,
    // cancellation, and the full exponent range; zero carry-in.
    uint32_t rng=0xa31f7d29u;
    auto next=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;uint8_t x=uint8_t(rng);return uint8_t((x&127)==127?x^1:x);};
    constexpr int SM=32,SN=32,SK=1024;
    std::vector<uint8_t> sa(SM*SK),sb(SN*SK);
    for(auto& x:sa)x=next();for(auto& x:sb)x=next();
    for(int i=0;i<SK;++i){sa[i]=0x80;sa[SK+i]=0x01;sa[2*SK+i]=0x7e;sb[i]=(i&1)?0xfe:0x7e;sb[SK+i]=0x01;}
    std::vector<uint32_t> sr(SM*SN);
    size_t stress_bad=0;
    for(int r=0;r<SM;++r)for(int c=0;c<SN;++c){
        sr[r*SN+c]=dot(sa.data()+r*SK,sb.data()+c*SK,SK);
        stress_bad+=split_dot_cpu(sa.data()+r*SK,sb.data()+c*SK,SK)!=sr[r*SN+c];
    }
    std::printf("[GATE] CPU_SPLIT_STRESS match=%zu/%d %s\n",sr.size()-stress_bad,SM*SN,stress_bad?"FAIL":"PASS");
    if(stress_bad)return 4;
    bool six_ok=check6_cpu(sa,sb,SM,SN,SK);
    std::printf("[GATE] CPU_RADIX64_SIX_RAW groups=%d %s\n",SM*SN*(SK/32),six_ok?"PASS":"FAIL");
    if(!six_ok)return 4;
    bool limb_ok=check512();size_t raw_bad=0;
    for(int z=0;z<3;++z)for(int r=0;r<M;++r)for(int c=0;c<N;++c)raw_bad+=fast_raw_cpu(a.data()+r*K,b.data()+c*K,ks[z])!=ref[z][r*N+c];
    constexpr int LK=4096,UM=32,UN=64;
    std::vector<uint8_t> ua(UM*LK),ub(UN*LK);
    for(auto& x:ua)x=next();for(auto& x:ub)x=next();
    // Full-range, independent, and intentionally extreme rows.
    for(int i=0;i<LK;++i){ua[i]=0x7e;ub[i]=0x7e;ub[LK+i]=(i&1)?0xfe:0x7e;ua[LK+i]=0x01;}
    std::vector<uint32_t> ur(UM*UN);
    size_t long_bad=0;
    for(int r=0;r<UM;++r)for(int c=0;c<UN;++c){
        ur[r*UN+c]=dot(ua.data()+r*LK,ub.data()+c*LK,LK);
        long_bad+=fast_raw_cpu(ua.data()+r*LK,ub.data()+c*LK,LK)!=ur[r*UN+c];
    }
    std::printf("[GATE] CPU_RADIX512_ALL_FINITE_PAIRS %s\n",limb_ok?"PASS":"FAIL");
    std::printf("[GATE] CPU_FAST_RAW_FIXTURE match=%zu/%d %s\n",size_t(3*M*N)-raw_bad,3*M*N,raw_bad?"FAIL":"PASS");
    std::printf("[GATE] CPU_FAST_RAW_UNIQUE_K4096 match=%zu/%d %s\n",ur.size()-long_bad,UM*UN,long_bad?"FAIL":"PASS");
    size_t packed_bad=0;
    for(int z=0;z<3;++z)for(int r=0;r<M;++r)for(int c=0;c<N;++c)
        packed_bad+=packed_dot_cpu(a.data()+r*K,b.data()+c*K,ks[z])!=ref[z][r*N+c];
    size_t packed_long_bad=0;
    for(int r=0;r<UM;++r)for(int c=0;c<UN;++c)
        packed_long_bad+=packed_dot_cpu(ua.data()+r*LK,ub.data()+c*LK,LK)!=ur[r*UN+c];
    std::printf("[GATE] CPU_PACKED_FIXTURE match=%zu/%d %s\n",size_t(3*M*N)-packed_bad,3*M*N,packed_bad?"FAIL":"PASS");
    std::printf("[GATE] CPU_PACKED_UNIQUE_K4096 match=%zu/%d %s\n",ur.size()-packed_long_bad,UM*UN,packed_long_bad?"FAIL":"PASS");
    auto qc=check_planes(a,b,ref[2],M,N,K);
    auto qs=check_planes(sa,sb,sr,SM,SN,SK);
    auto ql=check_planes(ua,ub,ur,UM,UN,LK);
    for(int i=0;i<3;++i){
        const PlaneCheck& q=i==0?qc:i==1?qs:ql;
        std::printf("[PLANE_GATE] shape=%s mismatch=%zu groups=%llu candidate_terms=%llu candidate_pct=%.6f zero_candidate_groups_pct=%.6f %s\n",
            i==0?"fixture1024":i==1?"stress1024":"unique4096",q.bad,
            (unsigned long long)q.groups,(unsigned long long)q.candidates,
            100.0*q.candidates/(32.0*q.groups),100.0*q.zero_corr/q.groups,q.bad?"FAIL":"PASS");
    }
    bool adapt_ok=adaptive_cpu_check(a,b,ref[2],M,N,K,"fixture1024");
    adapt_ok=adaptive_cpu_check(sa,sb,sr,SM,SN,SK,"stress1024")&&adapt_ok;
    adapt_ok=adaptive_cpu_check(ua,ub,ur,UM,UN,LK,"unique4096")&&adapt_ok;
    bool factor_ok=check_factor(a,b,ref[2],M,N,K,"fixture1024");
    factor_ok=check_factor(sa,sb,sr,SM,SN,SK,"stress1024")&&factor_ok;
    factor_ok=check_factor(ua,ub,ur,UM,UN,LK,"unique4096")&&factor_ok;
    // Independently sample the empirical fixture byte distribution, no repeated
    // rows, four times the K length. This is NOT a new protocol-generated job.
    constexpr int IM=128,IND_N=256,IK=4096;
    std::vector<uint8_t> ia(IM*IK),ib(IND_N*IK);
    auto rnd_index=[&](size_t n){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return size_t(rng)%n;};
    for(auto& x:ia)x=a[rnd_index(a.size())];for(auto& x:ib)x=b[rnd_index(b.size())];
    std::vector<uint32_t> ir(IM*IND_N);
    for(int r=0;r<IM;++r)for(int c=0;c<IND_N;++c)ir[r*IND_N+c]=dot(ia.data()+r*IK,ib.data()+c*IK,IK);
    factor_ok=check_factor(ia,ib,ir,IM,IND_N,IK,"independent4096")&&factor_ok;
    bool crt_ok=crt_cpu_gate(a,b,ref[2],M,N,K,"fixture1024");
    crt_ok=crt_cpu_gate(sa,sb,sr,SM,SN,SK,"stress1024")&&crt_ok;
    crt_ok=crt_cpu_gate(ua,ub,ur,UM,UN,LK,"unique4096")&&crt_ok;
    crt_ok=crt_cpu_gate(ia,ib,ir,IM,IND_N,IK,"independent4096")&&crt_ok;
    bool sparse_ok=sparse_cpu_gate(a,b,ref[2],M,N,K,"fixture1024");
    sparse_ok=sparse_cpu_gate(sa,sb,sr,SM,SN,SK,"stress1024")&&sparse_ok;
    sparse_ok=sparse_cpu_gate(ua,ub,ur,UM,UN,LK,"unique4096")&&sparse_ok;
    sparse_ok=sparse_cpu_gate(ia,ib,ir,IM,IND_N,IK,"independent4096")&&sparse_ok;
    bool adj_ok=adjacent_cpu_gate(a,b,ref[2],M,N,K,"fixture1024");
    adj_ok=adjacent_cpu_gate(sa,sb,sr,SM,SN,SK,"stress1024")&&adj_ok;
    adj_ok=adjacent_cpu_gate(ua,ub,ur,UM,UN,LK,"unique4096")&&adj_ok;
    adj_ok=adjacent_cpu_gate(ia,ib,ir,IM,IND_N,IK,"independent4096")&&adj_ok;
    bool fuse_ok=fused_cpu_gate(a,b,ref[2],M,N,K,"fixture1024");
    fuse_ok=fused_cpu_gate(sa,sb,sr,SM,SN,SK,"stress1024")&&fuse_ok;
    fuse_ok=fused_cpu_gate(ua,ub,ur,UM,UN,LK,"unique4096")&&fuse_ok;
    fuse_ok=fused_cpu_gate(ia,ib,ir,IM,IND_N,IK,"independent4096")&&fuse_ok;
    bool replay_ok=replay13_cpu_gate(a,b,ref[2],M,N,K,"fixture1024");
    replay_ok=replay13_cpu_gate(sa,sb,sr,SM,SN,SK,"stress1024")&&replay_ok;
    replay_ok=replay13_cpu_gate(ua,ub,ur,UM,UN,LK,"unique4096")&&replay_ok;
    replay_ok=replay13_cpu_gate(ia,ib,ir,IM,IND_N,IK,"independent4096")&&replay_ok;
    auto toom64=toom_table14<64>(),toom80=toom_table14<80>();
    bool toom_ok=toom_cpu_gate14<64>(toom64)&&toom_cpu_gate14<80>(toom80);
    auto toom128=toom_table14<128>();toom_ok=toom_cpu_gate14<128>(toom128)&&toom_ok;
    bool bound_ok=bound15_gate(a,b,ref[2],M,N,K,"fixture1024");
    bound_ok=bound15_gate(sa,sb,sr,SM,SN,SK,"stress1024")&&bound_ok;
    bound_ok=bound15_gate(ua,ub,ur,UM,UN,LK,"unique4096")&&bound_ok;
    bound_ok=bound15_gate(ia,ib,ir,IM,IND_N,IK,"independent4096")&&bound_ok;
        bool pair_ok=true;
    auto pt1024=pair_table16<1024>();
    pair_ok=pair16_gate<1024>(pt1024,a,b,ref[2],M,N,K,"fixture1024")&&pair_ok;
    pair_ok=pair16_gate<1024>(pt1024,sa,sb,sr,SM,SN,SK,"stress1024")&&pair_ok;
    pair_ok=pair16_gate<1024>(pt1024,ua,ub,ur,UM,UN,LK,"unique4096")&&pair_ok;
    pair_ok=pair16_gate<1024>(pt1024,ia,ib,ir,IM,IND_N,IK,"independent4096")&&pair_ok;
    auto pt2048=pair_table16<2048>();
    pair_ok=pair16_gate<2048>(pt2048,a,b,ref[2],M,N,K,"fixture1024")&&pair_ok;
    pair_ok=pair16_gate<2048>(pt2048,sa,sb,sr,SM,SN,SK,"stress1024")&&pair_ok;
    pair_ok=pair16_gate<2048>(pt2048,ua,ub,ur,UM,UN,LK,"unique4096")&&pair_ok;
    pair_ok=pair16_gate<2048>(pt2048,ia,ib,ir,IM,IND_N,IK,"independent4096")&&pair_ok;
    auto pt4096=pair_table16<4096>();
    pair_ok=pair16_gate<4096>(pt4096,a,b,ref[2],M,N,K,"fixture1024")&&pair_ok;
    pair_ok=pair16_gate<4096>(pt4096,sa,sb,sr,SM,SN,SK,"stress1024")&&pair_ok;
    pair_ok=pair16_gate<4096>(pt4096,ua,ub,ur,UM,UN,LK,"unique4096")&&pair_ok;
    pair_ok=pair16_gate<4096>(pt4096,ia,ib,ir,IM,IND_N,IK,"independent4096")&&pair_ok;
if(!limb_ok||raw_bad||long_bad||packed_bad||packed_long_bad||qc.bad||qs.bad||ql.bad||!adapt_ok||!factor_ok||!crt_ok||!sparse_ok||!adj_ok||!fuse_ok||!replay_ok||!toom_ok||!bound_ok||!pair_ok)return 4;if(cpu_only)return 0;
    constexpr int WM=512,WN=512,WK=4096;
    std::vector<uint8_t> wa(WM*WK),wb(WN*WK);
    for(auto& x:wa)x=a[rnd_index(a.size())];for(auto& x:wb)x=b[rnd_index(b.size())];
    std::vector<uint32_t> wref(WM*WN);
    for(int r=0;r<WM;++r)for(int c=0;c<WN;++c)wref[r*WN+c]=dot(wa.data()+size_t(r)*WK,wb.data()+size_t(c)*WK,WK);
    std::printf("[WIDE_LONG] independently sampled fixture marginals M=%d N=%d K=%d (not a protocol job)\n",WM,WN,WK);
    int count=0;ck(cudaGetDeviceCount(&count));int tested=0;bool fail=false;
    for(int dev=0;dev<count;++dev){
        cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,dev));
        if(!((p.major==8&&p.minor==9)||(p.major==12&&p.minor==0)))continue;
        ++tested;ck(cudaSetDevice(dev));
        std::printf("[DEVICE] ordinal=%d name=%s sm=%d%d multiprocessors=%d\n",dev,p.name,p.major,p.minor,p.multiProcessorCount);
        if(p.major==12){
            std::printf("[ROLE16] device=%d role=native-crosscheck-only performance=disabled\n",dev);
            bool ok=native_cross16(dev,a,b,ref[2],M,N,K,"fixture1024",&key,&want);
            ok=native_cross16(dev,sa,sb,sr,SM,SN,SK,"stress1024")&&ok;
            ok=native_cross16(dev,ua,ub,ur,UM,UN,LK,"unique4096")&&ok;
            ok=native_cross16(dev,ia,ib,ir,IM,IND_N,IK,"independent4096")&&ok;
            if(!ok)fail=true;
            continue;
        }
        std::printf("[ROLE16] device=%d role=ada-development target=0.80\n",dev);
        bool eligible[221];std::fill(eligible,eligible+221,true);
        auto stress=fast_suite(dev,p.major,sa,sb,sr,nullptr,nullptr,SM,SN,SK,"stress1024",false,eligible);
        auto long_stress=fast_suite(dev,p.major,ua,ub,ur,nullptr,nullptr,UM,UN,LK,"unique4096",false,eligible);
        if(!stress.ok||!long_stress.ok)fail=true;
        auto independent=fast_suite(dev,p.major,ia,ib,ir,nullptr,nullptr,IM,IND_N,IK,"independent4096",false,eligible);
        if(!independent.ok)fail=true;
        // Use compact prefix matrices, preserving row strides in all encodings.
        for(int z=0;z<3;++z){
            int k=ks[z];std::vector<uint8_t> pa(size_t(M)*k),pb(size_t(N)*k);
            for(int r=0;r<M;++r)std::memcpy(pa.data()+size_t(r)*k,a.data()+size_t(r)*K,k);
            for(int c=0;c<N;++c)std::memcpy(pb.data()+size_t(c)*k,b.data()+size_t(c)*K,k);
            auto f=fast_suite(dev,p.major,pa,pb,ref[z],z==2?&key:nullptr,z==2?&want:nullptr,M,N,k,z==0?"fixture32":z==1?"fixture128":"fixture1024",true,eligible);
            if(!f.ok)fail=true;
        }
        constexpr int FM=4*M,FN=4*N;
        std::vector<uint8_t> fa(size_t(FM)*K),fb(size_t(FN)*K);
        std::vector<uint32_t> fr(size_t(FM)*FN);
        for(int r=0;r<FM;++r){
            std::memcpy(fa.data()+size_t(r)*K,a.data()+size_t(r%M)*K,K);
            for(int c=0;c<FN;++c)fr[size_t(r)*FN+c]=ref[2][(r%M)*N+c%N];
        }
        for(int c=0;c<FN;++c)std::memcpy(fb.data()+size_t(c)*K,b.data()+size_t(c%N)*K,K);
        auto large_fast=fast_suite(dev,p.major,fa,fb,fr,nullptr,nullptr,FM,FN,K,"scale16x",true,eligible);
        if(!large_fast.ok)fail=true;
        // Measure independent K4096 separately; it has a distinct native baseline.
        auto independent_perf=fast_suite(dev,p.major,ia,ib,ir,nullptr,nullptr,IM,IND_N,IK,"independent4096_perf",true,eligible);
        if(!independent_perf.ok)fail=true;
        auto wide_long=fast_suite(dev,p.major,wa,wb,wref,nullptr,nullptr,WM,WN,WK,"wide_independent4096",true,eligible,true);
        if(!wide_long.ok)fail=true;
        if(!legacy)continue;
        Buffer<uint8_t> da(a.size()),db(b.size());Buffer<uint32_t> dc(M*N);
        ck(cudaMemcpy(da.p,a.data(),a.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(db.p,b.data(),b.size(),cudaMemcpyHostToDevice));
        std::vector<uint16_t> ha(a.size()),hb(b.size());
        for(size_t i=0;i<a.size();++i)ha[i]=half_bits(a[i]);
        for(size_t i=0;i<b.size();++i)hb[i]=half_bits(b[i]);
        Buffer<uint16_t> dha(ha.size()),dhb(hb.size());
        ck(cudaMemcpy(dha.p,ha.data(),ha.size()*2,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dhb.p,hb.data(),hb.size()*2,cudaMemcpyHostToDevice));
        auto ida=digits(a),idb=digits(b);
        Buffer<uint8_t> dia(ida.size()),dib(idb.size());
        ck(cudaMemcpy(dia.p,ida.data(),ida.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dib.p,idb.data(),idb.size(),cudaMemcpyHostToDevice));
        // Keep the independent stress gate separate from measured fixture launches.
        auto sia=digits(sa),sib=digits(sb);
        Buffer<uint8_t> dsa(sa.size()),dsb(sb.size()),dsia(sia.size()),dsib(sib.size());
        Buffer<uint32_t> dsout(SM*SN);
        ck(cudaMemcpy(dsa.p,sa.data(),sa.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dsb.p,sb.data(),sb.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dsia.p,sia.data(),sia.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dsib.p,sib.data(),sib.size(),cudaMemcpyHostToDevice));
        int8_split_kernel<<<((SM/16)*(SN/8)+3)/4,128>>>(dsa.p,dsb.p,dsia.p,dsib.p,dsout.p,SM,SN,SK,SK);
        ck(cudaGetLastError());ck(cudaDeviceSynchronize());
        std::vector<uint32_t> sg(SM*SN);
        ck(cudaMemcpy(sg.data(),dsout.p,sg.size()*4,cudaMemcpyDeviceToHost));
        size_t stress_gpu_bad=compare(sg,sr,"INT8_SPLIT_STRESS",dev,SK,SN);
        std::printf("[GATE] device=%d INT8_SPLIT_STRESS match=%zu/%d %s\n",dev,sg.size()-stress_gpu_bad,SM*SN,stress_gpu_bad?"FAIL":"PASS");
        if(stress_gpu_bad)fail=true;
        auto a6=digits6(a),b6=digits6(b),sa6=digits6(sa),sb6=digits6(sb);
        Buffer<uint8_t> da6(a6.size()),db6(b6.size()),dsa6(sa6.size()),dsb6(sb6.size());
        ck(cudaMemcpy(da6.p,a6.data(),a6.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(db6.p,b6.data(),b6.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dsa6.p,sa6.data(),sa6.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dsb6.p,sb6.data(),sb6.size(),cudaMemcpyHostToDevice));
        for(int t=0;t<3;++t){
            const char* stress_names[]={"INT8_SIX_MMA","SUBGROUP4_EXACT","SUBGROUP8_EXACT"};
            if(t==0)int8_six_kernel<<<((SM/16)*(SN/8)+3)/4,128>>>(dsa.p,dsb.p,dsa6.p,dsb6.p,dsout.p,SM,SN,SK,SK);
            if(t==1)subgroup_exact_kernel<4><<<(SM*SN*4+127)/128,128>>>(dsa.p,dsb.p,dsout.p,SM,SN,SK,SK);
            if(t==2)subgroup_exact_kernel<8><<<(SM*SN*8+127)/128,128>>>(dsa.p,dsb.p,dsout.p,SM,SN,SK,SK);
            ck(cudaGetLastError());ck(cudaDeviceSynchronize());
            ck(cudaMemcpy(sg.data(),dsout.p,sg.size()*4,cudaMemcpyDeviceToHost));
            size_t bad=compare(sg,sr,stress_names[t],dev,SK,SN);
            std::printf("[GATE] device=%d %s_STRESS match=%zu/%d %s\n",dev,stress_names[t],sg.size()-bad,SM*SN,bad?"FAIL":"PASS");
            if(bad)fail=true;
        }
        for(int t=0;t<3;++t){
            const char* names[]={"SUBGROUP2_U32","SUBGROUP4_U32","SUBGROUP8_U32"};
            if(t==0)subgroup_u32_kernel<2><<<(SM*SN*2+127)/128,128>>>(dsa.p,dsb.p,dsout.p,SM,SN,SK,SK);
            if(t==1)subgroup_u32_kernel<4><<<(SM*SN*4+127)/128,128>>>(dsa.p,dsb.p,dsout.p,SM,SN,SK,SK);
            if(t==2)subgroup_u32_kernel<8><<<(SM*SN*8+127)/128,128>>>(dsa.p,dsb.p,dsout.p,SM,SN,SK,SK);
            ck(cudaGetLastError());ck(cudaDeviceSynchronize());
            ck(cudaMemcpy(sg.data(),dsout.p,sg.size()*4,cudaMemcpyDeviceToHost));
            size_t bad=compare(sg,sr,names[t],dev,SK,SN);
            std::printf("[GATE] device=%d %s_STRESS match=%zu/%d %s\n",dev,names[t],sg.size()-bad,SM*SN,bad?"FAIL":"PASS");
            if(bad)fail=true;
        }
        Timer timer;std::vector<uint32_t> got(M*N);
        for(int z=0;z<3;++z)for(int mode=0;mode<12;++mode){
            int k=ks[z];const char* names[]={"CUDA_B200_EXACT","NATIVE_FP8","FP16_CHAIN","FP16_GROUP_RTZ","CUDA_B200_WARP_EXACT","INT8_SPLIT_CORRECTED","INT8_SIX_MMA","SUBGROUP4_EXACT","SUBGROUP8_EXACT","SUBGROUP2_U32","SUBGROUP4_U32","SUBGROUP8_U32"};
            const char* name=names[mode];
            auto launch=[&](){
                switch(mode){
                    case 0:exact_kernel<<<(M*N+127)/128,128>>>(da.p,db.p,dc.p,M,N,k,K);break;
                    case 1:native_kernel<<<(M/16)*(N/8),32>>>(da.p,db.p,dc.p,M,N,k,K);break;
                    case 2:half_kernel<false><<<((M/16)*(N/8)+3)/4,128>>>(dha.p,dhb.p,dc.p,M,N,k,K);break;
                    case 3:half_kernel<true><<<((M/16)*(N/8)+3)/4,128>>>(dha.p,dhb.p,dc.p,M,N,k,K);break;
                    case 4:warp_exact_kernel<<<(M*N+3)/4,128>>>(da.p,db.p,dc.p,M,N,k,K);break;
                    case 5:int8_split_kernel<<<((M/16)*(N/8)+3)/4,128>>>(da.p,db.p,dia.p,dib.p,dc.p,M,N,k,K);break;
                    case 6:int8_six_kernel<<<((M/16)*(N/8)+3)/4,128>>>(da.p,db.p,da6.p,db6.p,dc.p,M,N,k,K);break;
                    case 7:subgroup_exact_kernel<4><<<(M*N*4+127)/128,128>>>(da.p,db.p,dc.p,M,N,k,K);break;
                    case 8:subgroup_exact_kernel<8><<<(M*N*8+127)/128,128>>>(da.p,db.p,dc.p,M,N,k,K);break;
                    case 9:subgroup_u32_kernel<2><<<(M*N*2+127)/128,128>>>(da.p,db.p,dc.p,M,N,k,K);break;
                    case 10:subgroup_u32_kernel<4><<<(M*N*4+127)/128,128>>>(da.p,db.p,dc.p,M,N,k,K);break;
                    case 11:subgroup_u32_kernel<8><<<(M*N*8+127)/128,128>>>(da.p,db.p,dc.p,M,N,k,K);break;
                }
                ck(cudaGetLastError());
            };
            auto timed=[&](int reps){
                ck(cudaEventRecord(timer.a));for(int rep=0;rep<reps;++rep)launch();
                ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
                float total=0;ck(cudaEventElapsedTime(&total,timer.a,timer.b));return total/reps;
            };
            for(int w=0;w<8;++w)launch();ck(cudaDeviceSynchronize());
            float cal=timed(20);int reps=int(30.0f/(cal>0.0001f?cal:0.0001f));reps=std::max(20,std::min(2000,reps));
            float ts[3]={timed(reps),timed(reps),timed(reps)};std::sort(ts,ts+3);
            float ms=ts[1];
            std::printf("[TIMING] device=%d backend=%s K=%d reps=%d min_ms=%.6f median_ms=%.6f max_ms=%.6f\n",dev,name,k,reps,ts[0],ts[1],ts[2]);
            ck(cudaMemcpy(got.data(),dc.p,got.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
            size_t bad=compare(got,ref[z],name,dev,k,N);
            size_t badtickets=z==2?tickets(got,key,want,M,N):0;
            bool must_match=mode==0||mode>=4||(mode==1&&p.major==12);
            if(must_match&&(bad||badtickets))fail=true;
            std::printf("[SUMMARY] device=%d backend=%s K=%d match=%zu/%d mismatch=%zu ms=%.6f TMAC_s=%.6f tickets_bad=%zu tickets_checked=%d status=%s\n",
                dev,name,k,got.size()-bad,M*N,bad,ms,double(M)*N*k/(double(ms)*1e9),badtickets,z==2?80:0,(bad||badtickets)?(must_match?"FAIL":"EXPECTED_OR_DIAGNOSTIC_MISMATCH"):"PASS");
        }

        // Saturation/shape probe: repeat existing rows without changing the
        // numerical inputs. All 655360 outputs checked against mapped CPU oracle.
        // This is a scheduling/load probe, not a new independent fixture.
        constexpr int LM=4*M,LN=4*N;
        std::vector<uint8_t> la(size_t(LM)*K),lb(size_t(LN)*K);
        for(int r=0;r<LM;++r)std::memcpy(la.data()+size_t(r)*K,a.data()+size_t(r%M)*K,K);
        for(int c=0;c<LN;++c)std::memcpy(lb.data()+size_t(c)*K,b.data()+size_t(c%N)*K,K);
        Buffer<uint8_t> lda(la.size()),ldb(lb.size());Buffer<uint32_t> lout(size_t(LM)*LN);
        ck(cudaMemcpy(lda.p,la.data(),la.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(ldb.p,lb.data(),lb.size(),cudaMemcpyHostToDevice));
        std::vector<uint32_t> lg(size_t(LM)*LN);
        for(int t=0;t<5;++t){
            const char* names[]={"NATIVE_FP8","SUBGROUP4_EXACT","SUBGROUP2_U32","SUBGROUP4_U32","SUBGROUP8_U32"};
            auto launch=[&](){
                if(t==0)native_kernel<<<(LM/16)*(LN/8),32>>>(lda.p,ldb.p,lout.p,LM,LN,K,K);
                if(t==1)subgroup_exact_kernel<4><<<(LM*LN*4+127)/128,128>>>(lda.p,ldb.p,lout.p,LM,LN,K,K);
                if(t==2)subgroup_u32_kernel<2><<<(LM*LN*2+127)/128,128>>>(lda.p,ldb.p,lout.p,LM,LN,K,K);
                if(t==3)subgroup_u32_kernel<4><<<(LM*LN*4+127)/128,128>>>(lda.p,ldb.p,lout.p,LM,LN,K,K);
                if(t==4)subgroup_u32_kernel<8><<<(LM*LN*8+127)/128,128>>>(lda.p,ldb.p,lout.p,LM,LN,K,K);
                ck(cudaGetLastError());
            };
            auto timed=[&](int reps){
                ck(cudaEventRecord(timer.a));for(int j=0;j<reps;++j)launch();
                ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
                float ms=0;ck(cudaEventElapsedTime(&ms,timer.a,timer.b));return ms/reps;
            };
            for(int j=0;j<4;++j)launch();ck(cudaDeviceSynchronize());
            float cal=timed(4);int reps=std::max(4,std::min(1000,int(50.0f/(cal>0.0001f?cal:0.0001f))));
            float ts[3]={timed(reps),timed(reps),timed(reps)};std::sort(ts,ts+3);
            ck(cudaMemcpy(lg.data(),lout.p,lg.size()*4,cudaMemcpyDeviceToHost));
            size_t bad=0;
            for(int r=0;r<LM;++r)for(int c=0;c<LN;++c)bad+=lg[size_t(r)*LN+c]!=ref[2][(r%M)*N+(c%N)];
            bool must_match=t!=0||p.major==12;
            if(must_match&&bad)fail=true;
            std::printf("[SCALE] device=%d backend=%s M=%d N=%d K=%d match=%zu/%zu mismatch=%zu reps=%d min_ms=%.6f median_ms=%.6f max_ms=%.6f TMAC_s=%.6f status=%s\n",
                dev,names[t],LM,LN,K,lg.size()-bad,lg.size(),bad,reps,ts[0],ts[1],ts[2],double(LM)*LN*K/(double(ts[1])*1e9),bad?(must_match?"FAIL":"DIAGNOSTIC_MISMATCH"):"PASS");
        }

    }
    if(!tested)throw std::runtime_error("no SM89/SM120 GPU found");
    return fail?3:0;
 }catch(const std::exception& e){std::fprintf(stderr,"[ERROR] %s\n",e.what());return 1;}
}
