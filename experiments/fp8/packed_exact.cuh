// SPDX-License-Identifier: ISC
// Alpha 0.7: exact packed-product and predecoded operand experiments.
// Exp code is original unnormalized product exponent + 13; 0 is zero.
// All nonzero E4M3 products have code in [1,29].
// Low bit is sign; magnitude is held in bits [1,8].
// No input filtering, approximation or modified arithmetic.
HD inline uint16_t pack_product(uint8_t a,uint8_t b){
    Term t=product(a,b);
    return t.sig?uint16_t(((t.exp+13)<<9)|((t.sig>>17)<<1)|unsigned(t.neg)):0;
}
static std::vector<uint16_t> packed_table(bool signed_table){
    int n=signed_table?256:128;std::vector<uint16_t> tab(n*n);
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)tab[i*n+j]=pack_product(uint8_t(i),uint8_t(j));
    return tab;
}
HD inline uint32_t pack_mag(uint32_t v){return ((v>>1)&255u)<<19;}
HD inline uint32_t shift_clamp(uint32_t x,int d){
#ifdef __CUDA_ARCH__
    uint32_t z;asm("shr.u32 %0, %1, %2;" : "=r"(z) : "r"(x),"r"(d));return z;
#else
    return d>=32?0u:x>>d;
#endif
}
HD inline int32_t packed_align(uint32_t p,int anchor_code){
    uint32_t v=shift_clamp(pack_mag(p),anchor_code-int(p>>9));
    return (p&1)?-int32_t(v):int32_t(v);
}
// Each half (16 products and optionally carry) is <= 1,954,545,660.
// A modulo-2^32 sum preserves the magnitude. If the halves have equal
// sign that sign is exact; otherwise the sum is within signed32 range.
HD inline uint32_t finish_pair32(int32_t x,int32_t y,int anchor_code){
    uint32_t u=uint32_t(x)+uint32_t(y);
    if(!u)return 0;
    bool neg=(x<0)==(y<0)?x<0:(u>>31)!=0;
    uint32_t mag=neg?0u-u:u;
    int w=bits(mag),e=anchor_code-13+w-26;
    // E4M3 zero-carry, K<=4096 cannot generate FP32 subnormal or overflow.
    mag=w>24?mag>>(w-24):mag<<(24-w);
    return (neg?0x80000000u:0u)|(uint32_t(e+127)<<23)|(mag&0x7fffffu);
}
HD inline uint32_t packed_group_cpu(const uint8_t* a,const uint8_t* b,uint32_t prev){
    uint32_t v[32];int top=0;Term c=carry(prev);
    for(int j=0;j<32;++j){v[j]=pack_product(a[j],b[j]);int q=v[j]>>9;if(q>top)top=q;}
    int anchor=c.sig?c.exp+13:-126;
    if(top&&top>anchor)anchor=top;
    if(!top&&!c.sig)return 0;
    // For the rare carry-only group anchor_code can be negative. Zero
    // products must be treated as zero, without a negative shift.
    int32_t x=int32_t(aligned(c,anchor-13)),y=0;
    for(int j=0;j<16;++j)if(v[j])x+=packed_align(v[j],anchor);
    for(int j=16;j<32;++j)if(v[j])y+=packed_align(v[j],anchor);
    return finish_pair32(x,y,anchor);
}
HD inline uint32_t packed_dot_cpu(const uint8_t* a,const uint8_t* b,int k){
    uint32_t prev=0;
    for(int s=0;s<k;s+=32)prev=packed_group_cpu(a+s,b+s,prev);
    return (prev&0x7fffffffu)?prev:0;
}
// Unsigned lookup 32 KiB or signed lookup 128 KiB. 32-bit lookup form
// uses 64/256 KiB and may allow better alignment and load throughput.
template<bool SIGNED,bool WIDE> __device__ __forceinline__ uint32_t read_packed(
    uint8_t a,uint8_t b,const uint16_t* t16,const uint32_t* t32){
    unsigned i=SIGNED?unsigned(a)*256+b:unsigned(a&127)*128+(b&127);
    uint32_t v=WIDE?__ldg(t32+i):uint32_t(__ldg(t16+i));
    if constexpr(!SIGNED)v|=unsigned((a^b)>>7);
    // sign-only zero (code 0) is numerically zero, but still not an anchor.
    return v;
}
template<int S,int TB,bool SIGNED,bool WIDE,bool SHARED> __global__ void packed_lut_kernel(
    const uint8_t* a,const uint8_t* b,const uint16_t* t16,const uint32_t* t32,
    uint32_t* out,int m,int n,int k){
    constexpr int PER=32/S;
    __shared__ uint16_t sm[SHARED?16384:1];
    if constexpr(SHARED){
        for(int i=threadIdx.x;i<16384;i+=TB)sm[i]=t16[i];
        __syncthreads();
    }
    int lane=threadIdx.x&(S-1),id=(blockIdx.x*TB+threadIdx.x)/S;
    bool valid=id<m*n;int r=valid?id/n:0,cidx=valid?id%n:0;
    const uint8_t* ar=a+size_t(r)*k;const uint8_t* br=b+size_t(cidx)*k;
    uint32_t prev=0;
    for(int s=0;s<k;s+=32){
        uint32_t v[PER],top=0;
#pragma unroll
        for(int j=0;j<PER/4;++j){
            int off=s+lane*PER+4*j;
            uint32_t x=*reinterpret_cast<const uint32_t*>(ar+off),y=*reinterpret_cast<const uint32_t*>(br+off);
#pragma unroll
            for(int u=0;u<4;++u){
                uint8_t ax=uint8_t(x>>(8*u)),by=uint8_t(y>>(8*u));
                uint32_t q;
                if constexpr(SHARED)q=uint32_t(sm[(ax&127)*128+(by&127)])|unsigned((ax^by)>>7);
                else q=read_packed<SIGNED,WIDE>(ax,by,t16,t32);
                v[4*j+u]=q;top=top>q?top:q;
            }
        }
#pragma unroll
        for(int d=S/2;d;d>>=1){uint32_t z=__shfl_xor_sync(0xffffffffu,top,d,S);top=top>z?top:z;}
        Term carry_t=carry(prev);
        int anchor=carry_t.sig?carry_t.exp+13:-126;
        int pmax=int(top>>9);if(pmax&&pmax>anchor)anchor=pmax;
        // An all-zero group can have anchor_code<0. Shift count for
        // zero magnitude is clamped to zero; nonzero terms always d>=0.
        int32_t sum=lane==0?aligned_i32(carry_t,anchor-13):0;
#pragma unroll
        for(int j=0;j<PER;++j){
            uint32_t q=v[j];int d=anchor-int(q>>9);d=d<0?0:d;
            uint32_t z=shift_clamp(pack_mag(q),d);
            sum+=(q&1)?-int32_t(z):int32_t(z);
        }
#pragma unroll
        for(int d=S/2;d>1;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d,S);
        int32_t other=__shfl_xor_sync(0xffffffffu,sum,1,S);
        prev=finish_pair32(sum,other,anchor);
    }
    if(valid&&!lane)out[id]=prev;
}

// Predecode operand exponent and signed mantissa into separate byte planes.
// Nonzero exponent code is e+16, zero=0. Exponent sum [34,62] identifies
// a nonzero product, and maps to the packed product code via subtraction 33.
static void predecode(const std::vector<uint8_t>& in,std::vector<uint8_t>& exp,std::vector<uint8_t>& mant){
    exp.resize(in.size());mant.resize(in.size());
    for(size_t i=0;i<in.size();++i){
        uint8_t x=in[i];int e=(x>>3)&15,m=(x&7)+(e?8:0);
        exp[i]=m?uint8_t((e?e:1)+16):0;
        mant[i]=uint8_t((x&128)?-m:m);
    }
}
__global__ void predecode_kernel(const uint8_t* a,uint8_t* exp,uint8_t* mant,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    uint8_t x=a[i];int e=(x>>3)&15,m=(x&7)+(e?8:0);
    exp[i]=m?uint8_t((e?e:1)+16):0;
    mant[i]=uint8_t((x&128)?-m:m);
}
template<int S,int TB> __global__ void packed_simd_kernel(
    const uint8_t* ae,const uint8_t* be,const uint8_t* am,const uint8_t* bm,
    uint32_t* out,int m,int n,int k){
    constexpr int PER=32/S;
    int lane=threadIdx.x&(S-1),id=(blockIdx.x*TB+threadIdx.x)/S;
    bool valid=id<m*n;
    size_t ar=size_t(valid?id/n:0)*k,br=size_t(valid?id%n:0)*k;
    uint32_t prev=0;
    for(int s=0;s<k;s+=32){
        uint32_t es[PER/4],as[PER/4],bs[PER/4],top=0;
#pragma unroll
        for(int j=0;j<PER/4;++j){
            int off=s+lane*PER+4*j;
            uint32_t e1=*reinterpret_cast<const uint32_t*>(ae+ar+off),e2=*reinterpret_cast<const uint32_t*>(be+br+off);
            es[j]=__vadd4(e1,e2);
            as[j]=*reinterpret_cast<const uint32_t*>(am+ar+off);
            bs[j]=*reinterpret_cast<const uint32_t*>(bm+br+off);
            top=__vmaxu4(top,es[j]);
        }
        unsigned mx=0;
#pragma unroll
        for(int j=0;j<4;++j){unsigned z=(top>>(8*j))&255u;mx=mx>z?mx:z;}
#pragma unroll
        for(int d=S/2;d;d>>=1){unsigned z=__shfl_xor_sync(0xffffffffu,mx,d,S);mx=mx>z?mx:z;}
        Term ct=carry(prev);
        int anchor=ct.sig?ct.exp+46:-93; // raw packed exponent coordinate
        if(mx>=34&&int(mx)>anchor)anchor=int(mx);
        int32_t sum=lane==0?aligned_i32(ct,anchor-46):0;
        uint32_t broadcast=uint32_t(anchor>0?anchor:0)*0x01010101u;
#pragma unroll
        for(int j=0;j<PER/4;++j){
            uint32_t ds=__vsubus4(broadcast,es[j]);
#pragma unroll
            for(int u=0;u<4;++u){
                int x=int(int8_t(as[j]>>(8*u))),y=int(int8_t(bs[j]>>(8*u)));
                int v=x*y;uint32_t mag=uint32_t(v<0?-v:v)<<19;
                uint32_t z=shift_clamp(mag,int((ds>>(8*u))&255u));
                sum+=v<0?-int32_t(z):int32_t(z);
            }
        }
#pragma unroll
        for(int d=S/2;d>1;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d,S);
        int32_t other=__shfl_xor_sync(0xffffffffu,sum,1,S);
        prev=finish_pair32(sum,other,anchor-33);
    }
    if(valid&&!lane)out[id]=prev;
}
