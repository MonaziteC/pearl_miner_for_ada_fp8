// SPDX-License-Identifier: ISC
// V50: native FP8 lattice CRT2 + exact per-group fallback. Old native variants removed.
#include "scan_common.cuh"
template<int P> __device__ __forceinline__ int digit39(int x){
    int r=x%P;return r>P/2?r-P:r<-P/2?r+P:r;
}
HD inline int norm255_39(int r){return r<0?r+255:r>=255?r-255:r;}
HD inline int norm253_39(int r){return r<0?r+253:r>=253?r-253:r;}
HD inline int rot255_39(int r,int h){return int(((uint32_t(r)|(uint32_t(r)<<8))>>(h&7))&255u);}
__device__ __constant__ uint8_t inv253_39[32]={1,127,190,95,174,87,170,85,169,211,232,116,58,29,141,197,225,239,246,123,188,94,47,150,75,164,82,41,147,200,100,50};

HD inline int inv253get_39(int h){
#ifdef __CUDA_ARCH__
    return inv253_39[h];
#else
    int r=1;for(int i=0;i<h;++i)r=(r+((r&1)?253:0))/2;return r;
#endif
}
HD inline int digit257_39(int x){
    int r=(x-10)%257;if(r>128)r-=257;if(r<-128)r+=257;return r;
}
HD inline int mod255fast39(int x){
    int r=(x&65535)+(x>>16);r=(r&255)+(r>>8);r=(r&255)+(r>>8);
    return r<0?r+255:r>=255?r-255:r;
}
HD inline int mod257fast39(int x){
    int r=(x&65535)+(x>>16);r=(r&255)-(r>>8);r=(r&255)-(r>>8);
    return r<0?r+257:r>=257?r-257:r;
}
HD inline int norm65535_39(int x){return x<0?x+65535:x>=65535?x-65535:x;}
HD inline int mod65535signed39(int x){return norm65535_39((x&65535)+(x>>16));}
HD inline int mod65535abs39(uint32_t x,bool neg){
    uint32_t r=(x&65535u)+(x>>16);r=(r&65535u)+(r>>16);
    if(r==65535u)r=0;return neg&&r?65535-int(r):int(r);
}
HD inline int crt65535_39(int d0,int d1){
    int a=mod255fast39(d0),b=mod257fast39(d1);
    int t=a-b;t=(t+((t&1)?257:0))/2;if(t<0)t+=257;
    return a+255*t;
}
HD inline uint32_t maj39(uint32_t a,uint32_t b,uint32_t c){
#ifdef __CUDA_ARCH__
    uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0xe8;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;
#else
    return (a&b)|(a&c)|(b&c);
#endif
}
HD inline uint32_t xor39(uint32_t a,uint32_t b,uint32_t c){
#ifdef __CUDA_ARCH__
    uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0x96;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;
#else
    return a^b^c;
#endif
}

__device__ __forceinline__ int mod253_39(int x){int r=x%253;return r<0?r+253:r;}
__device__ __forceinline__ int delta_grid39(int q,int res,int j,int d0,int d1,int sa,int sb,int mode){
    if(mode==0){
        // P=255*253=64515: no bias or row-sum overhead.
        int a=norm255_39(rot255_39(mod255fast39(d0-res),j)-mod255fast39(q));
        int b=norm253_39((mod253_39(d1-res)*inv253get_39(j))%253-mod253_39(q));
        int t=mod253_39(127*(b-a));int x=a+255*t;
        return x>32257?x-64515:x;
    }
    if(mode==1){
        // P=255*257=65535: inverse is a 16-bit rotate.
        uint32_t r=uint32_t(norm65535_39(crt65535_39(d0,d1+10*(sa+sb)+3200)-mod65535signed39(res)));
        r=((r|(r<<16))>>(j&15))&65535u;
        int d=norm65535_39(int(r)-mod65535signed39(q));return d>32767?d-65535:d;
    }
    int d=norm255_39(rot255_39(mod255fast39(d0-res),j)-mod255fast39(q));
    return d>127?d-255:d;
}
__device__ __forceinline__ void mma39(const AFrag& a,const BFrag& b,float* d){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
// Let D be raw integer dot (2^-18 units), h=BW anchor-7.
// Choose j>=max(h,0), form Rj=sum signed per-product discarded low j bits.
// U=(D-Rj)/2^j is exactly integral. Recover U from the native estimate
// and one/two odd residues; reconstruct BW sum as
// U*2^(j-h) + sum signed trunc((|p| mod 2^j)/2^h).
// With the F13 model and max product exponent pe:
// first alignment <=16*2^(pe+5), carry trunc <=2^(pe+10),
// second alignment <=16*2^(pe+10), output <=2^(pe+11).
// Thus |estimate-D|<=19968*2^pe in raw units.
// j>=pe: |U-trunc(estimate/2^j)|<=20001 < 32257.
// j>=pe+8: <=111 <127. The residual cut is wider than BW's,
// but avoids a third/fourth INT8 MMA and 64-bit CRT.
// No claim that the empirical model is a hardware specification.

// V50 lattice fast path.  All finite E4M3 operands are integers in 2^-9 units.
// P=max unnormalized product exponent, h=BW anchor-7. Choose j=max(P,h,0).
// Each nonzero raw product has factor 2^(ea+eb-2); the exponent-plane
// comparator proves that 2^j divides EVERY product, so no BW term truncation
// is lost. Under the empirical F13/K16 model |D-F|<=19968*2^P,
// and truncating F/2^j costs <1: |U-q|<=19969 < 64515/2.
// Mod 255 and 253 reconstruct the signed small correction uniquely.
// Model is conditional, not guaranteed by PTX; full digest gate is mandatory.
__device__ __noinline__ uint32_t exact50(const uint8_t* a,const uint8_t* b,uint32_t prev){
    return group(a,b,prev);
}
__device__ __forceinline__ uint32_t correct50(
 const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,
 uint32_t prev,float f,int d0,int d1,bool& fast){
    fast=true;
    uint32_t active=ap.nz&bp.nz;
    if(!active)return (prev&0x7fffffffu)?prev:0u;
    uint32_t pp[5],c=0;
#pragma unroll
    for(int i=0;i<4;++i){uint32_t x=ap.b[i],y=bp.b[i];pp[i]=xor39(x,y,c);c=maj39(x,y,c);}
    pp[4]=c;
    uint32_t top=active;int mx=0;
#pragma unroll
    for(int i=4;i>=0;--i){uint32_t z=top&pp[i];bool take=z!=0;top=take?z:top;mx|=int(take)<<i;}
    int pe=mx-14;Term ct=carry(prev);
    int anchor=ct.sig&&ct.exp>pe?ct.exp:pe;
    int h=anchor-7,j=pe>h?pe:h;j=j>0?j:0;
    if(j>25||h< -19){fast=false;return exact50(a,b,prev);}
    if(j){
        int threshold=j+2;uint32_t mask=0;
#pragma unroll
        for(int i=0;i<5;++i)mask=maj39(mask,~pp[i],0u-uint32_t((threshold>>i)&1));
        if(mask&active){fast=false;return exact50(a,b,prev);}
    }
    float scaled=f*__uint_as_float(uint32_t(145-j)<<23);
    if(!(scaled>-1073741824.0f&&scaled<1073741824.0f)){fast=false;return exact50(a,b,prev);}
    int q=__float2int_rz(scaled);
    int d=delta_grid39(q,0,j,d0,d1,0,0,0);
    if(d< -19969||d>19969){fast=false;return exact50(a,b,prev);}
    int64_t sum=int64_t(q+d)*(int64_t(1)<<(j-h))+aligned(ct,anchor);
    if(sum>4294967295ll||sum< -4294967295ll){fast=false;return exact50(a,b,prev);}
    return finish_normal(sum,anchor);
}

template<int R,int C> __global__ void ada_scan50_lattice(
 const uint8_t* a,const uint8_t* b,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests,uint32_t* fallback){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR,P=2;
    __shared__ __align__(16) uint8_t src[ROWS][32],enc[P][ROWS][32];
    __shared__ ExpPlanes ep[ROWS];
    __shared__ uint32_t table[256];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=(m+AR-1)/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,ng=k/32;
    if(cb>=n/BR)return;
    for(int i=threadIdx.x;i<256;i+=W*32){
        int x=fixed_fp8(uint8_t(i));
        table[i]=uint32_t(uint8_t(digit39<255>(x)))|(uint32_t(uint8_t(digit39<253>(x)))<<8);
    }
    __syncthreads();uint32_t prev[4][4]={};unsigned fb=0;
    for(int s=0;s<ng;++s){
        int part=lane&7,sub=lane>>3;
        for(int row=warp*4+sub;row<ROWS;row+=W*4){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
            uint32_t x=(!ar||idx<m)?factor_load4((ar?a:b)+size_t(idx)*k+s*32+4*part):0u;
            *reinterpret_cast<uint32_t*>(&src[row][4*part])=x;
            uint32_t v[4];
#pragma unroll
            for(int i=0;i<4;++i)v[i]=table[uint8_t(x>>(8*i))];
#pragma unroll
            for(int p=0;p<P;++p){
                uint32_t z=0;
#pragma unroll
                for(int i=0;i<4;++i)z|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
                *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=z;

            }
            uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
            uint32_t ex=(x>>3)&0x0f0f0f0fu,en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;ex|=(~en)&nz;
            ExpPlanes e{};
#pragma unroll
            for(int p=0;p<5;++p){
                uint32_t z=p==4?nz:((ex>>p)&nz&0x01010101u);
                z=((z*0x01020408u)>>24)<<(4*part);
                z|=__shfl_xor_sync(0xffffffffu,z,4,8);z|=__shfl_xor_sync(0xffffffffu,z,2,8);z|=__shfl_xor_sync(0xffffffffu,z,1,8);
                if(p==4)e.nz=z;else e.b[p]=z;
            }
            if(!part)ep[row]=e;
        }
        __syncthreads();
        auto af=adj_a8(&src[wr*16+g][4*t],32);
        auto a0=adj_a8(&enc[0][wr*16+g][4*t],32);
        auto a1=adj_a8(&enc[1][wr*16+g][4*t],32);
#pragma unroll
        for(int j=0;j<4;++j){
            int bc=AR+wc*32+j*8;
            float f[4]={};int d0[4]={},d1[4]={};
            mma39(af,adj_b8(&src[bc+g][4*t]),f);
            adj_mma8(a0,adj_b8(&enc[0][bc+g][4*t]),d0);
            adj_mma8(a1,adj_b8(&enc[1][bc+g][4*t]),d1);
#pragma unroll
            for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col=bc+2*t+(q&1);
                bool fast;
                prev[j][q]=correct50(src[row],src[col],ep[row],ep[col],prev[j][q],f[q],d0[q],d1[q],fast);
                if(fallback)fb+=!fast;
            }
        }
        __syncthreads();
    }
    if(fallback){unsigned total=__reduce_add_sync(0xffffffffu,fb);if(!lane&&total)atomicAdd(fallback,total);}
    if(r0+wr*16<m)finish30(prev,r0/16+wr,c0/32+wc,n,m,key,bound,count,hits,digests);
}

const void* scan_lookup_38(const char* name){
    if(!std::strcmp(name,"ada_scan50_lattice<4,2>"))return reinterpret_cast<const void*>(ada_scan50_lattice<4,2>);
    if(!std::strcmp(name,"ada_scan50_lattice<2,2>"))return reinterpret_cast<const void*>(ada_scan50_lattice<2,2>);
    return nullptr;
}
