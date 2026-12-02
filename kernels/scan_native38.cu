// SPDX-License-Identifier: ISC
// V39: native SM89 FP8 as the only approximate dot; exact coarse-grid correction.
// Model contract (empirical, not PTX-guaranteed): two K16 FDPA stages, F=13,
// intermediate/output round toward zero at E8M13. A full real-job digest
// comparison against exact SCAN32 is mandatory. Local regtest only.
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
template<int MODE> __device__ __forceinline__ uint32_t correct39(
 const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,
 uint32_t prev,float f,int d0,int d1,int sa,int sb){
    uint32_t active=ap.nz&bp.nz;if(!active)return prev;
    uint32_t pp[5],c=0;
#pragma unroll
    for(int i=0;i<4;++i){uint32_t x=ap.b[i],y=bp.b[i];pp[i]=xor39(x,y,c);c=maj39(x,y,c);}
    pp[4]=c;
    uint32_t top=active;int mx=0;
#pragma unroll
    for(int i=4;i>=0;--i){uint32_t z=top&pp[i];bool take=z!=0;top=take?z:top;mx|=int(take)<<i;}
    int pe=mx-14;Term ct=carry(prev);int anchor=ct.sig&&ct.exp>pe?ct.exp:pe;
    int h=anchor-7,h0=h>0?h:0;
    int j=pe+(MODE==2?8:0);
    if(j<h0)j=h0;
    if(j>25||h< -19)return group(a,b,prev);
    // p = mantissa_product * 2^(exponent_sum-2). A residue is possible
    // only for exponent_sum < j+2. For most real groups this is sparse
    // in the dual-modulus path; single-modulus path intentionally widens it.
    int threshold=j+2;uint32_t mask=0;
#pragma unroll
    for(int i=0;i<5;++i)mask=maj39(mask,~pp[i],0u-uint32_t((threshold>>i)&1));
    mask=j==0?0:threshold>30?active:mask&active;
    uint32_t low=(1u<<j)-1u;
    int32_t res=0,lo=0;
    while(mask){
        int i=first32(mask);mask&=mask-1;Term t=product(a[i],b[i]);
        uint32_t z=((t.sig>>17)<<(t.exp+12))&low;
        int32_t v=int32_t(z),w=int32_t(z>>h0);
        res+=t.neg?-v:v;lo+=t.neg?-w:w;
    }
    float scale=__uint_as_float(uint32_t(145-j)<<23);
    float scaled=f*scale;
    // j>=pe implies |scaled|<2^30 in this finite E4M3 domain.
    if(!(scaled>-1073741824.0f&&scaled<1073741824.0f))return group(a,b,prev);
    int q=__float2int_rz(scaled);
    int d=delta_grid39(q,res,j,d0,d1,sa,sb,MODE);
    constexpr int limit=MODE==2?111:20001;
    if(d< -limit||d>limit)return group(a,b,prev);
    int64_t u=int64_t(q+d)*(int64_t(1)<<(j-h0))+lo;
    if(h<0)u*=int64_t(1)<<(-h);
    return finish_normal(u+aligned(ct,anchor),anchor);
}
// Fused row packing: one native FP8 MMA and either one or two INT8 MMAs.
// Metadata and residues are reused for all output cells within the CTA.
template<int R,int C,int MODE> __global__ void ada_scan39_grid(
 const uint8_t* a,const uint8_t* b,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR,P=MODE==2?1:2;
    __shared__ __align__(16) uint8_t src[ROWS][32],enc[P][ROWS][32];
    __shared__ ExpPlanes ep[ROWS];
    __shared__ int rowsum[MODE==1?ROWS:1];
    __shared__ uint32_t table[256];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=(m+AR-1)/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,ng=k/32;
    if(cb>=n/BR)return;
    for(int i=threadIdx.x;i<256;i+=W*32){
        int x=fixed_fp8(uint8_t(i));
        table[i]=uint32_t(uint8_t(digit39<255>(x)))|(uint32_t(uint8_t(MODE==1?digit257_39(x):digit39<253>(x)))<<8);
    }
    __syncthreads();uint32_t prev[4][4]={};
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
                if constexpr(MODE==1)if(p==1){
                    int sum=__dp4a(int(z),0x01010101,0);
                    sum+=__shfl_xor_sync(0xffffffffu,sum,4,8);sum+=__shfl_xor_sync(0xffffffffu,sum,2,8);sum+=__shfl_xor_sync(0xffffffffu,sum,1,8);
                    if(!part)rowsum[row]=sum;
                }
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
        AFrag a1{};if constexpr(P==2)a1=adj_a8(&enc[1][wr*16+g][4*t],32);
#pragma unroll
        for(int j=0;j<4;++j){
            int bc=AR+wc*32+j*8;
            float f[4]={};int d0[4]={},d1[4]={};
            mma39(af,adj_b8(&src[bc+g][4*t]),f);
            adj_mma8(a0,adj_b8(&enc[0][bc+g][4*t]),d0);
            if constexpr(P==2)adj_mma8(a1,adj_b8(&enc[1][bc+g][4*t]),d1);
#pragma unroll
            for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col=bc+2*t+(q&1);
                int sa=0,sb=0;if constexpr(MODE==1){sa=rowsum[row];sb=rowsum[col];}
                prev[j][q]=correct39<MODE>(src[row],src[col],ep[row],ep[col],prev[j][q],f[q],d0[q],d1[q],sa,sb);
            }
        }
        __syncthreads();
    }
    if(r0+wr*16<m)finish30(prev,r0/16+wr,c0/32+wc,n,m,key,bound,count,hits,digests);
}

 // V41: one 29-word record per K32: 3*8 packed residue words + 5 ExpPlanes words.
 // The input FP8 bytes remain in resident A/B. No expanded per-element metadata.
 __device__ __constant__ uint32_t lut41[256]={
    0x0u,0x10101u,0x20202u,0x30303u,0x40404u,0x50505u,0x60606u,0x70707u,
    0x80808u,0x90909u,0xa0a0au,0xb0b0bu,0xc0c0cu,0xd0d0du,0xe0e0eu,0xf0f0fu,
    0x101010u,0x121212u,0x141414u,0x161616u,0x181818u,0x1a1a1au,0x1c1c1cu,0x1e1e1eu,
    0x202020u,0x242424u,0x282828u,0x2c2c2cu,0x303030u,0x343434u,0x383838u,0x3c3c3cu,
    0x404040u,0x484848u,0x505050u,0x585858u,0x606060u,0x686868u,0x707070u,0x787878u,
    0x858381u,0x959391u,0xa5a3a1u,0xb5b3b1u,0xc5c3c1u,0xd5d3d1u,0xe5e3e1u,0xf5f3f1u,
    0x50301u,0x252321u,0x454341u,0x656361u,0x8a8682u,0xaaa6a2u,0xcac6c2u,0xeae6e2u,
    0xa0602u,0x4a4642u,0x8f8983u,0xcfc9c3u,0xf0903u,0x4f4943u,0x948c84u,0xd4ccc4u,
    0x140c04u,0x998f85u,0x190f05u,0x9e9286u,0x1e1206u,0xa39587u,0x231507u,0xa89888u,
    0x281808u,0x2d1b09u,0x321e0au,0x37210bu,0x3c240cu,0x41270du,0x462a0eu,0x4b2d0fu,
    0x503010u,0x5a3612u,0x643c14u,0x6e4216u,0x784818u,0x874e1au,0x91541cu,0x9b5a1eu,
    0xa56020u,0xb96c24u,0xcd7828u,0xe1872cu,0xf59330u,0x99f34u,0x1dab38u,0x31b73cu,
    0x45c340u,0x6ddb48u,0x9af350u,0xc20b58u,0xea2360u,0x123b68u,0x3a5370u,0x626b78u,
    0x8f8681u,0xdfb691u,0x2fe6a1u,0x8416b1u,0xd446c1u,0x2476d1u,0x74a9e1u,0xc9d9f1u,
    0x190901u,0xbe6921u,0x5ecc41u,0x32c61u,0xa88f82u,0x48efa2u,0xed4fc2u,0x92b2e2u,
    0x321202u,0x77d542u,0xc19883u,0x658c3u,0x4b1b03u,0x95de43u,0xdaa184u,0x1f61c4u,
    0x0u,0xffffffu,0xfefefeu,0xfdfdfdu,0xfcfcfcu,0xfbfbfbu,0xfafafau,0xf9f9f9u,
    0xf8f8f8u,0xf7f7f7u,0xf6f6f6u,0xf5f5f5u,0xf4f4f4u,0xf3f3f3u,0xf2f2f2u,0xf1f1f1u,
    0xf0f0f0u,0xeeeeeeu,0xecececu,0xeaeaeau,0xe8e8e8u,0xe6e6e6u,0xe4e4e4u,0xe2e2e2u,
    0xe0e0e0u,0xdcdcdcu,0xd8d8d8u,0xd4d4d4u,0xd0d0d0u,0xccccccu,0xc8c8c8u,0xc4c4c4u,
    0xc0c0c0u,0xb8b8b8u,0xb0b0b0u,0xa8a8a8u,0xa0a0a0u,0x989898u,0x909090u,0x888888u,
    0x7b7d7fu,0x6b6d6fu,0x5b5d5fu,0x4b4d4fu,0x3b3d3fu,0x2b2d2fu,0x1b1d1fu,0xb0d0fu,
    0xfbfdffu,0xdbdddfu,0xbbbdbfu,0x9b9d9fu,0x767a7eu,0x565a5eu,0x363a3eu,0x161a1eu,
    0xf6fafeu,0xb6babeu,0x71777du,0x31373du,0xf1f7fdu,0xb1b7bdu,0x6c747cu,0x2c343cu,
    0xecf4fcu,0x67717bu,0xe7f1fbu,0x626e7au,0xe2eefau,0x5d6b79u,0xddebf9u,0x586878u,
    0xd8e8f8u,0xd3e5f7u,0xcee2f6u,0xc9dff5u,0xc4dcf4u,0xbfd9f3u,0xbad6f2u,0xb5d3f1u,
    0xb0d0f0u,0xa6caeeu,0x9cc4ecu,0x92beeau,0x88b8e8u,0x79b2e6u,0x6face4u,0x65a6e2u,
    0x5ba0e0u,0x4794dcu,0x3388d8u,0x1f79d4u,0xb6dd0u,0xf761ccu,0xe355c8u,0xcf49c4u,
    0xbb3dc0u,0x9325b8u,0x660db0u,0x3ef5a8u,0x16dda0u,0xeec598u,0xc6ad90u,0x9e9588u,
    0x717a7fu,0x214a6fu,0xd11a5fu,0x7cea4fu,0x2cba3fu,0xdc8a2fu,0x8c571fu,0x37270fu,
    0xe7f7ffu,0x4297dfu,0xa234bfu,0xfdd49fu,0x58717eu,0xb8115eu,0x13b13eu,0x6e4e1eu,
    0xceeefeu,0x892bbeu,0x3f687du,0xfaa83du,0xb5e5fdu,0x6b22bdu,0x265f7cu,0xe19f3cu
 };
 __device__ __constant__ uint8_t inv251_41[32]={1,126,63,157,204,102,51,151,201,226,113,182,91,171,211,231,241,246,123,187,219,235,243,247,249,250,125,188,94,47,149,200};
 __device__ __forceinline__ int mod251_41(int x){int r=x%251;return r<0?r+251:r;}
 template<int P> __device__ __forceinline__ int qmod41(uint32_t mag,bool neg){
     uint32_t r=mag%P;return neg&&r?P-int(r):int(r);
 }
 __global__ void prepack41(const uint8_t* src,uint32_t* dst,int groups){
     int tid=blockIdx.x*blockDim.x+threadIdx.x,part=tid&7,group_id=tid>>3;
     // groups=M*K/32 or N*K/32, always a multiple of 4 for supported jobs.
     if(group_id>=groups)return;
     uint32_t x=factor_load4(src+size_t(group_id)*32+4*part);
     uint32_t v[4];
#pragma unroll
     for(int i=0;i<4;++i)v[i]=lut41[uint8_t(x>>(8*i))];
     uint32_t* rec=dst+size_t(group_id)*29;
#pragma unroll
     for(int p=0;p<3;++p){
         uint32_t z=0;
#pragma unroll
         for(int i=0;i<4;++i)z|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
         rec[p*8+part]=z;
     }
     uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
     uint32_t ex=(x>>3)&0x0f0f0f0fu,en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;ex|=(~en)&nz;
#pragma unroll
     for(int p=0;p<5;++p){
         uint32_t z=p==4?nz:((ex>>p)&nz&0x01010101u);
         z=((z*0x01020408u)>>24)<<(4*part);
         z|=__shfl_xor_sync(0xffffffffu,z,4,8);z|=__shfl_xor_sync(0xffffffffu,z,2,8);z|=__shfl_xor_sync(0xffffffffu,z,1,8);
         if(!part)rec[24+p]=z;
     }
 }
 __device__ __forceinline__ uint32_t fallback_group41(const uint8_t* a,const uint8_t* b,uint32_t prev,uint32_t* fallback){
     if(fallback)atomicAdd(fallback,1u);
     return group(a,b,prev);
 }
 // Conditional on the empirical F13/K16 model: |delta| <=19968*128+33.
 // The centered CRT guard detects some violations, NOT arbitrary modulo aliases.
 __device__ __forceinline__ uint32_t correct41(const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,
     uint32_t prev,float f,int d0,int d1,int d2,uint32_t* fallback){
     uint32_t active=ap.nz&bp.nz;if(!active)return prev;
     uint32_t pp[5],c=0;
#pragma unroll
     for(int i=0;i<4;++i){uint32_t x=ap.b[i],y=bp.b[i];pp[i]=xor39(x,y,c);c=maj39(x,y,c);}
     pp[4]=c;
     uint32_t top=active;int mx=0;
#pragma unroll
     for(int i=4;i>=0;--i){uint32_t z=top&pp[i];bool take=z!=0;top=take?z:top;mx|=int(take)<<i;}
     int pe=mx-14;Term ct=carry(prev);int anchor=ct.sig&&ct.exp>pe?ct.exp:pe;
     int h=anchor-7,j=h>0?h:0;
     if(j>25||h< -19)return fallback_group41(a,b,prev,fallback);
     int32_t res=0;
     if(j){
         int threshold=j+2;uint32_t mask=0;
#pragma unroll
         for(int i=0;i<5;++i)mask=maj39(mask,~pp[i],0u-uint32_t((threshold>>i)&1));
         mask=threshold>30?active:mask&active;
         uint32_t low=(1u<<j)-1u;
         while(mask){
             int i=first32(mask);mask&=mask-1;Term t=product(a[i],b[i]);
             int32_t z=int32_t(((t.sig>>17)<<(t.exp+12))&low);
             res+=t.neg?-z:z;
         }
     }
     float scaled=f*__uint_as_float(uint32_t(145-j)<<23);
     float magf=fabsf(scaled);
     if(!(magf<4294967296.0f))return fallback_group41(a,b,prev,fallback);
     uint32_t qm=__float2uint_rz(magf);bool neg=scaled<0.0f;
     int a0=norm255_39(rot255_39(mod255fast39(d0-res),j)-qmod41<255>(qm,neg));
     int a1=norm253_39((mod253_39(d1-res)*inv253get_39(j))%253-qmod41<253>(qm,neg));
     int a2=mod251_41((mod251_41(d2-res)*int(inv251_41[j]))%251-qmod41<251>(qm,neg));
     int u01=a0+255*mod253_39(127*(a1-a0));
     int d=u01+64515*mod251_41((a2-u01%251)*157);
     if(d>8096632)d-=16193265;
     if(d< -2555937||d>2555937)return fallback_group41(a,b,prev,fallback);
     int64_t u=(neg?-int64_t(qm):int64_t(qm))+d;
     if(h<0)u*=int64_t(1)<<(-h);
     return finish_normal(u+aligned(ct,anchor),anchor);
 }
 template<int R,int C> __global__ void ada_scan41_h(
     const uint8_t* a,const uint8_t* b,const uint32_t* pa,const uint32_t* pb,int m,int n,int k,
     const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests,uint32_t* fallback){
     constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR;
     __shared__ __align__(16) uint8_t src[ROWS][32],enc[3][ROWS][32];
     __shared__ ExpPlanes ep[ROWS];
     int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
     int nr=(m+AR-1)/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
     int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,ng=k/32;
     if(cb>=n/BR)return;
     uint32_t prev[4][4]={};
     for(int s=0;s<ng;++s){
         int part=lane&7,sub=lane>>3;
         for(int row=warp*4+sub;row<ROWS;row+=W*4){
             bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;bool valid=!ar||idx<m;
             size_t off=size_t(idx)*k+s*32;
             const uint32_t* rec=valid?(ar?pa:pb)+size_t(idx*ng+s)*29:nullptr;
             *reinterpret_cast<uint32_t*>(&src[row][4*part])=valid?factor_load4((ar?a:b)+off+4*part):0u;
#pragma unroll
             for(int p=0;p<3;++p)*reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=valid?rec[p*8+part]:0u;
             if(!part){
                 ExpPlanes e{};
                 if(valid){
#pragma unroll
                     for(int p=0;p<4;++p)e.b[p]=rec[24+p];
                     e.nz=rec[28];
                 }
                 ep[row]=e;
             }
         }
         __syncthreads();
         auto af=adj_a8(&src[wr*16+g][4*t],32);
         auto a0=adj_a8(&enc[0][wr*16+g][4*t],32);
         auto a1=adj_a8(&enc[1][wr*16+g][4*t],32);
         auto a2=adj_a8(&enc[2][wr*16+g][4*t],32);
#pragma unroll
         for(int j=0;j<4;++j){
             int bc=AR+wc*32+j*8;float f[4]={};int d0[4]={},d1[4]={},d2[4]={};
             mma39(af,adj_b8(&src[bc+g][4*t]),f);
             adj_mma8(a0,adj_b8(&enc[0][bc+g][4*t]),d0);
             adj_mma8(a1,adj_b8(&enc[1][bc+g][4*t]),d1);
             adj_mma8(a2,adj_b8(&enc[2][bc+g][4*t]),d2);
#pragma unroll
             for(int q=0;q<4;++q){
                 int row=wr*16+g+(q>=2?8:0),col=bc+2*t+(q&1);
                 prev[j][q]=correct41(src[row],src[col],ep[row],ep[col],prev[j][q],f[q],d0[q],d1[q],d2[q],fallback);
             }
         }
         __syncthreads();
     }
     if(r0+wr*16<m)finish30(prev,r0/16+wr,c0/32+wc,n,m,key,bound,count,hits,digests);
 }



// V43: one-modulus correction with an eight-bit wider alignment window.
// The F13/K16 empirical bound is |delta| <= 111 after j=pe+8.
// The runtime guard falls back to exact group() when the bound is exceeded;
// AUTO additionally compares every output tile against SCAN32 before selection.
__global__ void prepack43(const uint8_t* src,uint32_t* dst,int groups){
    int tid=blockIdx.x*blockDim.x+threadIdx.x,part=tid&7,group_id=tid>>3;
    if(group_id>=groups)return;
    uint32_t x=factor_load4(src+size_t(group_id)*32+4*part);
    uint32_t z=0;
#pragma unroll
    for(int i=0;i<4;++i)
        z|=uint32_t(uint8_t(lut41[uint8_t(x>>(8*i))]))<<(8*i);
    uint32_t* rec=dst+size_t(group_id)*13;
    rec[part]=z;
    uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
    uint32_t ex=(x>>3)&0x0f0f0f0fu,en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;
    ex|=(~en)&nz;
#pragma unroll
    for(int p=0;p<5;++p){
        uint32_t v=p==4?nz:((ex>>p)&nz&0x01010101u);
        v=((v*0x01020408u)>>24)<<(4*part);
        v|=__shfl_xor_sync(0xffffffffu,v,4,8);
        v|=__shfl_xor_sync(0xffffffffu,v,2,8);
        v|=__shfl_xor_sync(0xffffffffu,v,1,8);
        if(!part)rec[8+p]=v;
    }
}
__device__ __forceinline__ uint32_t fallback_group43(
    const uint8_t* a,const uint8_t* b,uint32_t prev,uint32_t* fallback){
    if(fallback)atomicAdd(fallback,1u);
    return group(a,b,prev);
}
__device__ __forceinline__ uint32_t correct43(
    const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,
    uint32_t prev,float f,int d0,uint32_t* fallback){
    uint32_t active=ap.nz&bp.nz;
    if(!active)return prev;
    uint32_t pp[5],c=0;
#pragma unroll
    for(int i=0;i<4;++i){
        uint32_t x=ap.b[i],y=bp.b[i];
        pp[i]=xor39(x,y,c);c=maj39(x,y,c);
    }
    pp[4]=c;
    uint32_t top=active;int mx=0;
#pragma unroll
    for(int i=4;i>=0;--i){
        uint32_t z=top&pp[i];bool take=z!=0;
        top=take?z:top;mx|=int(take)<<i;
    }
    int pe=mx-14;
    Term ct=carry(prev);
    int anchor=ct.sig&&ct.exp>pe?ct.exp:pe;
    int h=anchor-7,h0=h>0?h:0;
    int j=pe+8;
    if(j<h0)j=h0;
    if(j>25||h< -19)return fallback_group43(a,b,prev,fallback);
    int threshold=j+2;uint32_t mask=0;
#pragma unroll
    for(int i=0;i<5;++i)
        mask=maj39(mask,~pp[i],0u-uint32_t((threshold>>i)&1));
    mask=threshold>30?active:mask&active;
    uint32_t low=(1u<<j)-1u;
    int32_t res=0,lo=0;
    while(mask){
        int i=first32(mask);mask&=mask-1;
        Term t=product(a[i],b[i]);
        uint32_t z=((t.sig>>17)<<(t.exp+12))&low;
        int32_t v=int32_t(z),w=int32_t(z>>h0);
        res+=t.neg?-v:v;lo+=t.neg?-w:w;
    }
    float scaled=f*__uint_as_float(uint32_t(145-j)<<23);
    if(!(scaled>-1073741824.0f&&scaled<1073741824.0f))
        return fallback_group43(a,b,prev,fallback);
    int q=__float2int_rz(scaled);
    int d=norm255_39(rot255_39(mod255fast39(d0-res),j)-mod255fast39(q));
    if(d>127)d-=255;
    if(d< -111||d>111)return fallback_group43(a,b,prev,fallback);
    int64_t u=int64_t(q+d)*(int64_t(1)<<(j-h0))+lo;
    if(h<0)u*=int64_t(1)<<(-h);
    return finish_normal(u+aligned(ct,anchor),anchor);
}
template<int R,int C> __global__ void ada_scan43_h(
    const uint8_t* a,const uint8_t* b,const uint32_t* pa,const uint32_t* pb,
    int m,int n,int k,const uint32_t* key,const uint32_t* bound,
    uint32_t* count,uint32_t* hits,uint32_t* digests,uint32_t* fallback){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR;
    __shared__ __align__(16) uint8_t src[ROWS][32],enc[ROWS][32];
    __shared__ ExpPlanes ep[ROWS];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=(m+AR-1)/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,ng=k/32;
    if(cb>=n/BR)return;
    uint32_t prev[4][4]={};
    for(int s=0;s<ng;++s){
        int part=lane&7,sub=lane>>3;
        for(int row=warp*4+sub;row<ROWS;row+=W*4){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
            bool valid=!ar||idx<m;
            size_t off=size_t(idx)*k+s*32;
            const uint32_t* rec=valid?(ar?pa:pb)+size_t(idx*ng+s)*13:nullptr;
            *reinterpret_cast<uint32_t*>(&src[row][4*part])=
                valid?factor_load4((ar?a:b)+off+4*part):0u;
            *reinterpret_cast<uint32_t*>(&enc[row][4*part])=valid?rec[part]:0u;
            if(!part){
                ExpPlanes e{};
                if(valid){
#pragma unroll
                    for(int p=0;p<4;++p)e.b[p]=rec[8+p];
                    e.nz=rec[12];
                }
                ep[row]=e;
            }
        }
        __syncthreads();
        auto af=adj_a8(&src[wr*16+g][4*t],32);
        auto a0=adj_a8(&enc[wr*16+g][4*t],32);
#pragma unroll
        for(int j=0;j<4;++j){
            int bc=AR+wc*32+j*8;
            float f[4]={};int d0[4]={};
            mma39(af,adj_b8(&src[bc+g][4*t]),f);
            adj_mma8(a0,adj_b8(&enc[bc+g][4*t]),d0);
#pragma unroll
            for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col=bc+2*t+(q&1);
                prev[j][q]=correct43(src[row],src[col],ep[row],ep[col],
                    prev[j][q],f[q],d0[q],fallback);
            }
        }
        __syncthreads();
    }
    if(r0+wr*16<m)finish30(prev,r0/16+wr,c0/32+wc,n,m,key,bound,count,hits,digests);
}

const void* scan_lookup_38(const char* name){
    if(!std::strcmp(name,"prepack43"))return reinterpret_cast<const void*>(prepack43);
    if(!std::strcmp(name,"ada_scan43_h<4,2>"))return reinterpret_cast<const void*>(ada_scan43_h<4,2>);
    if(!std::strcmp(name,"ada_scan43_h<4,1>"))return reinterpret_cast<const void*>(ada_scan43_h<4,1>);
    if(!std::strcmp(name,"ada_scan43_h<2,2>"))return reinterpret_cast<const void*>(ada_scan43_h<2,2>);
    if(!std::strcmp(name,"ada_scan43_h<2,1>"))return reinterpret_cast<const void*>(ada_scan43_h<2,1>);
    if(!std::strcmp(name,"prepack41"))return reinterpret_cast<const void*>(prepack41);
    // V42: preserve V41 exact arithmetic and sweep smaller CTA layouts to reduce per-CTA resource pressure.
    if(!std::strcmp(name,"ada_scan42_h<4,1>"))return reinterpret_cast<const void*>(ada_scan41_h<4,1>);
    if(!std::strcmp(name,"ada_scan42_h<2,2>"))return reinterpret_cast<const void*>(ada_scan41_h<2,2>);
    if(!std::strcmp(name,"ada_scan42_h<2,1>"))return reinterpret_cast<const void*>(ada_scan41_h<2,1>);
    if(!std::strcmp(name,"ada_scan41_h<4,2>"))return reinterpret_cast<const void*>(ada_scan41_h<4,2>);
    if(!std::strcmp(name,"ada_scan39_grid<4,2,0>"))return reinterpret_cast<const void*>(ada_scan39_grid<4,2,0>);
    if(!std::strcmp(name,"ada_scan39_grid<4,2,1>"))return reinterpret_cast<const void*>(ada_scan39_grid<4,2,1>);
    if(!std::strcmp(name,"ada_scan39_grid<4,2,2>"))return reinterpret_cast<const void*>(ada_scan39_grid<4,2,2>);
    if(!std::strcmp(name,"ada_scan39_grid<4,1,0>"))return reinterpret_cast<const void*>(ada_scan39_grid<4,1,0>);
    // V40: same exact native FP8 arithmetic, alternate 128x32 CTA tile.
    if(!std::strcmp(name,"ada_scan39_grid<8,1,0>"))return reinterpret_cast<const void*>(ada_scan39_grid<8,1,0>);
    return nullptr;
}
