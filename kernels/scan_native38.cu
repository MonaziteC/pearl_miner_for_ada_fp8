// SPDX-License-Identifier: ISC
// V53: one retained native CRT3 control and new FP8 lab kernels only.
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
__device__ __forceinline__ void mma39(const AFrag& a,const BFrag& b,float* d){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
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


#include "v53_encoding.cuh"
__device__ __forceinline__ uint32_t band53(uint32_t x,int band,int width){
    uint32_t y=0;
#pragma unroll
    for(int i=0;i<4;++i){uint8_t v=uint8_t(x>>(8*i));int e=(v>>3)&15;e=e?e:1;
        if((v&127)&&((e-1)/width)==band)y|=uint32_t(v)<<(8*i);}
    return y;
}
__device__ __forceinline__ uint32_t mask53(uint32_t x,int width){
    uint32_t m=0;
#pragma unroll
    for(int i=0;i<4;++i){uint8_t v=uint8_t(x>>(8*i));int e=(v>>3)&15;e=e?e:1;if(v&127)m|=1u<<((e-1)/width);}
    return m;
}
__device__ __forceinline__ void mma16_53(uint32_t a0,uint32_t a1,uint32_t b,float* d){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
     : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a0),"r"(a1),"r"(b));
}
__device__ __forceinline__ void sparse53(uint32_t a0,uint32_t a1,uint32_t b0,uint32_t b1,uint32_t meta,float* d){
    uint32_t z=0;
    asm volatile("mma.sp.sync.aligned.m16n8k64.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0x0;"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a0),"r"(a1),"r"(z),"r"(z),"r"(b0),"r"(b1),"r"(z),"r"(z),"r"(meta));
}
// Fixed 2:4 complement: compress indices 0,1 or 2,3 from each quartet.
__device__ __forceinline__ uint32_t compress53(uint32_t x,uint32_t y,int part){
    int sh=16*part;return ((x>>sh)&65535u)|(((y>>sh)&65535u)<<16);
}
__device__ __forceinline__ uint32_t digits53(uint32_t x,int p){
    uint32_t y=0;
#pragma unroll
    for(int i=0;i<4;++i)y|=uint32_t(v53_digits[uint8_t(x>>(8*i))][p])<<(8*i);
    return y;
}
__device__ __forceinline__ void add53(int64_t* sums,float* f){
#pragma unroll
    for(int q=0;q<4;++q)sums[q]+=__float2ll_rn(f[q]*262144.0f);
}
// One warp computes a complete 16x8 tile at one sampled K32 step.
// Mode 0: EBP K16 width2; 1: EBP K32 width1; 2: fixed sparse complement;
// 3: magnitude-ranked tile-shared quartet permutation + sparse;
// 4: sparse complement + EBP width2; 5: searched exact digit cross products.
template<int MODE> __global__ void lab53(const uint8_t* a,const uint8_t* b,int m,int n,int k,int chains,int steps,int64_t* out,uint32_t* calls){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int id=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(id>=chains*steps)return;
    int chain=id/steps,step=id%steps,nt=n/8,tile=(chain*7919)%((m/16)*nt);
    int r=tile/nt*16,c=tile%nt*8,off=32*((chain*37)%(k/32-steps+1)+step);
    const uint8_t* ar=a+size_t(r+g)*k+off;
    const uint8_t* br=b+size_t(c+g)*k+off;
    AFrag af=adj_a8(ar+4*t,k); BFrag bf=adj_b8(br+4*t);
    int64_t sums[4]={};uint32_t count=0;
    if constexpr(MODE==0||MODE==1){
        constexpr int width=MODE==0?2:1;
        constexpr int halves=MODE==0?2:1;
        for(int h=0;h<halves;++h){
            uint32_t ma=0,mb=0;
            if constexpr(MODE==0){ma=mask53(af.v[2*h],width)|mask53(af.v[2*h+1],width);mb=mask53(bf.v[h],width);}
            else{for(int i=0;i<4;++i)ma|=mask53(af.v[i],width);for(int i=0;i<2;++i)mb|=mask53(bf.v[i],width);}
            ma=__reduce_or_sync(0xffffffffu,ma);mb=__reduce_or_sync(0xffffffffu,mb);
            for(uint32_t aa=ma;aa;aa&=aa-1){int p=__ffs(aa)-1;
                for(uint32_t bb=mb;bb;bb&=bb-1){int q=__ffs(bb)-1;float f[4]={};
                    if constexpr(MODE==0)mma16_53(band53(af.v[2*h],p,width),band53(af.v[2*h+1],p,width),band53(bf.v[h],q,width),f);
                    else{AFrag x;BFrag y;for(int i=0;i<4;++i)x.v[i]=band53(af.v[i],p,width);for(int i=0;i<2;++i)y.v[i]=band53(bf.v[i],q,width);mma39(x,y,f);}
                    add53(sums,f);++count;
                }
            }
        }
    }else if constexpr(MODE==2||MODE==3||MODE==4){
        // For the ranked path, choose a common permutation for every A row
        // and B column in a warp tile. Thus all original products survive.
        uint32_t perm=0xe4u;
        if constexpr(MODE==3){
            if(lane<8){int score[4]={},idx[4]={0,1,2,3};
                for(int i=0;i<16;++i)for(int j=0;j<4;++j)score[j]+=a[size_t(r+i)*k+off+4*lane+j]&127;
                for(int i=0;i<4;++i)for(int j=i+1;j<4;++j)if(score[idx[j]]>score[idx[i]]){int v=idx[i];idx[i]=idx[j];idx[j]=v;}
                perm=uint32_t(idx[0]|(idx[1]<<2)|(idx[2]<<4)|(idx[3]<<6));
            }
        }
        auto reorder=[&](uint32_t x,int quart){
            if constexpr(MODE==3){uint32_t p=__shfl_sync(0xffffffffu,perm,quart),v=0;
                for(int i=0;i<4;++i)v|=((x>>(8*((p>>(2*i))&3)))&255u)<<(8*i);return v;}
            else return x;
        };
        uint32_t ar0=reorder(factor_load4(ar+8*t),2*t),ar1=reorder(factor_load4(ar+8*t+4),2*t+1);
        uint32_t ar2=reorder(factor_load4(ar+8*k+8*t),2*t),ar3=reorder(factor_load4(ar+8*k+8*t+4),2*t+1);
        uint32_t b0=reorder(bf.v[0],t),b1=reorder(bf.v[1],t+4);
        uint32_t ma=1,mb=1;
        if constexpr(MODE==4){
            ma=__reduce_or_sync(0xffffffffu,mask53(ar0,2)|mask53(ar1,2)|mask53(ar2,2)|mask53(ar3,2));
            mb=__reduce_or_sync(0xffffffffu,mask53(b0,2)|mask53(b1,2));
        }
        for(uint32_t aa=ma;aa;aa&=aa-1){int p=__ffs(aa)-1;
            uint32_t x0=ar0,x1=ar1,x2=ar2,x3=ar3;
            if constexpr(MODE==4){x0=band53(x0,p,2);x1=band53(x1,p,2);x2=band53(x2,p,2);x3=band53(x3,p,2);}
            for(uint32_t bb=mb;bb;bb&=bb-1){int q=__ffs(bb)-1;uint32_t y0=b0,y1=b1;
                if constexpr(MODE==4){y0=band53(y0,q,2);y1=band53(y1,q,2);}
                for(int part=0;part<2;++part){float f[4]={};
                    sparse53(compress53(x0,x1,part),compress53(x2,x3,part),y0,y1,part?0xeeeeeeeeu:0x44444444u,f);
                    add53(sums,f);++count;
                }
            }
        }
    }else if constexpr(MODE==5){
        for(int p=0;p<V53_LIMBS;++p){AFrag x;
            for(int i=0;i<4;++i)x.v[i]=digits53(af.v[i],p);
            for(int q=0;q<V53_LIMBS;++q){BFrag y;for(int i=0;i<2;++i)y.v[i]=digits53(bf.v[i],q);
                float f[4]={};mma39(x,y,f);int64_t scale=int64_t(1)<<(v53_shifts[p]+v53_shifts[q]);
#pragma unroll
                for(int i=0;i<4;++i)sums[i]+=__float2ll_rn(f[i])*scale;
                ++count;
            }
        }
    }
#pragma unroll
    for(int q=0;q<4;++q)out[size_t(id)*128+4*lane+q]=sums[q];
    if(!lane)calls[id]=count;
}
const void* scan_lookup_38(const char* name){
    if(!std::strcmp(name,"prepack41"))return reinterpret_cast<const void*>(prepack41);
    if(!std::strcmp(name,"ada_scan42_h<2,2>"))return reinterpret_cast<const void*>(ada_scan41_h<2,2>);
    if(!std::strcmp(name,"lab53<0>"))return reinterpret_cast<const void*>(lab53<0>);
    if(!std::strcmp(name,"lab53<1>"))return reinterpret_cast<const void*>(lab53<1>);
    if(!std::strcmp(name,"lab53<2>"))return reinterpret_cast<const void*>(lab53<2>);
    if(!std::strcmp(name,"lab53<3>"))return reinterpret_cast<const void*>(lab53<3>);
    if(!std::strcmp(name,"lab53<4>"))return reinterpret_cast<const void*>(lab53<4>);
    if(!std::strcmp(name,"lab53<5>"))return reinterpret_cast<const void*>(lab53<5>);
    return nullptr;
}
