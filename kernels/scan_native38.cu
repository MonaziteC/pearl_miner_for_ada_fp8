// SPDX-License-Identifier: ISC
// V51: first compiled native SM89 FP8 lattice CRT2 candidate; exact per-group fallback is mandatory.
#include "scan_common.cuh"
template<int P> __device__ __forceinline__ int digit52(int x){
    int r=x%P;return r>P/2?r-P:r<-P/2?r+P:r;
}
__device__ __forceinline__ int norm255_52(int r){return r<0?r+255:r>=255?r-255:r;}
__device__ __forceinline__ int mod255fast52(int x){
    int r=(x&65535)+(x>>16);r=(r&255)+(r>>8);r=(r&255)+(r>>8);
    return r<0?r+255:r>=255?r-255:r;
}
__device__ __forceinline__ int rot255_52(int r,int h){return int(((uint32_t(r)|(uint32_t(r)<<8))>>(h&7))&255u);}
__device__ __constant__ uint8_t inv253_52[32]={1,127,190,95,174,87,170,85,169,211,232,116,58,29,141,197,225,239,246,123,188,94,47,150,75,164,82,41,147,200,100,50};
__device__ __forceinline__ int mod253_52(int x){int r=x%253;return r<0?r+253:r;}
__device__ __forceinline__ uint32_t maj52(uint32_t a,uint32_t b,uint32_t c){
    uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0xe8;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;
}
__device__ __forceinline__ uint32_t xor52(uint32_t a,uint32_t b,uint32_t c){
    uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0x96;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;
}
__device__ __constant__ uint8_t inv251_52[32]={1,126,63,157,204,102,51,151,201,226,113,182,91,171,211,231,241,246,123,187,219,235,243,247,249,250,125,188,94,47,149,200};
__device__ __forceinline__ int mod251_52(int x){int r=x%251;return r<0?r+251:r;}
__device__ __forceinline__ int lattice_delta52(int q,int j,int d0,int d1,int d2){
    int a=norm255_52(rot255_52(mod255fast52(d0),j)-mod255fast52(q));
    int b=mod253_52(mod253_52(d1)*int(inv253_52[j])-mod253_52(q));
    int c=mod251_52(mod251_52(d2)*int(inv251_52[j])-mod251_52(q));
    int t=mod253_52(127*(b-a));int x2=a+255*t;
    int t3=mod251_52((c-mod251_52(x2))*157);
    int x3=x2+64515*t3;
    return x3>8096632?x3-16193265:x3;
}
__device__ __forceinline__ void mma52(const AFrag& a,const BFrag& b,float* d){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
// V52 CRT3 widened-residual fast path. Three pairwise-coprime residues extend the
// correction interval to +/-8,096,632. Choose j=max(P-6,h,0): the
// conditional F13/K16 error bound scales to <1,278,016, inside CRT3.
// The exponent-plane gate still proves 2^j divides every raw product.
// The empirical model is not a PTX guarantee; exact K32 fallback and the
// all-output-tile digest gate remain mandatory.
__device__ __noinline__ uint32_t exact52(const uint8_t* a,const uint8_t* b,uint32_t prev){
    return group(a,b,prev);
}
__device__ __forceinline__ uint32_t correct52(
 const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,
 uint32_t prev,float f,int d0,int d1,int d2,bool& fast){
    fast=true;
    uint32_t active=ap.nz&bp.nz;
    if(!active)return (prev&0x7fffffffu)?prev:0u;
    uint32_t pp[5],c=0;
#pragma unroll
    for(int i=0;i<4;++i){uint32_t x=ap.b[i],y=bp.b[i];pp[i]=xor52(x,y,c);c=maj52(x,y,c);}
    pp[4]=c;
    uint32_t top=active;int mx=0;
#pragma unroll
    for(int i=4;i>=0;--i){uint32_t z=top&pp[i];bool take=z!=0;top=take?z:top;mx|=int(take)<<i;}
    int pe=mx-14;Term ct=carry(prev);
    int anchor=ct.sig&&ct.exp>pe?ct.exp:pe;
    int h=anchor-7,j=pe-6;j=j>h?j:h;j=j>0?j:0;
    if(j>25||h< -19){fast=false;return exact52(a,b,prev);}
    if(j){
        int threshold=j+2;uint32_t mask=0;
#pragma unroll
        for(int i=0;i<5;++i)mask=maj52(mask,~pp[i],0u-uint32_t((threshold>>i)&1));
        if(mask&active){fast=false;return exact52(a,b,prev);}
    }
    float scaled=f*__uint_as_float(uint32_t(145-j)<<23);
    if(!(scaled>-2147483000.0f&&scaled<2147483000.0f)){fast=false;return exact52(a,b,prev);}
    int q=__float2int_rz(scaled);
    int d=lattice_delta52(q,j,d0,d1,d2);
    if(d< -1278016||d>1278016){fast=false;return exact52(a,b,prev);}
    int64_t sum=int64_t(q+d)*(int64_t(1)<<(j-h))+aligned(ct,anchor);
    if(sum>4294967295ll||sum< -4294967295ll){fast=false;return exact52(a,b,prev);}
    return finish_normal(sum,anchor);
}

template<int R,int C> __global__ void ada_scan52_lattice(
 const uint8_t* a,const uint8_t* b,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests,uint32_t* fallback){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR,P=3;
    __shared__ __align__(16) uint8_t src[ROWS][32],enc[P][ROWS][32];
    __shared__ ExpPlanes ep[ROWS];
    __shared__ uint32_t table[256];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=(m+AR-1)/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,ng=k/32;
    if(cb>=n/BR)return;
    for(int i=threadIdx.x;i<256;i+=W*32){
        int x=fixed_fp8(uint8_t(i));
        table[i]=uint32_t(uint8_t(digit52<255>(x)))|(uint32_t(uint8_t(digit52<253>(x)))<<8)|(uint32_t(uint8_t(digit52<251>(x)))<<16);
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
        auto a2=adj_a8(&enc[2][wr*16+g][4*t],32);
#pragma unroll
        for(int j=0;j<4;++j){
            int bc=AR+wc*32+j*8;
            float f[4]={};int d0[4]={},d1[4]={},d2[4]={};
            mma52(af,adj_b8(&src[bc+g][4*t]),f);
            adj_mma8(a0,adj_b8(&enc[0][bc+g][4*t]),d0);
            adj_mma8(a1,adj_b8(&enc[1][bc+g][4*t]),d1);
            adj_mma8(a2,adj_b8(&enc[2][bc+g][4*t]),d2);
#pragma unroll
            for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col=bc+2*t+(q&1);
                bool fast;
                prev[j][q]=correct52(src[row],src[col],ep[row],ep[col],prev[j][q],f[q],d0[q],d1[q],d2[q],fast);
                if(fallback)fb+=!fast;
            }
        }
        __syncthreads();
    }
    if(fallback){unsigned total=__reduce_add_sync(0xffffffffu,fb);if(!lane&&total)atomicAdd(fallback,total);}
    if(r0+wr*16<m)finish30(prev,r0/16+wr,c0/32+wc,n,m,key,bound,count,hits,digests);
}

const void* scan_lookup_38(const char* name){
    if(!std::strcmp(name,"ada_scan52_lattice<4,2>"))return reinterpret_cast<const void*>(ada_scan52_lattice<4,2>);
    if(!std::strcmp(name,"ada_scan52_lattice<2,2>"))return reinterpret_cast<const void*>(ada_scan52_lattice<2,2>);
    return nullptr;
}
