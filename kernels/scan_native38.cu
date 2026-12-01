// SPDX-License-Identifier: ISC
// V38 SM89 FP8 transport. Native arithmetic is a candidate, never assumed B200-exact.
#include "scan_common.cuh"
__device__ __forceinline__ void mma38(const AFrag& a,const BFrag& b,float* d){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
       : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
       : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
__device__ __forceinline__ void copy38(uint8_t* dst,const uint8_t* src){
    unsigned addr=unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src):"memory");
}
__device__ __forceinline__ void commit38(){asm volatile("cp.async.commit_group;":::"memory");}
__device__ __forceinline__ void wait38(){asm volatile("cp.async.wait_group 0;":::"memory");}
// Two row-major stages; no Hopper/Blackwell TMA or mbarrier dependency.
template<int R,int C,int MI,int NJ,bool ASYNC> __global__ void ada_scan38(
 const uint8_t* a,const uint8_t* b,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int BM=R*MI*16,BN=C*NJ*8,ROWS=BM+BN,W=R*C;
    static_assert(NJ%4==0,"lottery tile");
    __shared__ __align__(16) uint8_t stage[ASYNC?2:1][ROWS][32];
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,warp=threadIdx.x>>5;
    int wr=warp/C,wc=warp%C,mb=m/BM,rb=blockIdx.x%mb,cb=blockIdx.x/mb;
    if(cb>=n/BN)return;
    int r0=rb*BM,c0=cb*BN,ng=k/32;
    auto issue=[&](int s,int buf){
        for(int i=threadIdx.x;i<ROWS*2;i+=W*32){
            int row=i>>1,part=i&1;
            const uint8_t* p=(row<BM?a+size_t(r0+row)*k:b+size_t(c0+row-BM)*k)+32*s+16*part;
            uint8_t* q=&stage[buf][row][16*part];
            if constexpr(ASYNC)copy38(q,p);
            else *reinterpret_cast<uint4*>(q)=*reinterpret_cast<const uint4*>(p);
        }
        if constexpr(ASYNC)commit38();
    };
    float acc[MI][NJ][4]={};
    if constexpr(ASYNC){issue(0,0);wait38();__syncthreads();}
    for(int s=0;s<ng;++s){
        int buf=ASYNC?s&1:0;
        if constexpr(ASYNC){if(s+1<ng)issue(s+1,buf^1);}
        else{issue(s,0);__syncthreads();}
        AFrag af[MI];BFrag bf[NJ];
#pragma unroll
        for(int i=0;i<MI;++i)af[i]=adj_a8(&stage[buf][wr*MI*16+i*16+g][4*t],32);
#pragma unroll
        for(int j=0;j<NJ;++j)bf[j]=adj_b8(&stage[buf][BM+wc*NJ*8+j*8+g][4*t]);
#pragma unroll
        for(int j=0;j<NJ;++j)for(int i=0;i<MI;++i)mma38(af[i],bf[j],acc[i][j]);
        if constexpr(ASYNC){if(s+1<ng)wait38();}
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<MI;++i)for(int h=0;h<NJ/4;++h){
        uint32_t p[4][4];
#pragma unroll
        for(int j=0;j<4;++j)for(int q=0;q<4;++q)p[j][q]=__float_as_uint(acc[i][4*h+j][q]);
        finish30(p,(r0+wr*MI*16+i*16)/16,(c0+wc*NJ*8+h*32)/32,n,m,key,bound,count,hits,digests);
    }
}
// Teacher forcing isolates one K32 operation from accumulated error;
// chained path reproduces native mining. Compare every sampled output/group.
__global__ void native38_gate(const uint8_t* a,const uint8_t* b,int m,int n,int k,unsigned long long* stats){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    unsigned nr=m/16,nc=n/8;
    int r=((blockIdx.x%nr)*37u%nr)*16,c=((blockIdx.x+blockIdx.x/nr)*53u%nc)*8;
    uint32_t ref[4]={};float chain[4]={};unsigned long long groups=0,stepbad=0,chainbad=0,finalbad=0,maxulp=0;
    for(int s=0;s<k/32;++s){
        const uint8_t* ap=a+size_t(r+g)*k+32*s+4*t;
        const uint8_t* bp=b+size_t(c+g)*k+32*s+4*t;
        auto af=adj_a8(ap,k);auto bf=adj_b8(bp);
        float forced[4];
#pragma unroll
        for(int q=0;q<4;++q)forced[q]=__uint_as_float(ref[q]);
        mma38(af,bf,forced);mma38(af,bf,chain);
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
            uint32_t want=group(a+size_t(row)*k+32*s,b+size_t(col)*k+32*s,ref[q]);
            uint32_t f=__float_as_uint(forced[q]),v=__float_as_uint(chain[q]);
            if(!(want&0x7fffffffu))want=0;if(!(f&0x7fffffffu))f=0;if(!(v&0x7fffffffu))v=0;
            ++groups;stepbad+=f!=want;chainbad+=v!=want;
            if(s==k/32-1)finalbad+=v!=want;
            if((f>>31)==(want>>31)){unsigned long long d=f>want?f-want:want-f;if(d>maxulp)maxulp=d;}
            ref[q]=want;
        }
    }
    atomicAdd(stats,groups);atomicAdd(stats+1,stepbad);atomicAdd(stats+2,chainbad);atomicAdd(stats+3,finalbad);atomicMax(stats+4,maxulp);
}
const void* scan_lookup_38(const char* name){
    if(!std::strcmp(name,"native38_gate"))return reinterpret_cast<const void*>(native38_gate);
    if(!std::strcmp(name,"ada_scan38<4,2,1,4,false>"))return reinterpret_cast<const void*>(ada_scan38<4,2,1,4,false>);
    if(!std::strcmp(name,"ada_scan38<4,2,1,4,true>"))return reinterpret_cast<const void*>(ada_scan38<4,2,1,4,true>);
    if(!std::strcmp(name,"ada_scan38<2,4,2,4,true>"))return reinterpret_cast<const void*>(ada_scan38<2,4,2,4,true>);
    if(!std::strcmp(name,"ada_scan38<2,4,5,8,true>"))return reinterpret_cast<const void*>(ada_scan38<2,4,5,8,true>);
    return nullptr;
}
