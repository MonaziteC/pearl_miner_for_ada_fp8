// SPDX-License-Identifier: ISC
// V38.1: FP8 MMA is an estimate only. Three exact modular dots reconstruct the
// integer K32 raw dot; plane replay then applies the protocol's exact carry.
#include "scan_common.cuh"
template<int P> __device__ __forceinline__ int residue38(int x){
    int r=x%P;if(r>P/2)r-=P;if(r<-(P/2))r+=P;return r;
}
template<int P,int64_t BASE,int INV> __device__ __forceinline__ int64_t extend38(int64_t x,int d){
    int64_t r=(int64_t(d)-x%P)%P;if(r<0)r+=P;return x+BASE*((r*INV)%P);
}
__device__ __forceinline__ int64_t nearest38(int64_t x,int64_t estimate){
    constexpr int64_t M=16193265LL;int64_t d=estimate-x;
    int64_t q=d>=0?(d+M/2)/M:-((-d+M/2)/M);return x+q*M;
}
__device__ __forceinline__ void mma38(const AFrag& a,const BFrag& b,float* d){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
       : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
       : "r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
__device__ __forceinline__ void asym_mma38(const uint8_t* ad,const uint8_t* bd,int m,int n,int k,
 int r,int c,int s,int lane,int pa,int pb,int32_t* d){
    int g=lane>>2,t=lane&3;
    const uint8_t* ar=ad+(size_t(pa)*m+r+g)*k+s+4*t;
    const uint8_t* br=bd+(size_t(pb)*n+c+g)*k+s+4*t;
    uint32_t a0=factor_load4(ar),a1=factor_load4(ar+8*k),a2=factor_load4(ar+16),a3=factor_load4(ar+8*k+16);
    uint32_t b0=factor_load4(br),b1=factor_load4(br+16);
    d[0]=d[1]=d[2]=d[3]=0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
      : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ uint32_t replay38(const uint8_t* a,const uint8_t* b,
 const ExpPlanes& ap,const ExpPlanes& bp,uint32_t prev,int64_t raw){
    ProductPlanes pp=add_planes(ap,bp);Term ct=carry(prev);
    int anchor=plane_max(pp);if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
    if(anchor==-139)return 0;
    int sh=anchor-7;int64_t sum=0;uint32_t mask=sh>0?plane_lt(pp,anchor-5):0;
    if(sh>0){
        uint32_t low=(uint32_t(1)<<sh)-1;int32_t residual=0;
        while(mask){int i=first32(mask);mask&=mask-1;Term t=product(a[i],b[i]);
            int pos=t.exp+12;uint32_t z=((t.sig>>17)<<pos)&low;
            residual+=t.neg?-int32_t(z):int32_t(z);}
        int64_t x=raw-residual;sum=x<0?-int64_t(uint64_t(-x)>>sh):int64_t(uint64_t(x)>>sh);
    }else sum=raw*int64_t(uint64_t(1)<<(-sh));
#ifdef __CUDA_ARCH__
    return finish_normal(sum+aligned(ct,anchor),anchor);
#else
    return finish_window(sum+aligned(ct,anchor),anchor);
#endif
}
__global__ void crt38_encode(const uint8_t* in,uint8_t* residues,ExpPlanes* planes,int size){
    int lane=threadIdx.x&31,group=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(group>=size/32)return;
    int i=group*32+lane;uint8_t v=in[i];int x=fixed_fp8(v);
    residues[i]=uint8_t(residue38<251>(x));
    residues[size_t(size)+i]=uint8_t(residue38<253>(x));
    residues[size_t(2)*size+i]=uint8_t(residue38<255>(x));
    unsigned e=(v>>3)&15,m=(v&7)+(e?8:0),ex=e?e:1;
    ExpPlanes p{};p.nz=__ballot_sync(0xffffffffu,m!=0);
#pragma unroll
    for(int j=0;j<4;++j)p.b[j]=__ballot_sync(0xffffffffu,m&&(ex&(1u<<j)));
    if(!lane)planes[group]=p;
}
__global__ void crt38_gate(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 int m,int n,int k,unsigned long long* stats){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    unsigned nr=m/16,nc=n/8,total=nr*nc,tile=(blockIdx.x*37u)%total;
    int r=int(tile%nr)*16,c=int(tile/nr)*8;
    unsigned long long groups=0,bad=0,bound_bad=0,max_error=0;
    for(int s=0;s<k/32;++s){
        AFrag af=adj_a8(a+size_t(r+g)*k+32*s+4*t,k);
        BFrag bf=adj_b8(b+size_t(c+g)*k+32*s+4*t);
        float f[4]={};mma38(af,bf,f);
        int32_t d[4];int64_t x[4];
        asym_mma38(ad,bd,m,n,k,r,c,32*s,lane,0,0,d);
#pragma unroll
        for(int q=0;q<4;++q)x[q]=(d[q]%251+251)%251;
        asym_mma38(ad,bd,m,n,k,r,c,32*s,lane,1,1,d);
#pragma unroll
        for(int q=0;q<4;++q)x[q]=extend38<253,251,126>(x[q],d[q]);
        asym_mma38(ad,bd,m,n,k,r,c,32*s,lane,2,2,d);
#pragma unroll
        for(int q=0;q<4;++q)x[q]=extend38<255,63503,32>(x[q],d[q]);
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
            const uint8_t* ap=a+size_t(row)*k+32*s;const uint8_t* bp=b+size_t(col)*k+32*s;
            int64_t truth=0;
#pragma unroll
            for(int z=0;z<32;++z)truth+=int64_t(fixed_fp8(ap[z]))*fixed_fp8(bp[z]);
            int64_t estimate=__float2ll_rn(f[q]*262144.0f),raw=nearest38(x[q],estimate),delta=estimate-truth;
            unsigned long long err=static_cast<unsigned long long>(delta<0?-delta:delta);
            ++groups;bad+=raw!=truth;bound_bad+=err>6500000ull;if(err>max_error)max_error=err;
        }
    }
    atomicAdd(stats,groups);atomicAdd(stats+1,bad);atomicAdd(stats+2,bound_bad);atomicMax(stats+3,max_error);
}
__device__ __forceinline__ void copy38(uint8_t* dst,const uint8_t* src){
    unsigned addr=unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"::"r"(addr),"l"(src):"memory");
}
__device__ __forceinline__ void commit38(){asm volatile("cp.async.commit_group;":::"memory");}
__device__ __forceinline__ void wait38(){asm volatile("cp.async.wait_group 0;":::"memory");}
template<int R,int C,int MI,int NJ,bool ASYNC> __global__ void ada_scan38_crt3(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const ExpPlanes* am,const ExpPlanes* bm,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int BM=R*MI*16,BN=C*NJ*8,ROWS=BM+BN,W=R*C;
    static_assert(NJ%4==0,"digest tile");
    __shared__ __align__(16) uint8_t stage[ASYNC?2:1][ROWS][32];
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,warp=threadIdx.x>>5;
    int wr=warp/C,wc=warp%C,mb=m/BM,rb=blockIdx.x%mb,cb=blockIdx.x/mb;
    if(cb>=n/BN)return;
    int r0=rb*BM,c0=cb*BN,ng=k/32;
    auto issue=[&](int s,int buf){
        for(int z=threadIdx.x;z<ROWS*2;z+=W*32){
            int row=z>>1,part=z&1;
            const uint8_t* p=(row<BM?a+size_t(r0+row)*k:b+size_t(c0+row-BM)*k)+32*s+16*part;
            uint8_t* q=&stage[buf][row][16*part];
            if constexpr(ASYNC)copy38(q,p);else *reinterpret_cast<uint4*>(q)=*reinterpret_cast<const uint4*>(p);
        }
        if constexpr(ASYNC)commit38();
    };
    uint32_t prev[MI][NJ][4]={};
    if constexpr(ASYNC){issue(0,0);wait38();__syncthreads();}
    for(int s=0;s<ng;++s){
        int buf=ASYNC?s&1:0;
        if constexpr(ASYNC){if(s+1<ng)issue(s+1,buf^1);}else{issue(s,0);__syncthreads();}
#pragma unroll
        for(int i=0;i<MI;++i){
            AFrag af=adj_a8(&stage[buf][wr*MI*16+i*16+g][4*t],32);
#pragma unroll
            for(int j=0;j<NJ;++j){
                BFrag bf=adj_b8(&stage[buf][BM+wc*NJ*8+j*8+g][4*t]);
                float f[4]={};mma38(af,bf,f);
                int r=r0+wr*MI*16+i*16,c=c0+wc*NJ*8+j*8;
                int32_t d[4];int64_t x[4];
                asym_mma38(ad,bd,m,n,k,r,c,32*s,lane,0,0,d);
#pragma unroll
                for(int q=0;q<4;++q)x[q]=(d[q]%251+251)%251;
                asym_mma38(ad,bd,m,n,k,r,c,32*s,lane,1,1,d);
#pragma unroll
                for(int q=0;q<4;++q)x[q]=extend38<253,251,126>(x[q],d[q]);
                asym_mma38(ad,bd,m,n,k,r,c,32*s,lane,2,2,d);
#pragma unroll
                for(int q=0;q<4;++q)x[q]=extend38<255,63503,32>(x[q],d[q]);
#pragma unroll
                for(int q=0;q<4;++q){
                    int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
                    int64_t estimate=__float2ll_rn(f[q]*262144.0f),raw=nearest38(x[q],estimate);
                    size_t ai=size_t(row)*(k/32)+s,bi=size_t(col)*(k/32)+s;
                    prev[i][j][q]=replay38(a+size_t(row)*k+32*s,b+size_t(col)*k+32*s,am[ai],bm[bi],prev[i][j][q],raw);
                }
            }
        }
        if constexpr(ASYNC){if(s+1<ng)wait38();}
        __syncthreads();
    }
#pragma unroll
    for(int i=0;i<MI;++i)for(int h=0;h<NJ/4;++h){
        uint32_t p[4][4];
#pragma unroll
        for(int j=0;j<4;++j)for(int q=0;q<4;++q)p[j][q]=prev[i][4*h+j][q];
        finish30(p,(r0+wr*MI*16+i*16)/16,(c0+wc*NJ*8+h*32)/32,n,m,key,bound,count,hits,digests);
    }
}
const void* scan_lookup_38(const char* name){
    if(!std::strcmp(name,"crt38_encode"))return reinterpret_cast<const void*>(crt38_encode);
    if(!std::strcmp(name,"crt38_gate"))return reinterpret_cast<const void*>(crt38_gate);
    if(!std::strcmp(name,"ada_scan38_crt3<4,2,1,4,true>"))return reinterpret_cast<const void*>(ada_scan38_crt3<4,2,1,4,true>);
    if(!std::strcmp(name,"ada_scan38_crt3<2,4,2,4,true>"))return reinterpret_cast<const void*>(ada_scan38_crt3<2,4,2,4,true>);
    return nullptr;
}
