// SPDX-License-Identifier: ISC
// Alpha 0.13: warp-specialized producer/consumer pipeline, exact radix64
// direct tiled baseline, GPU radix64 encoding and normalized replay.
// Pair-private named CTA barriers. No global intermediate matrix.
__global__ void encode_radix64_planes(const uint8_t* in,uint8_t* out,ExpPlanes* ep,int size){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=size/32)return;
    int i=id*32+lane;uint8_t u=in[i];int x=fixed_fp8(u),mag=x<0?-x:x,sign=x<0?-1:1;
    int l=sign*(mag&63),h=sign*((mag>>6)&63),z=sign*((mag>>12)&63);
    int d[6]={l,h,z,l+h,l+z,h+z};
#pragma unroll
    for(int j=0;j<6;++j)out[size_t(j)*size+i]=uint8_t(d[j]);
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,x!=0);int e=(u>>3)&15;e=e?e:1;
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,x&&(e&(1<<j)));
    if(!lane)ep[id]=q;
}
HD inline uint32_t replay13(const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,uint32_t prev,int64_t raw){
    ProductPlanes pp=add_planes(ap,bp);if(!pp.nz)return prev;
    Term ct=carry(prev);int anchor=plane_max(pp);
    if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
    int sh=anchor-7;int64_t sum;
    if(sh>0){
        uint32_t mask=plane_lt(pp,anchor-5),low=(uint32_t(1)<<sh)-1;
        int32_t res=0;
        while(mask){
            int i=first32(mask);mask&=mask-1;
            Term t=product(a[i],b[i]);uint32_t z=((t.sig>>17)<<(t.exp+12))&low;
            res+=t.neg?-int32_t(z):int32_t(z);
        }
        // Every term after subtraction is exactly divisible by 2^sh.
        // Signed arithmetic shift equals exact division even for negatives.
        int64_t x=raw-res;
#ifdef __CUDA_ARCH__
        sum=x>>sh;
#else
        sum=x/(int64_t(1)<<sh);
#endif
    }else sum=raw*(int64_t(1)<<(-sh));
#ifdef __CUDA_ARCH__
    return finish_normal(sum+aligned(ct,anchor),anchor);
#else
    return finish_window(sum+aligned(ct,anchor),anchor);
#endif
}
static bool replay13_cpu_gate(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    auto ap=host_planes(a),bp=host_planes(b);int ng=k/32;size_t bad=0;
    for(int r=0;r<m;++r)for(int c=0;c<n;++c){
        uint32_t prev=0;
        for(int s=0;s<ng;++s){
            size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
            const uint8_t* ar=a.data()+32*ai;const uint8_t* br=b.data()+32*bi;
            uint32_t z=replay13(ar,br,ap[ai],bp[bi],prev,fixed_dot32(ar,br));
            bad+=z!=group(ar,br,prev);prev=z;
        }
        bad+=((prev&0x7fffffffu)?prev:0u)!=ref[size_t(r)*n+c];
    }
    std::printf("[REPLAY13_CPU] shape=%s mismatch=%zu %s\n",shape,bad,bad?"FAIL":"PASS");return !bad;
}
// Producer MODE=0: six exact INT8 dots; MODE=1: FP16 + 255/256
// residues, still a hardware candidate; MODE=2: FP16 radix512 candidate.
template<int MODE,int R,int C> __device__ __forceinline__ void produce13(
 const uint8_t* ad,const uint8_t* bd,const uint16_t* ah,const uint16_t* bh,int m,int n,int k,int r,int c,int s,int lane,
 int64_t (&raw)[R][C][4]){
    int g=lane>>2,t=lane&3;
    if constexpr(MODE==0){
#pragma unroll
        for(int p=0;p<6;++p){
            AFrag af[R];BFrag bf[C];
#pragma unroll
            for(int i=0;i<R;++i)af[i]=adj_a8(ad+(size_t(p)*m+r+16*i+g)*k+s*32+4*t,k);
#pragma unroll
            for(int j=0;j<C;++j)bf[j]=adj_b8(bd+(size_t(p)*n+c+8*j+g)*k+s*32+4*t);
#pragma unroll
            for(int i=0;i<R;++i)for(int j=0;j<C;++j){
                int d[4]={};adj_mma8(af[i],bf[j],d);
#pragma unroll
                for(int q=0;q<4;++q)raw[i][j][q]+=int64_t(d[q])*weight6(p);
            }
        }
    }else if constexpr(MODE==1){
        int d0[R][C][4]={},d1[R][C][4]={};float f0[R][C][4]={},f1[R][C][4]={};
#pragma unroll
        for(int p=0;p<2;++p){
            AFrag af[R];BFrag bf[C];
#pragma unroll
            for(int i=0;i<R;++i)af[i]=adj_a8(ad+(size_t(p)*m+r+16*i+g)*k+s*32+4*t,k);
#pragma unroll
            for(int j=0;j<C;++j)bf[j]=adj_b8(bd+(size_t(p)*n+c+8*j+g)*k+s*32+4*t);
#pragma unroll
            for(int i=0;i<R;++i)for(int j=0;j<C;++j)adj_mma8(af[i],bf[j],p?d1[i][j]:d0[i][j]);
        }
#pragma unroll
        for(int p=0;p<2;++p){
            AFrag af[R];BFrag bf[C];
#pragma unroll
            for(int i=0;i<R;++i)af[i]=adj_a16(ah+size_t(r+16*i+g)*k+32*s+16*p+2*t,k);
#pragma unroll
            for(int j=0;j<C;++j)bf[j]=adj_b16(bh+size_t(c+8*j+g)*k+32*s+16*p+2*t);
#pragma unroll
            for(int i=0;i<R;++i)for(int j=0;j<C;++j)adj_mma16(af[i],bf[j],p?f1[i][j]:f0[i][j]);
        }
#pragma unroll
        for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
            int64_t e=__float2ll_rn(f0[i][j][q]*262144.0f)+__float2ll_rn(f1[i][j][q]*262144.0f);
            raw[i][j][q]=recover65280(d0[i][j][q],d1[i][j][q],e);
        }
    }else{
#pragma unroll
        for(int p=0;p<3;++p){
            float f[R][C][4]={};
#pragma unroll
            for(int h=0;h<2;++h){
                AFrag af[R];BFrag bf[C];
#pragma unroll
                for(int i=0;i<R;++i)af[i]=adj_a16(ah+(size_t(p)*m+r+16*i+g)*k+32*s+16*h+2*t,k);
#pragma unroll
                for(int j=0;j<C;++j)bf[j]=adj_b16(bh+(size_t(p)*n+c+8*j+g)*k+32*s+16*h+2*t);
#pragma unroll
                for(int i=0;i<R;++i)for(int j=0;j<C;++j)adj_mma16(af[i],bf[j],f[i][j]);
            }
            int w=p==0?1-512:p==1?262144-512:512;
#pragma unroll
            for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q)raw[i][j][q]+=int64_t(__float2int_rz(f[i][j][q]))*w;
        }
    }
}
template<int R,int C,bool FAST> __device__ __forceinline__ void consume13(
 const uint8_t* a,const uint8_t* b,const ExpPlanes* ap,const ExpPlanes* bp,int m,int n,int k,int r,int c,int s,int lane,
 const int64_t (&raw)[R][C][4],uint32_t (&prev)[R][C][4],unsigned long long* stats,unsigned long long& bad,unsigned long long& checked){
    int g=lane>>2,t=lane&3,ng=k/32;
#pragma unroll
    for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
        int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
        size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
        if(stats&&(m*n<=40960||((row*n+col)&31)==0)){
            bad+=raw[i][j][q]!=fixed_dot32(a+32*ai,b+32*bi);++checked;
        }
        if constexpr(FAST)prev[i][j][q]=replay13(a+32*ai,b+32*bi,ap[ai],bp[bi],prev[i][j][q],raw[i][j][q]);
        else prev[i][j][q]=plane_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],prev[i][j][q],raw[i][j][q]);
    }
}
template<int R,int C> __device__ __forceinline__ void store13(uint32_t* out,int n,int r,int c,int lane,const uint32_t (&prev)[R][C][4]){
    int g=lane>>2,t=lane&3;
#pragma unroll
    for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
        int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
        uint32_t z=prev[i][j][q];out[size_t(row)*n+col]=(z&0x7fffffffu)?z:0u;
    }
}
template<int WARPS,int MODE,int R,int C,bool FAST> __global__ void direct13_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,const uint16_t* ah,const uint16_t* bh,
 const ExpPlanes* ap,const ExpPlanes* bp,uint32_t* out,int m,int n,int k,unsigned long long* stats){
    int lane=threadIdx.x&31,tile=blockIdx.x*WARPS+threadIdx.x/32;
    int nt=n/(8*C);if(tile>=(m/(16*R))*nt)return;
    int r=tile/nt*16*R,c=tile%nt*8*C,ng=k/32;uint32_t prev[R][C][4]={};
    unsigned long long bad=0,checked=0;
    for(int s=0;s<ng;++s){
        int64_t raw[R][C][4]={};
        produce13<MODE,R,C>(ad,bd,ah,bh,m,n,k,r,c,s,lane,raw);
        consume13<R,C,FAST>(a,b,ap,bp,m,n,k,r,c,s,lane,raw,prev,stats,bad,checked);
    }
    store13(out,n,r,c,lane,prev);
    if(stats&&checked){if(bad)atomicAdd(stats,bad);atomicAdd(stats+1,checked);}
}
__device__ __forceinline__ void pair_barrier13(int id){
    asm volatile("bar.sync %0, 64;"::"r"(id):"memory");
}
// Each pair uses two warps: producer performs MMA for group s while
// consumer replays group s-1. Barrier establishes shared-memory ordering.
// SERIAL=true uses identical roles but two barriers per group and no
// overlap; serves as an A/B control for shared-memory handoff costs.
template<int PAIRS,int MODE,int R,int C,bool FAST,bool SERIAL> __global__ void pipe13_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,const uint16_t* ah,const uint16_t* bh,
 const ExpPlanes* ap,const ExpPlanes* bp,uint32_t* out,int m,int n,int k,unsigned long long* stats){
    __shared__ int64_t ring[PAIRS][2][R*C*128];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,pair=warp/2,role=warp&1;
    int tile=blockIdx.x*PAIRS+pair,nt=n/(8*C);if(tile>=(m/(16*R))*nt)return;
    int r=tile/nt*16*R,c=tile%nt*8*C,ng=k/32,bid=pair+1;
    uint32_t prev[R][C][4]={};unsigned long long bad=0,checked=0;
    int loops=SERIAL?ng:ng+1;
    for(int iter=0;iter<loops;++iter){
        if(role==0&&iter<ng){
            int64_t raw[R][C][4]={};produce13<MODE,R,C>(ad,bd,ah,bh,m,n,k,r,c,iter,lane,raw);
#pragma unroll
            for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q)
                ring[pair][iter&1][((i*C+j)*4+q)*32+lane]=raw[i][j][q];
        }
        if constexpr(SERIAL)pair_barrier13(bid);
        int s=SERIAL?iter:iter-1;
        if(role==1&&s>=0){
            int64_t raw[R][C][4];
#pragma unroll
            for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q)
                raw[i][j][q]=ring[pair][s&1][((i*C+j)*4+q)*32+lane];
            consume13<R,C,FAST>(a,b,ap,bp,m,n,k,r,c,s,lane,raw,prev,stats,bad,checked);
        }
        pair_barrier13(bid);
    }
    if(role==1){
        store13(out,n,r,c,lane,prev);
        if(stats&&checked){if(bad)atomicAdd(stats,bad);atomicAdd(stats+1,checked);}
    }
}
