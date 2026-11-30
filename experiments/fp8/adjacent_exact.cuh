// SPDX-License-Identifier: ISC
// Alpha 0.12: adjacent-modulus recovery, register-tiled MMA, and exact fused sparse replay.
// All approximate floating-point paths are diagnostic candidates only.
HD inline int64_t round_shift_signed(int64_t x,int sh){
    if(!sh)return x;
    int64_t v=int64_t(1)<<(sh-1);
    return x<0?-((-x+v)>>sh):(x+v)>>sh;
}
HD inline int mod255_center(int64_t x){
    int r=int(x%255);if(r>127)r-=255;if(r<-127)r+=255;return r;
}
// x = low + 256*q, x mod255 = (low+q) mod255.
// Nearest q in its congruence class, no general division by 65280.
HD inline int64_t recover65280(int d255,int d256,int64_t estimate){
    int low=int(uint32_t(d256)&255u);
    int64_t q=round_shift_signed(estimate-low,8);
    int e=mod255_center(int64_t(d255)-low-q);
    return (q+e)*256+low;
}
HD inline int64_t recover256(int d256,int64_t estimate){
    int low=int(uint32_t(d256)&255u);
    return round_shift_signed(estimate-low,8)*256+low;
}
static bool adjacent_cpu_gate(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    auto ap=host_planes(a),bp=host_planes(b);int ng=k/32;size_t bad=0;uint64_t samples=0;
    for(int r=0;r<m;++r)for(int c=0;c<n;++c){
        uint32_t prev=0;
        for(int s=0;s<ng;++s){
            size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
            const uint8_t* ar=a.data()+32*ai;const uint8_t* br=b.data()+32*bi;
            int64_t raw=fixed_dot32(ar,br);int d0=int(raw%255),d1=int(raw%256);
            if(((r*n+c+s)&63)==0){
                d0=d1=0;
                for(int j=0;j<32;++j){
                    int x=fixed_fp8(ar[j]),y=fixed_fp8(br[j]);
                    d0+=residue_byte<255>(x)*residue_byte<255>(y);
                    int u=int(uint32_t(x)&255u),v=int(uint32_t(y)&255u);
                    d1+=(u>=128?u-256:u)*(v>=128?v-256:v);
                }
                ++samples;
            }
            int64_t z=recover65280(d0,d1,raw+32639);
            bad+=z!=raw;bad+=recover65280(d0,d1,raw-32639)!=raw;
            bad+=recover256(d1,raw+127)!=raw;bad+=recover256(d1,raw-127)!=raw;
            prev=plane_replay(ar,br,ap[ai],bp[bi],prev,z);
        }
        bad+=((prev&0x7fffffffu)?prev:0u)!=ref[size_t(r)*n+c];
    }
    std::printf("[ADJ_CPU] shape=%s bad=%zu independently_multiplied=%llu %s\n",shape,bad,(unsigned long long)samples,bad?"FAIL":"PASS");return !bad;
}
template<bool FACTOR> __global__ void adjacent_encode(const uint8_t* in,uint8_t* res,uint16_t* half,ExpPlanes* ep,int* shifts,int size){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=size/32)return;
    int i=32*id+lane;uint8_t u=in[i];int x=fixed_fp8(u),mag=x<0?-x:x,shift=0;
    if constexpr(FACTOR)shift=__reduce_min_sync(0xffffffffu,mag?__ffs(mag)-1:18);
    int v=x/int(1u<<shift);
    res[i]=uint8_t(residue_byte<255>(v));res[size+i]=uint8_t(uint32_t(v)&255u);
    unsigned sign=(u&128u)<<8,e=(u>>3)&15,m=u&7;
    half[i]=e?uint16_t(sign|((e+8)<<10)|(m<<7)):m==0?uint16_t(sign):m==1?uint16_t(sign|(6<<10)):m<4?uint16_t(sign|(7<<10)|((m-2)<<9)):uint16_t(sign|(8<<10)|((m-4)<<8));
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,x!=0);int ex=e?int(e):1;
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,x&&(ex&(1<<j)));
    if(!lane){ep[id]=q;shifts[id]=shift;}
}
struct AFrag {uint32_t v[4];};
struct BFrag {uint32_t v[2];};
__device__ __forceinline__ AFrag adj_a8(const uint8_t* p,int k){return {{factor_load4(p),factor_load4(p+8*k),factor_load4(p+16),factor_load4(p+8*k+16)}};}
__device__ __forceinline__ BFrag adj_b8(const uint8_t* p){return {{factor_load4(p),factor_load4(p+16)}};}
__device__ __forceinline__ AFrag adj_a16(const uint16_t* p,int k){return {{half2bits(p),half2bits(p+8*k),half2bits(p+8),half2bits(p+8*k+8)}};}
__device__ __forceinline__ BFrag adj_b16(const uint16_t* p){return {{half2bits(p),half2bits(p+8)}};}
__device__ __forceinline__ void adj_mma8(const AFrag& a,const BFrag& b,int* d){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]):"r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
__device__ __forceinline__ void adj_mma16(const AFrag& a,const BFrag& b,float* d){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
// R,C are the number of base 16x8 tiles per warp. Fragment loads are shared
// across the row/column tile. The K32 carry is maintained independently.
template<int WARPS,int R,int C,bool FACTOR,bool SINGLE,bool CHAIN> __global__ void adjacent_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ar,const uint8_t* br,const uint16_t* ah,const uint16_t* bh,
 const ExpPlanes* ap,const ExpPlanes* bp,const int* ash,const int* bsh,uint32_t* out,int m,int n,int k,unsigned long long* stats){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*WARPS+threadIdx.x/32;
    int nt=n/(8*C);if(tile>=(m/(16*R))*nt)return;
    int r=tile/nt*16*R,c=tile%nt*8*C,ng=k/32;
    uint32_t prev[R][C][4]={};unsigned long long bad=0,checked=0,errmax=0;
    for(int s=0;s<ng;++s){
        int d0[R][C][4]={},d1[R][C][4]={};
        float f0[R][C][4]={},f1[R][C][4]={};
#pragma unroll
        for(int p=SINGLE?1:0;p<2;++p){
            AFrag af[R];BFrag bf[C];
#pragma unroll
            for(int i=0;i<R;++i)af[i]=adj_a8(ar+(size_t(p)*m+r+16*i+g)*k+32*s+4*t,k);
#pragma unroll
            for(int j=0;j<C;++j)bf[j]=adj_b8(br+(size_t(p)*n+c+8*j+g)*k+32*s+4*t);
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
            for(int i=0;i<R;++i)for(int j=0;j<C;++j)adj_mma16(af[i],bf[j],(CHAIN||!p)?f0[i][j]:f1[i][j]);
        }
#pragma unroll
        for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
            int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
            size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
            int64_t est=__float2ll_rn(f0[i][j][q]*262144.0f)+__float2ll_rn(f1[i][j][q]*262144.0f);
            int sh=FACTOR?ash[ai]+bsh[bi]:0;
            int64_t e=round_shift_signed(est,sh);
            int64_t scaled=SINGLE?recover256(d1[i][j][q],e):recover65280(d0[i][j][q],d1[i][j][q],e);
            int64_t raw=scaled*(int64_t(1)<<sh);
            if(stats&&(m*n<=40960||((row*n+col)&31)==0)){
                int64_t truth=fixed_dot32(a+32*ai,b+32*bi);bad+=raw!=truth;++checked;
                int64_t err=e-truth/(int64_t(1)<<sh);unsigned long long er=err<0?-err:err;
                if(er>errmax)errmax=er;
            }
            prev[i][j][q]=plane_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],prev[i][j][q],raw);
        }
    }
#pragma unroll
    for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
        int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
        uint32_t z=prev[i][j][q];out[size_t(row)*n+col]=(z&0x7fffffffu)?z:0u;
    }
    if(stats&&checked){if(bad)atomicAdd(stats,bad);atomicAdd(stats+1,checked);if(errmax)atomicMax(stats+2,errmax);}
}
// Exact fusion: when high-limb scale is >= B200 alignment quantum,
// every high product is exactly divisible. Correct just changed products
// in the ALIGNED domain instead of restoring raw and doing a second scan.
// For the other groups use unchanged exact sparse restore + plane replay.
HD inline uint32_t sparse_aligned_replay(const uint8_t* a,const uint8_t* b,SparseMeta am,SparseMeta bm,
 const ExpPlanes& ap,const ExpPlanes& bp,uint32_t prev,int64_t high,bool* fused=nullptr){
    ProductPlanes pp=add_planes(ap,bp);if(!pp.nz){if(fused)*fused=true;return prev;}
    Term ct=carry(prev);int anchor=plane_max(pp);if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
    int delta=am.shift+bm.shift-(anchor-7);
    if(delta<0){if(fused)*fused=false;return plane_replay(a,b,ap,bp,prev,sparse_restore(a,b,am,bm,high));}
    if(fused)*fused=true;
    int64_t scale=int64_t(1)<<delta,sum=high*scale+aligned(ct,anchor);
    uint32_t mask=(am.mask|bm.mask)&pp.nz;
    while(mask){
        int i=first32(mask);mask&=mask-1;
        int x=high_limb(fixed_fp8(a[i]),am.shift),y=high_limb(fixed_fp8(b[i]),bm.shift);
        sum+=aligned(product(a[i],b[i]),anchor)-int64_t(x*y)*scale;
    }
    return finish_window(sum,anchor);
}
static bool fused_cpu_gate(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    auto ap=host_planes(a),bp=host_planes(b);int ng=k/32;bool ok=true;
    for(int w: {7,9,10}){
        std::vector<SparseMeta> am(ap.size()),bm(bp.size());
        for(size_t i=0;i<am.size();++i)am[i]=sparse_meta_cpu(a.data()+32*i,w);
        for(size_t i=0;i<bm.size();++i)bm[i]=sparse_meta_cpu(b.data()+32*i,w);
        uint64_t hits=0,groups=0;size_t bad=0;
        for(int r=0;r<m;++r)for(int c=0;c<n;++c){
            uint32_t prev=0;
            for(int s=0;s<ng;++s){
                size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
                const uint8_t* ar=a.data()+32*ai;const uint8_t* br=b.data()+32*bi;
                int64_t high=0;for(int i=0;i<32;++i)high+=int64_t(high_limb(fixed_fp8(ar[i]),am[ai].shift))*high_limb(fixed_fp8(br[i]),bm[bi].shift);
                bool f=false;uint32_t x=sparse_aligned_replay(ar,br,am[ai],bm[bi],ap[ai],bp[bi],prev,high,&f);
                uint32_t y=group(ar,br,prev);bad+=x!=y;prev=x;hits+=f;++groups;
            }
            bad+=((prev&0x7fffffffu)?prev:0u)!=ref[size_t(r)*n+c];
        }
        std::printf("[FUSED_CPU] shape=%s width=%d bad=%zu fused_pct=%.6f groups=%llu %s\n",shape,w,bad,100.0*hits/groups,(unsigned long long)groups,bad?"FAIL":"PASS");ok=ok&&!bad;
    }
    return ok;
}
template<int WARPS,int WIDTH,int R,int C,bool FUSED> __global__ void tiled_sparse_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,const uint16_t* ah,const uint16_t* bh,
 const SparseMeta* am,const SparseMeta* bm,const ExpPlanes* ap,const ExpPlanes* bp,uint32_t* out,int m,int n,int k,unsigned long long* stats){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*WARPS+threadIdx.x/32;
    int nt=n/(8*C);if(tile>=(m/(16*R))*nt)return;
    int r=tile/nt*16*R,c=tile%nt*8*C,ng=k/32;
    uint32_t prev[R][C][4]={};unsigned long long bad=0,checked=0;
    for(int s=0;s<ng;++s){
        int32_t h[R][C][4]={};
        if constexpr(WIDTH==7){
            AFrag af[R];BFrag bf[C];
#pragma unroll
            for(int i=0;i<R;++i)af[i]=adj_a8(ad+size_t(r+16*i+g)*k+32*s+4*t,k);
#pragma unroll
            for(int j=0;j<C;++j)bf[j]=adj_b8(bd+size_t(c+8*j+g)*k+32*s+4*t);
#pragma unroll
            for(int i=0;i<R;++i)for(int j=0;j<C;++j)adj_mma8(af[i],bf[j],h[i][j]);
        }else{
            float f0[R][C][4]={},f1[R][C][4]={};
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
            for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q)h[i][j][q]=__float2int_rz(f0[i][j][q])+__float2int_rz(f1[i][j][q]);
        }
#pragma unroll
        for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
            int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
            size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
            if(stats&&(m*n<=40960||((row*n+col)&31)==0)){
                int64_t raw=sparse_restore(a+32*ai,b+32*bi,am[ai],bm[bi],h[i][j][q]);
                bad+=raw!=fixed_dot32(a+32*ai,b+32*bi);++checked;
            }
            if constexpr(FUSED)prev[i][j][q]=sparse_aligned_replay(a+32*ai,b+32*bi,am[ai],bm[bi],ap[ai],bp[bi],prev[i][j][q],h[i][j][q]);
            else prev[i][j][q]=plane_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],prev[i][j][q],sparse_restore(a+32*ai,b+32*bi,am[ai],bm[bi],h[i][j][q]));
        }
    }
#pragma unroll
    for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
        int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
        uint32_t z=prev[i][j][q];out[size_t(row)*n+col]=(z&0x7fffffffu)?z:0u;
    }
    if(stats&&checked){if(bad)atomicAdd(stats,bad);atomicAdd(stats+1,checked);}
}
