// SPDX-License-Identifier: ISC
// V30: independent owner rings, exact K32 order, early release, optional compact
// signed 48-bit raw results, L2 prefetch and a three-plane FP16 integer route.
// Included after scan_fold21, weight helpers and the established replay code.
#include <cuda/atomic>
#include <cuda_fp16.h>
#include <type_traits>
template<int D> HD inline unsigned ring30(unsigned s){return s%D;}
template<int D> static bool schedule30_cpu(){
    for(unsigned seed=1;seed<=128;++seed){
        unsigned seq[3][D],p[3]={},c[3]={},rng=seed;
        for(int o=0;o<3;++o)for(int j=0;j<D;++j)seq[o][j]=j;
        unsigned done=0;
        while(done<384){
            bool progress=false;
            for(int o=0;o<3;++o)if(p[o]<128&&seq[o][ring30<D>(p[o])]==p[o]){
                seq[o][ring30<D>(p[o])]=p[o]+1;++p[o];progress=true;
            }
            rng=rng*1664525u+1013904223u;
            for(int j=0;j<3;++j){unsigned o=(rng+j)%3;
                if(c[o]<128&&seq[o][ring30<D>(c[o])]==c[o]+1){
                    seq[o][ring30<D>(c[o])]=c[o]+D;++c[o];++done;progress=true;
                    if(rng&1)break;
                }
            }
            if(!progress)return false;
        }
        for(int o=0;o<3;++o)if(p[o]!=128||c[o]!=128)return false;
    }
    return true;
}
HD inline int digit30(int x,int p){
    int h=(x>=0?(x+256)/512:-((-x+256)/512)),l=x-512*h;
    return p==0?l:p==1?h:l+h;
}
HD inline int weight30(int p){return p==0?-511:p==1?261632:512;}
static bool arithmetic30_cpu(){
    int maxv=0;size_t checked=0;
    for(int a=0;a<256;++a)if((a&127)!=127){
        int x=fixed_fp8(uint8_t(a));
        for(int p=0;p<3;++p)maxv=std::max(maxv,std::abs(digit30(x,p)));
        for(int b=0;b<256;++b)if((b&127)!=127){
            int y=fixed_fp8(uint8_t(b));int64_t z=0;
            for(int p=0;p<3;++p)z+=int64_t(digit30(x,p))*digit30(y,p)*weight30(p);
            if(z!=int64_t(x)*y)return false;
            ++checked;
        }
    }
    // The 32-term FP16 integer dot fits a 24-bit significand in the worst case.
    bool ok=32ll*maxv*maxv<(1ll<<24)&&schedule30_cpu<2>()&&schedule30_cpu<3>()&&schedule30_cpu<4>();
    std::printf("[V30_CPU_GATE] finite_pairs=%zu max_digit=%d max_partial=%lld compact_bits=48 ring_model=%d %s\n",checked,maxv,32ll*maxv*maxv,int(ok),ok?"PASS":"FAIL");
    return ok;
}
__global__ void encode30_half(const uint8_t* in,uint8_t* packed,Meta15* meta,int rows,int k){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32,ng=k/32;
    if(id>=rows*ng)return;
    int row=id/ng,s=id%ng;uint8_t u=in[id*32+lane];int x=fixed_fp8(u);
    auto out=reinterpret_cast<__half*>(packed);
    for(int p=0;p<3;++p)out[index15<3,1,16>(p,row,s,rows,ng)+lane]=__int2half_rn(digit30(x,p));
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,x!=0);int e=(u>>3)&15;e=e?e:1;
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,x&&(e&(1<<j)));
    int lo=__reduce_min_sync(0xffffffffu,x?e:16),hi=__reduce_max_sync(0xffffffffu,x?e:0);
    if(!lane)meta[size_t(s)*rows+row]={q,lo,hi};
}
__device__ __forceinline__ unsigned acquire30(unsigned& v){
    return cuda::atomic_ref<unsigned,cuda::thread_scope_block>(v).load(cuda::memory_order_acquire);
}
__device__ __forceinline__ void publish30(unsigned& v,unsigned x){
    cuda::atomic_ref<unsigned,cuda::thread_scope_block>(v).store(x,cuda::memory_order_release);
}
template<bool HALF,bool PREF> __device__ __forceinline__ void raw30(
 const uint8_t* ad,const uint8_t* bd,int m,int n,int ng,int r,int c,int s,int lane,int64_t (&raw)[4][4]){
    int g=lane>>2,t=lane&3;
    if constexpr(PREF){
        if(s+1<ng){
            const uint8_t* a=ad+(HALF?2:1)*(HALF?index15<3,1,16>(0,r+g,s+1,m,ng):index15<5,1,16>(0,r+g,s+1,m,ng));
            const uint8_t* b=bd+(HALF?2:1)*(HALF?index15<3,1,8>(0,c+g,s+1,n,ng):index15<5,1,8>(0,c+g,s+1,n,ng));
            asm volatile("prefetch.global.L2 [%0]; prefetch.global.L2 [%1];"::"l"(a),"l"(b));
        }
    }
    if constexpr(!HALF){
#pragma unroll
        for(int p=0;p<5;++p){
            auto af=adj_a8(ad+index15<5,1,16>(p,r+g,s,m,ng)+4*t,32);
#pragma unroll
            for(int j=0;j<4;++j){
                auto bf=adj_b8(bd+index15<5,1,8>(p,c+8*j+g,s,n,ng)+4*t);
                int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                for(int q=0;q<4;++q)raw[j][q]+=int64_t(d[q])*toom_weight14<64>(p);
            }
        }
    }else{
        auto ah=reinterpret_cast<const uint16_t*>(ad);auto bh=reinterpret_cast<const uint16_t*>(bd);
#pragma unroll
        for(int p=0;p<3;++p){
            auto ap=ah+index15<3,1,16>(p,r+g,s,m,ng)+2*t;
            auto a0=adj_a16(ap,32);auto a1=adj_a16(ap+16,32);
#pragma unroll
            for(int j=0;j<4;++j){
                auto bp=bh+index15<3,1,8>(p,c+8*j+g,s,n,ng)+2*t;
                auto b0=adj_b16(bp);auto b1=adj_b16(bp+16);
                float d[4]={};adj_mma16(a0,b0,d);adj_mma16(a1,b1,d);
#pragma unroll
                for(int q=0;q<4;++q)raw[j][q]+=int64_t(__float2int_rz(d[q]))*weight30(p);
            }
        }
    }
}
__device__ __forceinline__ void finish30(uint32_t (&prev)[4][4],int tr,int tc,int n,int m,
 const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests){
    int lane=threadIdx.x&31,t=lane&3;
    uint32_t lo=0,hi=0;
#pragma unroll
    for(int j=0;j<4;++j)for(int v=0;v<4;++v){
        if(t==v){lo=scan_fold21(scan_fold21(lo,prev[j][0]),prev[j][1]);hi=scan_fold21(scan_fold21(hi,prev[j][2]),prev[j][3]);}
        lo=__shfl_sync(0xffffffffu,lo,v,4);hi=__shfl_sync(0xffffffffu,hi,v,4);
    }
    uint32_t words[16];
#pragma unroll
    for(int i=0;i<8;++i){words[i]=__shfl_sync(0xffffffffu,lo,4*i);words[8+i]=__shfl_sync(0xffffffffu,hi,4*i);}
    if(lane==0){
        uint32_t d[8],kk[8];for(int i=0;i<8;++i)kk[i]=key[i];blake3_keyed64(kk,words,d);
        size_t id=size_t(tr)*(n/32)+tc;
        if(digests)for(int i=0;i<8;++i)digests[id*8+i]=d[i];
        bool ok=true;for(int i=7;i>=0;--i){if(d[i]>bound[i]){ok=false;break;}if(d[i]<bound[i])break;}
        if(ok){uint32_t x=atomicAdd(count,1u);if(x<uint32_t((m/16)*(n/32)))hits[x]=(uint32_t(tr)<<16)|uint32_t(tc);}
    }
}
template<bool BOUNDS> __device__ __forceinline__ void replay30(
 const uint8_t* a,const uint8_t* b,const Meta15* am,const Meta15* bm,int m,int n,int k,int r,int c,int s,
 int lane,const int64_t (&raw)[4][4],uint32_t (&prev)[4][4]){
    int g=lane>>2,t=lane&3;
#pragma unroll
    for(int j=0;j<4;++j)for(int q=0;q<4;++q){
        int row=r+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
        const auto& aa=am[size_t(s)*m+row];const auto& bb=bm[size_t(s)*n+col];
        const uint8_t* ar=a+size_t(row)*k+32*s;const uint8_t* br=b+size_t(col)*k+32*s;
        if constexpr(BOUNDS)prev[j][q]=bounded15(ar,br,aa,bb,prev[j][q],raw[j][q]);
        else prev[j][q]=replay13(ar,br,aa.p,bb.p,prev[j][q],raw[j][q]);
    }
}
// Direct no-CTA-barrier reference: same prepacked producer/replay, no ring.
// Also allows half route to compete independently of the scheduling model.
template<int W,bool HALF,bool PREF,bool BOUNDS>
__global__ void ada_direct30(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests){
    int lane=threadIdx.x&31,tile=blockIdx.x*W+threadIdx.x/32,nc=n/32,ng=k/32;
    if(tile>=m/16*nc)return;
    int tr=tile/nc,tc=tile%nc;uint32_t prev[4][4]={};
    for(int s=0;s<ng;++s){
        int64_t raw[4][4]={};raw30<HALF,PREF>(ad,bd,m,n,ng,tr*16,tc*32,s,lane,raw);
        replay30<BOUNDS>(a,b,am,bm,m,n,k,tr*16,tc*32,s,lane,raw,prev);
    }
    finish30(prev,tr,tc,n,m,key,bound,count,hits,digests);
}
template<int OWN,int D,bool HALF,bool PREF,bool BOUNDS,bool COMPACT,bool SKIP>
__global__ void ada_hybrid30(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests){
    // Per-owner queues are CTA-local. All producer/consumer warps admitted
    // together; no cross-CTA spin dependency. Each slot carries 512 values.
    __shared__ unsigned seq[OWN][D];
    __shared__ uint32_t low[OWN][D][512];
    using H=typename std::conditional<COMPACT,int16_t,int32_t>::type;
    __shared__ H high[OWN][D][512];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,nc=n/32,ng=k/32;
    int base=blockIdx.x*OWN,total=m/16*nc;
    int valid=total-base<OWN?total-base:OWN;
    for(int i=threadIdx.x;i<OWN*D;i+=blockDim.x)seq[i/D][i%D]=i%D;
    __syncthreads();
    if(warp==0){
        unsigned next[OWN]={};int left=valid*ng,rr=0;
        while(left){
            int owner=-1;
            if(lane==0){
                for(int i=0;i<valid;++i){
                    int o=(rr+i)%valid;unsigned s=next[o];
                    if(s>=unsigned(ng))continue;
                    if(acquire30(seq[o][ring30<D>(s)])==s){owner=o;break;}
                    if constexpr(!SKIP)break;
                }
            }
            owner=__shfl_sync(0xffffffffu,owner,0);
            if(owner<0){__nanosleep(32);continue;}
            __syncwarp(); // propagate the leader's acquire before overwriting shared slot
            unsigned s=next[owner],slot=ring30<D>(s);int tile=base+owner;
            int64_t raw[4][4]={};raw30<HALF,PREF>(ad,bd,m,n,ng,tile/nc*16,tile%nc*32,s,lane,raw);
#pragma unroll
            for(int j=0;j<4;++j)for(int q=0;q<4;++q){
                int i=(j*4+q)*32+lane;int64_t x=raw[j][q];
                low[owner][slot][i]=uint32_t(x);high[owner][slot][i]=H(x>>32);
            }
            __syncwarp();if(!lane)publish30(seq[owner][slot],s+1);
            ++next[owner];--left;rr=(owner+1)%valid;
        }
    }else{
        int owner=warp-1;if(owner>=valid)return;
        int tile=base+owner,tr=tile/nc,tc=tile%nc;uint32_t prev[4][4]={};
        for(unsigned s=0;s<unsigned(ng);++s){
            unsigned slot=ring30<D>(s);
            // Each lane acquires the producer's release; all lanes finish
            // copying before lane 0 returns the slot, before expensive replay.
            while(acquire30(seq[owner][slot])!=s+1)__nanosleep(32);
            int64_t raw[4][4];
#pragma unroll
            for(int j=0;j<4;++j)for(int q=0;q<4;++q){
                int i=(j*4+q)*32+lane;
                raw[j][q]=int64_t(high[owner][slot][i])*4294967296ll+low[owner][slot][i];
            }
            __syncwarp();if(!lane)publish30(seq[owner][slot],s+D);
            replay30<BOUNDS>(a,b,am,bm,m,n,k,tr*16,tc*32,s,lane,raw,prev);
        }
        finish30(prev,tr,tc,n,m,key,bound,count,hits,digests);
    }
}
// Isolated real-operand stage diagnostics; no outputs count as mining.
// MODE 0: integer reconstruction only; 1: replay only from exact raw K32
// materialized by the first diagnostic pass; 2: FP16 reconstruction only.
// A bounded fixture keeps scratch traffic and WDDM dispatch length controlled.
template<int MODE> __global__ void lab30(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,int m,int n,int k,int64_t* rawbuf,uint32_t* sink,int jobs){
    int lane=threadIdx.x&31,tile=blockIdx.x*4+threadIdx.x/32,nc=n/32,ng=k/32;
    if(tile>=jobs)return;int r=tile/nc*16,c=tile%nc*32;
    uint32_t prev[4][4]={};uint32_t check=0;
    for(int s=0;s<ng;++s){
        int64_t raw[4][4]={};
        if constexpr(MODE==1){
            for(int j=0;j<4;++j)for(int q=0;q<4;++q)raw[j][q]=rawbuf[(size_t(tile)*ng+s)*512+(j*4+q)*32+lane];
            replay30<true>(a,b,am,bm,m,n,k,r,c,s,lane,raw,prev);
        }else{
            raw30<MODE==2,false>(ad,bd,m,n,ng,r,c,s,lane,raw);
            for(int j=0;j<4;++j)for(int q=0;q<4;++q){
                if constexpr(MODE==0)rawbuf[(size_t(tile)*ng+s)*512+(j*4+q)*32+lane]=raw[j][q];
                check^=uint32_t(raw[j][q])^uint32_t(raw[j][q]>>32);
            }
        }
    }
    if constexpr(MODE==1)for(int j=0;j<4;++j)for(int q=0;q<4;++q)check^=prev[j][q];
    sink[tile*32+lane]=check;
}

// Same-CTA mixed-unit probe: each role processes actual K32 inputs and writes
// a checksum and its own SM-clock span. No claim that these are mining rates.
// MODE: 0 INT8 all warps, 1 native FP8 all warps, 2 replay all warps,
// 3 INT8+replay, 4 FP8+replay. Mixed modes split roles equally.
template<int MODE> __global__ void units30(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,int m,int n,int k,const int64_t* rawbuf,uint32_t* sink,
 unsigned long long* spans,int jobs){
    int lane=threadIdx.x&31,warp=threadIdx.x/32,tile=blockIdx.x*4+warp,nc=n/32,ng=k/32;
    if(tile>=jobs)return;
    int r=tile/nc*16,c=tile%nc*32,g=lane>>2,t=lane&3;
    int role=MODE==0?0:MODE==1?1:MODE==2?2:warp<2?(MODE==3?0:1):2;
    int id[4][4]={};float fd[4][4]={};uint32_t prev[4][4]={};
    __syncthreads();unsigned long long start=clock64();
    for(int s=0;s<ng;++s){
        if(role==2){
            int64_t raw[4][4];
#pragma unroll
            for(int j=0;j<4;++j)for(int q=0;q<4;++q)raw[j][q]=rawbuf[(size_t(tile)*ng+s)*512+(j*4+q)*32+lane];
            replay30<true>(a,b,am,bm,m,n,k,r,c,s,lane,raw,prev);
        }else if(role==0){
            auto af=adj_a8(ad+index15<5,1,16>(0,r+g,s,m,ng)+4*t,32);
#pragma unroll
            for(int j=0;j<4;++j){
                auto bf=adj_b8(bd+index15<5,1,8>(0,c+8*j+g,s,n,ng)+4*t);
                adj_mma8(af,bf,id[j]);
            }
        }else{
            auto af=adj_a8(a+size_t(r+g)*k+32*s+4*t,k);
#pragma unroll
            for(int j=0;j<4;++j){
                auto bf=adj_b8(b+size_t(c+8*j+g)*k+32*s+4*t);
                float* z=fd[j];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(af.v[0]),"r"(af.v[1]),"r"(af.v[2]),"r"(af.v[3]),"r"(bf.v[0]),"r"(bf.v[1]));
            }
        }
    }
    unsigned long long end=clock64();uint32_t check=0;
#pragma unroll
    for(int j=0;j<4;++j)for(int q=0;q<4;++q)check^=role==0?uint32_t(id[j][q]):role==1?__float_as_uint(fd[j][q]):prev[j][q];
    sink[tile*32+lane]=check;
    if(!lane){spans[tile*3]=start;spans[tile*3+1]=end;spans[tile*3+2]=role;}
}
