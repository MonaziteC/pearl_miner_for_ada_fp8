// SPDX-License-Identifier: ISC
// V31 exact replay: apply narrow-domain proof before exponent search.
// No change to the consensus K32 order, carry, per-product truncation or fold.
struct Meta31 {
    ExpPlanes ep;
    ProductPlanes tz; // 5 bitplanes, ctz(abs(fixed_fp8)), zero excluded
    uint32_t range;   // [4:0] min exponent, [9:5] max exponent, [14:10] min ctz
};
HD inline int tz31(uint32_t x){
    if(!x)return 31;
#ifdef __CUDA_ARCH__
    return __ffs(x)-1;
#else
    int n=0;while(!(x&1u)){++n;x>>=1;}return n;
#endif
}
HD inline int min31(const ExpPlanes& p){
    uint32_t m=p.nz;int v=0;
    if(!m)return 16;
    for(int j=3;j>=0;--j){uint32_t z=m&~p.b[j];if(z)m=z;else{v|=1<<j;m&=p.b[j];}}
    return v;
}
HD inline int max31(const ExpPlanes& p){
    uint32_t m=p.nz;int v=0;
    for(int j=3;j>=0;--j){uint32_t z=m&p.b[j];if(z){m=z;v|=1<<j;}}
    return v;
}
HD inline uint32_t range31(const ExpPlanes& p,int t=0){return uint32_t(min31(p)|(max31(p)<<5)|(t<<10));}
HD inline Meta31 host31(const uint8_t* a){
    Meta31 m{};m.ep=make_planes(a);int mn=31;
    for(int i=0;i<32;++i){
        int v=fixed_fp8(a[i]);if(!v)continue;int t=tz31(uint32_t(v<0?-v:v));mn=mn<t?mn:t;
        m.tz.nz|=1u<<i;
        for(int j=0;j<5;++j)if(t&(1<<j))m.tz.b[j]|=1u<<i;
    }
    m.range=range31(m.ep,mn);return m;
}
// Lexicographic less-than from low to high, each step is a 3-input boolean
// function; nvcc may lower to LOP3. No branch on individual exponent lanes.
template<int N> HD inline uint32_t lt31(const uint32_t* p,uint32_t nz,int bound){
    if(bound<=0)return 0;
    if(bound>=(1<<N))return nz;
    uint32_t v=0;
#pragma unroll
    for(int j=0;j<N;++j)v=(bound&(1<<j))?(~p[j]|v):(~p[j]&v);
    return v&nz;
}
HD inline uint32_t tail_exact31(const ProductPlanes& a,const ProductPlanes& b,uint32_t mask,int sh){
    uint32_t v[6],c=0;
#pragma unroll
    for(int j=0;j<5;++j){uint32_t x=a.b[j],y=b.b[j],xy=x^y;v[j]=xy^c;c=(x&y)|(xy&c);}
    v[5]=c;
    return lt31<6>(v,mask,sh);
}
struct Stats31{
    unsigned long long groups=0,empty=0,carry_anchor=0,no_residue=0,candidates=0,nonzero=0,narrow=0,bad=0;
};
HD inline int32_t finish_residue31(uint8_t a,uint8_t b,uint32_t mask){
    // Unsigned modulo multiplication is exact for the requested low bits,
    // even if the full magnitude product exceeds 32 bits.
    int x=fixed_fp8(a),y=fixed_fp8(b);
    uint32_t u=uint32_t(x<0?-x:x),v=uint32_t(y<0?-y:y);
    uint32_t z=(u*v)&mask;
    return ((a^b)&128)?-int32_t(z):int32_t(z);
}
HD inline uint32_t finish_i31(int32_t sum,int anchor){
    if(!sum)return 0;
    uint32_t sign=sum<0?0x80000000u:0;
    uint32_t mag=sum<0?0u-uint32_t(sum):uint32_t(sum);
    int w=bits(mag),e=anchor+w-26;
    if(e < -126)return finish_window(sum,anchor);
    mag=w>24?mag>>(w-24):mag<<(24-w);
    return sign|(uint32_t(e+127)<<23)|(mag&0x7fffffu);
}
// M=0 upper/lower bounds + exact exponent mask
// M=1 conservative row exponent intersection
// M=2 min-ctz bound + conservative tail intersection
// M=3 exact tail bitplane addition (only when intersection nonempty)
// M=4 same as 3, unsigned modulo residual + signed32 finish
// M=5 same as 1, unsigned modulo residual + signed32 finish
template<int M,bool PROFILE=false> HD inline uint32_t replay31(
 const uint8_t* a,const uint8_t* b,const Meta31& am,const Meta31& bm,uint32_t prev,int64_t raw,Stats31* stats=nullptr){
    if constexpr(PROFILE)++stats->groups;
    uint32_t active=am.ep.nz&bm.ep.nz;
    if(!active){if constexpr(PROFILE){++stats->empty;++stats->no_residue;}return prev;}
    Term ct=carry(prev);
    int alo=am.range&31,blo=bm.range&31;
    int upper=int((am.range>>5)&31)+int((bm.range>>5)&31)-14;
    int anchor=ct.sig?ct.exp:-139;
    bool direct=anchor>=upper;
    if constexpr(PROFILE)stats->carry_anchor+=direct;
    ProductPlanes pp{};bool made=false;
    if(!direct){
        pp=add_planes(am.ep,bm.ep);made=true;int top=plane_max(pp);
        if(top>anchor)anchor=top;
    }
    int sh=anchor-7;int64_t sum;
    if(sh>0){
        uint32_t mask=0;
        if constexpr(M==2||M==3||M==4){
            int ta=(am.range>>10)&31,tb=(bm.range>>10)&31;
            if(ta+tb<sh){
                mask=lt31<5>(am.tz.b,active,sh-tb)&lt31<5>(bm.tz.b,active,sh-ta);
                if constexpr(M==3||M==4)if(mask)mask=tail_exact31(am.tz,bm.tz,mask,sh);
            }
        }else{
            int threshold=anchor-5;
            if(alo+blo<threshold){
                if constexpr(M==0){
                    if(!made)pp=add_planes(am.ep,bm.ep);
                    mask=plane_lt(pp,threshold);
                }else{
                    mask=lt31<4>(am.ep.b,active,threshold-blo)&lt31<4>(bm.ep.b,active,threshold-alo);
                }
            }
        }
        int32_t residual=0;uint32_t low=(uint32_t(1)<<sh)-1;
        if constexpr(PROFILE){stats->candidates+=pop32(mask);stats->no_residue+=!mask;}
        while(mask){
            int i=first32(mask);mask&=mask-1;
            int32_t r;
            if constexpr(M==4||M==5)r=finish_residue31(a[i],b[i],low);
            else{
                Term t=product(a[i],b[i]);uint32_t z=((t.sig>>17)<<(t.exp+12))&low;
                r=t.neg?-int32_t(z):int32_t(z);
            }
            if constexpr(PROFILE)stats->nonzero+=r!=0;
            residual+=r;
        }
        int64_t x=raw-residual;
#ifdef __CUDA_ARCH__
        sum=x>>sh;
#else
        sum=x/(int64_t(1)<<sh);
#endif
    }else{
        if constexpr(PROFILE)++stats->no_residue;
        sum=raw*(int64_t(1)<<(-sh));
    }
    // If carry is at least one exponent above every product, the complete
    // window magnitude <=32*(225<<18)+(0xffffff<<2)<INT32_MAX.
    bool narrow=anchor>upper;
    if constexpr(PROFILE)stats->narrow+=narrow;
    if constexpr(M==4||M==5){
        if(narrow){
            int32_t c=ct.neg?-int32_t(ct.sig<<2):int32_t(ct.sig<<2);
            return finish_i31(int32_t(sum)+c,anchor);
        }
    }
    int64_t total=sum+(direct?(ct.neg?-int64_t(ct.sig<<2):int64_t(ct.sig<<2)):aligned(ct,anchor));
#ifdef __CUDA_ARCH__
    return finish_normal(total,anchor);
#else
    return finish_window(total,anchor);
#endif
}
template<int M> static bool cpu_mode31(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,int m,int n,int k,Stats31& st){
    unsigned rng=0xa7c30031u;auto rnd=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;};
    for(int job=0;job<512;++job){
        int r=int(rnd()%m),c=int(rnd()%n);uint32_t prev=0;
        for(int s=0;s<k/32;++s){
            uint8_t ax[32],bx[32];const uint8_t* ar=a.data()+size_t(r)*k+s*32,*br=b.data()+size_t(c)*k+s*32;
            if(job>=256){
                for(int i=0;i<32;++i){
                    unsigned u=rnd()%256,v=rnd()%256;
                    if((u&127)==127)u^=1;if((v&127)==127)v^=1;
                    if(job>=384){if((i+s)%7==0)u=0;if((i+s)%11==0)v=128;}
                    if(job>=448&&s%4==0){u=(i&1)?126:254;v=126;}
                    ax[i]=uint8_t(u);bx[i]=uint8_t(v);
                }
                ar=ax;br=bx;
            }
            int64_t raw=0;for(int i=0;i<32;++i)raw+=int64_t(fixed_fp8(ar[i]))*fixed_fp8(br[i]);
            auto am=host31(ar),bm=host31(br);
            uint32_t expected=group(ar,br,prev);
            uint32_t got=replay31<M,true>(ar,br,am,bm,prev,raw,&st);
            if(got!=expected){++st.bad;return false;}prev=expected;
        }
    }
    return true;
}
static bool cpu_gate31(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,int m,int n,int k){
    bool ok=true;
#define CPU31(M) {Stats31 st{};bool pass=cpu_mode31<M>(a,b,m,n,k,st);ok=ok&&pass;std::printf("[REPLAY31_CPU_GATE] mode=%d groups=%llu carry_anchor=%llu no_candidates=%llu candidates=%llu nonzero=%llu narrow=%llu bad=%llu %s\n",M,st.groups,st.carry_anchor,st.no_residue,st.candidates,st.nonzero,st.narrow,st.bad,pass?"PASS":"FAIL");}
    CPU31(0);CPU31(1);CPU31(2);CPU31(3);CPU31(4);CPU31(5);
#undef CPU31
    return ok;
}
// Q-major metadata and optional preencoded Toom planes. B may be reused
// only under existing authenticated generation cache checks.
template<bool PACK> __global__ void encode31(const uint8_t* in,const uint8_t* lut,uint8_t* out,Meta31* meta,int rows,int k){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32,ng=k/32;
    if(id>=rows*ng)return;
    int row=id%rows,s=id/rows;
    uint8_t u=in[size_t(row)*k+s*32+lane];int x=fixed_fp8(u),e=(u>>3)&15;e=e?e:1;
    int t=tz31(uint32_t(x<0?-x:x));
    Meta31 v{};v.ep.nz=__ballot_sync(0xffffffffu,x!=0);v.tz.nz=v.ep.nz;
#pragma unroll
    for(int j=0;j<4;++j)v.ep.b[j]=__ballot_sync(0xffffffffu,x&&(e&(1<<j)));
#pragma unroll
    for(int j=0;j<5;++j)v.tz.b[j]=__ballot_sync(0xffffffffu,x&&(t&(1<<j)));
    int lo=__reduce_min_sync(0xffffffffu,x?e:16),hi=__reduce_max_sync(0xffffffffu,x?e:0),tz=__reduce_min_sync(0xffffffffu,t);
    v.range=uint32_t(lo|(hi<<5)|(tz<<10));
    if(!lane)meta[size_t(s)*rows+row]=v;
    if constexpr(PACK)for(int p=0;p<5;++p)out[((size_t(s)*5+p)*rows+row)*32+lane]=__ldg(lut+int(u)*5+p);
}
// Diagnostic raw inputs prepared once for identical replay-only timing.
__device__ __forceinline__ int row31(int id,int m){return int((uint32_t(id)*2654435761u)%uint32_t(m));}
__device__ __forceinline__ int col31(int id,int n){return int((uint32_t(id)*2246822519u+19u)%uint32_t(n));}
__global__ void lab31_raw(const uint8_t* a,const uint8_t* b,int m,int n,int k,int jobs,int64_t* raw){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=jobs)return;
    int r=row31(id,m),c=col31(id,n),ng=k/32;
    for(int s=0;s<ng;++s){int64_t x=0;for(int i=0;i<32;++i)x+=int64_t(fixed_fp8(a[size_t(r)*k+s*32+i]))*fixed_fp8(b[size_t(c)*k+s*32+i]);raw[size_t(id)*ng+s]=x;}
}
template<int M,bool PROFILE> __global__ void lab31_replay(const uint8_t* a,const uint8_t* b,const Meta31* am,const Meta31* bm,
 int m,int n,int k,int jobs,const int64_t* raw,uint32_t* out,Stats31* stats){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=jobs)return;
    int r=row31(id,m),c=col31(id,n),ng=k/32;uint32_t prev=0;Stats31 st{};
    for(int s=0;s<ng;++s){
        auto ar=a+size_t(r)*k+s*32,br=b+size_t(c)*k+s*32;const auto& aa=am[size_t(s)*m+r];const auto& bb=bm[size_t(s)*n+c];
        auto x=raw[size_t(id)*ng+s];uint32_t next;
        if constexpr(M<0)next=replay13(ar,br,aa.ep,bb.ep,prev,x);
        else next=replay31<M,PROFILE>(ar,br,aa,bb,prev,x,&st);
        if constexpr(PROFILE)st.bad+=next!=group(ar,br,prev);
        prev=next;
    }
    out[id]=prev;
    if constexpr(PROFILE){
        atomicAdd(&stats->groups,st.groups);atomicAdd(&stats->empty,st.empty);
        atomicAdd(&stats->carry_anchor,st.carry_anchor);atomicAdd(&stats->no_residue,st.no_residue);
        atomicAdd(&stats->candidates,st.candidates);atomicAdd(&stats->nonzero,st.nonzero);
        atomicAdd(&stats->narrow,st.narrow);atomicAdd(&stats->bad,st.bad);
    }
}

// V22 fused geometry, no dedicated producer or intermediate rings.
// L=0 fused digits + local exponent bounds; L=1 prepacked metadata only;
// L=2 B digit cache + prepacked metadata; L=3 both operands prepacked.
template<int R,int C,int M,int L,bool MAD=false,bool SPLIT=false>
__global__ void ada_fused31(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta31* am,const Meta31* bm,const uint64_t* lut,int m,int n,int k,
 const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR;
    static_assert(W<=8,"CTA warp count");
    static_assert(L!=0||M==0||M==1||M==5,"tail modes require metadata");
    __shared__ __align__(16) uint8_t enc[5][ROWS][32];
    __shared__ __align__(16) uint8_t src[ROWS][32];
    __shared__ Meta31 meta[ROWS];
    __shared__ uint64_t table[L==3?1:256];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,nc=n/BR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,tr=r0/16+wr,tc=c0/32+wc,ng=k/32;
    if(cb>=nc)return;
    if constexpr(L!=3){for(int i=threadIdx.x;i<256;i+=W*32)table[i]=lut[i];__syncthreads();}
    uint32_t prev[4][4]={};
    for(int s=0;s<ng;++s){
        int part=lane&7,sub=lane>>3;
        for(int row=warp*4+sub;row<ROWS;row+=W*4){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR,rows=ar?m:n;
            uint32_t x=factor_load4((ar?a:b)+size_t(idx)*k+s*32+4*part);
            *reinterpret_cast<uint32_t*>(&src[row][4*part])=x;
            if constexpr(L!=0){if(!part)meta[row]=(ar?am:bm)[size_t(s)*rows+idx];}
            if(L==3||(L==2&&!ar)){
                const uint8_t* in=ar?ad:bd;
#pragma unroll
                for(int p=0;p<5;++p)*reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=factor_load4(in+((size_t(s)*5+p)*rows+idx)*32+4*part);
            }else{
                uint64_t v[4];
#pragma unroll
                for(int i=0;i<4;++i)v[i]=table[uint8_t(x>>(8*i))];
                uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
                uint32_t ex=(x>>3)&0x0f0f0f0fu,en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;ex|=(~en)&nz;
                ExpPlanes ep{};
#pragma unroll
                for(int p=0;p<5;++p){
                    uint32_t q=0;
#pragma unroll
                    for(int i=0;i<4;++i)q|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
                    *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=q;
                    if constexpr(L==0){
                        uint32_t mask=p==4?nz:((ex>>p)&nz&0x01010101u);
                        mask=((mask*0x01020408u)>>24)<<(4*part);
                        mask|=__shfl_xor_sync(0xffffffffu,mask,4,8);mask|=__shfl_xor_sync(0xffffffffu,mask,2,8);mask|=__shfl_xor_sync(0xffffffffu,mask,1,8);
                        if(p==4)ep.nz=mask;else ep.b[p]=mask;
                    }
                }
                if constexpr(L==0)if(!part){meta[row].ep=ep;meta[row].range=range31(ep);}
            }
        }
        __syncthreads();
        int64_t raw[4][4]={};int low[4][4]={},high[4][4]={};
#pragma unroll
        for(int p=0;p<5;++p){
            auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
#pragma unroll
            for(int j=0;j<4;++j){
                auto bf=adj_b8(&enc[p][AR+wc*32+j*8+g][4*t]);int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                for(int q=0;q<4;++q){
                    int weight=toom_weight14<64>(p);
                    if constexpr(SPLIT){low[j][q]+=d[q]*weight_lo28<64>(p);high[j][q]+=d[q]*weight_hi28<64>(p);}
                    else if constexpr(MAD){int64_t v;asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(d[q]),"r"(weight),"l"(raw[j][q]));raw[j][q]=v;}
                    else raw[j][q]+=int64_t(d[q])*weight;
                }
            }
        }
#pragma unroll
        for(int j=0;j<4;++j)for(int q=0;q<4;++q){
            int row=wr*16+g+(q>=2?8:0),col=AR+wc*32+j*8+2*t+(q&1);
            int64_t value=SPLIT?int64_t(low[j][q])+4096ll*high[j][q]:raw[j][q];
            prev[j][q]=replay31<M>(src[row],src[col],meta[row],meta[col],prev[j][q],value);
        }
        __syncthreads();
    }
    finish30(prev,tr,tc,n,m,key,bound,count,hits,digests);
}
