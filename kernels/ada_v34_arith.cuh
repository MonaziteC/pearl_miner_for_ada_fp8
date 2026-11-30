// SPDX-License-Identifier: ISC
// V34: fused warp-row packing, exact 3-plane FP16 integer dots,
// and exact high-lattice dot + sparse original-product restoration.
// Native FP8/CRT is a separate diagnostic, never selectable for mining.
HD inline int digit34(int x,int p){
    int h=x>=0?(x+256)/512:-((-x+256)/512),l=x-512*h;
    return p==0?l:p==1?h:l+h;
}
HD inline int64_t restore34(int l,int h,int z){
    return int64_t(h)*262144ll+int64_t(z-l-h)*512ll+l;
}
template<int S> HD inline bool high34(uint8_t x){return ((x>>3)&15)>=S+1;}
template<int S> HD inline uint32_t low34(const ExpPlanes& p){
    if constexpr(S==8)return ~p.b[3]|~(p.b[0]|p.b[1]|p.b[2]);
    else return ~p.b[3]|~(p.b[1]|p.b[2]);
}
template<int S> HD inline uint32_t replay_high34(const uint8_t* a,const uint8_t* b,
 const ExpPlanes& ap,const ExpPlanes& bp,uint32_t prev,int high){
    ProductPlanes pp=add_planes(ap,bp);if(!pp.nz)return prev;
    Term ct=carry(prev);int anchor=plane_max(pp);
    if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
    int delta=2*S-(anchor-7);
    if(delta<0||delta>30)return group(a,b,prev);
    int64_t sum=int64_t(high)*(int64_t(1)<<delta)+aligned(ct,anchor);
    uint32_t mask=pp.nz&(low34<S>(ap)|low34<S>(bp));
    while(mask){int i=first32(mask);mask&=mask-1;sum+=aligned(product(a[i],b[i]),anchor);}
#ifdef __CUDA_ARCH__
    return finish_normal(sum,anchor);
#else
    return finish_window(sum,anchor);
#endif
}
HD inline int64_t near34(int r255,int r256,int64_t est){
    int l=int(uint32_t(r256)&255u);
    int64_t x=est-l,q=x>=0?(x+128)/256:-((-x+128)/256);
    int r=int((int64_t(r255)-l-q)%255);
    if(r>127)r-=255;if(r< -127)r+=255;
    return (q+r)*256+l;
}
HD inline int mod34(int x){int r=x%255;return r>127?r-255:r< -127?r+255:r;}
bool cpu_gate34(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,int m,int n,int k){
    size_t pairs=0;int md=0;
    for(int u=0;u<256;++u)if((u&127)!=127){
        int x=fixed_fp8(uint8_t(u));
        for(int p=0;p<3;++p)md=std::max(md,std::abs(digit34(x,p)));
        for(int v=0;v<256;++v)if((v&127)!=127){
            int y=fixed_fp8(uint8_t(v)),d[3];for(int p=0;p<3;++p)d[p]=digit34(x,p)*digit34(y,p);
            int64_t raw=int64_t(x)*y;
            if(restore34(d[0],d[1],d[2])!=raw)return false;
            for(int delta:{-32639,0,32639})if(near34(int(raw%255),int(raw%256),raw+delta)!=raw)return false;
            ++pairs;
        }
    }
    if(md>448||32ll*md*md>=16777216||16ll*896*896>=16777216)return false;
    uint32_t rng=0xe34ac293u;auto rnd=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;};
    size_t groups=0;unsigned long long low8=0,low9=0,real=0;
    for(int chain=0;chain<768;++chain){
        int r=rnd()%m,c=rnd()%n;uint32_t prev=0;
        for(int s=0;s<k/32;++s){
            uint8_t ax[32],bx[32];const uint8_t* ar=a.data()+size_t(r)*k+s*32,*br=b.data()+size_t(c)*k+s*32;
            if(chain>=384){for(int i=0;i<32;++i){
                unsigned x=rnd()&255,y=rnd()&255;if((x&127)==127)x^=1;if((y&127)==127)y^=1;
                if(chain>=640&&s%4==0){x=(i&1)?126:254;y=126;}
                if(chain>=704&&i%5==0)x=0;ax[i]=uint8_t(x);bx[i]=uint8_t(y);
            }ar=ax;br=bx;}
            auto ap=make_planes(ar),bp=make_planes(br);int h8=0,h9=0,d[3]={};
            for(int i=0;i<32;++i){
                int x=fixed_fp8(ar[i]),y=fixed_fp8(br[i]);
                if(high34<8>(ar[i])&&high34<8>(br[i]))h8+=(x/256)*(y/256);
                if(high34<9>(ar[i])&&high34<9>(br[i]))h9+=(x/512)*(y/512);
                for(int p=0;p<3;++p)d[p]+=digit34(x,p)*digit34(y,p);
            }
            uint32_t want=group(ar,br,prev);
            if(replay_high34<8>(ar,br,ap,bp,prev,h8)!=want||replay_high34<9>(ar,br,ap,bp,prev,h9)!=want||
               replay13(ar,br,ap,bp,prev,restore34(d[0],d[1],d[2]))!=want){
                std::printf("[V34_CPU_GATE] chain=%d group=%d FAIL\n",chain,s);return false;
            }
            if(chain<384){++real;low8+=pop32(ap.nz&bp.nz&(low34<8>(ap)|low34<8>(bp)));low9+=pop32(ap.nz&bp.nz&(low34<9>(ap)|low34<9>(bp)));}
            prev=want;++groups;
        }
    }
    std::printf("[V34_CPU_GATE] pairs=%zu groups=%zu max_digit=%d real_groups=%llu low8_pct=%.5f low9_pct=%.5f PASS\n",pairs,groups,md,real,100.0*low8/(32.0*real),100.0*low9/(32.0*real));
    return true;
}
// MODE 0: 5-plane INT8 with one warp per operand row, direct ballots.
// MODE 1: 3-plane FP16 exact radix512. Each K16 partial is exact; combine
// two independent K16 dots (or chained if bound <2^24).
// MODE 2/3: high-only integer FP16 dot, S=8/9, restore omitted original
// terms in official aligned domain. S=8 needs separate K16 partials.
template<int R,int C,int MODE,int CHUNK> __global__ void ada_scan34(
 const uint8_t* a,const uint8_t* b,const uint64_t* lut,int m,int n,int k,
 const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR,P=MODE==0?5:MODE==1?3:1,BYTES=MODE==0?32:64;
    static_assert(W<=8&&(CHUNK==1||CHUNK==2||CHUNK==4),"geometry");
    __shared__ __align__(16) uint8_t enc[P][ROWS][BYTES];
    __shared__ __align__(16) uint8_t src[ROWS][32];
    __shared__ ExpPlanes ep[ROWS];
    __shared__ uint64_t table[256];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,ng=k/32;
    if(cb>=n/BR)return;
    for(int i=threadIdx.x;i<256;i+=W*32){
        uint64_t v=0;
        if constexpr(MODE==0)v=lut[i];
        else if constexpr(MODE==1){for(int p=0;p<3;++p)v|=uint64_t(scaled_half_bits(digit34(fixed_fp8(uint8_t(i)),p)))<<(16*p);}
        else{constexpr int S=MODE==2?8:9;v=high34<S>(uint8_t(i))?scaled_half_bits(fixed_fp8(uint8_t(i))/(1<<S)):0;}
        table[i]=v;
    }
    __syncthreads();uint32_t prev[4][4]={};
    for(int s=0;s<ng;++s){
        for(int row=warp;row<ROWS;row+=W){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
            uint8_t u=(ar?a:b)[size_t(idx)*k+32*s+lane];
            src[row][lane]=u;uint64_t v=table[u];
#pragma unroll
            for(int p=0;p<P;++p){
                if constexpr(MODE==0)enc[p][row][lane]=uint8_t(v>>(8*p));
                else reinterpret_cast<uint16_t*>(enc[p][row])[lane]=uint16_t(v>>(16*p));
            }
            unsigned e=(u>>3)&15,nz=(u&127)!=0;e=e?e:1;
            ExpPlanes p{};p.nz=__ballot_sync(0xffffffffu,nz);
#pragma unroll
            for(int j=0;j<4;++j)p.b[j]=__ballot_sync(0xffffffffu,nz&&(e&(1u<<j)));
            if(!lane)ep[row]=p;
        }
        __syncthreads();
#pragma unroll
        for(int j=0;j<4;j+=CHUNK){
            int64_t raw[CHUNK][4]={};int ld[CHUNK][4]={},hd[CHUNK][4]={},zd[CHUNK][4]={};
#pragma unroll
            for(int p=0;p<P;++p){
                if constexpr(MODE==0){
                    auto af=adj_a8(&enc[p][wr*16+g][4*t],BYTES);
#pragma unroll
                    for(int c=0;c<CHUNK;++c){
                        auto bf=adj_b8(&enc[p][AR+wc*32+8*(j+c)+g][4*t]);
                        int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                        for(int q=0;q<4;++q)raw[c][q]+=int64_t(d[q])*toom_weight14<64>(p);
                    }
                }else{
                    auto ap=reinterpret_cast<const uint16_t*>(enc[p][wr*16+g])+2*t;
                    auto a0=adj_a16(ap,32),a1=adj_a16(ap+16,32);
#pragma unroll
                    for(int c=0;c<CHUNK;++c){
                        auto bp=reinterpret_cast<const uint16_t*>(enc[p][AR+wc*32+8*(j+c)+g])+2*t;
                        auto b0=adj_b16(bp),b1=adj_b16(bp+16);float f[4]={},f2[4]={};
                        adj_mma16(a0,b0,f);
                        if constexpr(MODE==2)adj_mma16(a1,b1,f2);else adj_mma16(a1,b1,f);
#pragma unroll
                        for(int q=0;q<4;++q){
                            int d=__float2int_rz(f[q]);if constexpr(MODE==2)d+=__float2int_rz(f2[q]);
                            if constexpr(MODE==1){if(p==0)ld[c][q]=d;else if(p==1)hd[c][q]=d;else zd[c][q]=d;}
                            else hd[c][q]=d;
                        }
                    }
                }
            }
#pragma unroll
            for(int c=0;c<CHUNK;++c)for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col=AR+wc*32+8*(j+c)+2*t+(q&1);
                if constexpr(MODE==0||MODE==1){
                    int64_t z=MODE==0?raw[c][q]:restore34(ld[c][q],hd[c][q],zd[c][q]);
                    prev[j+c][q]=replay13(src[row],src[col],ep[row],ep[col],prev[j+c][q],z);
                }else prev[j+c][q]=replay_high34<MODE==2?8:9>(src[row],src[col],ep[row],ep[col],prev[j+c][q],hd[c][q]);
            }
        }
        __syncthreads();
    }
    finish30(prev,r0/16+wr,c0/32+wc,n,m,key,bound,count,hits,digests);
}
__device__ __forceinline__ void fp8mma34(const AFrag& a,const BFrag& b,float* d){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
// Diagnostic: actual native Ada FP8 zero-carry raw estimate, direct native
// carry seeded with the official previous result, high-only dot, and
// approximate-assisted CRT. Never used for production or proof generation.
__global__ void lab34_native(const uint8_t* a,const uint8_t* b,int m,int n,int k,unsigned long long* stats){
    __shared__ __align__(16) uint8_t slab[4][24][32];
    int lane=threadIdx.x,g=lane>>2,t=lane&3;
    int r=16*(blockIdx.x%(m/16)),c=8*((blockIdx.x*37u)%(n/8));
    uint32_t prev[4]={};unsigned long long checked=0,rawbad=0,crtbad=0,carrybad=0,highbad=0,maxerr=0,err128=0,err32640=0;
    for(int s=0;s<k/32;++s){
        for(int row=0;row<24;++row){
            uint8_t u=(row<16?a+size_t(r+row)*k:b+size_t(c+row-16)*k)[32*s+lane];int x=fixed_fp8(u);
            slab[0][row][lane]=u;slab[1][row][lane]=uint8_t(mod34(x));
            slab[2][row][lane]=uint8_t(x);slab[3][row][lane]=high34<9>(u)?u:0;
        }
        __syncwarp();
        auto af=adj_a8(&slab[0][g][4*t],32);auto bf=adj_b8(&slab[0][16+g][4*t]);
        float f[4]={},carryf[4],hf[4]={};int d0[4]={},d1[4]={};
#pragma unroll
        for(int q=0;q<4;++q)carryf[q]=__uint_as_float(prev[q]);
        fp8mma34(af,bf,f);fp8mma34(af,bf,carryf);
        adj_mma8(adj_a8(&slab[1][g][4*t],32),adj_b8(&slab[1][16+g][4*t]),d0);
        adj_mma8(adj_a8(&slab[2][g][4*t],32),adj_b8(&slab[2][16+g][4*t]),d1);
        fp8mma34(adj_a8(&slab[3][g][4*t],32),adj_b8(&slab[3][16+g][4*t]),hf);
#pragma unroll
        for(int q=0;q<4;++q){
            const uint8_t* ar=slab[0][g+(q>=2?8:0)],*br=slab[0][16+2*t+(q&1)];
            int64_t raw=0,high=0;for(int i=0;i<32;++i){
                int64_t p=int64_t(fixed_fp8(ar[i]))*fixed_fp8(br[i]);raw+=p;
                if(high34<9>(ar[i])&&high34<9>(br[i]))high+=p;
            }
            int64_t est=__float2ll_rn(f[q]*262144.0f),he=__float2ll_rn(hf[q]*262144.0f);
            uint32_t want=group(ar,br,prev[q]);prev[q]=want;
            uint32_t got=__float_as_uint(carryf[q]);
            uint64_t er=est>=raw?uint64_t(est-raw):uint64_t(raw-est);
            ++checked;rawbad+=est!=raw;crtbad+=near34(d0[q],d1[q],est)!=raw;
            carrybad+=got!=want&&((got|want)&0x7fffffffu);highbad+=he!=high;
            maxerr=maxerr>er?maxerr:er;err128+=er>=128;err32640+=er>=32640;
        }
        __syncwarp();
    }
    atomicAdd(stats,checked);atomicAdd(stats+1,rawbad);atomicAdd(stats+2,crtbad);atomicAdd(stats+3,carrybad);
    atomicAdd(stats+4,highbad);atomicMax(stats+5,maxerr);atomicAdd(stats+6,err128);atomicAdd(stats+7,err32640);
}
