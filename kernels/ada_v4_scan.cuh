// SPDX-License-Identifier: ISC
// Production-shaped dense Pearl V4 scanner. One shared commitment, no
// materialized output matrix; fused fold, keyed digest, bounded hit indices.
// The 160x256 macro traversal matches f780; internal warp tile is 16x32.
// Native f780 is linked unchanged as a separate SM120 CUDA translation unit.
extern "C" int pm_f780_pack(const void*,void*,int,int,int,void*);
extern "C" int pm_f780_launch(const void*,const void*,int,int,int,const void*,const void*,void*,void*,int,void*,int,void*,void*);

HD inline uint32_t scan_fold21(uint32_t x,uint32_t v){
    if(!(v&0x7fffffffu))v=0;
    x=x*0x9e3779b1u+v;return (x<<13)|(x>>19);
}
template<int W,int B,int L,bool BOUNDS,bool MAD>
__global__ void ada_scan21(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,warp=threadIdx.x/32;
    int blocks_m=m/160,blocks_n=n/256,ng=k/32;
    int macro=blockIdx.x;if(macro>=blocks_m*blocks_n)return;
    int rb=macro%blocks_m,cb=macro/blocks_m;
    for(int local=warp;local<80;local+=W){
        int tr=rb*10+local/8,tc=cb*8+local%8,r=16*tr,c=32*tc;
        uint32_t prev[4][4]={};
        for(int s=0;s<ng;++s){
            int64_t raw[4][4]={};
#pragma unroll
            for(int p=0;p<5;++p){
                auto af=adj_a8(ad+index15<5,L,16>(p,r+g,s,m,ng)+4*t,32);
#pragma unroll
                for(int j=0;j<4;++j){
                    auto bf=adj_b8(bd+index15<5,L,8>(p,c+8*j+g,s,n,ng)+4*t);
                    int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                    for(int q=0;q<4;++q){
                        int w=toom_weight14<B>(p);
                        if constexpr(MAD){int64_t z;asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(z):"r"(d[q]),"r"(w),"l"(raw[j][q]));raw[j][q]=z;}
                        else raw[j][q]+=int64_t(d[q])*w;
                    }
                }
            }
#pragma unroll
            for(int j=0;j<4;++j)for(int q=0;q<4;++q){
                int row=r+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
                const uint8_t* ar=a+size_t(row)*k+32*s;const uint8_t* br=b+size_t(col)*k+32*s;
                const Meta15& aa=am[size_t(s)*m+row];const Meta15& bb=bm[size_t(s)*n+col];
                if constexpr(BOUNDS)prev[j][q]=bounded15(ar,br,aa,bb,prev[j][q],raw[j][q]);
                else prev[j][q]=replay13(ar,br,aa.p,bb.p,prev[j][q],raw[j][q]);
            }
        }
        // Row fold across four lanes in precisely the official column order.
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
}

// V22: one CTA scans an R x C block of 16x32 Pearl lottery tiles.
// Every A/B K32 row is staged ONCE for all R*C consumer warps.
// Each warp owns a complete jackpot; no output matrix and no cross-job products.
// Optional direct encoding eliminates global 5x operand expansion.
// S=1 is deliberately the initial production path: high CTA residency.

template<int B> HD inline int weight_hi28(int i){
    const int h[5]={B==64?31:61,B==64?-31:-62,B==64?-10:-20,B==64?11:21,B==64?3967:9748};
    return h[i];
}
template<int B> HD inline int weight_lo28(int i){return toom_weight14<B>(i)-4096*weight_hi28<B>(i);}
template<int B> static bool weight_gate28(const std::vector<uint8_t>& lut){
    int maxabs=0;for(auto x:lut)maxabs=std::max(maxabs,std::abs(signbyte14(x)));
    int64_t dotbound=int64_t(32)*maxabs*maxabs,lo=0,hi=0;
    for(int i=0;i<5;++i){lo+=int64_t(std::abs(weight_lo28<B>(i)))*dotbound;hi+=int64_t(std::abs(weight_hi28<B>(i)))*dotbound;}
    if(lo>2147483647ll||hi>2147483647ll)return false;
    for(int a=0;a<256;++a)if((a&127)!=127)for(int b=0;b<256;++b)if((b&127)!=127){
        int l=0,h=0;
        for(int i=0;i<5;++i){int x=signbyte14(lut[a*5+i])*signbyte14(lut[b*5+i]);l+=x*weight_lo28<B>(i);h+=x*weight_hi28<B>(i);}
        if(int64_t(l)+4096ll*h!=int64_t(fixed_fp8(uint8_t(a)))*fixed_fp8(uint8_t(b)))return false;
    }
    std::printf("[WEIGHT28_GATE] radix=%d maxabs=%d lo_bound=%lld hi_bound=%lld finite_pairs=64516 PASS\n",B,maxabs,(long long)lo,(long long)hi);
    return true;
}
static void exponent28(const std::vector<uint8_t>& a,const char* side){
    uint64_t hist[16]={},span[15]={},fits=0,groups=0,zero=0,small=0;
    for(size_t at=0;at<a.size();at+=32){
        int lo=16,hi=0,common=0,mx=0;
        for(int j=0;j<32;++j){uint8_t u=a[at+j];int x=std::abs(fixed_fp8(u)),e=(u>>3)&15;hist[e]++;if(!x){zero++;continue;}
            e=e?e:1;lo=std::min(lo,e);hi=std::max(hi,e);common|=x;mx=std::max(mx,x);}
        int sh=0;if(common)while(!(common&(1<<sh)))++sh;
        int sp=hi?hi-lo:0;span[sp]++;groups++;fits+=(mx>>sh)<=7680;small+=sp<=9;
    }
    std::printf("[EXP28] side=%s groups=%llu zeros=%llu span_le9=%llu exact_shift_fit=%llu hist_exp=",side,(unsigned long long)groups,(unsigned long long)zero,(unsigned long long)small,(unsigned long long)fits);
    for(int i=0;i<16;++i)std::printf("%s%llu",i?",":"",(unsigned long long)hist[i]);
    std::printf(" span_hist=");for(int i=0;i<15;++i)std::printf("%s%llu",i?",":"",(unsigned long long)span[i]);std::printf("\n");
}
template<int R,int C,int B,bool FUSED,bool RAW,bool BOUNDS,bool MAD,bool HYBRID=false,bool SPLIT32=false>
__global__ void ada_scan22(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,const uint64_t* lut,int m,int n,int k,
 const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR;
    static_assert(W<=8,"CTA warp count");
    __shared__ __align__(16) uint8_t enc[5][ROWS][32];
    __shared__ __align__(16) uint8_t src[RAW?ROWS:1][32];
    __shared__ Meta15 meta[ROWS];
    __shared__ uint64_t table[FUSED?256:1];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,nc=n/BR;
    int rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C;
    int tr=r0/16+wr,tc=c0/32+wc,r=16*tr,c=32*tc;
    int ng=k/32;
    if(cb>=nc)return;
    if (FUSED){
        for(int i=threadIdx.x;i<256;i+=W*32)table[i]=lut[i];
        __syncthreads();
    }
    uint32_t prev[4][4]={};
    for(int s=0;s<ng;++s){
        if (FUSED){
            // Vector loads + packed exponent bitplanes (V20 proven operation).
            int part=lane&7,sub=lane>>3;
            for(int row=warp*4+sub;row<ROWS;row+=W*4){
                bool arow=row<AR;int idx=arow?r0+row:c0+row-AR;
                uint32_t x=factor_load4((arow?a:b)+size_t(idx)*k+s*32+4*part);
                // B side packed once per authenticated B generation. AR is a
                // multiple of 16: all 4 row subgroups in a warp take same branch.
                if(HYBRID&&!arow){
                    for(int p=0;p<5;++p)*reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=factor_load4(bd+((size_t(s)*5+p)*n+idx)*32+4*part);
                    if(!part)meta[row]=bm[size_t(s)*n+idx];
                    if(RAW)*reinterpret_cast<uint32_t*>(&src[row][4*part])=x;
                    continue;
                }
                uint64_t v[4];
#pragma unroll
                for(int i=0;i<4;++i)v[i]=table[uint8_t(x>>(8*i))];
                uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
                uint32_t ex=(x>>3)&0x0f0f0f0fu;
                uint32_t en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;
                ex|=(~en)&nz;
#pragma unroll
                for(int p=0;p<5;++p){
                    uint32_t q=0;
#pragma unroll
                    for(int i=0;i<4;++i)q|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
                    *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=q;
                    uint32_t mask=p==4?nz:((ex>>p)&nz&0x01010101u);
                    mask=((mask*0x01020408u)>>24)<<(4*part);
                    mask|=__shfl_xor_sync(0xffffffffu,mask,4,8);
                    mask|=__shfl_xor_sync(0xffffffffu,mask,2,8);
                    mask|=__shfl_xor_sync(0xffffffffu,mask,1,8);
                    if(!part){if(p==4)meta[row].p.nz=mask;else meta[row].p.b[p]=mask;}
                }
                if(BOUNDS&&!part){
                    auto ep=meta[row].p;
                    uint32_t lo=ep.nz,hi=ep.nz;int mn=0,mx=0;
#pragma unroll
                    for(int bit=3;bit>=0;--bit){
                        uint32_t z=lo&~ep.b[bit];if(z)lo=z;else{mn|=1<<bit;lo&=ep.b[bit];}
                        z=hi&ep.b[bit];if(z){mx|=1<<bit;hi=z;}
                    }
                    meta[row].lo=ep.nz?mn:16;meta[row].hi=mx;
                }
                if (RAW){*reinterpret_cast<uint32_t*>(&src[row][4*part])=x;}
            }
        }else{
            // Group-major slab encoding. Coalesced dword copy of the
            // five planes; optional original bytes cached for sparse replay.
            for(int i=threadIdx.x;i<5*ROWS*8;i+=W*32){
                int p=i/(ROWS*8),row=i/8%ROWS,part=i%8;
                bool ar=row<AR;int idx=ar?r0+row:c0+row-AR,rows=ar?m:n;
                const uint8_t* in=ar?ad:bd;
                uint32_t x=factor_load4(in+((size_t(s)*5+p)*rows+idx)*32+4*part);
                *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=x;
            }
            for(int row=threadIdx.x;row<ROWS;row+=W*32){
                bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
                meta[row]=(ar?am:bm)[size_t(s)*(ar?m:n)+idx];
            }
            if (RAW){for(int i=threadIdx.x;i<ROWS*8;i+=W*32){
                int row=i/8,part=i%8;bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
                *reinterpret_cast<uint32_t*>(&src[row][4*part])=factor_load4((ar?a:b)+size_t(idx)*k+32*s+4*part);
            }}
        }
        __syncthreads();
        int64_t raw[4][4]={};int low28[4][4]={},high28[4][4]={};
#pragma unroll
        for(int p=0;p<5;++p){
            auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
#pragma unroll
            for(int j=0;j<4;++j){
                auto bf=adj_b8(&enc[p][AR+wc*32+j*8+g][4*t]);
                int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                for(int q=0;q<4;++q){
                    int weight=toom_weight14<B>(p);
                    if(SPLIT32){low28[j][q]+=d[q]*weight_lo28<B>(p);high28[j][q]+=d[q]*weight_hi28<B>(p);}
                    else if (MAD){int64_t v;asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(d[q]),"r"(weight),"l"(raw[j][q]));raw[j][q]=v;}
                    else raw[j][q]+=int64_t(d[q])*weight;
                }
            }
        }
#pragma unroll
        for(int j=0;j<4;++j)for(int q=0;q<4;++q){
            int row=g+(q>=2?8:0),col=j*8+2*t+(q&1);
            const uint8_t* ar=a+size_t(r+row)*k+32*s;
            const uint8_t* br=b+size_t(c+col)*k+32*s;
            if (RAW){ar=src[wr*16+row];br=src[AR+wc*32+col];}
            const Meta15& aa=meta[wr*16+row];const Meta15& bb=meta[AR+wc*32+col];
            int64_t value=SPLIT32?int64_t(low28[j][q])+4096ll*high28[j][q]:raw[j][q];
            if (BOUNDS)prev[j][q]=bounded15(ar,br,aa,bb,prev[j][q],value);
            else prev[j][q]=replay13(ar,br,aa.p,bb.p,prev[j][q],value);
        }
        __syncthreads();
    }
        // Row fold across four lanes in precisely the official column order.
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

// Exact signed radix128 decomposition after removing common powers of two.
HD inline void digit27(uint8_t u,int shift,int* d){
    int x=fixed_fp8(u),sgn=x<0?-1:1,mag=(x<0?-x:x)>>shift;
    int hi=(mag+64)>>7,lo=mag-hi*128;
    d[0]=sgn*lo;d[1]=sgn*hi;d[2]=sgn*(lo+hi);
}
static bool digit_gate27(){
    size_t pairs=0;
    for(int sa=0;sa<=14;++sa)for(int sb=0;sb<=14;++sb){
        for(int a=0;a<256;++a){
            if((a&127)==127)continue;int x=fixed_fp8(uint8_t(a));
            if(x% (1<<sa)||std::abs(x)/(1<<sa)>7680)continue;
            int da[3];digit27(uint8_t(a),sa,da);
            for(int b=0;b<256;++b){
                if((b&127)==127)continue;int y=fixed_fp8(uint8_t(b));
                if(y%(1<<sb)||std::abs(y)/(1<<sb)>7680)continue;
                int db[3];digit27(uint8_t(b),sb,db);
                for(int j=0;j<3;++j)if(std::abs(da[j])>127||std::abs(db[j])>127)return false;
                int64_t v=-127ll*da[0]*db[0]+16256ll*da[1]*db[1]+128ll*da[2]*db[2];
                if(v*(int64_t(1)<<(sa+sb))!=int64_t(x)*y)return false;
                ++pairs;
            }
        }
    }
    std::printf("[DIGIT27_CPU_GATE] pairs=%zu exact=1 PASS\n",pairs);return pairs>0;
}
template<int R,int C>
__global__ void ada_adaptive27(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,const uint64_t* lut,int m,int n,int k,
 const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests,uint32_t* stats){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR;
    static_assert(W<=8,"CTA warp count");
    __shared__ __align__(16) uint8_t enc[5][ROWS][32];
    __shared__ __align__(16) uint8_t src[ROWS][32];
    __shared__ Meta15 meta[ROWS];
    __shared__ uint64_t table[256];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,nc=n/BR;
    int rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C;
    int tr=r0/16+wr,tc=c0/32+wc,r=16*tr,c=32*tc;
    int ng=k/32;
    if(cb>=nc)return;
    for(int i=threadIdx.x;i<256;i+=W*32)table[i]=lut[i];
    __syncthreads();
    unsigned fast_groups=0;
    uint32_t prev[4][4]={};
    for(int s=0;s<ng;++s){
        // Every row is represented exactly as x*2^shift, shift=minimum
        // nonzero FP8 exponent minus one. Span <=9 => |x| <= 7680.
        int part=lane&7,sub=lane>>3;
        bool badspan=false;
        for(int row=warp*4+sub;row<ROWS;row+=W*4){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
            uint32_t x=factor_load4((ar?a:b)+size_t(idx)*k+s*32+4*part);
            *reinterpret_cast<uint32_t*>(&src[row][4*part])=x;
            uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
            uint32_t ex=(x>>3)&0x0f0f0f0fu;
            uint32_t ee=((ex+0x7f7f7f7fu)&0x80808080u)>>7;ex|=(~ee)&nz;
            ExpPlanes ep{};
#pragma unroll
            for(int bit=0;bit<5;++bit){
                uint32_t mask=bit==4?nz:((ex>>bit)&nz&0x01010101u);
                mask=((mask*0x01020408u)>>24)<<(4*part);
                mask|=__shfl_xor_sync(0xffffffffu,mask,4,8);
                mask|=__shfl_xor_sync(0xffffffffu,mask,2,8);
                mask|=__shfl_xor_sync(0xffffffffu,mask,1,8);
                if(bit==4)ep.nz=mask;else ep.b[bit]=mask;
            }
            if(!part){
                uint32_t lo=ep.nz,hi=ep.nz;int mn=0,mx=0;
#pragma unroll
                for(int bit=3;bit>=0;--bit){
                    uint32_t z=lo&~ep.b[bit];if(z)lo=z;else{mn|=1<<bit;lo&=ep.b[bit];}
                    z=hi&ep.b[bit];if(z){mx|=1<<bit;hi=z;}
                }
                meta[row]={ep,ep.nz?mn:16,mx};
                badspan|=ep.nz&&mx-mn>9;
            }
        }
        bool fast=!__syncthreads_or(badspan);fast_groups+=fast;
        for(int row=warp*4+sub;row<ROWS;row+=W*4){
            uint32_t x=*reinterpret_cast<const uint32_t*>(&src[row][4*part]);
            uint64_t v[4];int shift=meta[row].p.nz?meta[row].lo-1:0;
#pragma unroll
            for(int i=0;i<4;++i){
                uint8_t u=uint8_t(x>>(8*i));
                if(fast){
                    int dg[3];digit27(u,shift,dg);
                    v[i]=uint64_t(uint8_t(dg[0]))|(uint64_t(uint8_t(dg[1]))<<8)|(uint64_t(uint8_t(dg[2]))<<16);
                }else v[i]=table[u];
            }
#pragma unroll
            for(int p=0;p<5;++p){
                if(fast&&p>=3)break;
                uint32_t y=0;
#pragma unroll
                for(int i=0;i<4;++i)y|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
                *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=y;
            }
        }
        __syncthreads();
        int64_t raw[4][4]={};
#pragma unroll
        for(int p=0;p<5;++p){
            if(fast&&p>=3)break;
            auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
#pragma unroll
            for(int j=0;j<4;++j){
                auto bf=adj_b8(&enc[p][AR+wc*32+j*8+g][4*t]);
                int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                for(int q=0;q<4;++q){
                    int weight=fast?(p==0?-127:(p==1?16256:128)):toom_weight14<64>(p);
                    raw[j][q]+=int64_t(d[q])*weight;
                }
            }
        }
#pragma unroll
        for(int j=0;j<4;++j)for(int q=0;q<4;++q){
            int row=g+(q>=2?8:0),col=j*8+2*t+(q&1);
            const uint8_t* ar=src[wr*16+row];const uint8_t* br=src[AR+wc*32+col];
            const Meta15& aa=meta[wr*16+row];const Meta15& bb=meta[AR+wc*32+col];
            int64_t v=raw[j][q];
            if(fast){
                int sa=aa.p.nz?aa.lo-1:0,sb=bb.p.nz?bb.lo-1:0;
                v*=int64_t(1)<<(sa+sb);
            }
            prev[j][q]=bounded15(ar,br,aa,bb,prev[j][q],v);
        }
        __syncthreads();
    }
        if(threadIdx.x==0&&stats){atomicAdd(stats,fast_groups);atomicAdd(stats+1,unsigned(ng));}
        // Row fold across four lanes in precisely the official column order.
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

template<int R,int C,int B,int SPLIT,bool FUSED,bool RAW,bool BOUNDS,bool MAD,bool SPLIT32=false>
__global__ void ada_scan24(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,const uint64_t* lut,int m,int n,int k,
 const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int W=R*C*SPLIT,AR=16*R,BR=32*C,ROWS=AR+BR,J=4/SPLIT;
    static_assert(SPLIT==2||SPLIT==4,"split geometry");
    static_assert(W<=8,"CTA warp count");
    __shared__ __align__(16) uint8_t enc[5][ROWS][32];
    __shared__ __align__(16) uint8_t src[RAW?ROWS:1][32];
    __shared__ Meta15 meta[ROWS];
    __shared__ uint32_t final_cells[R*C][16][32];
    __shared__ uint64_t table[FUSED?256:1];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,nc=n/BR;
    int rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=(warp/SPLIT)/C,wc=(warp/SPLIT)%C,part_warp=warp%SPLIT;
    int tr=r0/16+wr,tc=c0/32+wc,r=16*tr,c=32*tc;
    int ng=k/32;
    if(cb>=nc)return;
    if (FUSED){
        for(int i=threadIdx.x;i<256;i+=W*32)table[i]=lut[i];
        __syncthreads();
    }
    uint32_t prev[J][4]={};
    for(int s=0;s<ng;++s){
        if (FUSED){
            // Vector loads + packed exponent bitplanes (V20 proven operation).
            int part=lane&7,sub=lane>>3;
            for(int row=warp*4+sub;row<ROWS;row+=W*4){
                bool arow=row<AR;int idx=arow?r0+row:c0+row-AR;
                uint32_t x=factor_load4((arow?a:b)+size_t(idx)*k+s*32+4*part);
                uint64_t v[4];
#pragma unroll
                for(int i=0;i<4;++i)v[i]=table[uint8_t(x>>(8*i))];
                uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
                uint32_t ex=(x>>3)&0x0f0f0f0fu;
                uint32_t en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;
                ex|=(~en)&nz;
#pragma unroll
                for(int p=0;p<5;++p){
                    uint32_t q=0;
#pragma unroll
                    for(int i=0;i<4;++i)q|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
                    *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=q;
                    uint32_t mask=p==4?nz:((ex>>p)&nz&0x01010101u);
                    mask=((mask*0x01020408u)>>24)<<(4*part);
                    mask|=__shfl_xor_sync(0xffffffffu,mask,4,8);
                    mask|=__shfl_xor_sync(0xffffffffu,mask,2,8);
                    mask|=__shfl_xor_sync(0xffffffffu,mask,1,8);
                    if(!part){if(p==4)meta[row].p.nz=mask;else meta[row].p.b[p]=mask;}
                }
                if (RAW){*reinterpret_cast<uint32_t*>(&src[row][4*part])=x;}
            }
        }else{
            // Group-major slab encoding. Coalesced dword copy of the
            // five planes; optional original bytes cached for sparse replay.
            for(int i=threadIdx.x;i<5*ROWS*8;i+=W*32){
                int p=i/(ROWS*8),row=i/8%ROWS,part=i%8;
                bool ar=row<AR;int idx=ar?r0+row:c0+row-AR,rows=ar?m:n;
                const uint8_t* in=ar?ad:bd;
                uint32_t x=factor_load4(in+((size_t(s)*5+p)*rows+idx)*32+4*part);
                *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=x;
            }
            for(int row=threadIdx.x;row<ROWS;row+=W*32){
                bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
                meta[row]=(ar?am:bm)[size_t(s)*(ar?m:n)+idx];
            }
            if (RAW){for(int i=threadIdx.x;i<ROWS*8;i+=W*32){
                int row=i/8,part=i%8;bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
                *reinterpret_cast<uint32_t*>(&src[row][4*part])=factor_load4((ar?a:b)+size_t(idx)*k+32*s+4*part);
            }}
        }
        __syncthreads();
        int64_t raw[J][4]={};int low28[J][4]={},high28[J][4]={};
#pragma unroll
        for(int p=0;p<5;++p){
            auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
#pragma unroll
            for(int j=0;j<J;++j){
                auto bf=adj_b8(&enc[p][AR+wc*32+(part_warp*J+j)*8+g][4*t]);
                int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                for(int q=0;q<4;++q){
                    int weight=toom_weight14<B>(p);
                    if(SPLIT32){low28[j][q]+=d[q]*weight_lo28<B>(p);high28[j][q]+=d[q]*weight_hi28<B>(p);}
                    else if (MAD){int64_t v;asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(d[q]),"r"(weight),"l"(raw[j][q]));raw[j][q]=v;}
                    else raw[j][q]+=int64_t(d[q])*weight;
                }
            }
        }
#pragma unroll
        for(int j=0;j<J;++j)for(int q=0;q<4;++q){
            int row=g+(q>=2?8:0),col=(part_warp*J+j)*8+2*t+(q&1);
            const uint8_t* ar=a+size_t(r+row)*k+32*s;
            const uint8_t* br=b+size_t(c+col)*k+32*s;
            if (RAW){ar=src[wr*16+row];br=src[AR+wc*32+col];}
            const Meta15& aa=meta[wr*16+row];const Meta15& bb=meta[AR+wc*32+col];
            int64_t value=SPLIT32?int64_t(low28[j][q])+4096ll*high28[j][q]:raw[j][q];
            if (BOUNDS&&!FUSED)prev[j][q]=bounded15(ar,br,aa,bb,prev[j][q],value);
            else prev[j][q]=replay13(ar,br,aa.p,bb.p,prev[j][q],value);
        }
        __syncthreads();
    }

    // Each warp writes only its own 8/16 columns; one warp per tile
    // then folds complete rows in the exact official order.
#pragma unroll
    for(int j=0;j<J;++j)for(int q=0;q<4;++q){
        int row=g+(q>=2?8:0),col=(part_warp*J+j)*8+2*t+(q&1);
        final_cells[warp/SPLIT][row][col]=prev[j][q];
    }
    __syncthreads();
    if(part_warp==0){
        uint32_t f=0;
        if(lane<16){
#pragma unroll
            for(int x=0;x<32;++x)f=scan_fold21(f,final_cells[warp/SPLIT][lane][x]);
        }
        uint32_t words[16];
#pragma unroll
        for(int i=0;i<16;++i)words[i]=__shfl_sync(0xffffffffu,f,i);
        if(lane==0){
            uint32_t d[8],kk[8];for(int i=0;i<8;++i)kk[i]=key[i];blake3_keyed64(kk,words,d);
            size_t id=size_t(tr)*(n/32)+tc;
            if(digests)for(int i=0;i<8;++i)digests[id*8+i]=d[i];
            bool ok=true;for(int i=7;i>=0;--i){if(d[i]>bound[i]){ok=false;break;}if(d[i]<bound[i])break;}
            if(ok){uint32_t x=atomicAdd(count,1u);if(x<uint32_t((m/16)*(n/32)))hits[x]=(uint32_t(tr)<<16)|uint32_t(tc);}
        }
    }
}


// V29: dominant high-limb plus sparse aligned corrections. All finite E4M3
// values are allowed, including signed zeros/subnormals and outlier exp15.
// M=0 dynamic INT8 7-bit, 1 fixed shift10 INT8 (saturate toward zero),
// 2 dynamic FP16 10-bit, 3 fixed shift8 FP16, 4 dynamic FP16 9-bit chained,
// 5/6 dual INT8 fixed shift10/11, fold small exact remainders into second dot.
struct Sparse29{ExpPlanes p;uint32_t miss,low;int shift,hi;};
template<int M> HD constexpr int sparse_width29(){return M==0||M==1||M>=5?7:M==4?9:10;}
template<int M> HD constexpr int sparse_bytes29(){return M==0||M==1?32:64;}
template<int M> HD inline int sparse_shift29(int mx){
    if constexpr(M==1||M==5)return 10;
    if constexpr(M==6)return 11;
    if constexpr(M==3)return 8;
    return high_shift(mx,sparse_width29<M>());
}
template<int M> HD inline int sparse_h29(int x,int sh){
    int h=high_limb(x,sh);if constexpr(M==1||M>=5){if(h>127)h=127;if(h< -127)h=-127;}return h;
}
template<int M> HD inline int sparse_l29(int x,int h,int sh){
    if constexpr(M<5)return 0;
    int r=x-h*(1<<sh),z=h+r;
    return r>=-127&&r<=127&&z>=-127&&z<=127?r:0;
}
template<int M> HD inline Sparse29 sparse_meta29_cpu(const uint8_t* p){
    int mx=0,ex=0;for(int i=0;i<32;++i){int x=fixed_fp8(p[i]);int ax=x<0?-x:x;if(ax>mx)mx=ax;if(x){int e=(p[i]>>3)&15;e=e?e:1;if(e>ex)ex=e;}}
    int sh=sparse_shift29<M>(mx);uint32_t miss=0,low=0;
    for(int i=0;i<32;++i){int x=fixed_fp8(p[i]),h=sparse_h29<M>(x,sh),l=sparse_l29<M>(x,h,sh);if(x!=h*(1<<sh)+l)miss|=uint32_t(1)<<i;if(l)low|=uint32_t(1)<<i;}
    return {make_planes(p),miss,low,sh,ex};
}
template<int M> __global__ void sparse_pack29(const uint8_t* in,uint8_t* packed,Sparse29* meta,int rows,int k){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32,ng=k/32;
    if(id>=rows*ng)return;
    int row=id/ng,s=id%ng;uint8_t u=in[32*size_t(id)+lane];int x=fixed_fp8(u);
    int maxval=__reduce_max_sync(0xffffffffu,x<0?-x:x),sh=sparse_shift29<M>(maxval),h=sparse_h29<M>(x,sh),l=sparse_l29<M>(x,h,sh);
    uint32_t miss=__ballot_sync(0xffffffffu,x!=h*(1<<sh)+l),low=__ballot_sync(0xffffffffu,l!=0);
    ExpPlanes p{};p.nz=__ballot_sync(0xffffffffu,x!=0);int e=(u>>3)&15;e=e?e:1;
#pragma unroll
    for(int j=0;j<4;++j)p.b[j]=__ballot_sync(0xffffffffu,x&&(e&(1<<j)));
    int hi=__reduce_max_sync(0xffffffffu,x?e:0);
    size_t pos=size_t(s)*rows+row;auto out=packed+pos*sparse_bytes29<M>();
    if constexpr(M==0||M==1)out[lane]=uint8_t(h);
    else if constexpr(M>=5){out[lane]=uint8_t(h);out[32+lane]=uint8_t(h+l);}
    else reinterpret_cast<uint16_t*>(out)[lane]=scaled_half_bits(h);
    if(!lane)meta[pos]={p,miss,low,sh,hi};
}
// Directly accumulate in the official anchor's integer units, not in the
// unscaled fixed-point lattice. Every omitted term is replaced EXACTLY by
// its individually truncated original product. The high-limb dot is an
// integer, never an approximate floating point accumulation.
template<int M> HD inline uint32_t sparse_finish29(const uint8_t* a,const uint8_t* b,const Sparse29& aa,const Sparse29& bb,uint32_t prev,int high,int extra){
    uint32_t active=aa.p.nz&bb.p.nz;if(!active)return prev;
    Term ct=carry(prev);int anchor=ct.sig?ct.exp:-139;
    if(anchor<aa.hi+bb.hi-14){int top=plane_max(add_planes(aa.p,bb.p));if(top>anchor)anchor=top;}
    int q=anchor-7,S=aa.shift+bb.shift,d=S-q;
    // Rare pathological carry/low-only groups use the original scalar
    // specification. Also bounds shift operations and signed intermediates.
    if(d<0||d>25)return group(a,b,prev);
    int64_t scale=int64_t(1)<<d,sum=int64_t(high)*scale+aligned(ct,anchor);
    uint32_t mask=aa.miss|bb.miss;
    int64_t cross_scale=0;
    if constexpr(M>=5){
        // z=h+l, zA*zB-hA*hB = cross+low*low. The low*low intersection
        // is explicitly corrected, not approximated. If cross lattice
        // is finer than the anchor, discard second dot for this cell and
        // restore ALL low terms from original bytes (exact fallback).
        int cross_shift=aa.shift-q;
        if(cross_shift>=0&&cross_shift<=25&&aa.shift==bb.shift){
            cross_scale=int64_t(1)<<cross_shift;
            sum+=int64_t(extra-high)*cross_scale;mask|=aa.low&bb.low;
        }else mask|=aa.low|bb.low;
    }
    mask&=active;
    while(mask){
        int i=first32(mask);mask&=mask-1;
        int x=fixed_fp8(a[i]),y=fixed_fp8(b[i]),ha=sparse_h29<M>(x,aa.shift),hb=sparse_h29<M>(y,bb.shift);
        int hh=ha*hb;int64_t base=int64_t(hh)*scale;
        if constexpr(M>=5)if(cross_scale){
            int za=ha+sparse_l29<M>(x,ha,aa.shift),zb=hb+sparse_l29<M>(y,hb,bb.shift);
            base+=int64_t(za*zb-hh)*cross_scale;
        }
        sum+=aligned(product(a[i],b[i]),anchor)-base;
    }
#ifdef __CUDA_ARCH__
    return finish_normal(sum,anchor);
#else
    return finish_window(sum,anchor);
#endif
}
template<int M> static bool sparse_gate29(const std::vector<uint8_t>& reala,const std::vector<uint8_t>& realb){
    if(reala.size()<4096||realb.size()<4096)return false;
    uint32_t state=0x1f2e3d4cu;auto rng=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
    const int trials=1536;uint64_t miss=0,low=0,cells=0,extra_use=0,fallback=0;
    for(int trial=0;trial<trials;++trial){
        uint8_t a[32],b[32];uint32_t prev=0,ref=0;
        for(int g=0;g<128;++g){
            for(int i=0;i<32;++i){
                if(trial<768){
                    // Real official quantized rows, same K32 offset; vary
                    // rows between K4096 dots and retain true carry chain.
                    size_t ra=size_t(trial*37)%(reala.size()/4096),rb=size_t(trial*61)%(realb.size()/4096);
                    a[i]=reala[ra*4096+g*32+i];b[i]=realb[rb*4096+g*32+i];
                }else{
                    uint8_t x=uint8_t(rng()),y=uint8_t(rng());if((x&127)==127)x^=1;if((y&127)==127)y^=1;
                    if(trial%7==0){x=uint8_t(rng()&7);y=uint8_t(rng()&7);}
                    if(trial%7==1){x=uint8_t((rng()&128)|126);y=uint8_t((rng()&128)|126);}
                    if(trial%7==2){x=uint8_t((rng()&135)|32);y=uint8_t((rng()&135)|104);}
                    if(trial%7==3){x=uint8_t((rng()&135)|104);y=uint8_t((rng()&135)|32);}
                    if(trial%7==4){x=uint8_t((rng()&135)|32);y=uint8_t((rng()&135)|32);}
                    if(trial%7==5){y=x^128;}
                    a[i]=x;b[i]=y;
                }
            }
            auto aa=sparse_meta29_cpu<M>(a),bb=sparse_meta29_cpu<M>(b);
            int high=0,z=0;
            for(int i=0;i<32;++i){
                int x=fixed_fp8(a[i]),y=fixed_fp8(b[i]),ha=sparse_h29<M>(x,aa.shift),hb=sparse_h29<M>(y,bb.shift);
                if(std::abs(ha)>((1<<sparse_width29<M>())-1)||std::abs(hb)>((1<<sparse_width29<M>())-1))return false;
                int za=ha+sparse_l29<M>(x,ha,aa.shift),zb=hb+sparse_l29<M>(y,hb,bb.shift);
                if(M>=5&&(std::abs(za)>127||std::abs(zb)>127))return false;
                high+=ha*hb;z+=za*zb;
            }
            auto pp=add_planes(aa.p,bb.p);Term ct=carry(prev);int anchor=plane_max(pp);if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
            int q=anchor-7,d=aa.shift+bb.shift-q;
            if(trial<768){
                ++cells;miss+=pop32((aa.miss|bb.miss)&pp.nz);low+=pop32((aa.low|bb.low)&pp.nz);
                fallback+=d<0||d>25;
                if(M>=5&&q<=aa.shift&&q>=aa.shift-25&&d>=0&&d<=25)++extra_use;
            }
            prev=sparse_finish29<M>(a,b,aa,bb,prev,high,z);ref=group(a,b,ref);
            if(prev!=ref&&((prev|ref)&0x7fffffffu)){
                std::printf("[SPARSE29_CPU_GATE] mode=%d trial=%d group=%d got=%08x expected=%08x FAIL\n",M,trial,g,prev,ref);return false;
            }
        }
    }
    std::printf("[SPARSE29_CPU_GATE] mode=%d checked_groups=%d real_groups=%llu miss_pct=%.5f low_pct=%.5f scalar_fallback_pct=%.5f dual_active_pct=%.5f PASS\n",M,trials*128,(unsigned long long)cells,100.0*miss/(32.0*cells),100.0*low/(32.0*cells),100.0*fallback/cells,100.0*extra_use/cells);
    return true;
}
template<int R,int C,int SPLIT,int M> __global__ void ada_sparse29(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,const Sparse29* am,const Sparse29* bm,
 int m,int n,int k,const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int W=R*C*SPLIT,AR=16*R,BR=32*C,ROWS=AR+BR,J=4/SPLIT,BYTES=sparse_bytes29<M>();
    static_assert(W<=8&&(SPLIT==1||SPLIT==2||SPLIT==4),"sparse geometry");
    __shared__ __align__(16) uint8_t enc[ROWS][BYTES],src[ROWS][32];
    __shared__ Sparse29 meta[ROWS];
    __shared__ uint32_t cells[SPLIT==1?1:R*C*512];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr,wr=(warp/SPLIT)/C,wc=(warp/SPLIT)%C,part_warp=warp%SPLIT;
    int r0=rb*AR,c0=cb*BR,tr=r0/16+wr,tc=c0/32+wc,ng=k/32;
    if(cb>=n/BR)return;
    uint32_t prev[J][4]={};
    for(int s=0;s<ng;++s){
        for(int i=threadIdx.x;i<ROWS*(BYTES/4);i+=W*32){
            int row=i/(BYTES/4),part=i%(BYTES/4);bool ar=row<AR;int idx=ar?r0+row:c0+row-AR,rows=ar?m:n;
            *reinterpret_cast<uint32_t*>(&enc[row][4*part])=factor_load4((ar?ad:bd)+(size_t(s)*rows+idx)*BYTES+4*part);
        }
        for(int i=threadIdx.x;i<ROWS*8;i+=W*32){
            int row=i/8,part=i%8;bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
            *reinterpret_cast<uint32_t*>(&src[row][4*part])=factor_load4((ar?a:b)+size_t(idx)*k+32*s+4*part);
        }
        for(int row=threadIdx.x;row<ROWS;row+=W*32){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;meta[row]=(ar?am:bm)[size_t(s)*(ar?m:n)+idx];
        }
        __syncthreads();
        // Replay each 16x8 fragment immediately to limit register lifetime.
#pragma unroll
        for(int j=0;j<J;++j){
            int cj=(part_warp*J+j)*8;int h[4]={},z[4]={};
            if constexpr(M==0||M==1||M>=5){
                auto af=adj_a8(&enc[wr*16+g][4*t],BYTES);
                auto bf=adj_b8(&enc[AR+wc*32+cj+g][4*t]);adj_mma8(af,bf,h);
                if constexpr(M>=5){
                    auto az=adj_a8(&enc[wr*16+g][32+4*t],BYTES);
                    auto bz=adj_b8(&enc[AR+wc*32+cj+g][32+4*t]);adj_mma8(az,bz,z);
                }
            }else{
                auto ap=reinterpret_cast<const uint16_t*>(&enc[wr*16+g][0]),bp=reinterpret_cast<const uint16_t*>(&enc[AR+wc*32+cj+g][0]);
                auto a0=adj_a16(ap+2*t,32);auto b0=adj_b16(bp+2*t);
                auto a1=adj_a16(ap+16+2*t,32);auto b1=adj_b16(bp+16+2*t);
                float f[4]={},f2[4]={};adj_mma16(a0,b0,f);
                // WIDTH9: 32*511^2 <2^24, so chained sum is exact.
                // WIDTH10: 16*1023^2 <2^24; two independent halves.
                if constexpr(M==4)adj_mma16(a1,b1,f);else adj_mma16(a1,b1,f2);
#pragma unroll
                for(int q=0;q<4;++q)h[q]=__float2int_rz(f[q])+(M==4?0:__float2int_rz(f2[q]));
            }
#pragma unroll
            for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col=AR+wc*32+cj+2*t+(q&1);
                prev[j][q]=sparse_finish29<M>(src[row],src[col],meta[row],meta[col],prev[j][q],h[q],z[q]);
            }
        }
        __syncthreads();
    }
    uint32_t words[16];
    if constexpr(SPLIT==1){
        uint32_t lo=0,hi=0;
#pragma unroll
        for(int j=0;j<4;++j)for(int v=0;v<4;++v){
            if(t==v){lo=scan_fold21(scan_fold21(lo,prev[j][0]),prev[j][1]);hi=scan_fold21(scan_fold21(hi,prev[j][2]),prev[j][3]);}
            lo=__shfl_sync(0xffffffffu,lo,v,4);hi=__shfl_sync(0xffffffffu,hi,v,4);
        }
#pragma unroll
        for(int i=0;i<8;++i){words[i]=__shfl_sync(0xffffffffu,lo,4*i);words[8+i]=__shfl_sync(0xffffffffu,hi,4*i);}
    }else{
#pragma unroll
        for(int j=0;j<J;++j)for(int q=0;q<4;++q){
            int row=g+(q>=2?8:0),col=(part_warp*J+j)*8+2*t+(q&1);
            cells[(warp/SPLIT)*512+row*32+col]=prev[j][q];
        }
        __syncthreads();
        if(part_warp!=0)return;
        uint32_t f=0;if(lane<16){
#pragma unroll
            for(int x=0;x<32;++x)f=scan_fold21(f,cells[(warp/SPLIT)*512+lane*32+x]);
        }
#pragma unroll
        for(int i=0;i<16;++i)words[i]=__shfl_sync(0xffffffffu,f,i);
    }
    if(lane==0){
        uint32_t d[8],kk[8];for(int i=0;i<8;++i)kk[i]=key[i];blake3_keyed64(kk,words,d);
        size_t id=size_t(tr)*(n/32)+tc;
        if(digests)for(int i=0;i<8;++i)digests[id*8+i]=d[i];
        bool ok=true;for(int i=7;i>=0;--i){if(d[i]>bound[i]){ok=false;break;}if(d[i]<bound[i])break;}
        if(ok){uint32_t x=atomicAdd(count,1u);if(x<uint32_t((m/16)*(n/32)))hits[x]=(uint32_t(tr)<<16)|uint32_t(tc);}
    }
}

#include "ada_v30_hybrid.cuh"
#include "ada_v31_replay.cuh"

struct ResidentJob27{
    std::shared_ptr<Buffer<uint8_t>> a,b;
};
struct ScanBuffers25{
    Buffer<uint8_t> da,db,ad,bd,l64,l80;
    Buffer<Meta15> am,bm;Buffer<Meta31> am31,bm31;Buffer<Sparse29> am29,bm29;Buffer<uint32_t> dk,dt,count,hits,dig,adapt_stats;
    Buffer<uint64_t> p64,p80;Timer timer,split_timer;
    std::vector<uint8_t> last_b;std::shared_ptr<Buffer<uint8_t>> last_b27;std::string packed_mode;
    ScanBuffers25(size_t a,size_t b,int tiles,bool native):da(a),db(b),ad(a*(native?1:6)),bd(b*(native?1:6)),l64(1280),l80(1280),am(native?1:a/32),bm(native?1:b/32),am31(native?1:a/32),bm31(native?1:b/32),am29(native?1:a/32),bm29(native?1:b/32),dk(8),dt(8),count(1),hits(tiles),dig(size_t(tiles)*8),adapt_stats(2),p64(256),p80(256){}
};
static int production_scan21(const std::string& dir,bool cpu,const std::string& results,int selected=-1,const std::string& mode="AUTO",const ResidentJob27* job=nullptr){
    auto params=read(dir+"/params.bin",84);
    if(std::memcmp(params.data(),"PRLSCN01",8))throw std::runtime_error("bad production bundle");
    int m=int(le(params.data()+8)),n=int(le(params.data()+12)),k=int(le(params.data()+16));
    if(m!=1600||(n!=2560&&n!=10240)||k!=4096)throw std::runtime_error("unexpected production shape");
    int tiles=(m/16)*(n/32),mac_blocks=(m/160)*(n/256);
    bool live=job!=nullptr;
    bool calibration=mode=="AUTO";
    std::vector<uint8_t> a,b;
    size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    if(!live||calibration){a=read(dir+"/a.bin",asize);b=read(dir+"/b.bin",bsize);}
    if(live&&(!job->a||!job->b))throw std::runtime_error("resident job missing operand");
    std::ifstream sf(dir+"/samples.bin",std::ios::binary|std::ios::ate);auto sz=sf.tellg();if(sz!=72&&sz!=576)throw std::runtime_error("bad sample length");sf.close();
    int ns=int(sz)/36;auto samples=read(dir+"/samples.bin",size_t(ns)*36);
    bool deferred=selected>=0&&mode!="AUTO"&&ns==2&&std::ifstream(dir+"/deferred26.flag").good();
    for(auto* v:{&a,&b})for(uint8_t x:*v)if((x&127)==127)throw std::runtime_error("nonfinite FP8");
    uint32_t key[8],bound[8];for(int i=0;i<8;++i){key[i]=le(params.data()+20+4*i);bound[i]=le(params.data()+52+4*i);}
    auto reference=[&](uint32_t id,uint32_t* d){
        int r=int(id/(n/32))*16,c=int(id%(n/32))*32;uint32_t msg[16]={};
        for(int i=0;i<16;++i)for(int j=0;j<32;++j)msg[i]=scan_fold21(msg[i],dot(a.data()+size_t(r+i)*k,b.data()+size_t(c+j)*k,k));
        blake3_keyed64(key,msg,d);
    };
    int bad=0;int cpu_samples=(selected>=0&&mode!="AUTO")?0:ns;for(int i=0;i<cpu_samples;++i){auto z=samples.data()+36*i;uint32_t d[8];reference(le(z),d);for(int j=0;j<8;++j)bad+=d[j]!=le(z+4+4*j);}
    std::printf("[SCAN_CPU_GATE] M=%d N=%d K=%d tiles=%d samples=%d word_bad=%d %s\n",m,n,k,tiles,cpu_samples,bad,cpu_samples?(bad?"FAIL":"PASS"):"SKIP_REDUNDANT_CPU_GPU_GATE_RETAINED");
    if(bad)return 4;
    if(cpu){
        bool ok=cpu_gate31(a,b,m,n,k)&&arithmetic30_cpu()&&digit_gate27()&&weight_gate28<64>(toom_table14<64>())&&weight_gate28<80>(toom_table14<80>());
        ok=sparse_gate29<0>(a,b)&&ok;ok=sparse_gate29<1>(a,b)&&ok;ok=sparse_gate29<2>(a,b)&&ok;
        ok=sparse_gate29<3>(a,b)&&ok;ok=sparse_gate29<4>(a,b)&&ok;ok=sparse_gate29<5>(a,b)&&ok;ok=sparse_gate29<6>(a,b)&&ok;
        return ok?0:4;
    }
    if(calibration){exponent28(a,"A");exponent28(b,"B");}
    int dc=0,tested=0;ck(cudaGetDeviceCount(&dc));bool fail=false;bool single=selected>=0&&mode!="AUTO";
    std::vector<uint32_t> cross;
    static const auto lut=toom_table14<64>(),lut80=toom_table14<80>();
    static const auto pk64=v4_pack18(lut),pk80=v4_pack18(lut80);
    for(int dev=0;dev<dc;++dev){
        if(selected>=0&&dev!=selected)continue;
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
        bool native=prop.major==12&&prop.minor==0;
        if(!native&&!(prop.major==8&&prop.minor==9))continue;
        if(!native&&calibration){
            bool ok=cpu_gate31(a,b,m,n,k)&&arithmetic30_cpu()&&sparse_gate29<0>(a,b)&&sparse_gate29<1>(a,b)&&sparse_gate29<2>(a,b)&&sparse_gate29<3>(a,b)&&sparse_gate29<4>(a,b)&&sparse_gate29<5>(a,b)&&sparse_gate29<6>(a,b);
            if(!ok)return 4;
        }
        ++tested;ck(cudaSetDevice(dev));
        static std::unique_ptr<ScanBuffers25> resident;
        std::unique_ptr<ScanBuffers25> transient;
        bool fresh=selected<0||!resident;
        if(selected<0)transient=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native);
        else if(!resident)resident=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native);
        auto& z=selected<0?*transient:*resident;
        auto &da=z.da,&db=z.db,&ad=z.ad,&bd=z.bd,&l64=z.l64,&l80=z.l80;
        auto &am=z.am,&bm=z.bm;auto &dk=z.dk,&dt=z.dt,&count=z.count,&hits=z.hits,&dig=z.dig;
        auto &p64=z.p64,&p80=z.p80;
        bool same_b=selected>=0&&(live?z.last_b27==job->b:z.last_b==b);
        bool reuse_b=single&&same_b&&z.packed_mode==mode;
        if(fresh){
            ck(cudaMemcpy(p64.p,pk64.data(),pk64.size()*8,cudaMemcpyHostToDevice));ck(cudaMemcpy(p80.p,pk80.data(),pk80.size()*8,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(l64.p,lut.data(),lut.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(l80.p,lut80.data(),lut80.size(),cudaMemcpyHostToDevice));
        }
        if(live){
            ck(cudaMemcpyAsync(da.p,job->a->p,asize,cudaMemcpyDeviceToDevice));
            if(!same_b){ck(cudaMemcpyAsync(db.p,job->b->p,bsize,cudaMemcpyDeviceToDevice));z.last_b27=job->b;z.packed_mode.clear();}
        }else{
            ck(cudaMemcpy(da.p,a.data(),asize,cudaMemcpyHostToDevice));
            if(!same_b){ck(cudaMemcpy(db.p,b.data(),bsize,cudaMemcpyHostToDevice));z.last_b=b;z.packed_mode.clear();}
        }
        ck(cudaMemcpy(dk.p,key,32,cudaMemcpyHostToDevice));ck(cudaMemcpy(dt.p,bound,32,cudaMemcpyHostToDevice));
        std::printf("[GPU_CACHE27] device=%d resident=%d reused_B_upload=%d reused_B_pack=%d device_inputs=%d\n",dev,int(!fresh),int(same_b),int(reuse_b),int(live));
        std::vector<uint32_t> got(size_t(tiles)*8),bestdig,besthits;
        float best=1e30f;const char* bestname="";
        auto &timer=z.timer,&split_timer=z.split_timer;
        auto measure=[&](auto&& f){
            f();ck(cudaDeviceSynchronize());
            float times[3];
            for(int i=0;i<3;++i){ck(cudaEventRecord(timer.a));f();ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));ck(cudaEventElapsedTime(times+i,timer.a,timer.b));}
            std::sort(times,times+3);return times[1];
        };

        auto eligible=[&](const char* name,auto fn,int threads){
            if(single&&mode!=name)return false;
            cudaFuncAttributes at{};int occ=0;
            cudaError_t err=cudaFuncGetAttributes(&at,fn);
            if(err==cudaSuccess&&threads<=at.maxThreadsPerBlock)
                err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,fn,threads,0);
            if(err!=cudaSuccess||threads>at.maxThreadsPerBlock||occ<1){
                std::printf("[SCAN_SKIP24] device=%d backend=%s threads=%d max_threads=%d regs=%d shared=%zu local=%zu active_cta=%d reason=%s\n",dev,name,threads,at.maxThreadsPerBlock,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,occ,err==cudaSuccess?"resource_limit":cudaGetErrorString(err));
                cudaGetLastError();if(single)fail=true;return false;
            }
            std::printf("[SCAN_RESOURCE24] device=%d backend=%s threads=%d regs=%d shared=%zu local=%zu active_cta=%d\n",dev,name,threads,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,occ);
            return true;
        };
        auto test=[&](const char* name,auto&& prep,auto&& scan,bool fused=false){
            if(single&&mode!=name)return;
            if(live&&calibration&&!native){
                std::string candidate(name);
                if(candidate.rfind("SCAN31_",0)!=0&&candidate!="SCAN22_4x2_FUSED_64_RAW"&&candidate!="SCAN22_2x2_FUSED_64_RAW"&&candidate!="SCAN24_2x2_S2_FUSED_64_RAW"&&candidate!="SCAN28_2x2_S2_64_I32"){
                    std::printf("[SCAN31_PRUNE] device=%d backend=%s reason=previously_slower\n",dev,name);return;
                }
            }
            try{
            auto run=[&](bool validation){ck(cudaMemsetAsync(count.p,0,4));scan(validation?dig.p:nullptr);ck(cudaGetLastError());};
            ck(cudaEventRecord(timer.a));prep();ck(cudaEventRecord(split_timer.a));run(true);ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
            float once=0,once_pack=0,once_scan=0;
            ck(cudaEventElapsedTime(&once,timer.a,timer.b));ck(cudaEventElapsedTime(&once_pack,timer.a,split_timer.a));ck(cudaEventElapsedTime(&once_scan,split_timer.a,timer.b));
            ck(cudaMemcpy(got.data(),dig.p,got.size()*4,cudaMemcpyDeviceToHost));
            uint32_t c=0;ck(cudaMemcpy(&c,count.p,4,cudaMemcpyDeviceToHost));
            if(c>uint32_t(tiles))throw std::runtime_error("hit overflow");
            std::vector<uint32_t> hh(c);if(c)ck(cudaMemcpy(hh.data(),hits.p,4*c,cudaMemcpyDeviceToHost));
            std::vector<uint32_t> expected;
            int errors=0;
            for(int i=0;i<ns;++i){auto z=samples.data()+36*i;auto id=le(z);if(id>=uint32_t(tiles))throw std::runtime_error("bad sample id");if(!deferred)for(int j=0;j<8;++j)errors+=got[size_t(id)*8+j]!=le(z+4+4*j);}
            for(int id=0;id<tiles;++id){bool ok=true;for(int j=7;j>=0;--j){auto v=got[size_t(id)*8+j];if(v>bound[j]){ok=false;break;}if(v<bound[j])break;}if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));}
            std::sort(hh.begin(),hh.end());std::sort(expected.begin(),expected.end());
            if(hh!=expected)++errors;
            if(!bestdig.empty()&&got!=bestdig)++errors;
            if(!cross.empty()&&got!=cross)++errors;
            std::printf("[SCAN_GATE] device=%d backend=%s digest_samples=%d deferred_samples=%d all_tiles=%d hits=%u mismatch=%d %s\n",dev,name,deferred?0:ns,deferred?ns:0,tiles,c,errors,errors?"FAIL":"PASS");
            if(errors){
                // A new candidate is eligible only if its whole calibration
                // digest set matches the retained official-compatible baseline.
                if(!single&&(std::string(name).rfind("SCAN29_",0)==0||std::string(name).rfind("SCAN30_",0)==0||std::string(name).rfind("SCAN31_",0)==0)&&!bestdig.empty()){
                    std::printf("[SCAN29_REJECT] device=%d backend=%s reason=exact_digest_gate\n",dev,name);return;
                }
                fail=true;return;
            }
            float ep=fused?0:once_pack,gp=once_scan,full=once;
            if(!single){ep=fused?0.0f:measure(prep);gp=measure([&](){run(true);});full=measure([&](){prep();run(true);});run(false);ck(cudaDeviceSynchronize());}
            std::printf("[SCAN_FRESH24] device=%d backend=%s pack_ms=%.6f scan_digest_ms=%.6f full_ms=%.6f\n",dev,name,once_pack,once_scan,once);
            // Re-read production-mode hits to ensure digest-disabled scan has same decisions.
            uint32_t c2=0;ck(cudaMemcpy(&c2,count.p,4,cudaMemcpyDeviceToHost));
            if(c2!=c){if(!single&&std::string(name).rfind("SCAN31_",0)==0&&!bestdig.empty()){std::printf("[SCAN31_REJECT] backend=%s reason=hit_count\n",name);return;}fail=true;return;}
            std::vector<uint32_t> hh2(c2);if(c2)ck(cudaMemcpy(hh2.data(),hits.p,4*c2,cudaMemcpyDeviceToHost));std::sort(hh2.begin(),hh2.end());
            if(hh2!=hh){if(!single&&std::string(name).rfind("SCAN31_",0)==0&&!bestdig.empty()){std::printf("[SCAN31_REJECT] backend=%s reason=hit_set\n",name);return;}fail=true;return;}
            std::printf("[SCAN_STAGE] device=%d backend=%s M=%d N=%d K=%d pack_ms=%.6f scan_ms=%.6f full_ms=%.6f scan_TMAC_s=%.6f full_TMAC_s=%.6f tiles_s=%.3f fused=%d\n",dev,name,m,n,k,ep,gp,full,gp>0?double(m)*n*k/(gp*1e9):0.0,double(m)*n*k/(full*1e9),1000.0*tiles/full,int(fused));
            if(full<best){best=full;bestname=name;bestdig=got;besthits=hh;}
            }catch(const std::runtime_error& ex){
                std::string why=ex.what();
                if(why.find("too many resources requested for launch")==std::string::npos)throw;
                cudaGetLastError();ck(cudaDeviceSynchronize());
                std::printf("[SCAN_SKIP24] device=%d backend=%s reason=launch_resource_limit\n",dev,name);
                if(single||native)fail=true;
            }
        };
        if(native){
            test("F780_NATIVE", [&](){ck(cudaError_t(pm_f780_pack(da.p,ad.p,m,k,0,nullptr)));if(!reuse_b)ck(cudaError_t(pm_f780_pack(db.p,bd.p,n,k,1,nullptr)));},
              [&](uint32_t* d){ck(cudaError_t(pm_f780_launch(ad.p,bd.p,m,n,k,dk.p,dt.p,count.p,hits.p,tiles,d,0,nullptr,nullptr)));});
        }else{
#define SCAN21(NAME,W,B,L,BOUNDS,MAD,LUT) \
            if(eligible(NAME,ada_scan21<W,B,L,BOUNDS,MAD>,W*32)) test(NAME,[&](){encode15<5,L,16><<<(int(asize)+127)/128,128>>>(da.p,LUT,ad.p,am.p,m,k);if(!reuse_b)encode15<5,L,8><<<(int(bsize)+127)/128,128>>>(db.p,LUT,bd.p,bm.p,n,k);ck(cudaGetLastError());}, \
              [&](uint32_t* d){ada_scan21<W,B,L,BOUNDS,MAD><<<mac_blocks,W*32>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());});
            SCAN21("ADA_TOOM64_SLAB_8W",8,64,1,false,false,l64.p)
            SCAN21("ADA_TOOM64_TILE_8W",8,64,2,false,false,l64.p)
            SCAN21("ADA_TOOM64_TILE_4W",4,64,2,false,false,l64.p)
            SCAN21("ADA_TOOM64_TILE_16W",16,64,2,false,false,l64.p)
            SCAN21("ADA_TOOM80_TILE_8W",8,80,2,false,false,l80.p)
            SCAN21("ADA_TOOM64_TILE_BOUNDS",8,64,2,true,false,l64.p)
            SCAN21("ADA_TOOM64_TILE_MAD",8,64,2,false,true,l64.p)
#undef SCAN21
            if(eligible("SCAN22_1x4_SLAB_64",ada_scan22<1,4,64,false,false,false,false>,128))
            test("SCAN22_1x4_SLAB_64",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<1,4,64,false,false,false,false><<<(m/16)*(n/128),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_2x2_SLAB_64",ada_scan22<2,2,64,false,false,false,false>,128))
            test("SCAN22_2x2_SLAB_64",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<2,2,64,false,false,false,false><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_2x4_SLAB_64_BOUNDS",ada_scan22<2,4,64,false,false,true,false>,256))
            test("SCAN22_2x4_SLAB_64_BOUNDS",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<2,4,64,false,false,true,false><<<(m/32)*(n/128),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_4x2_SLAB_64_RAW_BOUNDS",ada_scan22<4,2,64,false,true,true,false>,256))
            test("SCAN22_4x2_SLAB_64_RAW_BOUNDS",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<4,2,64,false,true,true,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_2x2_SLAB_64_RAW_BOUNDS_MAD",ada_scan22<2,2,64,false,true,true,true>,128))
            test("SCAN22_2x2_SLAB_64_RAW_BOUNDS_MAD",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<2,2,64,false,true,true,true><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_1x4_FUSED_64",ada_scan22<1,4,64,true,false,false,false>,128))
            test("SCAN22_1x4_FUSED_64",[](){},[&](uint32_t* d){ada_scan22<1,4,64,true,false,false,false><<<(m/16)*(n/128),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x2_FUSED_64",ada_scan22<2,2,64,true,false,false,false>,128))
            test("SCAN22_2x2_FUSED_64",[](){},[&](uint32_t* d){ada_scan22<2,2,64,true,false,false,false><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x2_FUSED_64_RAW",ada_scan22<2,2,64,true,true,false,false>,128))
            test("SCAN22_2x2_FUSED_64_RAW",[](){},[&](uint32_t* d){ada_scan22<2,2,64,true,true,false,false><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x4_FUSED_64",ada_scan22<2,4,64,true,false,false,false>,256))
            test("SCAN22_2x4_FUSED_64",[](){},[&](uint32_t* d){ada_scan22<2,4,64,true,false,false,false><<<(m/32)*(n/128),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_4x2_FUSED_64_RAW",ada_scan22<4,2,64,true,true,false,false>,256))
            test("SCAN22_4x2_FUSED_64_RAW",[](){},[&](uint32_t* d){ada_scan22<4,2,64,true,true,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x2_FUSED_80_RAW",ada_scan22<2,2,80,true,true,false,false>,128))
            test("SCAN22_2x2_FUSED_80_RAW",[](){},[&](uint32_t* d){ada_scan22<2,2,80,true,true,false,false><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x2_FUSED_64_RAW_MAD",ada_scan22<2,2,64,true,true,false,true>,128))
            test("SCAN22_2x2_FUSED_64_RAW_MAD",[](){},[&](uint32_t* d){ada_scan22<2,2,64,true,true,false,true><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);

            if(eligible("SCAN24_1x1_S2_SLAB_64_RAW_BOUNDS",ada_scan24<1,1,64,2,false,true,true,false>,64))test("SCAN24_1x1_S2_SLAB_64_RAW_BOUNDS",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan24<1,1,64,2,false,true,true,false><<<(m/16)*(n/32),64>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_1x1_S4_SLAB_64_RAW_BOUNDS",ada_scan24<1,1,64,4,false,true,true,false>,128))test("SCAN24_1x1_S4_SLAB_64_RAW_BOUNDS",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan24<1,1,64,4,false,true,true,false><<<(m/16)*(n/32),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_2x1_S2_SLAB_64_RAW_BOUNDS",ada_scan24<2,1,64,2,false,true,true,false>,128))test("SCAN24_2x1_S2_SLAB_64_RAW_BOUNDS",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan24<2,1,64,2,false,true,true,false><<<(m/32)*(n/32),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_1x2_S2_SLAB_64_RAW_BOUNDS",ada_scan24<1,2,64,2,false,true,true,false>,128))test("SCAN24_1x2_S2_SLAB_64_RAW_BOUNDS",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan24<1,2,64,2,false,true,true,false><<<(m/16)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_2x2_S2_SLAB_64_RAW_BOUNDS",ada_scan24<2,2,64,2,false,true,true,false>,256))test("SCAN24_2x2_S2_SLAB_64_RAW_BOUNDS",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan24<2,2,64,2,false,true,true,false><<<(m/32)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_1x1_S2_FUSED_64_RAW",ada_scan24<1,1,64,2,true,true,false,false>,64))test("SCAN24_1x1_S2_FUSED_64_RAW",[](){},[&](uint32_t* d){ada_scan24<1,1,64,2,true,true,false,false><<<(m/16)*(n/32),64>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_1x1_S4_FUSED_64_RAW",ada_scan24<1,1,64,4,true,true,false,false>,128))test("SCAN24_1x1_S4_FUSED_64_RAW",[](){},[&](uint32_t* d){ada_scan24<1,1,64,4,true,true,false,false><<<(m/16)*(n/32),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_2x1_S2_FUSED_64_RAW",ada_scan24<2,1,64,2,true,true,false,false>,128))test("SCAN24_2x1_S2_FUSED_64_RAW",[](){},[&](uint32_t* d){ada_scan24<2,1,64,2,true,true,false,false><<<(m/32)*(n/32),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_1x2_S2_FUSED_64_RAW",ada_scan24<1,2,64,2,true,true,false,false>,128))test("SCAN24_1x2_S2_FUSED_64_RAW",[](){},[&](uint32_t* d){ada_scan24<1,2,64,2,true,true,false,false><<<(m/16)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_2x2_S2_FUSED_64_RAW",ada_scan24<2,2,64,2,true,true,false,false>,256))test("SCAN24_2x2_S2_FUSED_64_RAW",[](){},[&](uint32_t* d){ada_scan24<2,2,64,2,true,true,false,false><<<(m/32)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_1x2_S2_FUSED_64_MAD",ada_scan24<1,2,64,2,true,false,false,true>,128))test("SCAN24_1x2_S2_FUSED_64_MAD",[](){},[&](uint32_t* d){ada_scan24<1,2,64,2,true,false,false,true><<<(m/16)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_1x2_S2_FUSED_80_RAW",ada_scan24<1,2,80,2,true,true,false,false>,128))test("SCAN24_1x2_S2_FUSED_80_RAW",[](){},[&](uint32_t* d){ada_scan24<1,2,80,2,true,true,false,false><<<(m/16)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);

            if(eligible("SCAN27_4x2_FUSED_64_BOUNDS",ada_scan22<4,2,64,true,true,true,false,false>,256))test("SCAN27_4x2_FUSED_64_BOUNDS",[](){},[&](uint32_t* d){ada_scan22<4,2,64,true,true,true,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN27_2x2_FUSED_64_BOUNDS",ada_scan22<2,2,64,true,true,true,false,false>,128))test("SCAN27_2x2_FUSED_64_BOUNDS",[](){},[&](uint32_t* d){ada_scan22<2,2,64,true,true,true,false,false><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN27_2x4_FUSED_64_BOUNDS",ada_scan22<2,4,64,true,true,true,false,false>,256))test("SCAN27_2x4_FUSED_64_BOUNDS",[](){},[&](uint32_t* d){ada_scan22<2,4,64,true,true,true,false,false><<<(m/32)*(n/128),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN27_4x2_BCACHE_64_BOUNDS",ada_scan22<4,2,64,true,true,true,false,true>,256))test("SCAN27_4x2_BCACHE_64_BOUNDS",[&](){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<4,2,64,true,true,true,false,true><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN27_2x2_BCACHE_64_BOUNDS",ada_scan22<2,2,64,true,true,true,false,true>,128))test("SCAN27_2x2_BCACHE_64_BOUNDS",[&](){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<2,2,64,true,true,true,false,true><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN27_2x4_BCACHE_64_BOUNDS",ada_scan22<2,4,64,true,true,true,false,true>,256))test("SCAN27_2x4_BCACHE_64_BOUNDS",[&](){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<2,4,64,true,true,true,false,true><<<(m/32)*(n/128),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN27_4x2_BCACHE_80_BOUNDS_MAD",ada_scan22<4,2,80,true,true,true,true,true>,256))test("SCAN27_4x2_BCACHE_80_BOUNDS_MAD",[&](){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l80.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<4,2,80,true,true,true,true,true><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN27_2x2_BCACHE_80_BOUNDS_MAD",ada_scan22<2,2,80,true,true,true,true,true>,128))test("SCAN27_2x2_BCACHE_80_BOUNDS_MAD",[&](){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l80.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<2,2,80,true,true,true,true,true><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);

            if(eligible("SCAN27_1x1_ADAPT3_5",ada_adaptive27<1,1>,32)){
                ck(cudaMemset(z.adapt_stats.p,0,8));
                test("SCAN27_1x1_ADAPT3_5",[](){},[&](uint32_t* d){ada_adaptive27<1,1><<<(m/16)*(n/32),32>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.adapt_stats.p);ck(cudaGetLastError());},true);
                uint32_t st[2];ck(cudaMemcpy(st,z.adapt_stats.p,8,cudaMemcpyDeviceToHost));
                std::printf("[ADAPT27] backend=SCAN27_1x1_ADAPT3_5 fast_groups=%u total_groups=%u fast_pct=%.3f\n",st[0],st[1],st[1]?100.0*st[0]/st[1]:0.0);
            }
            if(eligible("SCAN27_2x1_ADAPT3_5",ada_adaptive27<2,1>,64)){
                ck(cudaMemset(z.adapt_stats.p,0,8));
                test("SCAN27_2x1_ADAPT3_5",[](){},[&](uint32_t* d){ada_adaptive27<2,1><<<(m/32)*(n/32),64>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.adapt_stats.p);ck(cudaGetLastError());},true);
                uint32_t st[2];ck(cudaMemcpy(st,z.adapt_stats.p,8,cudaMemcpyDeviceToHost));
                std::printf("[ADAPT27] backend=SCAN27_2x1_ADAPT3_5 fast_groups=%u total_groups=%u fast_pct=%.3f\n",st[0],st[1],st[1]?100.0*st[0]/st[1]:0.0);
            }
            if(eligible("SCAN27_2x2_ADAPT3_5",ada_adaptive27<2,2>,128)){
                ck(cudaMemset(z.adapt_stats.p,0,8));
                test("SCAN27_2x2_ADAPT3_5",[](){},[&](uint32_t* d){ada_adaptive27<2,2><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.adapt_stats.p);ck(cudaGetLastError());},true);
                uint32_t st[2];ck(cudaMemcpy(st,z.adapt_stats.p,8,cudaMemcpyDeviceToHost));
                std::printf("[ADAPT27] backend=SCAN27_2x2_ADAPT3_5 fast_groups=%u total_groups=%u fast_pct=%.3f\n",st[0],st[1],st[1]?100.0*st[0]/st[1]:0.0);
            }
            if(eligible("SCAN27_4x2_ADAPT3_5",ada_adaptive27<4,2>,256)){
                ck(cudaMemset(z.adapt_stats.p,0,8));
                test("SCAN27_4x2_ADAPT3_5",[](){},[&](uint32_t* d){ada_adaptive27<4,2><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.adapt_stats.p);ck(cudaGetLastError());},true);
                uint32_t st[2];ck(cudaMemcpy(st,z.adapt_stats.p,8,cudaMemcpyDeviceToHost));
                std::printf("[ADAPT27] backend=SCAN27_4x2_ADAPT3_5 fast_groups=%u total_groups=%u fast_pct=%.3f\n",st[0],st[1],st[1]?100.0*st[0]/st[1]:0.0);
            }

            if(eligible("SCAN28_4x2_FUSED_64_I32",ada_scan22<4,2,64,true,true,false,false,false,true>,256))test("SCAN28_4x2_FUSED_64_I32",[](){},[&](uint32_t* d){ada_scan22<4,2,64,true,true,false,false,false,true><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_2x2_FUSED_64_I32",ada_scan22<2,2,64,true,true,false,false,false,true>,128))test("SCAN28_2x2_FUSED_64_I32",[](){},[&](uint32_t* d){ada_scan22<2,2,64,true,true,false,false,false,true><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_2x4_FUSED_64_I32",ada_scan22<2,4,64,true,true,false,false,false,true>,256))test("SCAN28_2x4_FUSED_64_I32",[](){},[&](uint32_t* d){ada_scan22<2,4,64,true,true,false,false,false,true><<<(m/32)*(n/128),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_4x2_FUSED_80_I32",ada_scan22<4,2,80,true,true,false,false,false,true>,256))test("SCAN28_4x2_FUSED_80_I32",[](){},[&](uint32_t* d){ada_scan22<4,2,80,true,true,false,false,false,true><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_2x2_FUSED_80_I32",ada_scan22<2,2,80,true,true,false,false,false,true>,128))test("SCAN28_2x2_FUSED_80_I32",[](){},[&](uint32_t* d){ada_scan22<2,2,80,true,true,false,false,false,true><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_4x2_BCACHE_64_I32",ada_scan22<4,2,64,true,true,false,false,true,true>,256))test("SCAN28_4x2_BCACHE_64_I32",[&](){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_scan22<4,2,64,true,true,false,false,true,true><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN28_2x2_S2_64_I32",ada_scan24<2,2,64,2,true,true,false,false,true>,256))test("SCAN28_2x2_S2_64_I32",[](){},[&](uint32_t* d){ada_scan24<2,2,64,2,true,true,false,false,true><<<(m/32)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_2x1_S2_80_I32",ada_scan24<2,1,80,2,true,true,false,false,true>,128))test("SCAN28_2x1_S2_80_I32",[](){},[&](uint32_t* d){ada_scan24<2,1,80,2,true,true,false,false,true><<<(m/32)*(n/32),128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);


            if(calibration&&!live){
                constexpr int jobs30=256;
                Buffer<int64_t> raw30buf(size_t(jobs30)*(k/32)*512);Buffer<uint32_t> sink30(jobs30*32);
                encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);
                encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());
                float a30=measure([&](){lab30<0><<<jobs30/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,raw30buf.p,sink30.p,jobs30);ck(cudaGetLastError());});
                float b30=measure([&](){lab30<1><<<jobs30/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,raw30buf.p,sink30.p,jobs30);ck(cudaGetLastError());});
                Buffer<unsigned long long> spans30(jobs30*3);
                std::vector<unsigned long long> clocks30(jobs30*3);
                auto units_report=[&](int mode30,float ms){
                    ck(cudaMemcpy(clocks30.data(),spans30.p,clocks30.size()*sizeof(unsigned long long),cudaMemcpyDeviceToHost));
                    double sums[3]={};int ns30[3]={};double overlap=0;int overlaps=0;
                    for(int t=0;t<jobs30;++t){
                        int role=int(clocks30[t*3+2]);if(role<0||role>2)throw std::runtime_error("LAB30 invalid role");
                        sums[role]+=double(clocks30[t*3+1]-clocks30[t*3]);++ns30[role];
                    }
                    if(mode30>=3)for(int t=0;t<jobs30;t+=4){
                        auto lo=std::max(clocks30[t*3],clocks30[(t+2)*3]);
                        auto hi=std::min(clocks30[t*3+1],clocks30[(t+2)*3+1]);
                        auto den=std::min(clocks30[t*3+1]-clocks30[t*3],clocks30[(t+2)*3+1]-clocks30[(t+2)*3]);
                        if(den){overlap+=hi>lo?double(hi-lo)/den:0.0;++overlaps;}
                    }
                    std::printf("[LAB30_UNITS] mode=%d wall_ms=%.6f i8_warps=%d i8_mean_cycles=%.1f fp8_warps=%d fp8_mean_cycles=%.1f replay_warps=%d replay_mean_cycles=%.1f overlap_pct=%.2f diagnostic_only=1\n",mode30,ms,ns30[0],ns30[0]?sums[0]/ns30[0]:0,ns30[1],ns30[1]?sums[1]/ns30[1]:0,ns30[2],ns30[2]?sums[2]/ns30[2]:0,overlaps?100.0*overlap/overlaps:0.0);
                };
#define UNIT30(MODE) units_report(MODE,measure([&](){units30<MODE><<<jobs30/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,raw30buf.p,sink30.p,spans30.p,jobs30);ck(cudaGetLastError());}))
                UNIT30(0);UNIT30(1);UNIT30(2);UNIT30(3);UNIT30(4);
#undef UNIT30
                encode30_half<<<(int(asize)+127)/128,128>>>(da.p,ad.p,am.p,m,k);
                encode30_half<<<(int(bsize)+127)/128,128>>>(db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());
                float c30=measure([&](){lab30<2><<<jobs30/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,raw30buf.p,sink30.p,jobs30);ck(cudaGetLastError());});
                std::printf("[LAB30] tiles=%d k=%d toom_export_ms=%.6f replay_import_ms=%.6f half_raw_ms=%.6f diagnostic_only=1\n",jobs30,k,a30,b30,c30);
            }
            bool lab_ok31[6]={true,true,true,true,true,true};

            if(calibration){
                constexpr int jobs31=8192;
                Buffer<int64_t> raw31buf(size_t(jobs31)*(k/32));Buffer<uint32_t> out31(jobs31);
                Buffer<Stats31> stats31(1);std::vector<uint32_t> ref31(jobs31),got31(jobs31);
                encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);
                encode31<false><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);
                lab31_raw<<<jobs31/128,128>>>(da.p,db.p,m,n,k,jobs31,raw31buf.p);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
                float base31=measure([&](){lab31_replay<-1,false><<<jobs31/128,128>>>(da.p,db.p,z.am31.p,z.bm31.p,m,n,k,jobs31,raw31buf.p,out31.p,nullptr);ck(cudaGetLastError());});
                ck(cudaMemcpy(ref31.data(),out31.p,jobs31*4,cudaMemcpyDeviceToHost));
                std::printf("[LAB31_BASE] chains=%d groups=%d replay13_ms=%.6f diagnostic_only=1\n",jobs31,jobs31*(k/32),base31);
#define LAB31(M) { \
                float ms=measure([&](){lab31_replay<M,false><<<jobs31/128,128>>>(da.p,db.p,z.am31.p,z.bm31.p,m,n,k,jobs31,raw31buf.p,out31.p,nullptr);ck(cudaGetLastError());}); \
                ck(cudaMemcpy(got31.data(),out31.p,jobs31*4,cudaMemcpyDeviceToHost));bool equal=got31==ref31; \
                ck(cudaMemset(stats31.p,0,sizeof(Stats31)));lab31_replay<M,true><<<jobs31/128,128>>>(da.p,db.p,z.am31.p,z.bm31.p,m,n,k,jobs31,raw31buf.p,out31.p,stats31.p);ck(cudaGetLastError()); \
                Stats31 st{};ck(cudaMemcpy(&st,stats31.p,sizeof(st),cudaMemcpyDeviceToHost)); \
                std::printf("[LAB31] mode=%d groups=%llu empty=%llu carry_anchor=%llu no_candidates=%llu candidates=%llu nonzero=%llu narrow=%llu oracle_bad=%llu final_equal=%d replay_ms=%.6f speedup=%.4f diagnostic_only=1\n",M,st.groups,st.empty,st.carry_anchor,st.no_residue,st.candidates,st.nonzero,st.narrow,st.bad,int(equal),ms,ms>0?base31/ms:0); \
                if(st.bad||!equal){std::printf("[LAB31_REJECT] mode=%d reason=oracle_mismatch\n",M);lab_ok31[M]=false;} \
                }
                LAB31(0);LAB31(1);LAB31(2);LAB31(3);LAB31(4);LAB31(5);
#undef LAB31
            }
            if(lab_ok31[0]&&eligible("SCAN31_4x2_CARRY",ada_fused31<4,2,0,0,false,false>,256))test("SCAN31_4x2_CARRY",[&](){},[&](uint32_t* d){ada_fused31<4,2,0,0,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(lab_ok31[1]&&eligible("SCAN31_4x2_NARROW_EXP",ada_fused31<4,2,1,0,false,false>,256))test("SCAN31_4x2_NARROW_EXP",[&](){},[&](uint32_t* d){ada_fused31<4,2,1,0,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(lab_ok31[5]&&eligible("SCAN31_4x2_NARROW_I32",ada_fused31<4,2,5,0,false,false>,256))test("SCAN31_4x2_NARROW_I32",[&](){},[&](uint32_t* d){ada_fused31<4,2,5,0,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(lab_ok31[5]&&eligible("SCAN31_2x2_NARROW_I32",ada_fused31<2,2,5,0,false,false>,128))test("SCAN31_2x2_NARROW_I32",[&](){},[&](uint32_t* d){ada_fused31<2,2,5,0,false,false><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(lab_ok31[1]&&eligible("SCAN31_4x2_META_EXP",ada_fused31<4,2,1,1,false,false>,256))test("SCAN31_4x2_META_EXP",[&](){encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<4,2,1,1,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[2]&&eligible("SCAN31_4x2_META_TZ_MIN",ada_fused31<4,2,2,1,false,false>,256))test("SCAN31_4x2_META_TZ_MIN",[&](){encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<4,2,2,1,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[3]&&eligible("SCAN31_4x2_META_TZ_EXACT",ada_fused31<4,2,3,1,false,false>,256))test("SCAN31_4x2_META_TZ_EXACT",[&](){encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<4,2,3,1,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_META_TZ_I32",ada_fused31<4,2,4,1,false,false>,256))test("SCAN31_4x2_META_TZ_I32",[&](){encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<4,2,4,1,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_2x2_META_TZ_I32",ada_fused31<2,2,4,1,false,false>,128))test("SCAN31_2x2_META_TZ_I32",[&](){encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<2,2,4,1,false,false><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_BPACK_TZ_I32",ada_fused31<4,2,4,2,false,false>,256))test("SCAN31_4x2_BPACK_TZ_I32",[&](){encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<true><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<4,2,4,2,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_ABPACK_TZ_I32",ada_fused31<4,2,4,3,false,false>,256))test("SCAN31_4x2_ABPACK_TZ_I32",[&](){encode31<true><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<true><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<4,2,4,3,false,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_META_TZ_MAD",ada_fused31<4,2,4,1,true,false>,256))test("SCAN31_4x2_META_TZ_MAD",[&](){encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<4,2,4,1,true,false><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_META_TZ_SPLIT",ada_fused31<4,2,4,1,false,true>,256))test("SCAN31_4x2_META_TZ_SPLIT",[&](){encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<4,2,4,1,false,true><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_2x4_META_TZ_I32",ada_fused31<2,4,4,1,false,false>,256))test("SCAN31_2x4_META_TZ_I32",[&](){encode31<false><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_fused31<2,4,4,1,false,false><<<(m/32)*(n/128),256>>>(da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_DIRECT_I8_4W",ada_direct30<4,false,false,true>,128))test("SCAN30_DIRECT_I8_4W",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_direct30<4,false,false,true><<<(tiles+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_DIRECT_I8_PREF_8W",ada_direct30<8,false,true,true>,256))test("SCAN30_DIRECT_I8_PREF_8W",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_direct30<8,false,true,true><<<(tiles+7)/8,256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_DIRECT_F16_4W",ada_direct30<4,true,false,true>,128))test("SCAN30_DIRECT_F16_4W",[&](){encode30_half<<<(int(asize)+127)/128,128>>>(da.p,ad.p,am.p,m,k);if(!reuse_b)encode30_half<<<(int(bsize)+127)/128,128>>>(db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_direct30<4,true,false,true><<<(tiles+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_DIRECT_F16_PREF_8W",ada_direct30<8,true,true,true>,256))test("SCAN30_DIRECT_F16_PREF_8W",[&](){encode30_half<<<(int(asize)+127)/128,128>>>(da.p,ad.p,am.p,m,k);if(!reuse_b)encode30_half<<<(int(bsize)+127)/128,128>>>(db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_direct30<8,true,true,true><<<(tiles+7)/8,256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB11_D2",ada_hybrid30<1,2,false,false,true,false,true>,64))test("SCAN30_HYB11_D2",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<1,2,false,false,true,false,true><<<(tiles+0)/1,64>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB12_D2",ada_hybrid30<2,2,false,false,true,false,true>,96))test("SCAN30_HYB12_D2",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<2,2,false,false,true,false,true><<<(tiles+1)/2,96>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D2",ada_hybrid30<3,2,false,false,true,false,true>,128))test("SCAN30_HYB13_D2",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<3,2,false,false,true,false,true><<<(tiles+2)/3,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D3_COMPACT",ada_hybrid30<3,3,false,false,true,true,true>,128))test("SCAN30_HYB13_D3_COMPACT",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<3,3,false,false,true,true,true><<<(tiles+2)/3,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D3_PREF",ada_hybrid30<3,3,false,true,true,true,true>,128))test("SCAN30_HYB13_D3_PREF",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<3,3,false,true,true,true,true><<<(tiles+2)/3,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D3_ORDERED",ada_hybrid30<3,3,false,true,true,true,false>,128))test("SCAN30_HYB13_D3_ORDERED",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<3,3,false,true,true,true,false><<<(tiles+2)/3,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB12_D4_COMPACT",ada_hybrid30<2,4,false,true,true,true,true>,96))test("SCAN30_HYB12_D4_COMPACT",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<2,4,false,true,true,true,true><<<(tiles+1)/2,96>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB12_D2_F16",ada_hybrid30<2,2,true,false,true,true,true>,96))test("SCAN30_HYB12_D2_F16",[&](){encode30_half<<<(int(asize)+127)/128,128>>>(da.p,ad.p,am.p,m,k);if(!reuse_b)encode30_half<<<(int(bsize)+127)/128,128>>>(db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<2,2,true,false,true,true,true><<<(tiles+1)/2,96>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D3_F16_PREF",ada_hybrid30<3,3,true,true,true,true,true>,128))test("SCAN30_HYB13_D3_F16_PREF",[&](){encode30_half<<<(int(asize)+127)/128,128>>>(da.p,ad.p,am.p,m,k);if(!reuse_b)encode30_half<<<(int(bsize)+127)/128,128>>>(db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<3,3,true,true,true,true,true><<<(tiles+2)/3,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB12_D2_REPLAY",ada_hybrid30<2,2,false,false,false,true,true>,96))test("SCAN30_HYB12_D2_REPLAY",[&](){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_hybrid30<2,2,false,false,false,true,true><<<(tiles+1)/2,96>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_I8_DYN7",ada_sparse29<4,2,1,0>,256))test("SCAN29_4x2_S1_I8_DYN7",[&](){sparse_pack29<0><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<0><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<4,2,1,0><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S1_I8_DYN7",ada_sparse29<2,2,1,0>,128))test("SCAN29_2x2_S1_I8_DYN7",[&](){sparse_pack29<0><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<0><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<2,2,1,0><<<(m/32)*(n/64),128>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_I8_DYN7",ada_sparse29<2,2,2,0>,256))test("SCAN29_2x2_S2_I8_DYN7",[&](){sparse_pack29<0><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<0><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<2,2,2,0><<<(m/32)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_I8_FIXED10",ada_sparse29<4,2,1,1>,256))test("SCAN29_4x2_S1_I8_FIXED10",[&](){sparse_pack29<1><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<1><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<4,2,1,1><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_DUAL10",ada_sparse29<4,2,1,5>,256))test("SCAN29_4x2_S1_DUAL10",[&](){sparse_pack29<5><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<5><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<4,2,1,5><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_DUAL10",ada_sparse29<2,2,2,5>,256))test("SCAN29_2x2_S2_DUAL10",[&](){sparse_pack29<5><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<5><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<2,2,2,5><<<(m/32)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_DUAL11",ada_sparse29<4,2,1,6>,256))test("SCAN29_4x2_S1_DUAL11",[&](){sparse_pack29<6><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<6><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<4,2,1,6><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_DUAL11",ada_sparse29<2,2,2,6>,256))test("SCAN29_2x2_S2_DUAL11",[&](){sparse_pack29<6><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<6><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<2,2,2,6><<<(m/32)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_F16_DYN10",ada_sparse29<4,2,1,2>,256))test("SCAN29_4x2_S1_F16_DYN10",[&](){sparse_pack29<2><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<2><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<4,2,1,2><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_F16_DYN10",ada_sparse29<2,2,2,2>,256))test("SCAN29_2x2_S2_F16_DYN10",[&](){sparse_pack29<2><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<2><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<2,2,2,2><<<(m/32)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_F16_FIXED8",ada_sparse29<4,2,1,3>,256))test("SCAN29_4x2_S1_F16_FIXED8",[&](){sparse_pack29<3><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<3><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<4,2,1,3><<<(m/64)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_F16_DYN9",ada_sparse29<2,2,2,4>,256))test("SCAN29_2x2_S2_F16_DYN9",[&](){sparse_pack29<4><<<(int(asize)+127)/128,128>>>(da.p,ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<4><<<(int(bsize)+127)/128,128>>>(db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){ada_sparse29<2,2,2,4><<<(m/32)*(n/64),256>>>(da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);

        }
        if(bestdig.empty()){fail=true;continue;}
        if(single)z.packed_mode=mode;else z.packed_mode.clear();
        if(selected>=0){std::ofstream stats(results+"/worker-stats.txt");stats.precision(10);stats<<bestname<<" "<<best<<"\n";if(!stats)throw std::runtime_error("write worker stats failed");}
        if(cross.empty())cross=bestdig;
        std::string file=results+"/gpu-"+std::to_string(dev)+".bin";std::ofstream o(file,std::ios::binary);
        auto put=[&](uint32_t v){char q[4];for(int j=0;j<4;++j)q[j]=char(v>>(8*j));o.write(q,4);};
        for(uint32_t v:besthits){uint32_t id=(v>>16)*(n/32)+(v&65535u);put(id);for(int i=0;i<8;++i)put(bestdig[size_t(id)*8+i]);}
        o.close();if(!o)throw std::runtime_error("write hits failed");
        if(deferred){
            std::ofstream sampleout(results+"/gpu-samples.bin",std::ios::binary);
            auto wr=[&](uint32_t v){char b[4];for(int j=0;j<4;++j)b[j]=char(v>>(8*j));sampleout.write(b,4);};
            for(int i=0;i<ns;++i){auto id=le(samples.data()+36*i);wr(id);for(int j=0;j<8;++j)wr(bestdig[size_t(id)*8+j]);}
            sampleout.close();if(!sampleout)throw std::runtime_error("sample write failed");
            if(live){
                std::ofstream strips(results+"/gpu-strips.bin",std::ios::binary);
                std::vector<uint8_t> tmp(size_t(32)*k);
                for(int i=0;i<ns;++i){
                    auto id=le(samples.data()+36*i);int tr=id/(n/32),tc=id%(n/32);
                    ck(cudaMemcpy(tmp.data(),job->a->p+size_t(tr)*16*k,size_t(16)*k,cudaMemcpyDeviceToHost));
                    strips.write(reinterpret_cast<char*>(tmp.data()),size_t(16)*k);
                    ck(cudaMemcpy(tmp.data(),job->b->p+size_t(tc)*32*k,size_t(32)*k,cudaMemcpyDeviceToHost));
                    strips.write(reinterpret_cast<char*>(tmp.data()),size_t(32)*k);
                }
                strips.close();if(!strips)throw std::runtime_error("sample strips write failed");
            }
        }
        std::printf("[SCAN_BEST] device=%d name=%s backend=%s full_ms=%.6f full_TMAC_s=%.6f hits=%zu scope=preloaded_shared_job_pack_and_scan result=%s\n",dev,prop.name,bestname,best,double(m)*n*k/(best*1e9),besthits.size(),file.c_str());
    }
    if(tested==2&&!fail)std::printf("[SCAN_CROSS] all_tile_digests=%d PASS\n",tiles);
    return fail||!tested?3:0;
}


// Queue independent jobs with separate output buffers. The same default
// stream orders reused scratch encoding and kernels, without a host wait
// between jobs. Input ownership remains alive until the final fence.
struct Params28{uint32_t key[8],bound[8];};
__global__ void params28(Params28 x,uint32_t* key,uint32_t* bound,uint32_t* count){
    int i=threadIdx.x;if(i<8){key[i]=x.key[i];bound[i]=x.bound[i];}if(!i)*count=0;
}
struct BatchSlot28{
    Buffer<uint32_t> key,bound,count,hits,dig;
    Timer time,split;
    std::vector<uint8_t> samples;
    std::string dir;Params28 params{};
    BatchSlot28(int tiles):key(8),bound(8),count(1),hits(tiles),dig(size_t(tiles)*8){}
};
static int queue_batch28(const std::vector<std::pair<unsigned,std::string>>& batch,const std::map<unsigned,ResidentJob27>& jobs,int dev,const std::string& mode){
    constexpr int m=1600,n=10240,k=4096,tiles=(m/16)*(n/32),mac_blocks=(m/160)*(n/256);
    constexpr size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    if(batch.empty()||batch.size()>8||mode=="AUTO")throw std::runtime_error("bad queued batch");
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    bool native=prop.major==12;
    static std::unique_ptr<ScanBuffers25> cache;
    static std::vector<std::unique_ptr<BatchSlot28>> slots;
    if(!cache){
        cache=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native);
        auto l64=toom_table14<64>(),l80=toom_table14<80>();auto p64=v4_pack18(l64),p80=v4_pack18(l80);
        ck(cudaMemcpy(cache->l64.p,l64.data(),l64.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(cache->l80.p,l80.data(),l80.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(cache->p64.p,p64.data(),p64.size()*8,cudaMemcpyHostToDevice));ck(cudaMemcpy(cache->p80.p,p80.data(),p80.size()*8,cudaMemcpyHostToDevice));
        for(int i=0;i<8;++i)slots.push_back(std::make_unique<BatchSlot28>(tiles));
    }
    auto& z=*cache;
    auto started=std::chrono::steady_clock::now();
    // Read all metadata before enqueuing, so no filesystem or console work
    // occurs between kernel submissions.
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];slot.dir=batch[i].second;
        auto p=read(slot.dir+"/params.bin",84);slot.samples=read(slot.dir+"/samples.bin",72);
        if(std::memcmp(p.data(),"PRLSCN01",8)||le(p.data()+8)!=m||le(p.data()+12)!=n||le(p.data()+16)!=k||!std::ifstream(slot.dir+"/deferred26.flag").good())throw std::runtime_error("bad queued job metadata");
        for(int j=0;j<8;++j){slot.params.key[j]=le(p.data()+20+4*j);slot.params.bound[j]=le(p.data()+52+4*j);}
        for(int j=0;j<2;++j)if(le(slot.samples.data()+36*j)>=tiles)throw std::runtime_error("queued sample out of range");
    }
    Timer total;
    ck(cudaEventRecord(total.a));
    unsigned b_reuse=0;
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);if(!job.a||!job.b)throw std::runtime_error("missing resident operands");
        auto ap=job.a->p,bp=job.b->p;
        bool reuse_b=z.last_b27==job.b&&z.packed_mode==mode;b_reuse+=reuse_b;
        ck(cudaEventRecord(slot.time.a));
        params28<<<1,32>>>(slot.params,slot.key.p,slot.bound.p,slot.count.p);ck(cudaGetLastError());
        // Flat dispatch avoids MSVC C1061 after CUDA host-stub expansion.
        do {
        if(mode=="F780_NATIVE"){
            ck(cudaError_t(pm_f780_pack(ap,z.ad.p,m,k,0,nullptr)));
            if(!reuse_b)ck(cudaError_t(pm_f780_pack(bp,z.bd.p,n,k,1,nullptr)));
            ck(cudaEventRecord(slot.split.a));
            ck(cudaError_t(pm_f780_launch(z.ad.p,z.bd.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,tiles,slot.dig.p,0,nullptr,nullptr)));
            break;
        }
        if(mode=="SCAN22_1x4_SLAB_64"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<1,4,64,false,false,false,false><<<(m/16)*(n/128),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_SLAB_64"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,64,false,false,false,false><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x4_SLAB_64_BOUNDS"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<2,4,64,false,false,true,false><<<(m/32)*(n/128),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_4x2_SLAB_64_RAW_BOUNDS"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<4,2,64,false,true,true,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_SLAB_64_RAW_BOUNDS_MAD"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,64,false,true,true,true><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_1x4_FUSED_64"){ck(cudaEventRecord(slot.split.a));ada_scan22<1,4,64,true,false,false,false><<<(m/16)*(n/128),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_FUSED_64"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,64,true,false,false,false><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,64,true,true,false,false><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x4_FUSED_64"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,4,64,true,false,false,false><<<(m/32)*(n/128),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_4x2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));ada_scan22<4,2,64,true,true,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_FUSED_80_RAW"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,80,true,true,false,false><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_FUSED_64_RAW_MAD"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,64,true,true,false,true><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x1_S2_SLAB_64_RAW_BOUNDS"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan24<1,1,64,2,false,true,true,false><<<(m/16)*(n/32),64>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x1_S4_SLAB_64_RAW_BOUNDS"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan24<1,1,64,4,false,true,true,false><<<(m/16)*(n/32),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_2x1_S2_SLAB_64_RAW_BOUNDS"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan24<2,1,64,2,false,true,true,false><<<(m/32)*(n/32),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x2_S2_SLAB_64_RAW_BOUNDS"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan24<1,2,64,2,false,true,true,false><<<(m/16)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_2x2_S2_SLAB_64_RAW_BOUNDS"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan24<2,2,64,2,false,true,true,false><<<(m/32)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x1_S2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));ada_scan24<1,1,64,2,true,true,false,false><<<(m/16)*(n/32),64>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x1_S4_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));ada_scan24<1,1,64,4,true,true,false,false><<<(m/16)*(n/32),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_2x1_S2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));ada_scan24<2,1,64,2,true,true,false,false><<<(m/32)*(n/32),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x2_S2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));ada_scan24<1,2,64,2,true,true,false,false><<<(m/16)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_2x2_S2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));ada_scan24<2,2,64,2,true,true,false,false><<<(m/32)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x2_S2_FUSED_64_MAD"){ck(cudaEventRecord(slot.split.a));ada_scan24<1,2,64,2,true,false,false,true><<<(m/16)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x2_S2_FUSED_80_RAW"){ck(cudaEventRecord(slot.split.a));ada_scan24<1,2,80,2,true,true,false,false><<<(m/16)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_4x2_FUSED_64_BOUNDS"){ck(cudaEventRecord(slot.split.a));ada_scan22<4,2,64,true,true,true,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x2_FUSED_64_BOUNDS"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,64,true,true,true,false,false><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x4_FUSED_64_BOUNDS"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,4,64,true,true,true,false,false><<<(m/32)*(n/128),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_4x2_BCACHE_64_BOUNDS"){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<4,2,64,true,true,true,false,true><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x2_BCACHE_64_BOUNDS"){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,64,true,true,true,false,true><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x4_BCACHE_64_BOUNDS"){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<2,4,64,true,true,true,false,true><<<(m/32)*(n/128),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_4x2_BCACHE_80_BOUNDS_MAD"){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l80.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<4,2,80,true,true,true,true,true><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x2_BCACHE_80_BOUNDS_MAD"){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l80.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,80,true,true,true,true,true><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_1x1_ADAPT3_5"){ck(cudaEventRecord(slot.split.a));ada_adaptive27<1,1><<<(m/16)*(n/32),32>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x1_ADAPT3_5"){ck(cudaEventRecord(slot.split.a));ada_adaptive27<2,1><<<(m/32)*(n/32),64>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x2_ADAPT3_5"){ck(cudaEventRecord(slot.split.a));ada_adaptive27<2,2><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_4x2_ADAPT3_5"){ck(cudaEventRecord(slot.split.a));ada_adaptive27<4,2><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_4x2_FUSED_64_I32"){ck(cudaEventRecord(slot.split.a));ada_scan22<4,2,64,true,true,false,false,false,true><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x2_FUSED_64_I32"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,64,true,true,false,false,false,true><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x4_FUSED_64_I32"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,4,64,true,true,false,false,false,true><<<(m/32)*(n/128),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_4x2_FUSED_80_I32"){ck(cudaEventRecord(slot.split.a));ada_scan22<4,2,80,true,true,false,false,false,true><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x2_FUSED_80_I32"){ck(cudaEventRecord(slot.split.a));ada_scan22<2,2,80,true,true,false,false,false,true><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_4x2_BCACHE_64_I32"){if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan22<4,2,64,true,true,false,false,true,true><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x2_S2_64_I32"){ck(cudaEventRecord(slot.split.a));ada_scan24<2,2,64,2,true,true,false,false,true><<<(m/32)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x1_S2_80_I32"){ck(cudaEventRecord(slot.split.a));ada_scan24<2,1,80,2,true,true,false,false,true><<<(m/32)*(n/32),128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_SLAB_8W"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan21<8,64,1,false,false><<<mac_blocks,256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_8W"){encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan21<8,64,2,false,false><<<mac_blocks,256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_4W"){encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan21<4,64,2,false,false><<<mac_blocks,128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_16W"){encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan21<16,64,2,false,false><<<mac_blocks,512>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM80_TILE_8W"){encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l80.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l80.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan21<8,80,2,false,false><<<mac_blocks,256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_BOUNDS"){encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan21<8,64,2,true,false><<<mac_blocks,256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_MAD"){encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_scan21<8,64,2,false,true><<<mac_blocks,256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_CARRY"){ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,0,0,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_NARROW_EXP"){ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,1,0,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_NARROW_I32"){ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,5,0,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_2x2_NARROW_I32"){ck(cudaEventRecord(slot.split.a));ada_fused31<2,2,5,0,false,false><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_EXP"){encode31<false><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,1,1,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_MIN"){encode31<false><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,2,1,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_EXACT"){encode31<false><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,3,1,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_I32"){encode31<false><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,4,1,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_2x2_META_TZ_I32"){encode31<false><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<2,2,4,1,false,false><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_BPACK_TZ_I32"){encode31<false><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<true><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,4,2,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_ABPACK_TZ_I32"){encode31<true><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<true><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,4,3,false,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_MAD"){encode31<false><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,4,1,true,false><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_SPLIT"){encode31<false><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<4,2,4,1,false,true><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_2x4_META_TZ_I32"){encode31<false><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)encode31<false><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_fused31<2,4,4,1,false,false><<<(m/32)*(n/128),256>>>(ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_DIRECT_I8_4W"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_direct30<4,false,false,true><<<(tiles+3)/4,128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_DIRECT_I8_PREF_8W"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_direct30<8,false,true,true><<<(tiles+7)/8,256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_DIRECT_F16_4W"){encode30_half<<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am.p,m,k);if(!reuse_b)encode30_half<<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_direct30<4,true,false,true><<<(tiles+3)/4,128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_DIRECT_F16_PREF_8W"){encode30_half<<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am.p,m,k);if(!reuse_b)encode30_half<<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_direct30<8,true,true,true><<<(tiles+7)/8,256>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB11_D2"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<1,2,false,false,true,false,true><<<(tiles+0)/1,64>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB12_D2"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<2,2,false,false,true,false,true><<<(tiles+1)/2,96>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D2"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<3,2,false,false,true,false,true><<<(tiles+2)/3,128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D3_COMPACT"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<3,3,false,false,true,true,true><<<(tiles+2)/3,128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D3_PREF"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<3,3,false,true,true,true,true><<<(tiles+2)/3,128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D3_ORDERED"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<3,3,false,true,true,true,false><<<(tiles+2)/3,128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB12_D4_COMPACT"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<2,4,false,true,true,true,true><<<(tiles+1)/2,96>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB12_D2_F16"){encode30_half<<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am.p,m,k);if(!reuse_b)encode30_half<<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<2,2,true,false,true,true,true><<<(tiles+1)/2,96>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D3_F16_PREF"){encode30_half<<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am.p,m,k);if(!reuse_b)encode30_half<<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<3,3,true,true,true,true,true><<<(tiles+2)/3,128>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB12_D2_REPLAY"){encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_hybrid30<2,2,false,false,false,true,true><<<(tiles+1)/2,96>>>(ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_I8_DYN7"){sparse_pack29<0><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<0><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<4,2,1,0><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S1_I8_DYN7"){sparse_pack29<0><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<0><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<2,2,1,0><<<(m/32)*(n/64),128>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_I8_DYN7"){sparse_pack29<0><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<0><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<2,2,2,0><<<(m/32)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_I8_FIXED10"){sparse_pack29<1><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<1><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<4,2,1,1><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_DUAL10"){sparse_pack29<5><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<5><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<4,2,1,5><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_DUAL10"){sparse_pack29<5><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<5><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<2,2,2,5><<<(m/32)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_DUAL11"){sparse_pack29<6><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<6><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<4,2,1,6><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_DUAL11"){sparse_pack29<6><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<6><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<2,2,2,6><<<(m/32)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_F16_DYN10"){sparse_pack29<2><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<2><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<4,2,1,2><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_F16_DYN10"){sparse_pack29<2><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<2><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<2,2,2,2><<<(m/32)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_F16_FIXED8"){sparse_pack29<3><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<3><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<4,2,1,3><<<(m/64)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_F16_DYN9"){sparse_pack29<4><<<(int(asize)+127)/128,128>>>(ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)sparse_pack29<4><<<(int(bsize)+127)/128,128>>>(bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));ada_sparse29<2,2,2,4><<<(m/32)*(n/64),256>>>(ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        throw std::runtime_error("unmapped calibrated backend: "+mode);
        } while(false);
        ck(cudaEventRecord(slot.time.b));z.last_b27=job.b;z.packed_mode=mode;
    }
    ck(cudaEventRecord(total.b));ck(cudaEventSynchronize(total.b));
    float total_ms=0;ck(cudaEventElapsedTime(&total_ms,total.a,total.b));
    auto submitted=std::chrono::steady_clock::now();
    std::vector<uint32_t> digest(size_t(tiles)*8);
    std::vector<uint8_t> strip(size_t(32)*k);
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);
        float ms=0,scan=0,pack=0;ck(cudaEventElapsedTime(&ms,slot.time.a,slot.time.b));ck(cudaEventElapsedTime(&scan,slot.split.a,slot.time.b));ck(cudaEventElapsedTime(&pack,slot.time.a,slot.split.a));
        ck(cudaMemcpy(digest.data(),slot.dig.p,digest.size()*4,cudaMemcpyDeviceToHost));
        uint32_t cnt=0;ck(cudaMemcpy(&cnt,slot.count.p,4,cudaMemcpyDeviceToHost));if(cnt>tiles)throw std::runtime_error("queued hit overflow");
        std::vector<uint32_t> hits(cnt),expected;
        if(cnt)ck(cudaMemcpy(hits.data(),slot.hits.p,4*cnt,cudaMemcpyDeviceToHost));
        for(int id=0;id<tiles;++id){
            bool ok=true;for(int j=7;j>=0;--j){uint32_t x=digest[size_t(id)*8+j];if(x>slot.params.bound[j]){ok=false;break;}if(x<slot.params.bound[j])break;}
            if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));
        }
        std::sort(hits.begin(),hits.end());std::sort(expected.begin(),expected.end());
        if(hits!=expected)throw std::runtime_error("queued digest/hit mismatch");
        auto write32=[](std::ofstream& f,uint32_t x){char b[4];for(int j=0;j<4;++j)b[j]=char(x>>(8*j));f.write(b,4);};
        std::ofstream o(slot.dir+"/gpu-"+std::to_string(dev)+".bin",std::ios::binary),sample(slot.dir+"/gpu-samples.bin",std::ios::binary),strips(slot.dir+"/gpu-strips.bin",std::ios::binary);
        for(uint32_t h:hits){uint32_t id=(h>>16)*(n/32)+(h&65535);write32(o,id);for(int j=0;j<8;++j)write32(o,digest[size_t(id)*8+j]);}
        for(int j=0;j<2;++j){
            uint32_t id=le(slot.samples.data()+36*j);write32(sample,id);for(int z=0;z<8;++z)write32(sample,digest[size_t(id)*8+z]);
            ck(cudaMemcpy(strip.data(),job.a->p+size_t(id/(n/32))*16*k,size_t(16)*k,cudaMemcpyDeviceToHost));strips.write(reinterpret_cast<char*>(strip.data()),16*k);
            ck(cudaMemcpy(strip.data(),job.b->p+size_t(id%(n/32))*32*k,size_t(32)*k,cudaMemcpyDeviceToHost));strips.write(reinterpret_cast<char*>(strip.data()),32*k);
        }
        o.close();sample.close();strips.close();if(!o||!sample||!strips)throw std::runtime_error("queued output write failed");
        std::ofstream stats(slot.dir+"/worker-stats.txt");stats.precision(10);stats<<mode<<" "<<ms<<"\n";stats.close();if(!stats)throw std::runtime_error("queued stats write failed");
        std::printf("[SCAN_QUEUE28] device=%d seq=%u backend=%s pack_ms=%.6f scan_ms=%.6f full_ms=%.6f full_TMAC_s=%.6f hits=%u all_digest_decisions=PASS deferred_samples=2\n",dev,batch[i].first,mode.c_str(),pack,scan,ms,double(m)*n*k/(ms*1e9),cnt);
    }
    double collect=std::chrono::duration<double>(std::chrono::steady_clock::now()-submitted).count();
    double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::printf("[QUEUE_BATCH28] device=%d jobs=%zu B_pack_reuse=%u gpu_span_ms=%.6f collect_s=%.6f wall_s=%.6f\n",dev,batch.size(),b_reuse,total_ms,collect,wall);
    return 0;
}
