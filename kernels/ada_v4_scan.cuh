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
template<int R,int C,int B,bool FUSED,bool RAW,bool BOUNDS,bool MAD,bool HYBRID=false>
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
        int64_t raw[4][4]={};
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
                    if (MAD){int64_t v;asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(d[q]),"r"(weight),"l"(raw[j][q]));raw[j][q]=v;}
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
            if (BOUNDS)prev[j][q]=bounded15(ar,br,aa,bb,prev[j][q],raw[j][q]);
            else prev[j][q]=replay13(ar,br,aa.p,bb.p,prev[j][q],raw[j][q]);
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

template<int R,int C,int B,int SPLIT,bool FUSED,bool RAW,bool BOUNDS,bool MAD>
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
        int64_t raw[J][4]={};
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
                    if (MAD){int64_t v;asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(d[q]),"r"(weight),"l"(raw[j][q]));raw[j][q]=v;}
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
            if (BOUNDS&&!FUSED)prev[j][q]=bounded15(ar,br,aa,bb,prev[j][q],raw[j][q]);
            else prev[j][q]=replay13(ar,br,aa.p,bb.p,prev[j][q],raw[j][q]);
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

struct ResidentJob27{
    std::shared_ptr<Buffer<uint8_t>> a,b;
};
struct ScanBuffers25{
    Buffer<uint8_t> da,db,ad,bd,l64,l80;
    Buffer<Meta15> am,bm;Buffer<uint32_t> dk,dt,count,hits,dig,adapt_stats;
    Buffer<uint64_t> p64,p80;Timer timer,split_timer;
    std::vector<uint8_t> last_b;std::shared_ptr<Buffer<uint8_t>> last_b27;std::string packed_mode;
    ScanBuffers25(size_t a,size_t b,int tiles,bool native):da(a),db(b),ad(a*(native?1:5)),bd(b*(native?1:5)),l64(1280),l80(1280),am(native?1:a/32),bm(native?1:b/32),dk(8),dt(8),count(1),hits(tiles),dig(size_t(tiles)*8),adapt_stats(2),p64(256),p80(256){}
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
    if(bad)return 4;if(cpu)return digit_gate27()?0:4;
    int dc=0,tested=0;ck(cudaGetDeviceCount(&dc));bool fail=false;bool single=selected>=0&&mode!="AUTO";
    std::vector<uint32_t> cross;
    static const auto lut=toom_table14<64>(),lut80=toom_table14<80>();
    static const auto pk64=v4_pack18(lut),pk80=v4_pack18(lut80);
    for(int dev=0;dev<dc;++dev){
        if(selected>=0&&dev!=selected)continue;
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
        bool native=prop.major==12&&prop.minor==0;
        if(!native&&!(prop.major==8&&prop.minor==9))continue;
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
            if(errors){fail=true;return;}
            float ep=fused?0:once_pack,gp=once_scan,full=once;
            if(!single){ep=fused?0.0f:measure(prep);gp=measure([&](){run(false);});full=measure([&](){prep();run(false);});}
            std::printf("[SCAN_FRESH24] device=%d backend=%s pack_ms=%.6f scan_digest_ms=%.6f full_ms=%.6f\n",dev,name,once_pack,once_scan,once);
            // Re-read production-mode hits to ensure digest-disabled scan has same decisions.
            uint32_t c2=0;ck(cudaMemcpy(&c2,count.p,4,cudaMemcpyDeviceToHost));
            if(c2!=c){fail=true;return;}
            std::vector<uint32_t> hh2(c2);if(c2)ck(cudaMemcpy(hh2.data(),hits.p,4*c2,cudaMemcpyDeviceToHost));std::sort(hh2.begin(),hh2.end());
            if(hh2!=hh){fail=true;return;}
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
