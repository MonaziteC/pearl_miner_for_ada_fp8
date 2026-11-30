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
bool digit_gate27(){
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
