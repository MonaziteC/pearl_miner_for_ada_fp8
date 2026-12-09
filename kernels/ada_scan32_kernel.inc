// SPDX-License-Identifier: ISC
// Same exact body; include separately so only V69 has a register launch bound.
template<int R,int C,int MODE,bool PROFILE=false,int CONFIG=-1,bool PIPELINE_DIAG=false,int REPLAY_DIAG_STAGE=-1,bool GRID_DIAG=false,bool SPLIT33=false,bool XPLANE64=false,bool V66_PREFETCH=false,bool V69_B_DMA=false>
__global__ ADA_SCAN32_ATTRIBUTE void ADA_SCAN32_NAME(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,const uint64_t* lut,int m,int n,int k,
 const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests,WarpStats32* stats,uint32_t* pipeline_diag){
    constexpr int B=64;
    static_assert(!V66_PREFETCH||XPLANE64,"Prefetch admission requires the exact XPlane shape");
    static_assert(!V69_B_DMA||(XPLANE64&&!V66_PREFETCH),"V69 requires the exact original XPlane layout and both asynchronous B copies");
    static_assert(!XPLANE64||(SPLIT33&&R==4&&C==2),"V64 layout requires 64-row tiles and Split33");
    static_assert(!SPLIT33||(MODE==18&&!PROFILE&&CONFIG==6&&!PIPELINE_DIAG&&REPLAY_DIAG_STAGE<0&&!GRID_DIAG),
        "V62 is the production MODE18 dataflow with a separate exact split carry");
    constexpr int RESOURCE_CONFIG=(CONFIG<0)?(MODE>=16?1:6):CONFIG;
    static_assert(RESOURCE_CONFIG>=0&&RESOURCE_CONFIG<=7,"invalid SCAN32 resource config");
    static_assert(!PIPELINE_DIAG||(R==4&&C==2&&MODE==18&&!PROFILE&&RESOURCE_CONFIG==6),
        "pipeline diagnostics are restricted to V55 MODE18 4x2 CONFIG6");
    static_assert(REPLAY_DIAG_STAGE<0||(REPLAY_DIAG_STAGE<4&&R==4&&C==2&&MODE==18&&!PROFILE&&RESOURCE_CONFIG==6),
        "isolated Replay46 diagnostics are restricted to V56 MODE18 4x2 CONFIG6");
    static_assert(!GRID_DIAG||(R==4&&C==2&&MODE==22&&!PROFILE&&RESOURCE_CONFIG==6),
        "V60 grid diagnostics are restricted to MODE22 4x2 CONFIG6");
    constexpr bool FUSED=true,COMPACT_META=(RESOURCE_CONFIG&1)!=0,RAW=(RESOURCE_CONFIG&2)!=0,
        SHARED_LUT=(RESOURCE_CONFIG&4)!=0,BOUNDS=false,GRID59=(MODE==22),
        MAD=(MODE==9||MODE==10||MODE==13||MODE==14||MODE==15||MODE==16||MODE==17||MODE==18||MODE==19||MODE==21||MODE==22),
        HYBRID=false,SPLIT32=(MODE==11||MODE==12||MODE==18||MODE==21||MODE==22);
    WarpStats32 local_stats{};
    uint32_t diag_cycles[13]={},diag_clock=0;
    uint32_t replay_diag_cycles[2]={};
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR;
    static_assert(W<=8,"CTA warp count");
    __shared__ __align__(16) uint8_t enc[5][ROWS][32];
    __shared__ __align__(16) uint8_t src[RAW?ROWS:1][32];
    __shared__ __align__(16) uint8_t prior[V66_PREFETCH?v66::rows:1][32];
    __shared__ SharedMeta32<COMPACT_META> meta[XPLANE64?1:ROWS];
    __shared__ __align__(16) uint32_t xplanes[XPLANE64?640:1];
    __shared__ uint64_t table[SHARED_LUT?256:1];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    if constexpr(V69_B_DMA)if(m!=1600||n!=10240||k!=4096)return;
    int nr=V69_B_DMA?25:m/AR,nc=V69_B_DMA?160:n/BR;
    int rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C;
    int tr=r0/16+wr,tc=c0/32+wc,r=16*tr,c=32*tc;
    int ng=k/32;
    if(cb>=nc)return;
    if constexpr(V66_PREFETCH)v66_copy_a(src[0],a,r0,k,0);
    if constexpr(PIPELINE_DIAG)diag_clock=uint32_t(clock64());
    if constexpr(SHARED_LUT){
        for(int i=threadIdx.x;i<256;i+=W*32)table[i]=lut[i];
        if constexpr(V66_PREFETCH)v66_wait_a();
        __syncthreads();
    }
    if constexpr(PIPELINE_DIAG)diag_cycles[0]=uint32_t(clock64())-diag_clock;
    uint32_t prev[4][4]={};
    for(int s=0;s<ng;++s){
        uint8_t (*a_home)[32]=src;
        if constexpr(V66_PREFETCH)if(v66::bank(s))a_home=prior;
        bool diag_sample=(s&15)==0;
        uint32_t grid_meta_cycles_local=0;
        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
        if constexpr(V69_B_DMA){
            // For this specialization bm is the immutable B Toom image (the
            // XPlane path has no legacy Meta15 input). The original raw B is
            // unchanged and staged separately for exact residual loads.
            xplane68_stage<false>(xplanes,ad,bd,rb,cb,ng,s);
            xplane69_b_stage<AR,ROWS>(enc,src,reinterpret_cast<const uint8_t*>(bm),b,cb,k,ng,s);
        }else if constexpr(XPLANE64)xplane64_stage(reinterpret_cast<uint32_t (*)[128]>(xplanes),ad,bd,rb,cb,ng,s);
        if (FUSED){
            // Vector loads + packed exponent bitplanes (V20 proven operation).
            int part=lane&7,sub=lane>>3;
#if ADA_SCAN32_BDMA_BODY
#pragma unroll 1
#endif
            for(int row=warp*4+sub;row<(V69_B_DMA?AR:ROWS);row+=W*4){
                bool arow=row<AR;int idx=arow?r0+row:c0+row-AR;
                uint32_t x;
                if constexpr(V66_PREFETCH){
                    if(row<v66::rows)x=factor_load4(&a_home[row][4*part]);
                    else x=factor_load4((arow?a:b)+size_t(idx)*k+s*32+4*part);
                }else x=factor_load4((arow?a:b)+size_t(idx)*k+s*32+4*part);
                // B side packed once per authenticated B generation. AR is a
                // multiple of 16: all 4 row subgroups in a warp take same branch.
                if constexpr(HYBRID){
                    if(!arow){
                        for(int p=0;p<5;++p)*reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=factor_load4(bd+((size_t(s)*5+p)*n+idx)*32+4*part);
                        if(!part)meta[row]=bm[size_t(s)*n+idx];
                        if constexpr(RAW)if(!V66_PREFETCH||row>=v66::rows)*reinterpret_cast<uint32_t*>(&src[row][4*part])=x;
                        continue;
                    }
                }
                uint64_t v[4];
#pragma unroll
                for(int i=0;i<4;++i){
                    if constexpr(SHARED_LUT)v[i]=table[uint8_t(x>>(8*i))];
                    else v[i]=__ldg(lut+uint8_t(x>>(8*i)));
                }
                uint32_t nz=0,ex=0;
                if constexpr(!XPLANE64){
                    nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
                    ex=(x>>3)&0x0f0f0f0fu;
                    uint32_t en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;
                    ex|=(~en)&nz;
                }
#pragma unroll
                for(int p=0;p<5;++p){
                    uint32_t q=0;
#pragma unroll
                    for(int i=0;i<4;++i)q|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
                    *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=q;
                    if constexpr(!XPLANE64){
                    uint32_t mask=p==4?nz:((ex>>p)&nz&0x01010101u);
                    mask=((mask*0x01020408u)>>24)<<(4*part);
                    if constexpr(MODE==14||MODE==15){
                        // Each eight-lane subgroup owns one complete K32 row.
                        // The four disjoint member masks reduce independently.
                        mask=__reduce_or_sync(0xffu<<(8*sub),mask);
                    }else{
                        mask|=__shfl_xor_sync(0xffffffffu,mask,4,8);
                        mask|=__shfl_xor_sync(0xffffffffu,mask,2,8);
                        mask|=__shfl_xor_sync(0xffffffffu,mask,1,8);
                    }
                    if(!part){if(p==4)meta[row].p.nz=mask;else meta[row].p.b[p]=mask;}
                    }
                }
                if constexpr(GRID59){
                    static_assert(!COMPACT_META,"V59 uses the existing lo metadata word");
                    uint32_t grid_meta_start=0;
                    if constexpr(GRID_DIAG)if(diag_sample)grid_meta_start=uint32_t(clock64());
                    // The same 64-bit Toom LUT loads also carry |fixed_fp8| in bits 40..63.
                    uint32_t z=uint32_t((v[0]|v[1]|v[2]|v[3])>>40);
                    z|=__shfl_xor_sync(0xffffffffu,z,1,8);
                    const unsigned mask8=0xffu<<(8*sub);
                    const uint32_t all=__reduce_or_sync(mask8,z)|8u;
                    uint32_t lo=uint32_t(__ffs(z|0x8000u)-1)<<(6*(part>>1));
                    lo=__reduce_or_sync(mask8,lo);
                    if(!part)meta[row].lo=int(lo|(uint32_t(29-__clz(all))<<24));
                    if constexpr(GRID_DIAG)if(diag_sample)grid_meta_cycles_local+=uint32_t(clock64())-grid_meta_start;
                }
                if constexpr(BOUNDS){
                    if(!part){
                        auto ep=meta[row].p;
                        uint32_t lo=ep.nz,hi=ep.nz;int mn=0,mx=0;
#pragma unroll
                        for(int bit=3;bit>=0;--bit){
                            uint32_t z=lo&~ep.b[bit];if(z)lo=z;else{mn|=1<<bit;lo&=ep.b[bit];}
                            z=hi&ep.b[bit];if(z){mx|=1<<bit;hi=z;}
                        }
                        if constexpr(!COMPACT_META){meta[row].lo=ep.nz?mn:16;meta[row].hi=mx;}
                    }
                }
                if constexpr(RAW){if(!V66_PREFETCH||row>=v66::rows)*reinterpret_cast<uint32_t*>(&src[row][4*part])=x;}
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
                meta[row].p=(ar?am:bm)[size_t(s)*(ar?m:n)+idx].p;
                if constexpr(!COMPACT_META){
                    meta[row].lo=(ar?am:bm)[size_t(s)*(ar?m:n)+idx].lo;
                    meta[row].hi=(ar?am:bm)[size_t(s)*(ar?m:n)+idx].hi;
                }
            }
            if constexpr(RAW){for(int i=threadIdx.x;i<ROWS*8;i+=W*32){
                int row=i/8,part=i%8;bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
                *reinterpret_cast<uint32_t*>(&src[row][4*part])=factor_load4((ar?a:b)+size_t(idx)*k+32*s+4*part);
            }}
        }
        if constexpr(XPLANE64)xplane64_wait();
        __syncthreads();
        if constexpr(V66_PREFETCH){
            // Inactive raw bank is disjoint from this window's A and all B.
            if(v66::next(s,ng))v66_copy_a(v66::bank(s)?src[0]:prior[0],a,r0,k,s+1);
        }
        if constexpr(GRID_DIAG)if(diag_sample){
            const uint32_t meta_max=__reduce_max_sync(0xffffffffu,grid_meta_cycles_local);
            if(lane==0){++local_stats.grid_meta_samples;local_stats.grid_meta_cycles+=meta_max;}
        }
        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[1]+=uint32_t(clock64())-diag_clock;
        if constexpr(MODE==2||MODE==3||MODE==4||MODE==5||MODE==6||MODE==7||MODE==8||MODE==9||MODE==10||MODE==11||MODE==12||MODE==13||MODE==14||MODE==15||MODE==16||MODE==17||MODE==18||MODE==19||MODE==21||MODE==22){
            if constexpr(MODE==4||MODE==5||MODE==6||MODE==8||MODE==9||MODE==10||MODE==11||MODE==12||MODE==13||MODE==14||MODE==15||MODE==18||MODE==19||MODE==21||MODE==22){
#pragma unroll
                for(int j=0;j<4;j+=2){
                    int64_t raw[2][4]={},raw_odd[2][4]={};
                    int32_t low[2][4]={},high[2][4]={};
#pragma unroll
                    for(int p=0;p<5;++p){
                        // A fragment is invariant across adjacent output columns.
                        // Load it once, then issue both B-side MMA operations.
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
                        auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
                        auto bf0=adj_b8(&enc[p][AR+wc*32+j*8+g][4*t]);
                        auto bf1=adj_b8(&enc[p][AR+wc*32+(j+1)*8+g][4*t]);
                        int d0[4]={},d1[4]={};adj_mma8(af,bf0,d0);adj_mma8(af,bf1,d1);
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[2]+=uint32_t(clock64())-diag_clock;
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
#pragma unroll
                        for(int q=0;q<4;++q){
                            if constexpr(SPLIT32){
                                // Exact radix-4096 split: w[p] = lo[p] + 4096*hi[p].
                                // The exhaustive finite-FP8 weight gate proves both
                                // signed accumulators remain inside int32.
                                int wl=weight_lo28<64>(p),wh=weight_hi28<64>(p);
                                int32_t l0,l1,h0,h1;
                                asm("mad.lo.s32 %0,%1,%2,%3;":"=r"(l0):"r"(d0[q]),"r"(wl),"r"(low[0][q]));
                                asm("mad.lo.s32 %0,%1,%2,%3;":"=r"(h0):"r"(d0[q]),"r"(wh),"r"(high[0][q]));
                                asm("mad.lo.s32 %0,%1,%2,%3;":"=r"(l1):"r"(d1[q]),"r"(wl),"r"(low[1][q]));
                                asm("mad.lo.s32 %0,%1,%2,%3;":"=r"(h1):"r"(d1[q]),"r"(wh),"r"(high[1][q]));
                                low[0][q]=l0;high[0][q]=h0;low[1][q]=l1;high[1][q]=h1;
                            }else if constexpr(MODE==19){
                                // V50: split five Toom planes into independent even/odd MAD.WIDE chains.
                                int w=toom_weight14<64>(p);int64_t v0,v1;
                                if(p&1){
                                    asm("mad.wide.s32 %0,%1,%2,%3;"
                                        :"=l"(v0):"r"(d0[q]),"r"(w),"l"(raw_odd[0][q]));
                                    asm("mad.wide.s32 %0,%1,%2,%3;"
                                        :"=l"(v1):"r"(d1[q]),"r"(w),"l"(raw_odd[1][q]));
                                    raw_odd[0][q]=v0;raw_odd[1][q]=v1;
                                }else{
                                    asm("mad.wide.s32 %0,%1,%2,%3;"
                                        :"=l"(v0):"r"(d0[q]),"r"(w),"l"(raw[0][q]));
                                    asm("mad.wide.s32 %0,%1,%2,%3;"
                                        :"=l"(v1):"r"(d1[q]),"r"(w),"l"(raw[1][q]));
                                    raw[0][q]=v0;raw[1][q]=v1;
                                }
                            }else if constexpr(MAD){
                                int w=toom_weight14<64>(p);
                                int64_t v0,v1;
                                asm("mad.wide.s32 %0,%1,%2,%3;"
                                    :"=l"(v0):"r"(d0[q]),"r"(w),"l"(raw[0][q]));
                                asm("mad.wide.s32 %0,%1,%2,%3;"
                                    :"=l"(v1):"r"(d1[q]),"r"(w),"l"(raw[1][q]));
                                raw[0][q]=v0;raw[1][q]=v1;
                            }else{
                                int w=toom_weight14<64>(p);
                                raw[0][q]+=int64_t(d0[q])*w;
                                raw[1][q]+=int64_t(d1[q])*w;
                            }
                        }
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[3]+=uint32_t(clock64())-diag_clock;
                    }
#pragma unroll
                    for(int q=0;q<4;++q){
                        int row=wr*16+g+(q>=2?8:0);
                        int col0=AR+wc*32+j*8+2*t+(q&1);
                        int col1=AR+wc*32+(j+1)*8+2*t+(q&1);
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
                        int64_t value0,value1;
                        if constexpr(SPLIT33){
                            // Never reconstruct 64-bit X on this specialization.
                            value0=0;value1=0;
                        }else if constexpr(SPLIT32){
                            value0=int64_t(low[0][q])+int64_t(high[0][q])*4096ll;
                            value1=int64_t(low[1][q])+int64_t(high[1][q])*4096ll;
                        }else if constexpr(MODE==19){
                            value0=raw[0][q]+raw_odd[0][q];
                            value1=raw[1][q]+raw_odd[1][q];
                        }else{
                            value0=raw[0][q];value1=raw[1][q];
                        }
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[3]+=uint32_t(clock64())-diag_clock;
                        const uint8_t *ar,*br0,*br1;
                        if constexpr(RAW){
                            if constexpr(V66_PREFETCH)ar=(wr<2?a_home:src)[row];
                            else ar=src[row];
                            br0=src[col0];br1=src[col1];
                        }else{
                            ar=a+size_t(r0+row)*k+32*s;
                            br0=b+size_t(c0+col0-AR)*k+32*s;
                            br1=b+size_t(c0+col1-AR)*k+32*s;
                        }
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
                        if constexpr(GRID59){
                            const uint32_t ga=uint32_t(meta[row].lo);
                            prev[j][q]=replay59<GRID_DIAG>(ar,br0,meta[row].p,meta[col0].p,ga,uint32_t(meta[col0].lo),prev[j][q],value0,&local_stats,diag_sample);
                            prev[j+1][q]=replay59<GRID_DIAG>(ar,br1,meta[row].p,meta[col1].p,ga,uint32_t(meta[col1].lo),prev[j+1][q],value1,&local_stats,diag_sample);
                        }else if constexpr(V69_B_DMA){
                            const uint32_t* xp=xplanes;
                            const auto ma=xplane68_get(xp,row);
                            prev[j][q]=replay46<false,-1,false,false,true>(ar,br0,ma,xplane68_get(xp,col0),prev[j][q],0,nullptr,low[0][q],high[0][q]);
                            prev[j+1][q]=replay46<false,-1,false,false,true>(ar,br1,ma,xplane68_get(xp,col1),prev[j+1][q],0,nullptr,low[1][q],high[1][q]);
                        }else if constexpr(XPLANE64){
                            auto xp=reinterpret_cast<const uint32_t (*)[128]>(xplanes);
                            const auto ma=xplane64_get(xp,row);
                            prev[j][q]=replay46<false,-1,false,false,true>(ar,br0,ma,xplane64_get(xp,col0),prev[j][q],0,nullptr,low[0][q],high[0][q]);
                            prev[j+1][q]=replay46<false,-1,false,false,true>(ar,br1,ma,xplane64_get(xp,col1),prev[j+1][q],0,nullptr,low[1][q],high[1][q]);
                        }else if constexpr(SPLIT33){
                            prev[j][q]=replay46<false,-1,false,false,true>(ar,br0,meta[row].p,meta[col0].p,prev[j][q],0,nullptr,low[0][q],high[0][q]);
                            prev[j+1][q]=replay46<false,-1,false,false,true>(ar,br1,meta[row].p,meta[col1].p,prev[j+1][q],0,nullptr,low[1][q],high[1][q]);
                        }else{
                        prev[j][q]=replay32_sampled<MODE,PROFILE,PIPELINE_DIAG,REPLAY_DIAG_STAGE>(ar,br0,meta[row].p,meta[col0].p,prev[j][q],value0,local_stats,diag_sample,(PIPELINE_DIAG?&diag_cycles[8]:replay_diag_cycles));
                        prev[j+1][q]=replay32_sampled<MODE,PROFILE,PIPELINE_DIAG,REPLAY_DIAG_STAGE>(ar,br1,meta[row].p,meta[col1].p,prev[j+1][q],value1,local_stats,diag_sample,(PIPELINE_DIAG?&diag_cycles[8]:replay_diag_cycles));
                        }
                        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[4]+=uint32_t(clock64())-diag_clock;
                    }
                }
            }else{
#pragma unroll
                for(int j=0;j<4;++j){
                    int64_t raw[4]={};
#pragma unroll
                    for(int p=0;p<5;++p){
                        auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
                        auto bf=adj_b8(&enc[p][AR+wc*32+j*8+g][4*t]);int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                        for(int q=0;q<4;++q){
                            int w=toom_weight14<64>(p);
                            if constexpr(MAD){
                                int64_t v;
                                asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(v):"r"(d[q]),"r"(w),"l"(raw[q]));
                                raw[q]=v;
                            }else raw[q]+=int64_t(d[q])*w;
                        }
                    }
#pragma unroll
                    for(int q=0;q<4;++q){
                        int row=wr*16+g+(q>=2?8:0),col=AR+wc*32+j*8+2*t+(q&1);
                        const uint8_t *ar,*br;
                        if constexpr(RAW){ar=src[row];br=src[col];}
                        else{ar=a+size_t(r0+row)*k+32*s;br=b+size_t(c0+col-AR)*k+32*s;}
                        prev[j][q]=replay32_sampled<MODE,PROFILE,PIPELINE_DIAG,REPLAY_DIAG_STAGE>(ar,br,meta[row].p,meta[col].p,prev[j][q],raw[q],local_stats,diag_sample,(PIPELINE_DIAG?&diag_cycles[8]:replay_diag_cycles));
                    }
                }
            }
        }else{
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
            prev[j][q]=replay32_sampled<MODE,PROFILE,PIPELINE_DIAG,REPLAY_DIAG_STAGE>(ar,br,aa.p,bb.p,prev[j][q],value,local_stats,diag_sample,(PIPELINE_DIAG?&diag_cycles[8]:replay_diag_cycles));
        }
        }
        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_clock=uint32_t(clock64());
        if constexpr(V66_PREFETCH)if(v66::next(s,ng))v66_wait_a();
        // The existing end barrier makes other lanes' copies visible before reuse.
        __syncthreads();
        if constexpr(PIPELINE_DIAG)if(diag_sample)diag_cycles[5]+=uint32_t(clock64())-diag_clock;
    }
        if constexpr(PROFILE)if(lane==0&&stats){
            atomicAdd(&stats->calls,local_stats.calls);atomicAdd(&stats->all_clear,local_stats.all_clear);
            atomicAdd(&stats->mixed,local_stats.mixed);atomicAdd(&stats->all_residue,local_stats.all_residue);
            atomicAdd(&stats->lanes_residue,local_stats.lanes_residue);atomicAdd(&stats->loop_max_sum,local_stats.loop_max_sum);
            atomicAdd(&stats->carry_all,local_stats.carry_all);atomicAdd(&stats->carry_lanes,local_stats.carry_lanes);
        }
        if constexpr(GRID_DIAG)if(lane==0&&stats){
            atomicAdd(&stats->grid_calls,local_stats.grid_calls);
            atomicAdd(&stats->grid_fast_warps,local_stats.grid_fast_warps);
            atomicAdd(&stats->grid_fallback_warps,local_stats.grid_fallback_warps);
            atomicAdd(&stats->grid_ok_lanes,local_stats.grid_ok_lanes);
            atomicAdd(&stats->grid_vote_cycles,local_stats.grid_vote_cycles);
            atomicAdd(&stats->grid_fast_cycles,local_stats.grid_fast_cycles);
            atomicAdd(&stats->grid_fallback_cycles,local_stats.grid_fallback_cycles);
            atomicAdd(&stats->grid_total_cycles,local_stats.grid_total_cycles);
            atomicAdd(&stats->grid_meta_samples,local_stats.grid_meta_samples);
            atomicAdd(&stats->grid_meta_cycles,local_stats.grid_meta_cycles);
        }
        // Row fold across four lanes in precisely the official column order.
        if constexpr(PIPELINE_DIAG)diag_clock=uint32_t(clock64());
        uint32_t lo=0,hi=0;
#pragma unroll
        for(int j=0;j<4;++j)for(int v=0;v<4;++v){
            if(t==v){lo=scan_fold21(scan_fold21(lo,prev[j][0]),prev[j][1]);hi=scan_fold21(scan_fold21(hi,prev[j][2]),prev[j][3]);}
            lo=__shfl_sync(0xffffffffu,lo,v,4);hi=__shfl_sync(0xffffffffu,hi,v,4);
        }
        uint32_t words[16];
#pragma unroll
        for(int i=0;i<8;++i){words[i]=__shfl_sync(0xffffffffu,lo,4*i);words[8+i]=__shfl_sync(0xffffffffu,hi,4*i);}
        if constexpr(PIPELINE_DIAG){diag_cycles[6]=uint32_t(clock64())-diag_clock;diag_clock=uint32_t(clock64());}
        if(lane==0){
            uint32_t d[8],kk[8];for(int i=0;i<8;++i)kk[i]=key[i];blake3_keyed64(kk,words,d);
            int out_r=tr,out_c=tc;
            if constexpr(V69_B_DMA){
                // No coordinate carried across K32; uniform special registers
                // are reread after all K windows for the final proof output.
                uint32_t cta,tid;
                asm volatile("mov.u32 %0, %%ctaid.x;mov.u32 %1, %%tid.x;"
                    :"=r"(cta),"=r"(tid)::"memory");
                out_r=int(cta%25u)*4+int(tid/64u);
                out_c=int(cta/25u)*2+int((tid/32u)&1u);
            }
            size_t id=size_t(out_r)*(V69_B_DMA?320:(n/32))+out_c;
            if(digests)for(int i=0;i<8;++i)digests[id*8+i]=d[i];
            bool ok=true;for(int i=7;i>=0;--i){if(d[i]>bound[i]){ok=false;break;}if(d[i]<bound[i])break;}
            if(ok){uint32_t x=atomicAdd(count,1u);if(x<uint32_t(V69_B_DMA?32000:(m/16)*(n/32)))hits[x]=(uint32_t(out_r)<<16)|uint32_t(out_c);}
        }
        if constexpr(PIPELINE_DIAG){
            diag_cycles[7]=lane==0?uint32_t(clock64())-diag_clock:0u;
            size_t base=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)*13;
            for(int i=0;i<13;++i)pipeline_diag[base+i]=diag_cycles[i];
        }
        if constexpr(REPLAY_DIAG_STAGE>=0){
            size_t base=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)*2;
            pipeline_diag[base]=replay_diag_cycles[0];
            pipeline_diag[base+1]=replay_diag_cycles[1];
        }
}
