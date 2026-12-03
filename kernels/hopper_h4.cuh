#pragma once
// H4 inherits H3 Toom5, Split32 and exact Hopper K128 semantics.
// Only residue width, tile-state lifetime and encode placement change.
template<class ACC> __device__ __forceinline__ ACC h4_residual(
 const uint8_t* a,const uint8_t* b,const uint16_t* tab,uint32_t mask,uint32_t low){
    ACC res=0;
    while(mask){
        int i=__ffs(mask)-1;mask&=mask-1;uint8_t x=a[i],y=b[i];
        unsigned q=h3_pair(tab,x,y);
        uint32_t z=((q&255u)<<((q>>8)-2))&low;
        int v=int(z);res+=((x^y)&128)?-v:v;
    }
    return res;
}
__global__ void h4_pack(const uint8_t* in,const uint64_t* lut,uint8_t* out,ExpPlanes* meta,int rows,int k){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32,ng=k/32;
    if(id>=rows*ng)return;
    int row=id/ng,s=id%ng;uint8_t x=in[id*32+lane];
    uint64_t v=__ldg(lut+x);
#pragma unroll
    for(int p=0;p<5;++p)out[((size_t(s)*5+p)*rows+row)*32+lane]=uint8_t(v>>(8*p));
    ExpPlanes ep{};unsigned e=(x>>3)&15;e=e?e:1;bool nz=(x&127)!=0;
    ep.nz=__ballot_sync(0xffffffffu,nz);
#pragma unroll
    for(int p=0;p<4;++p)ep.b[p]=__ballot_sync(0xffffffffu,nz&&(e&(1<<p)));
    if(!lane)meta[size_t(s)*rows+row]=ep;
}
__device__ __forceinline__ uint32_t h4_replay(
 const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,
 const uint16_t* tab,uint32_t prev,int64_t raw){
    uint32_t active=ap.nz&bp.nz;if(!active)return prev;
    uint32_t pp[5],c=0;
#pragma unroll
    for(int i=0;i<4;++i){uint32_t x=ap.b[i],y=bp.b[i];pp[i]=h3_xor(x,y,c);c=h3_maj(x,y,c);}pp[4]=c;
    int mx=0;uint32_t top=active;
#pragma unroll
    for(int i=4;i>=0;--i){uint32_t z=top&pp[i];bool take=z!=0;top=take?z:top;mx|=int(take)<<i;}
    int anchor=mx-14;Term ct=carry(prev);if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
    const int h=anchor+5;int64_t sum;
    if(h>0){
        // Raw lattice is 2^-18. Hopper grid is 2^(anchor-13),
        // thus h=anchor+5, and candidates have exponent sum < anchor+7.
        // K128 finite bound ensures h<=29. Use 64-bit residue sum:
        // 32 terms can exceed int32 even when each residue fits.
        uint32_t low=(1u<<h)-1,mask=0;int bound=anchor+7;
        if(bound>30)mask=active;
        else if(bound>2){
            uint32_t lt=0;
#pragma unroll
            for(int i=0;i<5;++i)lt=h3_maj(lt,~pp[i],0u-uint32_t((bound>>i)&1));
            mask=lt&active;
        }
        // The absolute sum is bounded by 32*(2^h-1).
        // At h<=26 signed int32 cannot overflow, even with all signs equal.
        int64_t res=h<=26?int64_t(h4_residual<int>(a,b,tab,mask,low)):h4_residual<int64_t>(a,b,tab,mask,low);
        sum=(raw-res)>>h;
    }else sum=raw*(int64_t(1)<<(-h));
    return h1_norm(int(sum)+h1_align(ct,anchor),anchor);
}
template<int J,bool PREPACK> __global__ void h4_toom(
 const uint8_t* a,const uint8_t* b,const uint64_t* lut,const uint16_t* tab,uint32_t* out,int m,int n,int k,
 const uint8_t* pa,const uint8_t* pb,const ExpPlanes* ma,const ExpPlanes* mb){
    constexpr int R=4,C=2,W=R*C,AR=16*R,BR=8*J*C,ROWS=AR+BR;
    __shared__ __align__(16) uint8_t enc[5][ROWS][32],src[ROWS][32];
    __shared__ ExpPlanes meta[ROWS];
    __shared__ uint64_t table[PREPACK?1:256];
    int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,t=lane&3;
    int nr=m/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C;
    if constexpr(!PREPACK){for(int i=threadIdx.x;i<256;i+=W*32)table[i]=lut[i];__syncthreads();}
    uint32_t prev[J][4]={};float total[J][4]={};
    for(int s=0;s<k/32;++s){
        if constexpr(PREPACK){
            // The same row is encoded once per job, then loaded coalesced by every CTA.
            for(int i=threadIdx.x;i<5*ROWS*8;i+=W*32){
                int p=i/(ROWS*8),row=(i/8)%ROWS,part=i&7;
                bool ar=row<AR;int idx=ar?r0+row:c0+row-AR,rows=ar?m:n;
                *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=factor_load4((ar?pa:pb)+((size_t(s)*5+p)*rows+idx)*32+4*part);
            }
            for(int i=threadIdx.x;i<ROWS*8;i+=W*32){
                int row=i/8,part=i&7;bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
                *reinterpret_cast<uint32_t*>(&src[row][4*part])=factor_load4((ar?a:b)+size_t(idx)*k+s*32+4*part);
            }
            for(int row=threadIdx.x;row<ROWS;row+=W*32){
                bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
                meta[row]=(ar?ma:mb)[size_t(s)*(ar?m:n)+idx];
            }
        }else{
        int part=lane&7,sub=lane>>3;
        for(int row=warp*4+sub;row<ROWS;row+=W*4){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
            uint32_t x=factor_load4((ar?a:b)+size_t(idx)*k+s*32+4*part);
            uint64_t v[4];
#pragma unroll
            for(int i=0;i<4;++i)v[i]=table[uint8_t(x>>(8*i))];
            uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
            uint32_t ex=(x>>3)&0x0f0f0f0fu,en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;ex|=(~en)&nz;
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
                if(!part){if(p==4)meta[row].nz=mask;else meta[row].b[p]=mask;}
            }
            *reinterpret_cast<uint32_t*>(&src[row][4*part])=x;
        }
        }
        __syncthreads();
#pragma unroll
        for(int j=0;j<J;j+=2){
            int low[2][4]={},high[2][4]={};
#pragma unroll
            for(int p=0;p<5;++p){
                auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
                auto bf0=adj_b8(&enc[p][AR+wc*(8*J)+j*8+g][4*t]);
                auto bf1=adj_b8(&enc[p][AR+wc*(8*J)+(j+1)*8+g][4*t]);
                int d0[4]={},d1[4]={};adj_mma8(af,bf0,d0);adj_mma8(af,bf1,d1);
                const int wl=weight_lo28<64>(p),wh=weight_hi28<64>(p);
#pragma unroll
                for(int q=0;q<4;++q){
                    low[0][q]+=d0[q]*wl;high[0][q]+=d0[q]*wh;
                    low[1][q]+=d1[q]*wl;high[1][q]+=d1[q]*wh;
                }
            }
#pragma unroll
            for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col0=AR+wc*(8*J)+j*8+2*t+(q&1),col1=col0+8;
                int64_t x=int64_t(low[0][q])+4096ll*high[0][q],y=int64_t(low[1][q])+4096ll*high[1][q];
                prev[j][q]=h4_replay(src[row],src[col0],meta[row],meta[col0],tab,prev[j][q],x);
                prev[j+1][q]=h4_replay(src[row],src[col1],meta[row],meta[col1],tab,prev[j+1][q],y);
                if((s&3)==3){total[j][q]=__fadd_rn(total[j][q],__uint_as_float(prev[j][q]));prev[j][q]=0;
                    total[j+1][q]=__fadd_rn(total[j+1][q],__uint_as_float(prev[j+1][q]));prev[j+1][q]=0;}
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int j=0;j<J;++j)for(int q=0;q<4;++q){
        int row=r0+wr*16+g+(q>=2?8:0),col=c0+wc*(8*J)+j*8+2*t+(q&1);
        float x=total[j][q];out[size_t(row)*n+col]=x==0?0u:__float_as_uint(x);
    }
}

static void h4_benchmark(const uint8_t* a,const uint8_t* b,const std::vector<uint8_t>& ha,const std::vector<uint8_t>& hb,int m,int n,int k,int dev){
    constexpr int sm=128,sn=512;const size_t cells=size_t(m)*n;
    if(k!=4096||m%64||n%64||m<sm||n<sn||ha.size()<size_t(m)*k||hb.size()<size_t(n)*k)throw std::runtime_error("H4 shape unavailable");
    std::vector<uint16_t> hosttab(16384);
    for(int x=0;x<127;++x)for(int y=0;y<127;++y){
        Term p=product(uint8_t(x),uint8_t(y));if(p.sig)hosttab[x*128+y]=uint16_t(((p.exp+14)<<8)|(p.sig>>17));
    }
    Buffer<uint16_t> tab(hosttab.size());ck(cudaMemcpy(tab.p,hosttab.data(),hosttab.size()*2,cudaMemcpyHostToDevice));
    auto hostlut=v4_pack18(toom_table14<64>());
    Buffer<uint64_t> lut(256);ck(cudaMemcpy(lut.p,hostlut.data(),256*8,cudaMemcpyHostToDevice));
    Buffer<uint8_t> pa(size_t(m)*k*5),pb(size_t(n)*k*5);
    Buffer<ExpPlanes> ma(size_t(m)*k/32),mb(size_t(n)*k/32);
    Buffer<uint32_t> ref(cells),baseout(cells),dst(cells);Timer tm;
    auto timed=[&](auto fn){
        ck(cudaEventRecord(tm.a));fn();ck(cudaGetLastError());ck(cudaEventRecord(tm.b));ck(cudaEventSynchronize(tm.b));
        float ms=0;ck(cudaEventElapsedTime(&ms,tm.a,tm.b));return ms;};
    auto median=[](std::vector<float> v){std::sort(v.begin(),v.end());return v.size()%2?v[v.size()/2]:(v[v.size()/2-1]+v[v.size()/2])*0.5f;};
    auto packA=[&](){h4_pack<<<(m*k+255)/256,256>>>(a,lut.p,pa.p,ma.p,m,k);};
    auto packB=[&](){h4_pack<<<(n*k+255)/256,256>>>(b,lut.p,pb.p,mb.p,n,k);};
    packA();packB();ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    std::vector<float> ap,bp;for(int i=0;i<6;++i){ap.push_back(timed(packA));bp.push_back(timed(packB));}
    float packa=median(ap),packb=median(bp);
    std::printf("[H4_PACK] A_ms=%.6f B_ms=%.6f full_ms=%.6f bytes=%zu\n",packa,packb,packa+packb,size_t(m+n)*k*5+size_t(m+n)*k/32*sizeof(ExpPlanes));
    const char* names[]={"H3_V50_TOOM_LUT_4x2","H4_NARROW","H4_NARROW_COL2","H4_PREPACK","H4_PREPACK_COL2"};
    auto launch=[&](int mode,uint32_t* out){
        switch(mode){
        case 0:h3_toom<4,2,true><<<(m/64)*(n/64),256>>>(a,b,lut.p,tab.p,out,m,n,k);break;
        case 1:h4_toom<4,false><<<(m/64)*(n/64),256>>>(a,b,lut.p,tab.p,out,m,n,k,nullptr,nullptr,nullptr,nullptr);break;
        case 2:h4_toom<2,false><<<(m/64)*(n/32),256>>>(a,b,lut.p,tab.p,out,m,n,k,nullptr,nullptr,nullptr,nullptr);break;
        case 3:h4_toom<4,true><<<(m/64)*(n/64),256>>>(a,b,lut.p,tab.p,out,m,n,k,pa.p,pb.p,ma.p,mb.p);break;
        case 4:h4_toom<2,true><<<(m/64)*(n/32),256>>>(a,b,lut.p,tab.p,out,m,n,k,pa.p,pb.p,ma.p,mb.p);break;
        }
    };
    bool eligible[5]={};
    auto resource=[&](int mode,auto fn){cudaFuncAttributes at{};int occ=0;ck(cudaFuncGetAttributes(&at,fn));
        ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,fn,256,0));
        eligible[mode]=at.localSizeBytes==0&&occ>0&&at.maxThreadsPerBlock>=256;
        std::printf("[H4_RESOURCE] backend=%s regs=%d shared=%zu local=%zu active_cta=%d eligible=%d\n",names[mode],at.numRegs,at.sharedSizeBytes,at.localSizeBytes,occ,int(eligible[mode]));};
    resource(0,h3_toom<4,2,true>);resource(1,h4_toom<4,false>);resource(2,h4_toom<2,false>);resource(3,h4_toom<4,true>);resource(4,h4_toom<2,true>);
    if(!eligible[0])throw std::runtime_error("H4 baseline resource gate");
    // H2 is used solely as an independent full oracle, not as another tuning candidate.
    h2_subwarp<4><<<(m*n*4+255)/256,256>>>(a,b,ref.p,m,n,k);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    std::vector<uint32_t> rh(cells),fh(cells);ck(cudaMemcpy(rh.data(),ref.p,cells*4,cudaMemcpyDeviceToHost));
    unsigned cpu_bad=0;for(unsigned i=0;i<512;++i){size_t j=(size_t(i)*4050307u+123457u)%cells;cpu_bad+=rh[j]!=h1_host_dot(ha.data()+(j/n)*k,hb.data()+(j%n)*k,k);}
    auto bad_count=[&](uint32_t* p){ck(cudaMemcpy(fh.data(),p,cells*4,cudaMemcpyDeviceToHost));size_t bad=0;for(size_t j=0;j<cells;++j)bad+=fh[j]!=rh[j];return bad;};
    launch(0,baseout.p);ck(cudaGetLastError());ck(cudaDeviceSynchronize());size_t bb=bad_count(baseout.p);
    std::printf("[H4_GATE] reference=SUB4 cpu_cells=512 cpu_bad=%u baseline_bad=%zu cells=%zu\n",cpu_bad,bb,cells);
    if(cpu_bad||bb)throw std::runtime_error("H4 oracle/baseline mismatch");
    double work=double(m)*n*k/1e9;int best=0;double bestgain=0;float bestms=0;
    for(int mode=1;mode<=4;++mode){
        if(!eligible[mode]){std::printf("[H4_SKIP] backend=%s reason=resource_gate\n",names[mode]);continue;}
        launch(mode,dst.p);ck(cudaGetLastError());ck(cudaDeviceSynchronize());size_t bad=bad_count(dst.p);
        if(bad){std::printf("[H4_REJECT] backend=%s bad=%zu cells=%zu reason=exactness\n",names[mode],bad,cells);continue;}
        std::vector<float> aavg,bavg;std::vector<float> gain;int wins=0;
        float extra=mode>=3?packa+packb:0.0f;
        for(int pair=0;pair<6;++pair){
            float a0,b0,b1,a1;
            // Alternate ABBA / BAAB to balance warmup and monotonic clock drift.
            if(!(pair&1)){
                a0=timed([&](){launch(0,baseout.p);});b0=timed([&](){launch(mode,dst.p);});
                b1=timed([&](){launch(mode,dst.p);});a1=timed([&](){launch(0,baseout.p);});
            }else{
                b0=timed([&](){launch(mode,dst.p);});a0=timed([&](){launch(0,baseout.p);});
                a1=timed([&](){launch(0,baseout.p);});b1=timed([&](){launch(mode,dst.p);});
            }
            float am=(a0+a1)*0.5f,bm=(b0+b1)*0.5f;
            aavg.push_back(am);bavg.push_back(bm);float g=100.0f*(am/(bm+extra)-1);gain.push_back(g);wins+=g>0;
            std::printf("[H4_ABBA] backend=%s pair=%d order=%s A0_ms=%.6f B0_ms=%.6f B1_ms=%.6f A1_ms=%.6f pack_ms=%.6f fresh_gain_pct=%.6f\n",names[mode],pair,pair&1?"BAAB":"ABBA",a0,b0,b1,a1,extra,g);
        }
        bad=bad_count(dst.p);size_t baseline_bad=bad_count(baseout.p);
        float am=median(aavg),bm=median(bavg),g=median(gain);
        bool keep=!bad&&!baseline_bad&&g>=3.0f&&wins>=5;
        std::printf("[H4_FULL] backend=%s baseline_ms=%.6f scan_ms=%.6f scan_TMAC_s=%.6f fresh_pack_ms=%.6f fresh_TMAC_s=%.6f reused_B_TMAC_s=%.6f paired_gain_pct=%.6f wins=%d/6 bad=%zu baseline_bad=%zu cells=%zu decision=%s\n",
            names[mode],am,bm,work/bm,extra,work/(bm+extra),work/(bm+(mode>=3?packa:0.0f)),g,wins,bad,baseline_bad,cells,keep?"RETAIN_FOR_REPLICATION":"REJECT");
        if(keep&&g>bestgain){best=mode;bestgain=g;bestms=bm+extra;}
    }
    if(!best)bestms=timed([&](){launch(0,baseout.p);});
    std::printf("[H4_VERDICT] best=%s paired_gain_pct=%.6f fresh_TMAC_s=%.6f bw_1p82_gate=%s offline_only=1\n",names[best],bestgain,work/bestms,work/bestms>1.82?"PASS":"NOT_MET");
}
