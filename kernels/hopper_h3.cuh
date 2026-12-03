#pragma once
// H3: Hopper exact offline. V50-style shared Toom5/Split32 producer,
// dense residual variants and compact product-table subgroup control.
__device__ __forceinline__ uint16_t h3_pair(const uint16_t* tab,uint8_t a,uint8_t b){
    return __ldg(tab+int(a&127)*128+(b&127));
}
template<int S> __global__ void h3_lut_direct(const uint8_t* a,const uint8_t* b,const uint16_t* tab,uint32_t* out,int m,int n,int k){
    constexpr int P=32/S;int lane=threadIdx.x&(S-1),cell=(blockIdx.x*blockDim.x+threadIdx.x)/S;
    if(cell>=m*n)return;
    const uint8_t* ar=a+size_t(cell/n)*k,*br=b+size_t(cell%n)*k;
    uint32_t local=0;float total=0;
    for(int s=0;s<k;s+=32){
        unsigned p[P];Term ct=carry(local);int mx=ct.sig?ct.exp:-139;
#pragma unroll
        for(int i=0;i<P;++i){int j=s+lane+i*S;uint8_t x=ar[j],y=br[j];unsigned q=h3_pair(tab,x,y);
            p[i]=q|((unsigned(x^y)&128u)<<9);if(q){int e=int(q>>8)-14;mx=e>mx?e:mx;}}
#pragma unroll
        for(int d=S/2;d;d>>=1){int x=__shfl_xor_sync(0xffffffffu,mx,d,S);mx=x>mx?x:mx;}
        int sum=lane==0?h1_align(ct,mx):0;
#pragma unroll
        for(int i=0;i<P;++i){unsigned q=p[i];int e=int((q>>8)&31)-14,d=mx-e;unsigned v=(q&255u)<<7;
            unsigned z=0;if(v&&d>=0&&d<32)z=v>>d;sum+=(q&65536u)?-int(z):int(z);}
#pragma unroll
        for(int d=S/2;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d,S);
        local=h1_norm(sum,mx);
        if((s&127)==96){total=__fadd_rn(total,__uint_as_float(local));local=0;}
    }
    if(!lane)out[cell]=total==0?0u:__float_as_uint(total);
}
__device__ __forceinline__ uint32_t h3_xor(uint32_t a,uint32_t b,uint32_t c){
    uint32_t x;asm("lop3.b32 %0,%1,%2,%3,0x96;":"=r"(x):"r"(a),"r"(b),"r"(c));return x;
}
__device__ __forceinline__ uint32_t h3_maj(uint32_t a,uint32_t b,uint32_t c){
    uint32_t x;asm("lop3.b32 %0,%1,%2,%3,0xe8;":"=r"(x):"r"(a),"r"(b),"r"(c));return x;
}
template<bool LUT> __device__ __forceinline__ uint32_t h3_replay(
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
        int64_t res=0;
        while(mask){
            int i=__ffs(mask)-1;mask&=mask-1;uint8_t x=a[i],y=b[i];uint32_t z;
            if constexpr(LUT){unsigned q=h3_pair(tab,x,y);z=((q&255u)<<((q>>8)-2))&low;}
            else{
                unsigned ex=(x>>3)&15,ey=(y>>3)&15;
                unsigned mx=(x&7)+(ex?8:0),my=(y&7)+(ey?8:0);
                z=((mx*my)<<((ex?ex-1:0)+(ey?ey-1:0)))&low;
            }
            int v=int(z);res+=((x^y)&128)?-v:v;
        }
        sum=(raw-res)>>h;
    }else sum=raw*(int64_t(1)<<(-h));
    return h1_norm(int(sum)+h1_align(ct,anchor),anchor);
}
template<int R,int C,bool LUT> __global__ void h3_toom(
 const uint8_t* a,const uint8_t* b,const uint64_t* lut,const uint16_t* tab,uint32_t* out,int m,int n,int k){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR;
    __shared__ __align__(16) uint8_t enc[5][ROWS][32],src[ROWS][32];
    __shared__ ExpPlanes meta[ROWS];
    __shared__ uint64_t table[256];
    int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,t=lane&3;
    int nr=m/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C;
    for(int i=threadIdx.x;i<256;i+=W*32)table[i]=lut[i];
    __syncthreads();
    uint32_t prev[4][4]={};float total[4][4]={};
    for(int s=0;s<k/32;++s){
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
        __syncthreads();
#pragma unroll
        for(int j=0;j<4;j+=2){
            int low[2][4]={},high[2][4]={};
#pragma unroll
            for(int p=0;p<5;++p){
                auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
                auto bf0=adj_b8(&enc[p][AR+wc*32+j*8+g][4*t]);
                auto bf1=adj_b8(&enc[p][AR+wc*32+(j+1)*8+g][4*t]);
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
                int row=wr*16+g+(q>=2?8:0),col0=AR+wc*32+j*8+2*t+(q&1),col1=col0+8;
                int64_t x=int64_t(low[0][q])+4096ll*high[0][q],y=int64_t(low[1][q])+4096ll*high[1][q];
                prev[j][q]=h3_replay<LUT>(src[row],src[col0],meta[row],meta[col0],tab,prev[j][q],x);
                prev[j+1][q]=h3_replay<LUT>(src[row],src[col1],meta[row],meta[col1],tab,prev[j+1][q],y);
                if((s&3)==3){total[j][q]=__fadd_rn(total[j][q],__uint_as_float(prev[j][q]));prev[j][q]=0;
                    total[j+1][q]=__fadd_rn(total[j+1][q],__uint_as_float(prev[j+1][q]));prev[j+1][q]=0;}
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int j=0;j<4;++j)for(int q=0;q<4;++q){
        int row=r0+wr*16+g+(q>=2?8:0),col=c0+wc*32+j*8+2*t+(q&1);
        float x=total[j][q];out[size_t(row)*n+col]=x==0?0u:__float_as_uint(x);
    }
}
static void h3_benchmark(const uint8_t* a,const uint8_t* b,const std::vector<uint8_t>& ha,const std::vector<uint8_t>& hb,int m,int n,int k,int dev){
    constexpr int sm=128,sn=512;const size_t cells=size_t(sm)*sn;
    if(k!=4096||m%64||n%64||m<sm||n<sn||ha.size()<size_t(m)*k||hb.size()<size_t(n)*k)throw std::runtime_error("H3 shape unavailable");
    std::vector<uint16_t> hosttab(16384);
    for(int x=0;x<127;++x)for(int y=0;y<127;++y){
        Term p=product(uint8_t(x),uint8_t(y));if(p.sig)hosttab[x*128+y]=uint16_t(((p.exp+14)<<8)|(p.sig>>17));
    }
    Buffer<uint16_t> tab(hosttab.size());ck(cudaMemcpy(tab.p,hosttab.data(),hosttab.size()*2,cudaMemcpyHostToDevice));
    auto hostlut=v4_pack18(toom_table14<64>());
    Buffer<uint64_t> lut(256);ck(cudaMemcpy(lut.p,hostlut.data(),256*8,cudaMemcpyHostToDevice));
    Buffer<uint32_t> ref(cells),dst(cells);Timer tm;
    auto measure=[&](auto launch){launch();ck(cudaGetLastError());ck(cudaDeviceSynchronize());float ms[3];
        for(int j=0;j<3;++j){ck(cudaEventRecord(tm.a));launch();ck(cudaGetLastError());ck(cudaEventRecord(tm.b));ck(cudaEventSynchronize(tm.b));ck(cudaEventElapsedTime(ms+j,tm.a,tm.b));}
        std::sort(ms,ms+3);return ms[1];};
    const char* names[]={"H2_SUB4","H3_LUT_SUB2","H3_LUT_SUB4","H3_LUT_SUB8","H3_V50_TOOM_4x2","H3_V50_TOOM_LUT_4x2","H3_V50_TOOM_LUT_2x2"};
    auto launch=[&](int mode,int M,int N,uint32_t* p){
        int mn=M*N;
        switch(mode){
        case 0:h2_subwarp<4><<<(mn*4+255)/256,256>>>(a,b,p,M,N,k);break;
        case 1:h3_lut_direct<2><<<(mn*2+255)/256,256>>>(a,b,tab.p,p,M,N,k);break;
        case 2:h3_lut_direct<4><<<(mn*4+255)/256,256>>>(a,b,tab.p,p,M,N,k);break;
        case 3:h3_lut_direct<8><<<(mn*8+255)/256,256>>>(a,b,tab.p,p,M,N,k);break;
        case 4:h3_toom<4,2,false><<<(M/64)*(N/64),256>>>(a,b,lut.p,tab.p,p,M,N,k);break;
        case 5:h3_toom<4,2,true><<<(M/64)*(N/64),256>>>(a,b,lut.p,tab.p,p,M,N,k);break;
        case 6:h3_toom<2,2,true><<<(M/32)*(N/64),128>>>(a,b,lut.p,tab.p,p,M,N,k);break;
        }
    };
    auto resource=[&](const char* name,auto fn,int threads){cudaFuncAttributes at{};int occ=0;
        ck(cudaFuncGetAttributes(&at,fn));ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,fn,threads,0));
        std::printf("[H3_RESOURCE] backend=%s regs=%d shared=%zu local=%zu active_cta=%d threads=%d\n",name,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,occ,threads);};
    resource(names[0],h2_subwarp<4>,256);resource(names[1],h3_lut_direct<2>,256);
    resource(names[2],h3_lut_direct<4>,256);resource(names[3],h3_lut_direct<8>,256);
    resource(names[4],h3_toom<4,2,false>,256);resource(names[5],h3_toom<4,2,true>,256);resource(names[6],h3_toom<2,2,true>,128);
    h1_exact<<<(sm*sn+7)/8,256>>>(a,b,ref.p,sm,sn,k);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
    std::vector<uint32_t> truth(cells),got(cells);ck(cudaMemcpy(truth.data(),ref.p,cells*4,cudaMemcpyDeviceToHost));
    unsigned cpu_bad=0;for(unsigned i=0;i<256;++i){size_t j=(size_t(i)*40503u+17u)%cells;cpu_bad+=truth[j]!=h1_host_dot(ha.data()+(j/sn)*k,hb.data()+(j%sn)*k,k);}
    std::printf("[H3_GATE] reference=H1_EXACT cpu_cells=256 cpu_bad=%u %s\n",cpu_bad,cpu_bad?"FAIL":"PASS");
    if(cpu_bad)throw std::runtime_error("H3 reference mismatch");
    bool pass[7]={};float bestms=1e30f;int best=-1;
    for(int mode=0;mode<7;++mode){
        float ms=measure([&](){launch(mode,sm,sn,dst.p);});ck(cudaMemcpy(got.data(),dst.p,cells*4,cudaMemcpyDeviceToHost));
        size_t bad=0;for(size_t j=0;j<cells;++j)bad+=got[j]!=truth[j];pass[mode]=!bad;
        std::printf("[H3_BENCH] backend=%s M=%d N=%d K=%d ms=%.6f TMAC_s=%.6f bad=%zu cells=%zu mining_eligible=0\n",names[mode],sm,sn,k,ms,double(cells)*k/(ms*1e9),bad,cells);
    }
    // Full-shape selection avoids the undersubscribed V50-style subset.
    // Compare every full output with independent H2_SUB4 after its subset gate.
    if(!pass[0])throw std::runtime_error("H3 baseline mismatch");
    Buffer<uint32_t> fullref(size_t(m)*n),full(size_t(m)*n);
    float base=measure([&](){launch(0,m,n,fullref.p);});
    std::vector<uint32_t> fh(size_t(m)*n),rh(fh.size());ck(cudaMemcpy(rh.data(),fullref.p,rh.size()*4,cudaMemcpyDeviceToHost));
    unsigned fullcpu=0;for(unsigned i=0;i<256;++i){size_t j=(size_t(i)*4050307u+123457u)%rh.size();fullcpu+=rh[j]!=h1_host_dot(ha.data()+(j/n)*k,hb.data()+(j%n)*k,k);}
    size_t overlap=0;for(int i=0;i<sm;++i)for(int j=0;j<sn;++j)overlap+=rh[size_t(i)*n+j]!=truth[size_t(i)*sn+j];
    if(fullcpu||overlap)throw std::runtime_error("H3 full reference mismatch");
    best=0;bestms=base;
    std::printf("[H3_FULL] backend=%s ms=%.6f TMAC_s=%.6f bad=0 cells=%zu cpu_bad=%u overlap_bad=%zu\n",names[0],base,double(m)*n*k/(base*1e9),rh.size(),fullcpu,overlap);
    for(int mode=1;mode<7;++mode)if(pass[mode]){
        float ms=measure([&](){launch(mode,m,n,full.p);});ck(cudaMemcpy(fh.data(),full.p,fh.size()*4,cudaMemcpyDeviceToHost));
        size_t bad=0;for(size_t i=0;i<fh.size();++i)bad+=fh[i]!=rh[i];
        std::printf("[H3_FULL] backend=%s ms=%.6f TMAC_s=%.6f bad=%zu cells=%zu\n",names[mode],ms,double(m)*n*k/(ms*1e9),bad,fh.size());
        if(!bad&&ms<bestms){bestms=ms;best=mode;}
    }
    double speed=double(m)*n*k/(bestms*1e9);
    std::printf("[H3_VERDICT] best=%s full_TMAC_s=%.6f speedup_vs_SUB4=%.6f bw_1p82_gate=%s offline_only=1\n",names[best],speed,base/bestms,speed>1.82?"PASS":"NOT_MET");
}
