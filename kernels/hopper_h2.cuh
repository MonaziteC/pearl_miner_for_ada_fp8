#pragma once
// H2: exact subgroup baselines; one-INT8 high-limb dot with exact aligned
// correction; two native FP8 approximation controls. All offline.
template<int S> __global__ void h2_subwarp(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k){
    constexpr int P=32/S;
    int lane=threadIdx.x&(S-1),cell=(blockIdx.x*blockDim.x+threadIdx.x)/S;
    // Benchmark dimensions are multiples of 32/S.
    if(cell>=m*n)return;
    const uint8_t* ar=a+size_t(cell/n)*k,*br=b+size_t(cell%n)*k;
    uint32_t local=0;float total=0;
    for(int s=0;s<k;s+=32){
        Term p[P],ct=carry(local);int anchor=ct.sig?ct.exp:-139;
#pragma unroll
        for(int i=0;i<P;++i){int j=s+lane+i*S;p[i]=product(ar[j],br[j]);if(p[i].sig&&p[i].exp>anchor)anchor=p[i].exp;}
#pragma unroll
        for(int d=S/2;d;d>>=1){int x=__shfl_xor_sync(0xffffffffu,anchor,d,S);anchor=x>anchor?x:anchor;}
        int sum=lane==0?h1_align(ct,anchor):0;
#pragma unroll
        for(int i=0;i<P;++i)sum+=h1_align(p[i],anchor);
#pragma unroll
        for(int d=S/2;d;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d,S);
        local=h1_norm(sum,anchor);
        if((s&127)==96){total=__fadd_rn(total,__uint_as_float(local));local=0;}
    }
    if(!lane)out[cell]=total==0?0u:__float_as_uint(total);
}
struct H2Meta {ExpPlanes p;uint32_t mask;int shift;};
__global__ void h2_pack(const uint8_t* in,uint8_t* high,H2Meta* meta,int groups){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=groups)return;
    uint8_t u=in[id*32+lane];int v=fixed_fp8(u),mag=v<0?-v:v;
    int mx=__reduce_max_sync(0xffffffffu,mag),t=mx?32-__clz(uint32_t(mx))-7:0;t=t>0?t:0;
    int q=mag>>t;if(v<0)q=-q;
    high[id*32+lane]=uint8_t(q);
    int e=(u>>3)&15;e=e?e:1;H2Meta mm{};
    mm.p.nz=__ballot_sync(0xffffffffu,v!=0);
#pragma unroll
    for(int i=0;i<4;++i)mm.p.b[i]=__ballot_sync(0xffffffffu,v&&(e&(1<<i)));
    mm.mask=__ballot_sync(0xffffffffu,v!=q*(1<<t));mm.shift=t;
    if(!lane)meta[id]=mm;
}
template<bool PROFILE> __device__ __forceinline__ uint32_t h2_replay(
 const uint8_t* a,const uint8_t* b,const uint8_t* qa,const uint8_t* qb,
 const H2Meta& am,const H2Meta& bm,uint32_t prev,int dot,
 unsigned& fast,unsigned& corrected,unsigned& fallback){
    ProductPlanes pp=add_planes(am.p,bm.p);Term ct=carry(prev);
    int anchor=plane_max(pp);if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
    if(anchor==-139)return 0;
    int h=anchor+5,t=am.shift+bm.shift;
    int sum=h1_align(ct,anchor);
    if(t>=h){
        // Each high-limb product is an integer multiple of the Hopper grid.
        // Correct only positions where at least one operand lost low bits.
        int delta=t-h;int64_t scale=int64_t(1)<<delta;
        int64_t acc=int64_t(dot)*scale;
        uint32_t mask=(am.mask|bm.mask)&pp.nz;
        if constexpr(PROFILE){++fast;corrected+=__popc(mask);}
        while(mask){
            int i=__ffs(mask)-1;mask&=mask-1;
            acc+=int64_t(h1_align(product(a[i],b[i]),anchor))-int64_t(int(int8_t(qa[i]))*int(int8_t(qb[i])))*scale;
        }
        sum+=int(acc);
    }else{
        // A product-wise truncation is required if the dot's grid is finer.
        // Never shift the aggregate and pretend individual truncations agree.
        if constexpr(PROFILE)++fallback;
        uint32_t mask=pp.nz;
        while(mask){int i=__ffs(mask)-1;mask&=mask-1;sum+=h1_align(product(a[i],b[i]),anchor);}
    }
    return h1_norm(sum,anchor);
}
template<int R,int C,bool PROFILE=false> __global__ void h2_tensor(
 const uint8_t* a,const uint8_t* b,const uint8_t* qa,const uint8_t* qb,
 const H2Meta* am,const H2Meta* bm,uint32_t* out,int m,int n,int k,unsigned long long* stats){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    int nt=n/(8*C);if(tile>=(m/(16*R))*nt)return;
    int r=tile/nt*16*R,c=tile%nt*8*C,ng=k/32;
    uint32_t prev[R][C][4]={};float total[R][C][4]={};unsigned fast=0,corrected=0,fallback=0;
    for(int s=0;s<ng;++s){
        AFrag af[R];BFrag bf[C];
#pragma unroll
        for(int i=0;i<R;++i)af[i]=adj_a8(qa+size_t(r+16*i+g)*k+32*s+4*t,k);
#pragma unroll
        for(int j=0;j<C;++j)bf[j]=adj_b8(qb+size_t(c+8*j+g)*k+32*s+4*t);
#pragma unroll
        for(int i=0;i<R;++i)for(int j=0;j<C;++j){
            int d[4]={};adj_mma8(af[i],bf[j],d);
#pragma unroll
            for(int q=0;q<4;++q){
                int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
                size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
                prev[i][j][q]=h2_replay<PROFILE>(a+32*ai,b+32*bi,qa+32*ai,qb+32*bi,am[ai],bm[bi],prev[i][j][q],d[q],fast,corrected,fallback);
                if((s&3)==3){total[i][j][q]=__fadd_rn(total[i][j][q],__uint_as_float(prev[i][j][q]));prev[i][j][q]=0;}
            }
        }
    }
#pragma unroll
    for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
        int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);float x=total[i][j][q];
        out[size_t(row)*n+col]=x==0?0u:__float_as_uint(x);
    }
    if constexpr(PROFILE)if((tile&15)==0){atomicAdd(stats,(unsigned long long)fast);atomicAdd(stats+1,(unsigned long long)corrected);atomicAdd(stats+2,(unsigned long long)fallback);}
}
__device__ __forceinline__ void h2_fmma(AFrag a,BFrag b,float* z){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
     : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
__device__ __forceinline__ float h2_trunc14(float x){return __uint_as_float(__float_as_uint(x)&0xfffffc00u);}
template<bool SPLIT> __global__ void h2_native(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=tile/(n/8)*16,c=tile%(n/8)*8;float z[4]={},total[4]={};
    for(int s=0;s<k;s+=32){
        AFrag af=adj_a8(a+size_t(r+g)*k+s+4*t,k);BFrag bf=adj_b8(b+size_t(c+g)*k+s+4*t);
        if constexpr(SPLIT){
            // Independent zero-masked K16 halves; still approximate because
            // each half may select a different anchor and truncate terms.
            AFrag a0={{af.v[0],af.v[1],0,0}},a1={{0,0,af.v[2],af.v[3]}};
            BFrag b0={{bf.v[0],0}},b1={{0,bf.v[1]}};float x[4]={},y[4]={};
            h2_fmma(a0,b0,x);h2_fmma(a1,b1,y);
#pragma unroll
            for(int q=0;q<4;++q)z[q]=h2_trunc14(__fadd_rn(z[q],__fadd_rn(x[q],y[q])));
        }else{
            h2_fmma(af,bf,z);
#pragma unroll
            for(int q=0;q<4;++q)z[q]=h2_trunc14(z[q]);
        }
        if((s&127)==96){
#pragma unroll
            for(int q=0;q<4;++q){total[q]=__fadd_rn(total[q],z[q]);z[q]=0;}
        }
    }
#pragma unroll
    for(int q=0;q<4;++q){int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);out[size_t(row)*n+col]=total[q]==0?0u:__float_as_uint(total[q]);}
}
static void h2_benchmark(const uint8_t* a,const uint8_t* b,const std::vector<uint8_t>& ha,const std::vector<uint8_t>& hb,int m,int n,int k,int dev){
    constexpr int sm=128,sn=512;const size_t cells=size_t(sm)*sn;
    if(k!=4096||m<sm||n<sn||m%32||n%16||ha.size()<size_t(m)*k||hb.size()<size_t(n)*k)throw std::runtime_error("H2 shape unavailable");
    Buffer<uint8_t> qa(size_t(m)*k),qb(size_t(n)*k);
    Buffer<H2Meta> ma(size_t(m)*k/32),mb(size_t(n)*k/32);
    Buffer<uint32_t> ref(cells),dst(cells);Timer tm;
    auto measure=[&](auto launch){
        launch();ck(cudaGetLastError());ck(cudaDeviceSynchronize());float ms[3];
        for(int j=0;j<3;++j){ck(cudaEventRecord(tm.a));launch();ck(cudaGetLastError());ck(cudaEventRecord(tm.b));ck(cudaEventSynchronize(tm.b));ck(cudaEventElapsedTime(ms+j,tm.a,tm.b));}
        std::sort(ms,ms+3);return ms[1];
    };
    float pack=measure([&](){
        h2_pack<<<(m*k+255)/256,256>>>(a,qa.p,ma.p,m*k/32);
        h2_pack<<<(n*k+255)/256,256>>>(b,qb.p,mb.p,n*k/32);
    });
    std::printf("[H2_PACK] full_shape=1 M=%d N=%d K=%d ms=%.6f bytes=%zu\n",m,n,k,pack,size_t(m+n)*k+size_t(m+n)*k/32*sizeof(H2Meta));
    float ex=measure([&](){h1_exact<<<(sm*sn+7)/8,256>>>(a,b,ref.p,sm,sn,k);});
    std::vector<uint32_t> truth(cells),got(cells);
    ck(cudaMemcpy(truth.data(),ref.p,cells*4,cudaMemcpyDeviceToHost));
    std::vector<uint8_t> fa(1024,0),fb(1024,0x38);std::fill(fa.begin(),fa.begin()+128,0x78);std::fill(fa.begin()+128,fa.begin()+256,0x38);
    float f=32896.0f;uint32_t fu;std::memcpy(&fu,&f,4);
    if(h1_host_dot(fa.data(),fb.data(),1024)!=fu)throw std::runtime_error("H2 reset fixture FAIL");
    unsigned cpu_bad=0;
    for(unsigned i=0;i<256;++i){size_t j=(size_t(i)*40503u+17u)%cells;cpu_bad+=truth[j]!=h1_host_dot(ha.data()+(j/sn)*k,hb.data()+(j%sn)*k,k);}
    std::printf("[H2_GATE] H1_reference_cpu_cells=256 cpu_bad=%u reset_fixture=PASS %s\n",cpu_bad,cpu_bad?"FAIL":"PASS");
    if(cpu_bad)throw std::runtime_error("H2 reference mismatch");
    const char* names[]={"H1_EXACT","H2_SUB4","H2_SUB8","H2_SUB16","H2_INT8_1x1","H2_INT8_2x2","H2_NATIVE_TRUNC14","H2_NATIVE_SPLIT16","H1_NATIVE"};
    auto launch=[&](int mode,int M,int N,uint32_t* p){
        int mn=M*N;
        switch(mode){
        case 0:h1_exact<<<(mn+7)/8,256>>>(a,b,p,M,N,k);break;
        case 1:h2_subwarp<4><<<(mn*4+255)/256,256>>>(a,b,p,M,N,k);break;
        case 2:h2_subwarp<8><<<(mn*8+255)/256,256>>>(a,b,p,M,N,k);break;
        case 3:h2_subwarp<16><<<(mn*16+255)/256,256>>>(a,b,p,M,N,k);break;
        case 4:h2_tensor<1,1><<<((M/16)*(N/8)+7)/8,256>>>(a,b,qa.p,qb.p,ma.p,mb.p,p,M,N,k,nullptr);break;
        case 5:h2_tensor<2,2><<<((M/32)*(N/16)+7)/8,256>>>(a,b,qa.p,qb.p,ma.p,mb.p,p,M,N,k,nullptr);break;
        case 6:h2_native<false><<<((M/16)*(N/8)+7)/8,256>>>(a,b,p,M,N,k);break;
        case 7:h2_native<true><<<((M/16)*(N/8)+7)/8,256>>>(a,b,p,M,N,k);break;
        case 8:h1_native<<<((M/16)*(N/8)+7)/8,256>>>(a,b,p,M,N,k);break;
        }
    };
    int best=0;float bestms=ex;bool exact_failed=false;
    std::printf("[H2_BENCH] backend=%s M=%d N=%d K=%d ms=%.6f TMAC_s=%.6f bad=0 cells=%zu exact=1 mining_eligible=0\n",names[0],sm,sn,k,ex,double(cells)*k/(ex*1e9),cells);
    for(int mode=1;mode<=8;++mode){
        float ms=measure([&](){launch(mode,sm,sn,dst.p);});
        ck(cudaMemcpy(got.data(),dst.p,cells*4,cudaMemcpyDeviceToHost));
        size_t bad=0;double errsum=0,errmax=0;
        for(size_t j=0;j<cells;++j){bad+=got[j]!=truth[j];float x,y;std::memcpy(&x,&got[j],4);std::memcpy(&y,&truth[j],4);double e=std::fabs(double(x)-double(y));errsum+=e;errmax=std::max(errmax,e);}
        std::printf("[H2_BENCH] backend=%s M=%d N=%d K=%d ms=%.6f TMAC_s=%.6f bad=%zu cells=%zu match_pct=%.6f mean_abs=%.9g max_abs=%.9g exact_candidate=%d mining_eligible=0\n",names[mode],sm,sn,k,ms,double(cells)*k/(ms*1e9),bad,cells,100.0*(cells-bad)/cells,errsum/cells,errmax,int(mode<=5));
        if(mode<=5){if(bad)exact_failed=true;else if(ms<bestms){best=mode;bestms=ms;}}
    }
    Buffer<unsigned long long> stats(3);ck(cudaMemset(stats.p,0,3*sizeof(unsigned long long)));
    h2_tensor<1,1,true><<<((sm/16)*(sn/8)+7)/8,256>>>(a,b,qa.p,qb.p,ma.p,mb.p,dst.p,sm,sn,k,stats.p);
    ck(cudaGetLastError());ck(cudaDeviceSynchronize());unsigned long long st[3];ck(cudaMemcpy(st,stats.p,sizeof(st),cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(got.data(),dst.p,cells*4,cudaMemcpyDeviceToHost));size_t profbad=0;for(size_t j=0;j<cells;++j)profbad+=got[j]!=truth[j];
    std::printf("[H2_INT8_PROFILE] fast_groups=%llu fallback_groups=%llu corrected_terms=%llu eligible_pct=%.6f mean_corrected=%.6f sample_tile_stride=16 profile_bad=%zu\n",st[0],st[2],st[1],100.0*st[0]/std::max(1ull,st[0]+st[2]),double(st[1])/std::max(1ull,st[0]),profbad);
    if(profbad)exact_failed=true;
    // Only a winning exact backend is measured on the full production shape.
    // Full output check against the complete overlapping subset and 256 new CPU samples.
    Buffer<uint32_t> full(size_t(m)*n);
    float fullms=measure([&](){launch(best,m,n,full.p);});
    std::vector<uint32_t> fh(size_t(m)*n);ck(cudaMemcpy(fh.data(),full.p,fh.size()*4,cudaMemcpyDeviceToHost));
    size_t bad=0;for(int i=0;i<sm;++i)for(int j=0;j<sn;++j)bad+=fh[size_t(i)*n+j]!=truth[size_t(i)*sn+j];
    unsigned fullcpu=0;for(unsigned i=0;i<256;++i){size_t j=(size_t(i)*4050307u+123457u)%fh.size();fullcpu+=fh[j]!=h1_host_dot(ha.data()+(j/n)*k,hb.data()+(j%n)*k,k);}
    std::printf("[H2_FULL] backend=%s M=%d N=%d K=%d ms=%.6f TMAC_s=%.6f full_pack_ms=%.6f overlap_bad=%zu cpu_bad=%u exact_candidates_failed=%d mining_eligible=0\n",names[best],m,n,k,fullms,double(m)*n*k/(fullms*1e9),best==4||best==5?pack:0.0f,bad,fullcpu,int(exact_failed));
    std::printf("[H2_VERDICT] best=%s subset_speedup=%.6f full_gate=%s offline_only=1\n",names[best],ex/bestms,bad||fullcpu?"FAIL":"PASS");
    if(bad||fullcpu)throw std::runtime_error("H2 full gate FAIL");
}
