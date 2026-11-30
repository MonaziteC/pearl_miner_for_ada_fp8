// SPDX-License-Identifier: ISC
// Alpha 0.14: redundant signed Toom-3 operand representation.
// For all finite E4M3 encodings, evaluate quadratic at 0,1,-1,2,infinity
// with each value fitting a signed byte. Interpolation at radix 64 or 80
// has integer coefficients. Exactly five INT8 tensor dots per K32 group.
template<int B> HD inline int toom_weight14(int j){
    constexpr int b2=B*B,b3=b2*B,b4=b3*B;
    const int w[5]={(b3-2*b2-B+2)/2,(-b3+b2+2*B)/2,(-b3+3*b2-2*B)/6,(b3-B)/6,b4-2*b3-b2+2*B};
    return w[j];
}
template<int B> static std::vector<uint8_t> toom_table14(){
    std::vector<uint8_t> v(256*5);int worst=0;
    for(int u=0;u<127;++u){
        int x=fixed_fp8(uint8_t(u)),best=128,bsum=100000,qbest[5]={};
        int h0=x/(B*B);
        for(int h=h0-3;h<=h0+3;++h){
            int m0=(x-h*B*B)/B;
            for(int m=m0-3;m<=m0+3;++m){
                int l=x-m*B-h*B*B,q[5]={l,l+m+h,l-m+h,l+2*m+4*h,h};
                int mx=0,sm=0;
                for(int j=0;j<5;++j){int z=q[j]<0?-q[j]:q[j];mx=std::max(mx,z);sm+=z;}
                if(mx<best||(mx==best&&sm<bsum)){best=mx;bsum=sm;for(int j=0;j<5;++j)qbest[j]=q[j];}
            }
        }
        if(best>127)throw std::runtime_error("Toom3 signed-byte encoding not found");
        worst=std::max(worst,best);
        for(int j=0;j<5;++j){v[u*5+j]=uint8_t(qbest[j]);v[(u+128)*5+j]=uint8_t(-qbest[j]);}
    }
    std::fprintf(stderr,"[TOOM_TABLE] radix=%d finite=254 max_abs=%d\n",B,worst);
    return v;
}
HD inline int signbyte14(uint8_t x){return int(x)-(x>=128?256:0);}
template<int B> static bool toom_cpu_gate14(const std::vector<uint8_t>& v){
    size_t bad=0,checked=0;
    for(int a=0;a<256;++a)if((a&127)!=127)
        for(int b=0;b<256;++b)if((b&127)!=127){
            int64_t z=0;
            for(int j=0;j<5;++j)z+=int64_t(signbyte14(v[a*5+j]))*signbyte14(v[b*5+j])*toom_weight14<B>(j);
            bad+=z!=int64_t(fixed_fp8(uint8_t(a)))*fixed_fp8(uint8_t(b));++checked;
        }
    std::printf("[TOOM_PAIR_GATE] radix=%d checked=%zu mismatch=%zu %s\n",B,checked,bad,bad?"FAIL":"PASS");
    return !bad;
}
// Row-major and group-major plane layouts. Group-major puts all row fragments
// for one K32 slab next to each other; each row stride is exactly 32 bytes.
template<int PLANES,bool GROUP> __global__ void encode14(const uint8_t* in,const uint8_t* lut,uint8_t* out,ExpPlanes* ep,int rows,int k){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int ng=k/32,size=rows*k;if(id>=size/32)return;
    int i=id*32+lane;uint8_t u=in[i];int x=fixed_fp8(u),mag=x<0?-x:x,sign=x<0?-1:1;
    int l=sign*(mag&63),h=sign*((mag>>6)&63),z=sign*((mag>>12)&63);
    int d[6]={l,h,z,l+h,l+z,h+z};
    size_t loc=GROUP?(size_t(id%ng)*rows+id/ng)*32+lane:i;
#pragma unroll
    for(int j=0;j<PLANES;++j)out[size_t(j)*size+loc]=PLANES==5?__ldg(lut+int(u)*5+j):uint8_t(d[j]);
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,x!=0);int e=(u>>3)&15;e=e?e:1;
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,x&&(e&(1<<j)));
    if(!lane)ep[id]=q;
}
template<int B> __device__ __forceinline__ int weight14(int p){if constexpr(B==0)return int(weight6(p));else return toom_weight14<B>(p);}
template<int B,int R,int C,bool GROUP,bool WIDE> __device__ __forceinline__ void produce14(
 const uint8_t* ad,const uint8_t* bd,int m,int n,int k,int r,int c,int s,int lane,int64_t (&raw)[R][C][4]){
    int g=lane>>2,t=lane&3;constexpr int P=B==0?6:5;
    int stride=GROUP?32:k;
#pragma unroll
    for(int p=0;p<P;++p){
        AFrag af[R];BFrag bf[C];
#pragma unroll
        for(int i=0;i<R;++i){
            size_t off=GROUP?(size_t(s)*m+r+16*i+g)*32:size_t(r+16*i+g)*k+32*s;
            af[i]=adj_a8(ad+size_t(p)*m*k+off+4*t,stride);
        }
#pragma unroll
        for(int j=0;j<C;++j){
            size_t off=GROUP?(size_t(s)*n+c+8*j+g)*32:size_t(c+8*j+g)*k+32*s;
            bf[j]=adj_b8(bd+size_t(p)*n*k+off+4*t);
        }
        int w=weight14<B>(p);
#pragma unroll
        for(int i=0;i<R;++i)for(int j=0;j<C;++j){
            int d[4]={};adj_mma8(af[i],bf[j],d);
#pragma unroll
            for(int q=0;q<4;++q){
                int64_t v;
                if constexpr(WIDE){asm("mul.wide.s32 %0,%1,%2;":"=l"(v):"r"(d[q]),"r"(w));}
                else v=int64_t(d[q])*w;
                raw[i][j][q]+=v;
            }
        }
    }
}
template<int WARPS,int B,int R,int C,bool GROUP,bool WIDE,bool PAIR> __global__ void toom14_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,const ExpPlanes* ap,const ExpPlanes* bp,
 uint32_t* out,int m,int n,int k,unsigned long long* stats){
    int lane=threadIdx.x&31,tile=blockIdx.x*WARPS+threadIdx.x/32,nt=n/(8*C);
    if(tile>=(m/(16*R))*nt)return;
    int r=tile/nt*16*R,c=tile%nt*8*C,ng=k/32;
    uint32_t prev[R][C][4]={};unsigned long long bad=0,checked=0;
    int s=0;
    if constexpr(PAIR){
        for(;s+1<ng;s+=2){
            int64_t raw0[R][C][4]={},raw1[R][C][4]={};
            produce14<B,R,C,GROUP,WIDE>(ad,bd,m,n,k,r,c,s,lane,raw0);
            produce14<B,R,C,GROUP,WIDE>(ad,bd,m,n,k,r,c,s+1,lane,raw1);
            consume13<R,C,true>(a,b,ap,bp,m,n,k,r,c,s,lane,raw0,prev,stats,bad,checked);
            consume13<R,C,true>(a,b,ap,bp,m,n,k,r,c,s+1,lane,raw1,prev,stats,bad,checked);
        }
    }
    for(;s<ng;++s){
        int64_t raw[R][C][4]={};
        produce14<B,R,C,GROUP,WIDE>(ad,bd,m,n,k,r,c,s,lane,raw);
        consume13<R,C,true>(a,b,ap,bp,m,n,k,r,c,s,lane,raw,prev,stats,bad,checked);
    }
    store13(out,n,r,c,lane,prev);
    if(stats&&checked){if(bad)atomicAdd(stats,bad);atomicAdd(stats+1,checked);}
}
template<class F> static void resource14(F fn,int threads,int dev,const char* shape,const char* name){
    cudaFuncAttributes attr{};int active=0;
    ck(cudaFuncGetAttributes(&attr,fn));ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,fn,threads,0));
    std::printf("[RESOURCE14] device=%d shape=%s backend=%s registers=%d local_bytes=%zu static_shared=%zu active_blocks_per_sm=%d block_threads=%d\n",
        dev,shape,name,attr.numRegs,attr.localSizeBytes,attr.sharedSizeBytes,active,threads);
}
