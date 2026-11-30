// SPDX-License-Identifier: ISC
// Alpha 0.10: CRT modular dots and approximate high-bit reconstruction.
// Six coprime moduli cover the entire signed finite E4M3 K32 integer dot.
// Approximation-assisted variants are hardware candidates, NEVER mandatory
// exact backends: the vendor does not guarantee the required error bounds.
template<int P> HD inline int residue_byte(int x){
    int r=x%P;if(r>P/2)r-=P;if(r<-P/2)r+=P;return r;
}
template<int P> HD inline int positive_mod(int64_t x){
    int r=int(x%P);return r<0?r+P:r;
}
template<int P,int64_t BASE,int INV> HD inline int64_t crt_extend(int64_t x,int d){
    int r=positive_mod<P>(int64_t(d)-positive_mod<P>(x));
    int t=(r*INV)%P;
    return x+BASE*t;
}
HD inline int64_t crt_modulus(int n){
    return n==1?251LL:n==2?63503LL:n==3?16193265LL:n==4?3999736455LL:n==5?963936485655LL:230380820071545LL;
}
HD inline int64_t crt_reconstruct(const int* d,int n){
    int64_t x=positive_mod<251>(d[0]);
    if(n>=2)x=crt_extend<253,251,126>(x,d[1]);
    if(n>=3)x=crt_extend<255,63503,32>(x,d[2]);
    if(n>=4)x=crt_extend<247,16193265,238>(x,d[3]);
    if(n>=5)x=crt_extend<241,3999736455LL,109>(x,d[4]);
    if(n>=6)x=crt_extend<239,963936485655LL,219>(x,d[5]);
    return x;
}
HD inline int64_t crt_center(int64_t x,int n){
    int64_t m=crt_modulus(n);return x>m/2?x-m:x;
}
template<int N> HD inline int64_t crt_nearest(int64_t x,int64_t estimate){
    const int64_t m=N==2?63503LL:N==3?16193265LL:3999736455LL;
    int64_t d=estimate-x;
    int64_t q=d>=0?(d+m/2)/m:-((-d+m/2)/m);
    return x+q*m;
}
HD inline int crt_count(int64_t bound){
    // The upper bound is on |raw|, so a symmetric interval is unique.
    for(int n=1;n<6;++n)if(bound<=crt_modulus(n)/2)return n;
    return 6;
}
HD inline int64_t fixed_dot32(const uint8_t* a,const uint8_t* b){
    int64_t x=0;for(int i=0;i<32;++i)x+=int64_t(fixed_fp8(a[i]))*fixed_fp8(b[i]);return x;
}
HD inline void crt_digits(int x,int* r){
    r[0]=residue_byte<251>(x);r[1]=residue_byte<253>(x);r[2]=residue_byte<255>(x);
    r[3]=residue_byte<247>(x);r[4]=residue_byte<241>(x);r[5]=residue_byte<239>(x);
}
static bool crt_cpu_gate(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    auto ap=host_planes(a),bp=host_planes(b);
    int ng=k/32;size_t bad=0;uint64_t count[7]={},samples=0;
    // Every output is replayed through CRT; residues are independently
    // multiplied for sampled groups; the remaining groups use scalar raw
    // modulo to independently exercise reconstruction on the full dataset.
    for(int r=0;r<m;++r)for(int c=0;c<n;++c){
        uint32_t prev=0;
        for(int s=0;s<ng;++s){
            const uint8_t* ar=a.data()+size_t(r)*k+32*s;
            const uint8_t* br=b.data()+size_t(c)*k+32*s;
            int64_t raw=fixed_dot32(ar,br);
            int d[6];crt_digits(0,d);
            if(((r*n+c+s)&63)==0){
                for(int i=0;i<32;++i){int x[6],y[6];crt_digits(fixed_fp8(ar[i]),x);crt_digits(fixed_fp8(br[i]),y);for(int j=0;j<6;++j)d[j]+=x[j]*y[j];}
                ++samples;
            }else{
                d[0]=positive_mod<251>(raw);d[1]=positive_mod<253>(raw);d[2]=positive_mod<255>(raw);
                d[3]=positive_mod<247>(raw);d[4]=positive_mod<241>(raw);d[5]=positive_mod<239>(raw);
            }
            int64_t x=crt_center(crt_reconstruct(d,6),6);
            bad+=x!=raw;
            int am=0,bm=0;for(int i=0;i<32;++i){int u=fixed_fp8(ar[i]),v=fixed_fp8(br[i]);u=u<0?-u:u;v=v<0?-v:v;am=am>u?am:u;bm=bm>v?bm:v;}
            int cnt=crt_count(int64_t(32)*am*bm);++count[cnt];
            bad+=crt_center(crt_reconstruct(d,cnt),cnt)!=raw;
            // Test nearest congruent recovery with positive and negative
            // synthetic errors strictly inside the half-modulus window.
            bad+=crt_nearest<3>(crt_reconstruct(d,3),raw+8000000)!=raw;
            bad+=crt_nearest<3>(crt_reconstruct(d,3),raw-8000000)!=raw;
            prev=plane_replay(ar,br,ap[size_t(r)*ng+s],bp[size_t(c)*ng+s],prev,x);
        }
        bad+=((prev&0x7fffffffu)?prev:0)!=ref[size_t(r)*n+c];
    }
    std::printf("[CRT_CPU] shape=%s bad=%zu independently_multiplied=%llu cell_mod1=%llu cell_mod2=%llu cell_mod3=%llu cell_mod4=%llu cell_mod5=%llu cell_mod6=%llu %s\n",
      shape,bad,(unsigned long long)samples,(unsigned long long)count[1],(unsigned long long)count[2],(unsigned long long)count[3],(unsigned long long)count[4],(unsigned long long)count[5],(unsigned long long)count[6],bad?"FAIL":"PASS");
    return !bad;
}
__global__ void crt_encode(const uint8_t* in,uint8_t* residues,uint16_t* half,ExpPlanes* ep,int* rowmax,int size){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=size/32)return;
    int i=32*id+lane;uint8_t v=in[i];int x=fixed_fp8(v),r[6];crt_digits(x,r);
#pragma unroll
    for(int j=0;j<6;++j)residues[size_t(j)*size+i]=uint8_t(r[j]);
    unsigned sign=(v&128u)<<8,e=(v>>3)&15,m=v&7;
    uint16_t h=e?uint16_t(sign|((e+8)<<10)|(m<<7)):m==0?uint16_t(sign):m==1?uint16_t(sign|(6<<10)):m<4?uint16_t(sign|(7<<10)|((m-2)<<9)):uint16_t(sign|(8<<10)|((m-4)<<8));
    half[i]=h;
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,x!=0);int ex=e?int(e):1;
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,x&&(ex&(1<<j)));
    int ma=__reduce_max_sync(0xffffffffu,x<0?-x:x);
    if(!lane){ep[id]=q;rowmax[id]=ma;}
}
template<int R> __global__ void crt_tile_max(const int* rowmax,int* tile,int rows,int ng){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=rows/R*ng)return;
    int r=(id/ng)*R,s=id%ng,ma=0;
#pragma unroll
    for(int i=0;i<R;++i){int z=rowmax[size_t(r+i)*ng+s];ma=ma>z?ma:z;}
    tile[id]=ma;
}
__device__ __forceinline__ void crt_native_mma(const uint8_t* a,const uint8_t* b,int m,int n,int k,int r,int c,int s,int lane,float* d){
    int g=lane>>2,t=lane&3;
    const uint8_t* ar=a+size_t(r+g)*k+s+4*t;
    const uint8_t* br=b+size_t(c+g)*k+s+4*t;
    uint32_t x0=factor_load4(ar),x1=factor_load4(ar+8*k),x2=factor_load4(ar+16),x3=factor_load4(ar+8*k+16);
    uint32_t y0=factor_load4(br),y1=factor_load4(br+16);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(y0),"r"(y1));
}
// MODE=0: unconditional 6 residue dots; MODE=1: provably sufficient
// number of residues from tile bound; MODE=2/3: FP16+2/3 residues;
// MODE=4: native FP8+4 residues. Raw check is a separate validation launch,
// not measured. Candidate reconstruction is NOT certified merely by CRT.
template<int WARPS,int MODE> __global__ void crt_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const uint16_t* ah,const uint16_t* bh,const ExpPlanes* ap,const ExpPlanes* bp,
 const int* at,const int* bt,uint32_t* out,int m,int n,int k,
 unsigned long long* stats){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*WARPS+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=tile/(n/8)*16,c=tile%(n/8)*8,ng=k/32;
    uint32_t prev[4]={};unsigned long long bad=0,checked=0,errmax=0;
    for(int s=0;s<ng;++s){
        int count=MODE==0?6:MODE==2?2:MODE==3?3:4;
        if constexpr(MODE==1)count=crt_count(int64_t(32)*__ldg(at+size_t(r/16)*ng+s)*__ldg(bt+size_t(c/8)*ng+s));
        int64_t x[4]={};
        // Incremental Garner avoids retaining all six MMA output fragments.
        int32_t d[4];
        asym_mma(ad,bd,m,n,k,r,c,s*32,lane,0,0,d);
#pragma unroll
        for(int q=0;q<4;++q)x[q]=positive_mod<251>(d[q]);
#define CRT_STEP(N,P,BASE,INV) if(count>=N){asym_mma(ad,bd,m,n,k,r,c,s*32,lane,N-1,N-1,d);for(int q=0;q<4;++q)x[q]=crt_extend<P,BASE,INV>(x[q],d[q]);}
        CRT_STEP(2,253,251,126)
        CRT_STEP(3,255,63503,32)
        CRT_STEP(4,247,16193265,238)
        CRT_STEP(5,241,3999736455LL,109)
        CRT_STEP(6,239,963936485655LL,219)
#undef CRT_STEP
        int64_t estimate[4]={};
        if constexpr(MODE==2||MODE==3){
            const uint16_t* ar=ah+size_t(r+g)*k;
            const uint16_t* br=bh+size_t(c+g)*k;
            float h0[4]={},h1[4]={};
            mma_half(h0,ar,ar+8*k,br,s*32+2*t);
            mma_half(h1,ar,ar+8*k,br,s*32+16+2*t);
#pragma unroll
            for(int q=0;q<4;++q)estimate[q]=__float2ll_rn(h0[q]*262144.0f)+__float2ll_rn(h1[q]*262144.0f);
        }else if constexpr(MODE==4){
            float f[4]={};crt_native_mma(a,b,m,n,k,r,c,s*32,lane,f);
#pragma unroll
            for(int q=0;q<4;++q)estimate[q]=__float2ll_rn(f[q]*262144.0f);
        }
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
            size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
            int64_t raw;
            if constexpr(MODE==2)raw=crt_nearest<2>(x[q],estimate[q]);
            else if constexpr(MODE==3)raw=crt_nearest<3>(x[q],estimate[q]);
            else if constexpr(MODE==4)raw=crt_nearest<4>(x[q],estimate[q]);
            else raw=crt_center(x[q],count);
            if(stats && (m*n<=40960||((row*n+col)&31)==0)){
                int64_t truth=fixed_dot32(a+32*ai,b+32*bi);
                bad+=raw!=truth;++checked;
                if constexpr(MODE>=2){
                    int64_t e=estimate[q]-truth;unsigned long long v=e<0?-e:e;
                    if(v>errmax)errmax=v;
                }
            }
            prev[q]=plane_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],prev[q],raw);
        }
    }
    int i=(r+g)*n+c+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
    if(stats&&checked){if(bad)atomicAdd(stats,bad);atomicAdd(stats+1,checked);if(errmax)atomicMax(stats+2,errmax);}
}
