// SPDX-License-Identifier: ISC
// Alpha 0.15: separate timing from instrumentation at compile time;
// interleave Toom planes within K32 slabs/row tiles, group-major replay
// metadata, optional exact exponent bounds, and alternative tile order.
struct Meta15 { ExpPlanes p; int lo,hi; };
template<int P,int L,int T> HD inline size_t index15(int plane,int row,int s,int rows,int ng){
    if constexpr(L==0)return (size_t(plane)*ng*rows+size_t(s)*rows+row)*32;
    if constexpr(L==1)return ((size_t(s)*P+plane)*rows+row)*32;
    return (((size_t(s)*(rows/T)+row/T)*P+plane)*T+row%T)*32;
}
template<int P,int L,int T> __global__ void encode15(const uint8_t* in,const uint8_t* lut,uint8_t* out,Meta15* meta,int rows,int k){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32,ng=k/32;
    if(id>=rows*ng)return;
    int row=id/ng,s=id%ng;uint8_t u=in[id*32+lane];
    int x=fixed_fp8(u),mag=x<0?-x:x,sign=x<0?-1:1;
    int l=sign*(mag&63),m=sign*((mag>>6)&63),h=sign*((mag>>12)&63);
    int d[6]={l,m,h,l+m,l+h,m+h};
#pragma unroll
    for(int j=0;j<P;++j)out[index15<P,L,T>(j,row,s,rows,ng)+lane]=P==5?__ldg(lut+int(u)*5+j):uint8_t(d[j]);
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,x!=0);int e=(u>>3)&15;e=e?e:1;
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,x&&(e&(1<<j)));
    int lo=__reduce_min_sync(0xffffffffu,x?e:16),hi=__reduce_max_sync(0xffffffffu,x?e:0);
    if(!lane)meta[size_t(s)*rows+row]={q,lo,hi};
}
HD inline Meta15 meta15_cpu(const uint8_t* x){
    auto q=make_planes(x);int lo=16,hi=0;
    for(int i=0;i<32;++i)if(fixed_fp8(x[i])){int e=(x[i]>>3)&15;e=e?e:1;if(e<lo)lo=e;if(e>hi)hi=e;}
    return {q,lo,hi};
}
HD inline uint32_t bounded15(const uint8_t* a,const uint8_t* b,const Meta15& am,const Meta15& bm,uint32_t prev,int64_t raw){
    if(!(am.p.nz&bm.p.nz))return prev;
    Term ct=carry(prev);
    int lower=am.lo+bm.lo-14,upper=am.hi+bm.hi-14;
    int anchor=ct.sig?ct.exp:-139;ProductPlanes pp{};bool made=false;
    if(anchor<upper){
        if(lower==upper)anchor=upper;
        else{pp=add_planes(am.p,bm.p);made=true;int top=plane_max(pp);if(top>anchor)anchor=top;}
    }
    int sh=anchor-7;int64_t sum;
    if(sh>0){
        int32_t res=0;
        if(lower<anchor-19){
            if(!made)pp=add_planes(am.p,bm.p);
            uint32_t mask=plane_lt(pp,anchor-5),low=(uint32_t(1)<<sh)-1;
            while(mask){
                int i=first32(mask);mask&=mask-1;
                Term t=product(a[i],b[i]);uint32_t z=((t.sig>>17)<<(t.exp+12))&low;
                res+=t.neg?-int32_t(z):int32_t(z);
            }
        }
        int64_t x=raw-res;
#ifdef __CUDA_ARCH__
        sum=x>>sh;
#else
        sum=x/(int64_t(1)<<sh);
#endif
    }else sum=raw*(int64_t(1)<<(-sh));
#ifdef __CUDA_ARCH__
    return finish_normal(sum+aligned(ct,anchor),anchor);
#else
    return finish_window(sum+aligned(ct,anchor),anchor);
#endif
}
static bool bound15_gate(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    int ng=k/32;std::vector<Meta15> ap(a.size()/32),bp(b.size()/32);
    for(size_t i=0;i<ap.size();++i)ap[i]=meta15_cpu(a.data()+32*i);
    for(size_t i=0;i<bp.size();++i)bp[i]=meta15_cpu(b.data()+32*i);
    size_t bad=0;
    for(int r=0;r<m;++r)for(int c=0;c<n;++c){
        uint32_t prev=0;
        for(int s=0;s<ng;++s){
            size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
            const uint8_t* ar=a.data()+32*ai;const uint8_t* br=b.data()+32*bi;
            uint32_t v=bounded15(ar,br,ap[ai],bp[bi],prev,fixed_dot32(ar,br));
            bad+=v!=group(ar,br,prev);prev=v;
        }
        bad+=((prev&0x7fffffffu)?prev:0u)!=ref[size_t(r)*n+c];
    }
    std::printf("[BOUND15_CPU] shape=%s bad=%zu %s\n",shape,bad,bad?"FAIL":"PASS");return !bad;
}
// Retain exactly the same numerical expression in CHECK and production.
// CHECK=false does not compile the raw scalar dot, atomics, or check state.
template<int W,int B,int R,int C,int L,int ORDER,bool BOUNDS,bool MAD,bool CHECK>
__global__ void kernel15(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,uint32_t* out,int m,int n,int k,unsigned long long* stats){
    constexpr int P=B==0?6:5;
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*W+threadIdx.x/32;
    int nr=m/(16*R),nc=n/(8*C),ng=k/32;if(tile>=nr*nc)return;
    int tr,tc;
    if constexpr(ORDER==1){tr=tile%nr;tc=tile/nr;}
    else if constexpr(ORDER==2){
        int rg=tile/(4*nc),rem=tile%(4*nc),left=nr-rg*4;int sz=left<4?left:4;
        tr=rg*4+rem%sz;tc=rem/sz;
    }else{tr=tile/nc;tc=tile%nc;}
    int r=tr*16*R,c=tc*8*C;
    uint32_t prev[R][C][4]={};
    unsigned long long bad=0,checked=0;
    for(int s=0;s<ng;++s){
        int64_t raw[R][C][4]={};
#pragma unroll
        for(int p=0;p<P;++p){
            AFrag af[R];BFrag bf[C];
#pragma unroll
            for(int i=0;i<R;++i)af[i]=adj_a8(ad+index15<P,L,16>(p,r+16*i+g,s,m,ng)+4*t,32);
#pragma unroll
            for(int j=0;j<C;++j)bf[j]=adj_b8(bd+index15<P,L,8>(p,c+8*j+g,s,n,ng)+4*t);
            int w=weight14<B>(p);
#pragma unroll
            for(int i=0;i<R;++i)for(int j=0;j<C;++j){
                int d[4]={};adj_mma8(af[i],bf[j],d);
#pragma unroll
                for(int q=0;q<4;++q){
                    if constexpr(MAD){
                        int64_t z;
                        asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(z):"r"(d[q]),"r"(w),"l"(raw[i][j][q]));
                        raw[i][j][q]=z;
                    }else raw[i][j][q]+=int64_t(d[q])*w;
                }
            }
        }
#pragma unroll
        for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
            int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
            const uint8_t* ar=a+size_t(row)*k+32*s;const uint8_t* br=b+size_t(col)*k+32*s;
            const Meta15& aa=am[size_t(s)*m+row];const Meta15& bb=bm[size_t(s)*n+col];
            if constexpr(CHECK){
                if(m*n<=40960||((row*n+col)&31)==0){bad+=raw[i][j][q]!=fixed_dot32(ar,br);++checked;}
            }
            if constexpr(BOUNDS)prev[i][j][q]=bounded15(ar,br,aa,bb,prev[i][j][q],raw[i][j][q]);
            else prev[i][j][q]=replay13(ar,br,aa.p,bb.p,prev[i][j][q],raw[i][j][q]);
        }
    }
    store13(out,n,r,c,lane,prev);
    if constexpr(CHECK){if(checked){if(bad)atomicAdd(stats,bad);atomicAdd(stats+1,checked);}}
}
