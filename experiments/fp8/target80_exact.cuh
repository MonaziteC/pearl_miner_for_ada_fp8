// SPDX-License-Identifier: ISC
// Alpha 0.16: three-MMA exact two-limb dot with explicit operand residuals.
// Approximate operand encoding is NEVER used without exact correction.
// All finite E4M3 inputs, K<=4096, same B200 replay.
struct Pair16 { int8_t lo,hi,add; int32_t approx; };
struct Meta16 { ExpPlanes p; uint32_t residual; };
template<int B> static std::vector<Pair16> pair_table16(){
    std::vector<Pair16> v(256);int covered=0,maxerr=0;
    for(int u=0;u<127;++u){
        int x=fixed_fp8(uint8_t(u)),best=0x7fffffff,bl=0,bh=0;
        for(int h=0;h<=127;++h){
            int l=x-B*h;if(l<-127)l=-127;if(l>127-h)l=127-h;
            int e=x-l-B*h;if(e<0)e=-e;
            if(e<best){best=e;bl=l;bh=h;}
        }
        v[u]={int8_t(bl),int8_t(bh),int8_t(bl+bh),bl+B*bh};
        v[u+128]={int8_t(-bl),int8_t(-bh),int8_t(-bl-bh),-bl-B*bh};
        covered+=2*(best==0);maxerr=std::max(maxerr,best);
    }
    std::printf("[PAIR16_TABLE] radix=%d exact_codes=%d/254 max_abs_residual=%d\n",B,covered,maxerr);
    return v;
}
template<int B> HD inline int weight16(int p){return p==0?1-B:p==1?B*B-B:B;}
HD inline int64_t restore16(const uint8_t* a,const uint8_t* b,const Pair16* lut,uint32_t mask,int64_t raw){
    while(mask){
        int i=first32(mask);mask&=mask-1;
        int x=fixed_fp8(a[i]),y=fixed_fp8(b[i]),u=lut[a[i]].approx,v=lut[b[i]].approx;
        // x*y-u*v = (x-u)*y + u*(y-v); signed 64-bit products.
        raw+=int64_t(x-u)*y+int64_t(u)*(y-v);
    }
    return raw;
}
template<int B> static bool pair16_gate(const std::vector<Pair16>& lut,
 const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    size_t bad=0;
    for(int i=0;i<256;++i)if((i&127)!=127)for(int j=0;j<256;++j)if((j&127)!=127){
        auto x=lut[i],y=lut[j];
        int64_t v=int64_t(x.lo)*y.lo*weight16<B>(0)+int64_t(x.hi)*y.hi*weight16<B>(1)+int64_t(x.add)*y.add*weight16<B>(2);
        bad+=v!=int64_t(x.approx)*y.approx;
    }
    auto ap=host_planes(a),bp=host_planes(b);int ng=k/32;
    uint64_t candidates=0,empty=0,groups=0;
    for(int r=0;r<m;++r)for(int c=0;c<n;++c){
        uint32_t prev=0;
        for(int s=0;s<ng;++s){
            size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
            const uint8_t* ar=a.data()+32*ai;const uint8_t* br=b.data()+32*bi;
            int64_t raw=0;uint32_t mask=0;
            for(int i=0;i<32;++i){
                auto x=lut[ar[i]],y=lut[br[i]];
                raw+=int64_t(x.approx)*y.approx;
                if(x.approx!=fixed_fp8(ar[i])||y.approx!=fixed_fp8(br[i]))mask|=uint32_t(1)<<i;
            }
            mask&=ap[ai].nz&bp[bi].nz;
            candidates+=pop32(mask);empty+=!mask;++groups;
            raw=restore16(ar,br,lut.data(),mask,raw);
            bad+=raw!=fixed_dot32(ar,br);
            prev=replay13(ar,br,ap[ai],bp[bi],prev,raw);
        }
        bad+=((prev&0x7fffffffu)?prev:0u)!=ref[size_t(r)*n+c];
    }
    std::printf("[PAIR16_CPU] radix=%d shape=%s bad=%zu groups=%llu candidate_pct=%.6f empty_pct=%.6f %s\n",
        B,shape,bad,(unsigned long long)groups,100.0*candidates/(32.0*groups),100.0*empty/groups,bad?"FAIL":"PASS");
    return !bad;
}
template<int L,int T> __global__ void pair_encode16(const uint8_t* in,const Pair16* lut,uint8_t* out,Meta16* meta,int rows,int k){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32,ng=k/32;
    if(id>=rows*ng)return;
    int row=id/ng,s=id%ng;uint8_t x=in[id*32+lane];Pair16 v=lut[x];
    out[index15<3,L,T>(0,row,s,rows,ng)+lane]=uint8_t(v.lo);
    out[index15<3,L,T>(1,row,s,rows,ng)+lane]=uint8_t(v.hi);
    out[index15<3,L,T>(2,row,s,rows,ng)+lane]=uint8_t(v.add);
    int f=fixed_fp8(x),e=(x>>3)&15;e=e?e:1;
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,f!=0);
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,f&&(e&(1<<j)));
    uint32_t mask=__ballot_sync(0xffffffffu,f!=v.approx);
    if(!lane)meta[size_t(s)*rows+row]={q,mask};
}
template<int W,int B,int R,int C,int L,bool DIRECT,bool CHECK> __global__ void pair16_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,const Pair16* lut,
 const Meta16* am,const Meta16* bm,uint32_t* out,int m,int n,int k,unsigned long long* stats){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*W+threadIdx.x/32,nc=n/(8*C),ng=k/32;
    if(tile>=(m/(16*R))*nc)return;
    int r=tile/nc*16*R,c=tile%nc*8*C;
    uint32_t prev[R][C][4]={};unsigned long long bad=0,checked=0;
    for(int s=0;s<ng;++s){
        int64_t raw[R][C][4]={};
#pragma unroll
        for(int p=0;p<3;++p){
            AFrag af[R];BFrag bf[C];
#pragma unroll
            for(int i=0;i<R;++i)af[i]=adj_a8(ad+index15<3,L,16>(p,r+16*i+g,s,m,ng)+4*t,32);
#pragma unroll
            for(int j=0;j<C;++j)bf[j]=adj_b8(bd+index15<3,L,8>(p,c+8*j+g,s,n,ng)+4*t);
#pragma unroll
            for(int i=0;i<R;++i)for(int j=0;j<C;++j){
                int d[4]={};adj_mma8(af[i],bf[j],d);int w=weight16<B>(p);
#pragma unroll
                for(int q=0;q<4;++q)raw[i][j][q]+=int64_t(d[q])*w;
            }
        }
#pragma unroll
        for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
            int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
            const uint8_t* ar=a+size_t(row)*k+32*s;const uint8_t* br=b+size_t(col)*k+32*s;
            const Meta16& aa=am[size_t(s)*m+row];const Meta16& bb=bm[size_t(s)*n+col];
            uint32_t mask=(aa.residual|bb.residual)&aa.p.nz&bb.p.nz;
            if constexpr(CHECK){
                int64_t v=restore16(ar,br,lut,mask,raw[i][j][q]);
                if(m*n<=40960||((row*n+col)&31)==0){bad+=v!=fixed_dot32(ar,br);++checked;}
            }
            // Dense masks may be cheaper with the independent exact scalar
            // oracle. No approximate final output is ever accepted.
            if constexpr(DIRECT){
                if(pop32(mask)>12){prev[i][j][q]=group(ar,br,prev[i][j][q]);continue;}
            }
            int64_t v=restore16(ar,br,lut,mask,raw[i][j][q]);
            prev[i][j][q]=replay13(ar,br,aa.p,bb.p,prev[i][j][q],v);
        }
    }
    store13(out,n,r,c,lane,prev);
    if constexpr(CHECK){if(checked){if(bad)atomicAdd(stats,bad);atomicAdd(stats+1,checked);}}
}
// SM120 only: independent native hardware oracle, not a performance test.

template<int W,int B,int R,int C,int L,int ORDER,bool BOUNDS,bool MAD,bool CHECK>
__global__ void raw16_kernel(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,int64_t* out,int m,int n,int k,unsigned long long* stats){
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
    int64_t prev[R][C][4]={};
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
            prev[i][j][q]+=raw[i][j][q];
        }
    }
#pragma unroll
    for(int i=0;i<R;++i)for(int j=0;j<C;++j)for(int q=0;q<4;++q){
        int row=r+16*i+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
        out[size_t(row)*n+col]=prev[i][j][q];
    }
}
