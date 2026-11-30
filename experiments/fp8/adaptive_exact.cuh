// SPDX-License-Identifier: ISC
// Alpha 0.9: row-group power-of-two factoring, adaptive exact INT8 MMA,
// and bounded sparse replay. Inputs are unchanged; no approximate fast path.
struct GroupMeta { int shift,mag,emin,emax; };
HD inline GroupMeta meta_cpu(const uint8_t* a){
    GroupMeta q{18,0,16,0};
    for(int i=0;i<32;++i){
        int x=fixed_fp8(a[i]),v=x<0?-x:x;
        if(!v)continue;
        int t=first32(uint32_t(v)),e=(a[i]>>3)&15;e=e?e:1;
        if(t<q.shift)q.shift=t;if(v>q.mag)q.mag=v;
        if(e<q.emin)q.emin=e;if(e>q.emax)q.emax=e;
    }
    q.mag>>=q.shift;return q;
}
HD inline uint32_t bounds_replay(const uint8_t* a,const uint8_t* b,
    const ExpPlanes& ap,const ExpPlanes& bp,const GroupMeta& am,const GroupMeta& bm,
    uint32_t prev,int64_t raw){
    if(!(ap.nz&bp.nz))return prev;
    Term ct=carry(prev);
    int lower=am.emin+bm.emin-14,upper=am.emax+bm.emax-14;
    int anchor=ct.sig?ct.exp:-139;
    ProductPlanes pp{};bool made=false;
    if(anchor<upper){
        if(lower==upper)anchor=upper;
        else{
            pp=add_planes(ap,bp);made=true;
            int v=plane_max(pp);if(v>anchor)anchor=v;
        }
    }
    int sh=anchor-7;int64_t sum;
    if(sh>0){
        int32_t res=0;
        if(lower<anchor-19){
            if(!made)pp=add_planes(ap,bp);
            uint32_t mask=plane_lt(pp,anchor-5),low=(uint32_t(1)<<sh)-1;
            while(mask){
                int i=first32(mask);mask&=mask-1;
                Term t=product(a[i],b[i]);int pos=t.exp+12;
                uint32_t v=((t.sig>>17)<<pos)&low;
                res+=t.neg?-int32_t(v):int32_t(v);
            }
        }
        int64_t x=raw-res;
        sum=x<0?-int64_t(uint64_t(-x)>>sh):int64_t(uint64_t(x)>>sh);
    }else sum=raw*int64_t(uint64_t(1)<<(-sh));
    return finish_window(sum+aligned(ct,anchor),anchor);
}
// GPU packs metadata, exponent bitplanes, and six radix64 Karatsuba
// planes + signed direct byte in one pass. All divisions are exact.
// Per row/group, divide by its common power of two; restore AFTER MMA.
__global__ void adaptive_encode(const uint8_t* a,uint8_t* digits,ExpPlanes* ep,
    GroupMeta* meta,int size){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=size/32)return;
    int idx=id*32+lane;
    uint8_t u=a[idx];int x=fixed_fp8(u),mag=x<0?-x:x,e=(u>>3)&15;e=e?e:1;
    int tz=mag?__ffs(mag)-1:18;
    int shift=__reduce_min_sync(0xffffffffu,tz);
    int vmax=__reduce_max_sync(0xffffffffu,mag)>>shift;
    int emin=__reduce_min_sync(0xffffffffu,mag?e:16);
    int emax=__reduce_max_sync(0xffffffffu,mag?e:0);
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,mag!=0);
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,mag&&(e&(1<<j)));
    if(!lane){ep[id]=q;meta[id]={shift,vmax,emin,emax};}
    mag>>=shift;int sign=x<0?-1:1;
    int d0=sign*(mag&63),d1=sign*((mag>>6)&63),d2=sign*((mag>>12)&63);
    int ds[7]={d0,d1,d2,d0+d1,d0+d2,d1+d2,mag<=127?sign*mag:0};
#pragma unroll
    for(int j=0;j<7;++j)digits[size_t(j)*size+idx]=uint8_t(ds[j]);
}
HD inline int64_t adaptive_restore(int64_t v,int shift){return v*int64_t(uint64_t(1)<<shift);}
static bool adaptive_cpu_check(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,
 const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    int ng=k/32;auto ap=host_planes(a),bp=host_planes(b);
    std::vector<GroupMeta> am(ap.size()),bm(bp.size());
    for(size_t i=0;i<am.size();++i)am[i]=meta_cpu(a.data()+32*i);
    for(size_t i=0;i<bm.size();++i)bm[i]=meta_cpu(b.data()+32*i);
    uint64_t classes[3]={},tiles[3]={},skip_max=0,skip_mask=0,groups=0;size_t bad=0;
    for(int s=0;s<ng;++s)for(int r=0;r<m;r+=16)for(int c=0;c<n;c+=8){
        int ma=0,mb=0;
        for(int i=0;i<16;++i)ma=std::max(ma,am[size_t(r+i)*ng+s].mag);
        for(int i=0;i<8;++i)mb=std::max(mb,bm[size_t(c+i)*ng+s].mag);
        ++tiles[(ma<=127&&mb<=127)?0:(ma<=4095&&mb<=4095)?1:2];
    }
    for(int r=0;r<m;++r)for(int c=0;c<n;++c){
        uint32_t prev=0;
        for(int s=0;s<ng;++s){
            size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
            auto aa=am[ai],bb=bm[bi];const uint8_t* ar=a.data()+32*ai;const uint8_t* br=b.data()+32*bi;
            int kind=aa.mag<=127&&bb.mag<=127?0:aa.mag<=4095&&bb.mag<=4095?1:2;
            ++classes[kind];++groups;
            int64_t raw=0,orig=0;
            for(int i=0;i<32;++i){
                int x=fixed_fp8(ar[i]),y=fixed_fp8(br[i]);
                orig+=int64_t(x)*y;
                int ax=x/int(1u<<aa.shift),by=y/int(1u<<bb.shift);
                if(kind==0){raw+=int64_t(ax)*by;continue;}
                int sa=ax<0?-1:1,sb=by<0?-1:1,ua=ax<0?-ax:ax,ub=by<0?-by:by;
                int da[3]={sa*(ua&63),sa*((ua>>6)&63),sa*(ua>>12)};
                int db[3]={sb*(ub&63),sb*((ub>>6)&63),sb*(ub>>12)};
                int pa[6]={da[0],da[1],da[2],da[0]+da[1],da[0]+da[2],da[1]+da[2]};
                int pb[6]={db[0],db[1],db[2],db[0]+db[1],db[0]+db[2],db[1]+db[2]};
                // For 2 digits, recompute weights for absent third digit.
                const int64_t w2[4]={1-64,4096-64,0,64};
                for(int j=0;j<(kind==1?4:6);++j)raw+=int64_t(pa[j])*pb[j]*(kind==1?w2[j]:weight6(j));
            }
            raw=adaptive_restore(raw,aa.shift+bb.shift);if(raw!=orig)++bad;
            Term ct=carry(prev);int top=plane_max(add_planes(ap[ai],bp[bi]));
            int anchor=ct.sig?std::max(ct.exp,top):top;
            skip_max+=ct.sig&&ct.exp>=aa.emax+bb.emax-14;
            skip_mask+=aa.emin+bb.emin-14>=anchor-19;
            prev=bounds_replay(ar,br,ap[ai],bp[bi],aa,bb,prev,raw);
        }
        bad+=((prev&0x7fffffffu)?prev:0)!=ref[size_t(r)*n+c];
    }
    std::printf("[ADAPT_GATE] shape=%s bad=%zu groups=%llu cell1=%llu cell3=%llu cell6=%llu tile1=%llu tile3=%llu tile6=%llu skip_max_pct=%.4f skip_mask_pct=%.4f %s\n",
        shape,bad,(unsigned long long)groups,(unsigned long long)classes[0],(unsigned long long)classes[1],(unsigned long long)classes[2],
        (unsigned long long)tiles[0],(unsigned long long)tiles[1],(unsigned long long)tiles[2],
        100.0*skip_max/groups,100.0*skip_mask/groups,bad?"FAIL":"PASS");
    return !bad;
}
__device__ __forceinline__ void adaptive_mma(const uint8_t* ad,const uint8_t* bd,
 int m,int n,int k,int r,int c,int s,int lane,int plane,int32_t* d){
    int g=lane>>2,t=lane&3;
    const uint8_t* ar=ad+(size_t(plane)*m+r+g)*k+s+4*t;
    const uint8_t* br=bd+(size_t(plane)*n+c+g)*k+s+4*t;
    uint32_t a0=load4(ar),a1=load4(ar+8*k),a2=load4(ar+16),a3=load4(ar+8*k+16);
    uint32_t b0=load4(br),b1=load4(br+16);
    d[0]=d[1]=d[2]=d[3]=0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
     : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
template<int WARPS,bool AUTO,bool BOUNDS> __global__ void adaptive_int8_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const ExpPlanes* ap,const ExpPlanes* bp,const GroupMeta* am,const GroupMeta* bm,
 uint32_t* out,int m,int n,int k){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*WARPS+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=tile/(n/8)*16,c=tile%(n/8)*8,ng=k/32;
    uint32_t prev[4]={};
    for(int s=0;s<ng;++s){
        int mode=2;
        if constexpr(AUTO){
            int amax=am[size_t(r+g)*ng+s].mag,ma2=am[size_t(r+g+8)*ng+s].mag;
            amax=__reduce_max_sync(0xffffffffu,amax>ma2?amax:ma2);
            int bmax=__reduce_max_sync(0xffffffffu,bm[size_t(c+g)*ng+s].mag);
            mode=amax<=127&&bmax<=127?0:amax<=4095&&bmax<=4095?1:2;
        }
        int32_t d[4];int64_t raw[4]={};
        if(mode==0){
            adaptive_mma(ad,bd,m,n,k,r,c,s*32,lane,6,d);
#pragma unroll
            for(int q=0;q<4;++q)raw[q]=d[q];
        }else if(mode==1){
#pragma unroll
            for(int j=0;j<3;++j){
                int plane=j==2?3:j;
                int w=j==0?1-64:j==1?4096-64:64;
                adaptive_mma(ad,bd,m,n,k,r,c,s*32,lane,plane,d);
#pragma unroll
                for(int q=0;q<4;++q)raw[q]+=int64_t(d[q])*w;
            }
        }else{
#pragma unroll
            for(int j=0;j<6;++j){
                adaptive_mma(ad,bd,m,n,k,r,c,s*32,lane,j,d);
                int64_t w=weight6(j);
#pragma unroll
                for(int q=0;q<4;++q)raw[q]+=int64_t(d[q])*w;
            }
        }
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
            size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
            GroupMeta aa=am[ai],bb=bm[bi];
            int64_t v=adaptive_restore(raw[q],aa.shift+bb.shift);
            if constexpr(BOUNDS)prev[q]=bounds_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],aa,bb,prev[q],v);
            else prev[q]=plane_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],prev[q],v);
        }
    }
    int i=(r+g)*n+c+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}

__global__ void bounded_half512_kernel(const uint8_t* a,const uint8_t* b,const uint16_t* ad,const uint16_t* bd,
                                const ExpPlanes* ap,const ExpPlanes* bp,const GroupMeta* am,const GroupMeta* bm,uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=(tile/(n/8))*16,col=(tile%(n/8))*8;
    uint32_t prev[4]={};
    for(int s=0;s<k;s+=32){
        int64_t raw[4]={};
#pragma unroll
        for(int j=0;j<3;++j){
            const uint16_t* ar=ad+(size_t(j)*m+r+g)*stride;
            const uint16_t* br=bd+(size_t(j)*n+col+g)*stride;
            float z[4]={};
            mma_half(z,ar,ar+8*stride,br,s+2*t);
            mma_half(z,ar,ar+8*stride,br,s+16+2*t);
            const int w=j==0?1-512:j==1?262144-512:512;
#pragma unroll
            for(int q=0;q<4;++q)raw[q]+=int64_t(__float2int_rz(z[q]))*w;
        }
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),c=col+2*t+(q&1);
            size_t ai=size_t(row)*(k/32)+s/32,bi=size_t(c)*(k/32)+s/32;
            prev[q]=bounds_replay(a+size_t(row)*stride+s,b+size_t(c)*stride+s,ap[ai],bp[bi],am[ai],bm[bi],prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}



__global__ void bounded_int8_kernel(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
                                  const ExpPlanes* ap,const ExpPlanes* bp,const GroupMeta* am,const GroupMeta* bm,uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=(tile/(n/8))*16,col=(tile%(n/8))*8;
    uint32_t prev[4]={};
    for(int s=0;s<k;s+=32){
        uint32_t af[3][4],bf[3][2];
#pragma unroll
        for(int d=0;d<3;++d){
            const uint8_t* a0=ad+(size_t(d)*m+r+g)*stride+s+4*t;
            const uint8_t* a1=a0+8*stride;
            const uint8_t* b0=bd+(size_t(d)*n+col+g)*stride+s+4*t;
            af[d][0]=load4(a0);af[d][1]=load4(a1);af[d][2]=load4(a0+16);af[d][3]=load4(a1+16);
            bf[d][0]=load4(b0);bf[d][1]=load4(b0+16);
        }
        int64_t raw[4]={};
#pragma unroll
        for(int i=0;i<3;++i){
#pragma unroll
            for(int j=0;j<3;++j){
                int32_t d0=0,d1=0,d2=0,d3=0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3)
                : "r"(af[i][0]),"r"(af[i][1]),"r"(af[i][2]),"r"(af[i][3]),"r"(bf[j][0]),"r"(bf[j][1]));
                const int64_t weight=int64_t(1)<<(7*(i+j));
                raw[0]+=int64_t(d0)*weight;raw[1]+=int64_t(d1)*weight;
                raw[2]+=int64_t(d2)*weight;raw[3]+=int64_t(d3)*weight;
            }
        }
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),c=col+2*t+(q&1);
            size_t ai=size_t(row)*(k/32)+s/32,bi=size_t(c)*(k/32)+s/32;
            prev[q]=bounds_replay(a+size_t(row)*stride+s,b+size_t(c)*stride+s,ap[ai],bp[bi],am[ai],bm[bi],prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}



