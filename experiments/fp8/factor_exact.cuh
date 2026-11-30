// SPDX-License-Identifier: ISC
// 0.9.1: exact common-factor replay, asymmetric INT8, adaptive FP16,
// compact metadata, group-major tile dispatch and DP4A cross-checks.
HD inline uint32_t compact_meta(GroupMeta a){
    return uint32_t(a.mag)|(uint32_t(a.shift)<<18)|(uint32_t(a.emin)<<23)|(uint32_t(a.emax)<<28);
}
HD inline GroupMeta expand_meta(uint32_t a){
    return {int((a>>18)&31),int(a&0x3ffffu),int((a>>23)&31),int(a>>28)};
}
// The raw dot is in units 2^(factor-18), not 2^-18.
// If factor >= anchor-7 all 32 original products are already exactly
// divisible by the alignment quantum. This is stronger than the exponent-only
// lower bound; no residual mask is required. Never change the B200 anchor.
HD inline uint32_t factored_replay(const uint8_t* a,const uint8_t* b,
 const ExpPlanes& ap,const ExpPlanes& bp,GroupMeta am,GroupMeta bm,
 uint32_t prev,int64_t raw){
    if(!(ap.nz&bp.nz))return prev;
    Term ct=carry(prev);
    int lower=am.emin+bm.emin-14,upper=am.emax+bm.emax-14;
    int anchor=ct.sig?ct.exp:-139;
    ProductPlanes pp{};bool made=false;
    if(anchor<upper){
        if(lower==upper)anchor=upper;
        else{pp=add_planes(ap,bp);made=true;int z=plane_max(pp);if(z>anchor)anchor=z;}
    }
    int sh=anchor-7,factor=am.shift+bm.shift,delta=factor-sh;
    int64_t sum=0;
    if(delta>=0){
        sum=raw*int64_t(uint64_t(1)<<delta);
    }else if(lower>=anchor-19){
        // All terms divisible: signed quotient exact, not a rounding operation.
        sum=raw<0?-int64_t(uint64_t(-raw)>>(-delta)):int64_t(uint64_t(raw)>>(-delta));
    }else{
        if(!made)pp=add_planes(ap,bp);
        uint32_t mask=plane_lt(pp,anchor-5),low=(uint32_t(1)<<sh)-1;
        int32_t residual=0;
        while(mask){
            int i=first32(mask);mask&=mask-1;
            Term t=product(a[i],b[i]);int pos=t.exp+12;
            uint32_t z=((t.sig>>17)<<pos)&low;
            residual+=t.neg?-int32_t(z):int32_t(z);
        }
        int64_t x=adaptive_restore(raw,factor)-residual;
        sum=x<0?-int64_t(uint64_t(-x)>>sh):int64_t(uint64_t(x)>>sh);
    }
#ifdef __CUDA_ARCH__
    return finish_normal(sum+aligned(ct,anchor),anchor);
#else
    return finish_window(sum+aligned(ct,anchor),anchor);
#endif
}
HD inline uint16_t scaled_half_bits(int x){
    if(!x)return 0;
    uint32_t mag=uint32_t(x<0?-x:x);if(mag>65504)return 0;
    int e=bits(mag)-1;
    uint32_t sig=e>10?mag>>(e-10):mag<<(10-e);
    return uint16_t((x<0?0x8000u:0u)|((e+15)<<10)|(sig&1023u));
}
HD inline void factor_limbs(int x,int& l,int& h){
    int v=x<0?-x:x;int z=((v+256)&511)-256;
    l=x<0?-z:z;h=(x<0?-(v-z):v-z)/512;
}
// Tile maximum arrays share identical classification between all warp lanes.
// Compact per-group metadata is reused by all output lanes.
template<int R> __global__ void factor_tile_max(const GroupMeta* meta,int* out,int rows,int ng){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=rows/R*ng)return;
    int r=(id/ng)*R,s=id%ng,ma=0;
#pragma unroll
    for(int i=0;i<R;++i){int v=meta[size_t(r+i)*ng+s].mag;ma=ma>v?ma:v;}
    out[id]=ma;
}
__global__ void factor_pack_kernel(const uint8_t* in,const GroupMeta* meta,
 uint32_t* compact,uint16_t* half,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=size)return;
    GroupMeta g=meta[i/32];
    if((i&31)==0)compact[i/32]=compact_meta(g);
    int x=fixed_fp8(in[i])/int(1u<<g.shift),l,h;factor_limbs(x,l,h);
    half[i]=scaled_half_bits(l);half[size+i]=scaled_half_bits(h);
    half[2*size+i]=scaled_half_bits(l+h);half[3*size+i]=scaled_half_bits(x);
}
// Asymmetric INT8 modes: 1x1, 1x2, 1x3 or transpose. If neither operand
// fits one signed byte, use radix64 Karatsuba (3 or 6 products).
HD inline int asym_count(int a,int b){
    if(a<=127&&b<=127)return 1;
    if(a<=127||b<=127){int v=a>b?a:b;return v<=4095?2:3;}
    return a<=4095&&b<=4095?3:6;
}
HD inline int half_mode(int a,int b,int wide){
    // Each K16 half accumulated independently. Conservative <=2^23
    // absolute sum; relaxed <=2^24. Exact binary16 operands required.
    if(a<=65504&&b<=65504&&int64_t(a)*b<=(wide?1048576:524288))return 0;
    if(a<=1024)return 1;
    if(b<=1024)return 2;
    return 3;
}
static bool check_factor(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,
 const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    auto ap=host_planes(a),bp=host_planes(b);int ng=k/32;
    std::vector<GroupMeta> am(ap.size()),bm(bp.size());
    size_t bad=0;uint64_t classes[7]={},hm[4]={},hr[4]={},fac=0,groups=0;
    for(size_t i=0;i<am.size();++i)am[i]=meta_cpu(a.data()+32*i);
    for(size_t i=0;i<bm.size();++i)bm[i]=meta_cpu(b.data()+32*i);
    for(int s=0;s<ng;++s)for(int r=0;r<m;r+=16)for(int c=0;c<n;c+=8){
        int aa=0,bb=0;
        for(int i=0;i<16;++i)aa=std::max(aa,am[size_t(r+i)*ng+s].mag);
        for(int i=0;i<8;++i)bb=std::max(bb,bm[size_t(c+i)*ng+s].mag);
        ++classes[asym_count(aa,bb)];++hm[half_mode(aa,bb,0)];++hr[half_mode(aa,bb,1)];
    }
    for(int r=0;r<m;++r)for(int c=0;c<n;++c){
        uint32_t prev=0;
        for(int s=0;s<ng;++s){
            size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
            auto aa=expand_meta(compact_meta(am[ai])),bb=expand_meta(compact_meta(bm[bi]));
            const uint8_t* ar=a.data()+32*ai;const uint8_t* br=b.data()+32*bi;
            int64_t raw=0,check=0;
            for(int i=0;i<32;++i){
                int x=fixed_fp8(ar[i])/int(1u<<aa.shift),y=fixed_fp8(br[i])/int(1u<<bb.shift);
                int l,h,u,v;factor_limbs(x,l,h);factor_limbs(y,u,v);
                raw+=int64_t(x)*y;
                check+=int64_t(l)*u*(1-512)+int64_t(h)*v*(262144-512)+int64_t(l+h)*(u+v)*512;
            }
            if(raw!=check)++bad;
            Term ct=carry(prev);int top=plane_max(add_planes(ap[ai],bp[bi]));
            int anchor=ct.sig?std::max(ct.exp,top):top;
            fac+=aa.shift+bb.shift>=anchor-7;++groups;
            prev=factored_replay(ar,br,ap[ai],bp[bi],aa,bb,prev,raw);
        }
        bad+=((prev&0x7fffffffu)?prev:0u)!=ref[size_t(r)*n+c];
    }
    std::printf("[FACTOR_GATE] shape=%s bad=%zu groups=%llu factor_no_residue_pct=%.5f tile_mma1=%llu tile_mma2=%llu tile_mma3=%llu tile_mma6=%llu half_direct=%llu half_left=%llu half_right=%llu half_split=%llu half_relaxed_direct=%llu %s\n",
      shape,bad,(unsigned long long)groups,100.0*fac/groups,(unsigned long long)classes[1],(unsigned long long)classes[2],(unsigned long long)classes[3],(unsigned long long)classes[6],
      (unsigned long long)hm[0],(unsigned long long)hm[1],(unsigned long long)hm[2],(unsigned long long)hm[3],(unsigned long long)hr[0],bad?"FAIL":"PASS");
    return !bad;
}
__device__ __forceinline__ uint32_t factor_load4(const uint8_t* p){return *reinterpret_cast<const uint32_t*>(p);}
__device__ __forceinline__ void asym_mma(const uint8_t* ad,const uint8_t* bd,int m,int n,int k,int r,int c,int s,int lane,int pa,int pb,int32_t* d){
    int g=lane>>2,t=lane&3;
    const uint8_t* ar=ad+(size_t(pa)*m+r+g)*k+s+4*t;
    const uint8_t* br=bd+(size_t(pb)*n+c+g)*k+s+4*t;
    uint32_t a0=factor_load4(ar),a1=factor_load4(ar+8*k),a2=factor_load4(ar+16),a3=factor_load4(ar+8*k+16);
    uint32_t b0=factor_load4(br),b1=factor_load4(br+16);
    d[0]=d[1]=d[2]=d[3]=0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void accumulate_asym(const uint8_t* ad,const uint8_t* bd,int m,int n,int k,int r,int c,int s,int lane,int ma,int mb,int64_t* raw){
    int32_t d[4];
    if(ma<=127||mb<=127){
        bool left=ma<=127;int other=left?mb:ma;
        int lim=other<=127?1:other<=4095?2:3;
        for(int j=0;j<lim;++j){
            int pl=other<=127?6:j;
            asym_mma(ad,bd,m,n,k,r,c,s,lane,left?6:pl,left?pl:6,d);
            int64_t w=int64_t(1)<<(6*j);
#pragma unroll
            for(int q=0;q<4;++q)raw[q]+=int64_t(d[q])*w;
        }
    }else if(ma<=4095&&mb<=4095){
#pragma unroll
        for(int j=0;j<3;++j){
            int pl=j==2?3:j,w=j==0?1-64:j==1?4096-64:64;
            asym_mma(ad,bd,m,n,k,r,c,s,lane,pl,pl,d);
#pragma unroll
            for(int q=0;q<4;++q)raw[q]+=int64_t(d[q])*w;
        }
    }else{
#pragma unroll
        for(int j=0;j<6;++j){
            asym_mma(ad,bd,m,n,k,r,c,s,lane,j,j,d);
            int64_t w=weight6(j);
#pragma unroll
            for(int q=0;q<4;++q)raw[q]+=int64_t(d[q])*w;
        }
    }
}
template<int WARPS,bool OLD_REPLAY,bool WARP_MAX> __global__ void asym_int8_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const ExpPlanes* ap,const ExpPlanes* bp,const uint32_t* am,const uint32_t* bm,
 const int* at,const int* bt,uint32_t* out,int m,int n,int k){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*WARPS+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=tile/(n/8)*16,c=tile%(n/8)*8,ng=k/32;uint32_t prev[4]={};
    for(int s=0;s<ng;++s){
        int ma,mb;
        if constexpr(WARP_MAX){
            int x=int(am[size_t(r+g)*ng+s]&0x3ffffu),y=int(am[size_t(r+g+8)*ng+s]&0x3ffffu);
            ma=__reduce_max_sync(0xffffffffu,x>y?x:y);
            mb=__reduce_max_sync(0xffffffffu,int(bm[size_t(c+g)*ng+s]&0x3ffffu));
        }else{ma=__ldg(at+size_t(r/16)*ng+s);mb=__ldg(bt+size_t(c/8)*ng+s);}
        int64_t raw[4]={};accumulate_asym(ad,bd,m,n,k,r,c,s*32,lane,ma,mb,raw);
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
            size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
            GroupMeta aa=expand_meta(__ldg(am+ai)),bb=expand_meta(__ldg(bm+bi));
            if constexpr(OLD_REPLAY)prev[q]=bounds_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],aa,bb,prev[q],adaptive_restore(raw[q],aa.shift+bb.shift));
            else prev[q]=factored_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],aa,bb,prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+c+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}
// Independent K16 accumulations prevent carry-in loss across the two MMA
// operations. Hardware candidate: the numerical gate is still required.
__device__ __forceinline__ void factor_half_dot(const uint16_t* ad,const uint16_t* bd,int m,int n,int k,int r,int c,int s,int lane,int pa,int pb,int64_t w,int64_t* raw){
    int g=lane>>2,t=lane&3;
    const uint16_t* ar=ad+(size_t(pa)*m+r+g)*k;
    const uint16_t* br=bd+(size_t(pb)*n+c+g)*k;
    float x[4]={},y[4]={};
    mma_half(x,ar,ar+8*k,br,s+2*t);mma_half(y,ar,ar+8*k,br,s+16+2*t);
#pragma unroll
    for(int q=0;q<4;++q)raw[q]+=int64_t(__float2int_rz(x[q])+__float2int_rz(y[q]))*w;
}
template<int WARPS,int WIDE,bool ADAPT> __global__ void factor_half_kernel(
 const uint8_t* a,const uint8_t* b,const uint16_t* ad,const uint16_t* bd,
 const ExpPlanes* ap,const ExpPlanes* bp,const uint32_t* am,const uint32_t* bm,
 const int* at,const int* bt,uint32_t* out,int m,int n,int k){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*WARPS+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=tile/(n/8)*16,c=tile%(n/8)*8,ng=k/32;uint32_t prev[4]={};
    for(int s=0;s<ng;++s){
        int ma=__ldg(at+size_t(r/16)*ng+s),mb=__ldg(bt+size_t(c/8)*ng+s);
        int mode=ADAPT?half_mode(ma,mb,WIDE):3;int64_t raw[4]={};
        if(mode==0)factor_half_dot(ad,bd,m,n,k,r,c,s*32,lane,3,3,1,raw);
        else if(mode==1||mode==2){
            bool left=mode==1;
            factor_half_dot(ad,bd,m,n,k,r,c,s*32,lane,left?3:0,left?0:3,1,raw);
            factor_half_dot(ad,bd,m,n,k,r,c,s*32,lane,left?3:1,left?1:3,512,raw);
        }else{
#pragma unroll
            for(int j=0;j<3;++j)factor_half_dot(ad,bd,m,n,k,r,c,s*32,lane,j,j,j==0?1-512:j==1?262144-512:512,raw);
        }
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
            size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
            GroupMeta aa=expand_meta(__ldg(am+ai)),bb=expand_meta(__ldg(bm+bi));
            prev[q]=factored_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],aa,bb,prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+c+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}
// CUDA Core integer dot product instruction: independent implementation,
// no Tensor Core, same factored replay. DP4A computes four signed byte products.
__device__ __forceinline__ int dp4_group(const uint8_t* a,const uint8_t* b){
    int v=0;
#pragma unroll
    for(int i=0;i<32;i+=4)v=__dp4a(int(factor_load4(a+i)),int(factor_load4(b+i)),v);
    return v;
}
template<int TB,bool AUTO> __global__ void factor_dp4a_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const ExpPlanes* ap,const ExpPlanes* bp,const uint32_t* am,const uint32_t* bm,
 uint32_t* out,int m,int n,int k){
    int id=blockIdx.x*TB+threadIdx.x;if(id>=m*n)return;
    int r=id/n,c=id%n,ng=k/32;uint32_t prev=0;
    for(int s=0;s<ng;++s){
        size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
        GroupMeta aa=expand_meta(__ldg(am+ai)),bb=expand_meta(__ldg(bm+bi));
        int64_t raw=0;const uint8_t* ar=ad+32*ai;const uint8_t* br=bd+32*bi;
        if(AUTO&&(aa.mag<=127||bb.mag<=127)){
            bool left=aa.mag<=127;int other=left?bb.mag:aa.mag;
            int lim=other<=127?1:other<=4095?2:3;
            for(int j=0;j<lim;++j){
                int pl=other<=127?6:j;
                raw+=int64_t(dp4_group(ar+size_t(left?6:pl)*m*k,br+size_t(left?pl:6)*n*k))*(int64_t(1)<<(6*j));
            }
        }else if(AUTO&&aa.mag<=4095&&bb.mag<=4095){
#pragma unroll
            for(int j=0;j<3;++j){
                int pl=j==2?3:j,w=j==0?1-64:j==1?4096-64:64;
                raw+=int64_t(dp4_group(ar+size_t(pl)*m*k,br+size_t(pl)*n*k))*w;
            }
        }else{
#pragma unroll
            for(int j=0;j<6;++j)raw+=int64_t(dp4_group(ar+size_t(j)*m*k,br+size_t(j)*n*k))*weight6(j);
        }
        prev=factored_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],aa,bb,prev,raw);
    }
    out[id]=(prev&0x7fffffffu)?prev:0;
}
