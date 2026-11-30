// SPDX-License-Identifier: ISC
// Alpha 0.8: bit-sliced exponent algebra, sparse exact residuals,
// and independent tensor/raw and replay stages. Finite E4M3, K<=4096.
struct ExpPlanes { uint32_t b[4],nz; };
struct ProductPlanes { uint32_t b[5],nz; };
HD inline ExpPlanes make_planes(const uint8_t* x){
    ExpPlanes p{};
    for(int i=0;i<32;++i){
        unsigned e=(x[i]>>3)&15,m=(x[i]&7)+(e?8:0);
        if(!m)continue;
        e=e?e:1;uint32_t mask=uint32_t(1)<<i;
        p.nz|=mask;
        for(int j=0;j<4;++j)if(e&(1u<<j))p.b[j]|=mask;
    }
    return p;
}
// 32 independent four-bit additions, in five bitplanes. Each bit position
// describes one original product; zeros are excluded from anchor/residue masks.
HD inline ProductPlanes add_planes(const ExpPlanes& a,const ExpPlanes& b){
    ProductPlanes p{};p.nz=a.nz&b.nz;uint32_t c=0;
    for(int j=0;j<4;++j){
        uint32_t x=a.b[j],y=b.b[j],xy=x^y;
        p.b[j]=xy^c;c=(x&y)|(xy&c);
    }
    p.b[4]=c;return p;
}
HD inline int plane_max(const ProductPlanes& p){
    uint32_t active=p.nz;int x=0;
    if(!active)return -139;
    for(int j=4;j>=0;--j){
        uint32_t z=active&p.b[j];
        if(z){active=z;x|=1<<j;}
    }
    return x-14;
}
HD inline uint32_t plane_lt(const ProductPlanes& p,int bound){
    if(bound<=2)return 0;
    if(bound>30)return p.nz;
    uint32_t eq=p.nz,lt=0;
    for(int j=4;j>=0;--j){
        if(bound&(1<<j)){lt|=eq&~p.b[j];eq&=p.b[j];}
        else eq&=~p.b[j];
    }
    return lt;
}
HD inline int pop32(uint32_t x){
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    int n=0;while(x){x&=x-1;++n;}return n;
#endif
}
HD inline int first32(uint32_t x){
#ifdef __CUDA_ARCH__
    return __ffs(x)-1;
#else
    int n=0;while(!(x&1)){x>>=1;++n;}return n;
#endif
}
HD inline uint32_t plane_replay(const uint8_t* a,const uint8_t* b,
    const ExpPlanes& ap,const ExpPlanes& bp,uint32_t prev,int64_t raw,
    uint64_t* candidates=nullptr,uint64_t* groups=nullptr,uint64_t* zero_corr=nullptr){
    ProductPlanes pp=add_planes(ap,bp);
    Term ct=carry(prev);
    int anchor=plane_max(pp);
    if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
    if(anchor==-139){if(groups)++*groups;if(zero_corr)++*zero_corr;return 0;}
    int sh=anchor-7;int64_t sum=0;
    // raw uses 2^-18 units. A product at exponent e has a mantissa
    // multiplied by 2^(e+12) in those units. Only e<anchor-19 can lose
    // bits: equivalently, unbiassed operand exponent sum < anchor-5.
    uint32_t mask=sh>0?plane_lt(pp,anchor-5):0;
    if(groups)++*groups;
    if(candidates)*candidates+=pop32(mask);
    if(zero_corr&&mask==0)++*zero_corr;
    if(sh>0){
        uint32_t low=(uint32_t(1)<<sh)-1;
        int32_t res=0;
        while(mask){
            int i=first32(mask);mask&=mask-1;
            Term t=product(a[i],b[i]);int pos=t.exp+12;
            uint32_t r=((t.sig>>17)<<pos)&low;
            res+=t.neg?-int32_t(r):int32_t(r);
        }
        int64_t x=raw-res;
        sum=x<0?-int64_t(uint64_t(-x)>>sh):int64_t(uint64_t(x)>>sh);
    }else sum=raw*int64_t(uint64_t(1)<<(-sh));
    return finish_window(sum+aligned(ct,anchor),anchor);
}
static std::vector<ExpPlanes> host_planes(const std::vector<uint8_t>& x){
    std::vector<ExpPlanes> p(x.size()/32);
    for(size_t i=0;i<p.size();++i)p[i]=make_planes(x.data()+32*i);
    return p;
}
struct PlaneCheck { uint64_t groups=0,candidates=0,zero_corr=0;size_t bad=0; };
static PlaneCheck check_planes(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,
    const std::vector<uint32_t>& ref,int m,int n,int k){
    auto ap=host_planes(a),bp=host_planes(b);PlaneCheck q;
    int ng=k/32;
    for(int r=0;r<m;++r)for(int c=0;c<n;++c){
        uint32_t prev=0;
        for(int s=0;s<ng;++s){
            const uint8_t* ar=a.data()+size_t(r)*k+s*32;
            const uint8_t* br=b.data()+size_t(c)*k+s*32;
            int64_t raw=0;
            for(int i=0;i<32;++i)raw+=int64_t(fixed_fp8(ar[i]))*fixed_fp8(br[i]);
            prev=plane_replay(ar,br,ap[size_t(r)*ng+s],bp[size_t(c)*ng+s],prev,raw,&q.candidates,&q.groups,&q.zero_corr);
        }
        q.bad+=((prev&0x7fffffffu)?prev:0u)!=ref[size_t(r)*n+c];
    }
    return q;
}
// Warp ballot packs the entire row group in parallel. One warp per 32 bytes.
__global__ void encode_planes_kernel(const uint8_t* a,ExpPlanes* p,int groups){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=groups)return;
    uint8_t x=a[id*32+lane];int e=(x>>3)&15,m=(x&7)+(e?8:0);
    e=e?e:1;ExpPlanes q{};
    q.nz=__ballot_sync(0xffffffffu,m!=0);
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,m&&(e&(1<<j)));
    if(!lane)p[id]=q;
}
__device__ __forceinline__ uint16_t int_half_device(int x){
    if(!x)return 0;
    uint32_t mag=uint32_t(x<0?-x:x);int e=31-__clz(mag);
    return uint16_t((x<0?0x8000u:0u)|((e+15)<<10)|((mag<<(10-e))&1023u));
}
__global__ void encode_half512_kernel(const uint8_t* a,uint16_t* h,int size){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=size)return;
    int l,u;limbs512(a[i],l,u);
    h[i]=int_half_device(l);h[size+i]=int_half_device(u);h[2*size+i]=int_half_device(l+u);
}
// An aligned table indexed by (anchor, |a|, |b|) trades cache footprint
// for removal of per-product decode and shift. Signed table folds sign too.
// Valid anchor from a nonzero product is >=-12; for finite E4M3, K<=4096
// the largest carry exponent is <31. Empty product groups preserve carry.
static constexpr int AL_MIN=-12,AL_MAX=31,AL_COUNT=AL_MAX-AL_MIN+1;
static std::vector<uint32_t> aligned_table(bool sign){
    int n=sign?256:128;std::vector<uint32_t> v(size_t(AL_COUNT)*n*n);
    for(int e=AL_MIN;e<=AL_MAX;++e)for(int i=0;i<n;++i)for(int j=0;j<n;++j){
        Term t=product(uint8_t(i),uint8_t(j));
        // Entries above anchor are unreachable; avoid negative shifts.
        int64_t x=t.sig&&t.exp<=e?aligned(t,e):0;
        v[(size_t(e-AL_MIN)*n+i)*n+j]=uint32_t(x);
    }
    return v;
}
template<int S,bool TABLE,bool SIGNED> __global__ void plane_direct_kernel(
    const uint8_t* a,const uint8_t* b,const ExpPlanes* ap,const ExpPlanes* bp,
    const uint16_t* packed,const uint32_t* aligned_tab,uint32_t* out,int m,int n,int k){
    constexpr int PER=32/S;int lane=threadIdx.x&(S-1);
    int id=(blockIdx.x*blockDim.x+threadIdx.x)/S;
    bool valid=id<m*n;int row=valid?id/n:0,col=valid?id%n:0,ng=k/32;
    const uint8_t* ar=a+size_t(row)*k;const uint8_t* br=b+size_t(col)*k;
    uint32_t prev=0;
    for(int s=0;s<ng;++s){
        int top=-139;
        if(!lane)top=plane_max(add_planes(ap[size_t(row)*ng+s],bp[size_t(col)*ng+s]));
        top=__shfl_sync(0xffffffffu,top,0,S);
        // Uniform within each subgroup. No warp shuffles inside this branch
        // until convergence: compute zero contribution for product-empty groups.
        Term ct=carry(prev);int anchor=ct.sig&&ct.exp>top?ct.exp:top;
        bool nonempty=top!=-139;
        int safe=anchor<AL_MIN?AL_MIN:anchor>AL_MAX?AL_MAX:anchor;
        int32_t sum=lane==0?aligned_i32(ct,anchor):0;
#pragma unroll
        for(int j=0;j<PER/4;++j){
            int off=s*32+lane*PER+4*j;
            uint32_t x=*reinterpret_cast<const uint32_t*>(ar+off),y=*reinterpret_cast<const uint32_t*>(br+off);
#pragma unroll
            for(int u=0;u<4;++u){
                uint8_t ax=uint8_t(x>>(8*u)),by=uint8_t(y>>(8*u));
                if constexpr(TABLE){
                    if constexpr(SIGNED){
                        int idx=(safe-AL_MIN)*65536+int(ax)*256+by;
                        sum+=int32_t(__ldg(aligned_tab+idx));
                    }else{
                        int idx=(safe-AL_MIN)*16384+int(ax&127)*128+(by&127);
                        int32_t v=int32_t(__ldg(aligned_tab+idx));sum+=((ax^by)&128)?-v:v;
                    }
                }else{
                    uint32_t q=uint32_t(__ldg(packed+int(ax&127)*128+(by&127)))|unsigned((ax^by)>>7);
                    int d=anchor+13-int(q>>9);d=d<0?0:d;
                    int32_t v=int32_t(shift_clamp(pack_mag(q),d));sum+=(q&1)?-v:v;
                }
            }
        }
#pragma unroll
        for(int d=S/2;d>1;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d,S);
        int32_t other=__shfl_xor_sync(0xffffffffu,sum,1,S);
        uint32_t next=finish_pair32(sum,other,anchor+13);
        prev=nonempty?next:prev;
    }
    if(valid&&!lane)out[id]=(prev&0x7fffffffu)?prev:0;
}
// Split K32 raw products from sequential carry replay. Each raw output
// uses six FP16 MMA instructions for three integer-valued dot products.
// Group-major layout makes writes and later replay loads coalesced.
__global__ void plane_raw512_kernel(const uint16_t* ad,const uint16_t* bd,
    int64_t* raw,int m,int n,int k){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,ng=k/32;
    int tile=blockIdx.x*4+threadIdx.x/32,nt=(m/16)*(n/8);
    int s=tile/nt;tile%=nt;if(s>=ng)return;
    int r=(tile/(n/8))*16,col=(tile%(n/8))*8;
    int64_t v[4]={};
#pragma unroll
    for(int j=0;j<3;++j){
        const uint16_t* ar=ad+(size_t(j)*m+r+g)*k;
        const uint16_t* br=bd+(size_t(j)*n+col+g)*k;
        float z[4]={};
        mma_half(z,ar,ar+8*k,br,s*32+2*t);
        mma_half(z,ar,ar+8*k,br,s*32+16+2*t);
        const int w=j==0?1-512:j==1?262144-512:512;
#pragma unroll
        for(int q=0;q<4;++q)v[q]+=int64_t(__float2int_rz(z[q]))*w;
    }
    size_t base=(size_t(s)*m+r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)raw[base+(q>=2?8*n:0)+(q&1)]=v[q];
}
__global__ void plane_replay_kernel(const uint8_t* a,const uint8_t* b,
    const ExpPlanes* ap,const ExpPlanes* bp,const int64_t* raw,uint32_t* out,int m,int n,int k){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=m*n)return;
    int row=id/n,col=id%n,ng=k/32;uint32_t prev=0;
    for(int s=0;s<ng;++s){
        prev=plane_replay(a+size_t(row)*k+s*32,b+size_t(col)*k+s*32,
             ap[size_t(row)*ng+s],bp[size_t(col)*ng+s],prev,raw[size_t(s)*m*n+id]);
    }
    out[id]=(prev&0x7fffffffu)?prev:0;
}
// Independent scalar raw-dot check for the staged producer; compare all
// groups for small cases and deterministic samples for larger matrices.
__global__ void check_raw512_kernel(const uint8_t* a,const uint8_t* b,
    const int64_t* raw,uint32_t* bad,int m,int n,int k,int checks,int step){
    int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=checks)return;
    size_t idx=size_t(j)*step;
    int s=int(idx/(size_t(m)*n)),id=int(idx%(size_t(m)*n)),row=id/n,col=id%n;
    int64_t ref=0;
    for(int i=0;i<32;++i)ref+=int64_t(fixed_fp8(a[size_t(row)*k+s*32+i]))*fixed_fp8(b[size_t(col)*k+s*32+i]);
    if(ref!=raw[idx])atomicAdd(bad,1u);
}

__global__ void plane_half512_kernel(const uint8_t* a,const uint8_t* b,const uint16_t* ad,const uint16_t* bd,
                                const ExpPlanes* ap,const ExpPlanes* bp,uint32_t* out,int m,int n,int k,int stride){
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
            prev[q]=plane_replay(a+size_t(row)*stride+s,b+size_t(c)*stride+s,ap[size_t(row)*(k/32)+s/32],bp[size_t(c)*(k/32)+s/32],prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}


__global__ void plane_int8_kernel(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
                                  const ExpPlanes* ap,const ExpPlanes* bp,uint32_t* out,int m,int n,int k,int stride){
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
            prev[q]=plane_replay(a+size_t(row)*stride+s,b+size_t(c)*stride+s,ap[size_t(row)*(k/32)+s/32],bp[size_t(c)*(k/32)+s/32],prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}



