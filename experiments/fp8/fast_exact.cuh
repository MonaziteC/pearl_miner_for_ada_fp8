// SPDX-License-Identifier: ISC
// Alpha 0.6: exact fast paths. Included after the original 0.5 kernels.
// No approximation, input modification, or change of the B200 anchor rule.

// A finite E4M3 zero-carry dot cannot produce a nonzero subnormal FP32:
// products are multiples of 2^-18 and every later truncation preserves that
// lattice or coarsens it. For the tested K<=4096, no FP32 overflow is possible.
__device__ __forceinline__ uint32_t finish_normal(int64_t sum,int anchor){
    if(!sum)return 0;
    uint32_t sign=sum<0?0x80000000u:0u;
    uint32_t mag=uint32_t(sum<0?-sum:sum);
    if(!mag)return sign;
    int w=32-__clz(mag),e=anchor+w-26;
    // 26-bit truncation followed by 24-bit truncation is equivalent to
    // directly normalizing to 24 bits (no subnormals in this domain).
    mag=w>24?mag>>(w-24):mag<<(24-w);
    return sign|(uint32_t(e+127)<<23)|(mag&0x7fffffu);
}

// A 16-product half-group plus the entire FP32 carry fits signed 32-bit,
// even using a deliberately conservative 225 mantissa-product bound:
// 16*(225<<19)+(0xffffff<<2) = 1954545660 < INT32_MAX.
// Use signed 32-bit reductions until the final merge; widen only once.
// The full group magnitude is <2^32.
__device__ __forceinline__ int32_t aligned_i32(Term t,int anchor){
    int d=anchor-t.exp;
    uint32_t v=(!t.sig||d>=32)?0u:(t.sig<<2)>>d;
    return t.neg?-int32_t(v):int32_t(v);
}

static std::vector<uint16_t> make_prod_lut(){
    std::vector<uint16_t> v(128*128);
    for(int a=0;a<128;++a)for(int b=0;b<128;++b){
        Term t=product(uint8_t(a),uint8_t(b));
        v[a*128+b]=t.sig?uint16_t(((t.exp+14)<<8)|(t.sig>>17)):0;
    }
    return v;
}
template<bool LUT> __device__ __forceinline__ Term fast_product(uint8_t a,uint8_t b,const uint16_t* table){
    if constexpr(LUT){
        uint16_t v=__ldg(table+(a&127u)*128+(b&127u));
        return {uint32_t(v&255u)<<17,int(v>>8)-14,bool((a^b)&128)};
    }else{
        return product(a,b);
    }
}

// Vector-load contiguous K segments. Optional CTA tiling stages all operand
// rows once (for K up to 4096, shared bytes <=48 KiB for the 4x8 tile).
template<int S,int TB,bool LUT,bool TILE> __global__ void fast_exact_kernel(
    const uint8_t* a,const uint8_t* b,const uint16_t* table,uint32_t* out,int m,int n,int k,int stride){
    constexpr int R=4,C=TB/S/R,PER=32/S;
    int lane=threadIdx.x&(S-1),group=threadIdx.x/S;
    int id=(blockIdx.x*TB+threadIdx.x)/S;
    int row=id/n,col=id%n;
    extern __shared__ __align__(16) uint8_t sh[];
    if constexpr(TILE){
        int tile_cols=(n+C-1)/C,br=blockIdx.x/tile_cols*R,bc=blockIdx.x%tile_cols*C;
        row=br+group/C;col=bc+group%C;
        for(int i=threadIdx.x;i<(R+C)*k/4;i+=TB){
            int rr=i/(k/4),off=i%(k/4)*4;
            bool is_a=rr<R;
            int idx=is_a?br+rr:bc+rr-R;
            const uint8_t* base=is_a?a:b;
            uint32_t x=idx<(is_a?m:n)?reinterpret_cast<const uint32_t*>(base+size_t(idx)*stride+off)[0]:0u;
            reinterpret_cast<uint32_t*>(sh)[i]=x;
        }
        __syncthreads();
    }
    bool valid=row<m&&col<n;
    const uint8_t* ar=TILE?sh+size_t(group/C)*k:a+size_t(valid?row:0)*stride;
    const uint8_t* br=TILE?sh+size_t(R+group%C)*k:b+size_t(valid?col:0)*stride;
    uint32_t prev=0;
    for(int s=0;s<k;s+=32){
        Term c=carry(prev),v[PER];
        int anchor=c.sig?c.exp:-139;
#pragma unroll
        for(int j=0;j<PER/4;++j){
            int off=s+lane*PER+4*j;
            uint32_t x=*reinterpret_cast<const uint32_t*>(ar+off),y=*reinterpret_cast<const uint32_t*>(br+off);
#pragma unroll
            for(int u=0;u<4;++u){
                Term q=fast_product<LUT>(uint8_t(x>>(8*u)),uint8_t(y>>(8*u)),table);
                v[4*j+u]=q;
                if(q.sig&&q.exp>anchor)anchor=q.exp;
            }
        }
#pragma unroll
        for(int d=S/2;d;d>>=1){
            int x=__shfl_xor_sync(0xffffffffu,anchor,d,S);
            anchor=anchor>x?anchor:x;
        }
        int32_t sum=lane==0?aligned_i32(c,anchor):0;
#pragma unroll
        for(int j=0;j<PER;++j)sum+=aligned_i32(v[j],anchor);
#pragma unroll
        for(int d=S/2;d>1;d>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,d,S);
        int32_t other=__shfl_xor_sync(0xffffffffu,sum,1,S);
        prev=finish_normal(int64_t(sum)+int64_t(other),anchor);
    }
    if(valid&&!lane)out[size_t(row)*n+col]=prev;
}

// Fast exact residue correction: variable 64-bit integer division is avoided.
// The dividend is divisible by 2^sh after subtracting all signed residues.
// For the tested domain the residual accumulator fits int32.
HD inline uint32_t replay_raw_fast(const uint8_t* a,const uint8_t* b,uint32_t prev,int64_t raw){
    Term c=carry(prev);
    int anchor=c.sig?c.exp:-139;
    for(int i=0;i<32;++i){Term t=product(a[i],b[i]);if(t.sig&&t.exp>anchor)anchor=t.exp;}
    if(anchor==-139)return 0;
    int sh=anchor-7;
    int64_t sum;
    if(sh>0){
        uint32_t mask=(uint32_t(1)<<sh)-1;
        int32_t residues=0;
        for(int i=0;i<32;++i){
            Term t=product(a[i],b[i]);int pos=t.exp+12;
            if(t.sig&&pos<sh){
                int32_t v=int32_t(((t.sig>>17)<<pos)&mask);
                residues+=t.neg?-v:v;
            }
        }
        int64_t x=raw-residues;
        sum=x<0?-int64_t(uint64_t(-x)>>sh):int64_t(uint64_t(x)>>sh);
    }else sum=raw*int64_t(uint64_t(1)<<(-sh));
    return finish_window(sum+aligned(c,anchor),anchor);
}
HD inline uint32_t fast_raw_cpu(const uint8_t* a,const uint8_t* b,int k){
    uint32_t prev=0;
    for(int s=0;s<k;s+=32){
        int64_t raw=0;
        for(int i=0;i<32;++i)raw+=int64_t(fixed_fp8(a[s+i]))*fixed_fp8(b[s+i]);
        prev=replay_raw_fast(a+s,b+s,prev,raw);
    }
    return (prev&0x7fffffffu)?prev:0u;
}

// Balanced radix-512 split into two signed integer limbs, each exactly
// representable as FP16. Karatsuba uses three dot products instead of nine
// INT8 products. |lo|<=256, |hi|<=448, |lo+hi|<=704,
// so the mathematical integer sum magnitude is <2^24 for 32 terms.
// Hardware exactness still must be tested, NOT assumed.
HD inline void limbs512(uint8_t x,int& lo,int& hi){
    int v=fixed_fp8(x),mag=v<0?-v:v;
    int l=((mag+256)&511)-256,h=(mag-l)/512;
    lo=v<0?-l:l;hi=v<0?-h:h;
}
static uint16_t half_integer(int x){
    if(!x)return 0;
    unsigned s=x<0?0x8000u:0u,mag=unsigned(x<0?-x:x);
    int e=bits(mag)-1;
    return uint16_t(s|((e+15)<<10)|((mag<<(10-e))&1023u));
}
static std::vector<uint16_t> half512(const std::vector<uint8_t>& in){
    std::vector<uint16_t> out(3*in.size());
    for(size_t i=0;i<in.size();++i){
        int l,h;limbs512(in[i],l,h);
        out[i]=half_integer(l);out[in.size()+i]=half_integer(h);out[2*in.size()+i]=half_integer(l+h);
    }
    return out;
}
static bool check512(){
    for(int i=0;i<256;++i)if((i&127)!=127)for(int j=0;j<256;++j)if((j&127)!=127){
        int a,b,c,d;limbs512(uint8_t(i),a,b);limbs512(uint8_t(j),c,d);
        int64_t p=int64_t(a)*c,q=int64_t(b)*d,r=int64_t(a+b)*(c+d);
        if((1-512)*p+(262144-512)*q+512*r!=int64_t(fixed_fp8(uint8_t(i)))*fixed_fp8(uint8_t(j)))return false;
    }
    return true;
}
__global__ void half512_kernel(const uint8_t* a,const uint8_t* b,const uint16_t* ad,const uint16_t* bd,
                                uint32_t* out,int m,int n,int k,int stride){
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
            prev[q]=replay_raw_fast(a+size_t(row)*stride+s,b+size_t(c)*stride+s,prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}

// Stronger native diagnostic: four warps per CTA, each reusing two A and B
// fragments to produce 32x16 outputs instead of the original 16x8.
__global__ void native_tiled_kernel(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=(m/32)*(n/16))return;
    int r=tile/(n/16)*32,col=tile%(n/16)*16;
    float acc[2][2][4]={};
    for(int s=0;s<k;s+=32){
        uint32_t af[2][4],bf[2][2];
#pragma unroll
        for(int i=0;i<2;++i){
            const uint8_t* ar=a+size_t(r+16*i+g)*stride+s+4*t;
            af[i][0]=load4(ar);af[i][1]=load4(ar+8*stride);af[i][2]=load4(ar+16);af[i][3]=load4(ar+8*stride+16);
            const uint8_t* br=b+size_t(col+8*i+g)*stride+s+4*t;
            bf[i][0]=load4(br);bf[i][1]=load4(br+16);
        }
#pragma unroll
        for(int i=0;i<2;++i){
#pragma unroll
            for(int j=0;j<2;++j){
                float* c=acc[i][j];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(af[i][0]),"r"(af[i][1]),"r"(af[i][2]),"r"(af[i][3]),"r"(bf[j][0]),"r"(bf[j][1]));
            }
        }
    }
#pragma unroll
    for(int i=0;i<2;++i){
#pragma unroll
        for(int j=0;j<2;++j){
            int z=(r+16*i+g)*n+col+8*j+2*t;
            out[z]=__float_as_uint(acc[i][j][0]);out[z+1]=__float_as_uint(acc[i][j][1]);
            out[z+8*n]=__float_as_uint(acc[i][j][2]);out[z+8*n+1]=__float_as_uint(acc[i][j][3]);
        }
    }
}

__global__ void int8_fast9_kernel(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
                                  uint32_t* out,int m,int n,int k,int stride){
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
            prev[q]=replay_raw_fast(a+size_t(row)*stride+s,b+size_t(c)*stride+s,prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}



__global__ void int8_fast6_kernel(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
                                uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=(tile/(n/8))*16,col=(tile%(n/8))*8;
    uint32_t prev[4]={};
    for(int s=0;s<k;s+=32){
        int64_t raw[4]={};
#pragma unroll
        for(int j=0;j<6;++j){
            const uint8_t* a0=ad+(size_t(j)*m+r+g)*stride+s+4*t;
            const uint8_t* a1=a0+8*stride;
            const uint8_t* b0=bd+(size_t(j)*n+col+g)*stride+s+4*t;
            uint32_t x0=load4(a0),x1=load4(a1),x2=load4(a0+16),x3=load4(a1+16);
            uint32_t y0=load4(b0),y1=load4(b0+16);
            int32_t d0=0,d1=0,d2=0,d3=0;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3)
                : "r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(y0),"r"(y1));
            const int64_t w=weight6(j);
            raw[0]+=int64_t(d0)*w;raw[1]+=int64_t(d1)*w;raw[2]+=int64_t(d2)*w;raw[3]+=int64_t(d3)*w;
        }
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),c=col+2*t+(q&1);
            prev[q]=replay_raw_fast(a+size_t(row)*stride+s,b+size_t(c)*stride+s,prev[q],raw[q]);
        }
    }
    int i=(r+g)*n+col+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
}
