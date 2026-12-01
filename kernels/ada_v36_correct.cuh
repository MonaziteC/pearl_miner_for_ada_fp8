// SPDX-License-Identifier: ISC
// V36: FP16 aligned correction; same empirical hardware model as V35.
HD inline uint16_t half36(uint8_t x){
    unsigned sign=(x&128u)<<8,e=(x>>3)&15,m=x&7;
    return e?uint16_t(sign|((e+8)<<10)|(m<<7)):m==0?uint16_t(sign):
        m==1?uint16_t(sign|(6<<10)):m<4?uint16_t(sign|(7<<10)|((m-2)<<9)):uint16_t(sign|(8<<10)|((m-4)<<8));
}
template<int P> HD inline int mod36(int64_t x){int r=int(x%P);return r<0?r+P:r;}
template<int P> HD inline int digit36(int x){int r=x%P;return r>P/2?r-P:r<-P/2?r+P:r;}
HD inline int min36(int a,int b){return a<b?a:b;}
HD inline int max36(int a,int b){return a>b?a:b;}
HD inline int64_t loss36(int cut){return cut>0?(int64_t(1)<<cut)-1:0;}
HD inline int expraw36(int64_t x){
    uint64_t u=x<0?uint64_t(-x):uint64_t(x);if(!u)return -139;
    return (u>>32)?31+bits(uint32_t(u>>32)):bits(uint32_t(u))-1;
}
HD inline int64_t floor36(int64_t x,int h){
#ifdef __CUDA_ARCH__
    return x>>h;
#else
    int64_t g=int64_t(1)<<h;return x>=0?x/g:-((-x+g-1)/g);
#endif
}
HD inline uint32_t mask36(const ProductPlanes& pp,int cut){
    // fixed product = mantissa_product * 2^(effective exponent sum - 2)
    return cut>0?plane_lt(pp,cut+2):0;
}
template<int MODE> HD inline int64_t bound36(const ProductPlanes& pp,int pe,int f0cut,int f1cut){
    if constexpr(MODE==3){
        // First K16 anchor <= pe. Its |sum| < 64*2^pe, therefore
        // exponent <= pe+5. RZ E8M13 output grid <= 2^(pe+10).
        const uint32_t a=0x0000ffffu,b=0xffff0000u;
        int c0=pe+5,c1=pe+10,cc=pe+10;
        uint32_t l0=mask36(pp,c0),l1=mask36(pp,c1),lc=mask36(pp,cc);
        return int64_t(pop32(l0&a))*loss36(c0)+((lc&a)?loss36(cc):0)
             +int64_t(pop32(l1&b))*loss36(c1)+(mask36(pp,f0cut)?loss36(f0cut):0);
    }else{
        // Independent K16 halves, two K8 stages each. Use global product
        // exponent upper bound for both halves, including the possible
        // unnormalized E4M3 products (safe for normalized FP16 subnormals).
        int c0=pe-6,c1=pe-2,cc=pe-1;
        const uint32_t a=0x000000ffu,b=0x0000ff00u,c=0x00ff0000u,d=0xff000000u;
        uint32_t l0=mask36(pp,c0),l1=mask36(pp,c1),lc=mask36(pp,cc);
        int64_t e=int64_t(pop32(l0&(a|c)))*loss36(c0)+int64_t(pop32(l1&(b|d)))*loss36(c1);
        e+=((lc&a)?loss36(cc):0)+((lc&c)?loss36(cc):0);
        e+=(mask36(pp,f0cut)&0x0000ffffu)?loss36(f0cut):0;
        e+=(mask36(pp,f1cut)&0xffff0000u)?loss36(f1cut):0;
        return e;
    }
}

// Direct aligned-domain *correction* rather than reconstructing a wide CRT integer.
// 2^32 = 2^64 = 1 (mod 255). Fold unsigned words, then correct two's complement.
HD inline uint32_t u255_36(uint32_t x){
    x=(x&65535u)+(x>>16);x=(x&255u)+(x>>8);x=(x&255u)+(x>>8);
    return x>=255u?x-255u:x;
}
HD inline int s255_36(int64_t x){
    uint64_t u=uint64_t(x);int r=int(u255_36(uint32_t(u))+u255_36(uint32_t(u>>32)))-(x<0);
    if(r<0)r+=255;return r>=255?r-255:r;
}
// Signed high word, 2^32 = 81 (mod 253).
HD inline int s253_36(int64_t x){
    uint64_t u=uint64_t(x);int hi=int32_t(u>>32);
    int r=(int(uint32_t(u)%253u)+(hi%253)*81)%253;
    return r<0?r+253:r;
}
HD inline int norm255_36(int r){return r<0?r+255:r>=255?r-255:r;}
HD inline int norm253_36(int r){return r<0?r+253:r>=253?r-253:r;}
HD inline int rot255_36(int r,int h){return int(((uint32_t(r)|(uint32_t(r)<<8))>>(h&7))&255u);}
__device__ __constant__ uint8_t inv253_36[32]={1,127,190,95,174,87,170,85,169,211,232,116,58,29,141,197,225,239,246,123,188,94,47,150,75,164,82,41,147,200,100,50};

HD inline int inv253get_36(int h){
#ifdef __CUDA_ARCH__
    return inv253_36[h];
#else
    int r=1;for(int i=0;i<h;++i)r=(r+((r&1)?253:0))/2;return r;
#endif
}
template<bool DUAL> HD inline int delta36(int64_t q,int32_t res,int h,int d0,int d1){
    int a=norm255_36(rot255_36(s255_36(int64_t(d0)-res),h)-s255_36(q));
    if constexpr(!DUAL)return a>127?a-255:a;
    int b=norm253_36((s253_36(int64_t(d1)-res)*inv253get_36(h))%253-s253_36(q));
    int x=a+255*mod36<253>(127*(b-a));
    return x>32257?x-64515:x;
}
HD inline int64_t abs36(int64_t x){return x<0?-x:x;}
HD inline uint32_t fbits36(float x){
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    uint32_t u;std::memcpy(&u,&x,4);return u;
#endif
}
HD inline float ffrom36(uint32_t u){
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float x;std::memcpy(&x,&u,4);return x;
#endif
}
HD inline int32_t ftoi36(float x){
#ifdef __CUDA_ARCH__
    return __float2int_rz(x);
#else
    return int32_t(x);
#endif
}
HD inline int64_t rawf36(float x){
#ifdef __CUDA_ARCH__
    return __float2ll_rn(x*262144.0f);
#else
    return int64_t(x*262144.0f);
#endif
}
struct Quot36{int64_t q;uint32_t rem;};
template<bool SCALED> HD inline Quot36 quotient36(float f0,float f1,int32_t res,int h){
    uint32_t g=1u<<h;
    if constexpr(SCALED){
        // Each independent K16 estimate in aligned units fits int32:
        // 16 * (225<<19) < 2^31. Power-of-two scaling is exact.
        float scale=ffrom36(uint32_t(145-h)<<23);
        float x=f0*scale,y=f1*scale;
        int32_t i=ftoi36(x),j=ftoi36(y);
        // For integral magnitudes above 2^24 the conversion round trip is
        // exact because the input was already a representable integer.
        int32_t rx=ftoi36((x-float(i))*float(g)),ry=ftoi36((y-float(j))*float(g));
        int32_t r=rx+ry-res;int64_t q=int64_t(i)+j+floor36(r,h);
        return {q,uint32_t(r)&(g-1)};
    }else{
        int64_t x=rawf36(f0)+rawf36(f1)-res;
        return {floor36(x,h),uint32_t(x)&(g-1)};
    }
}
HD inline int64_t coarse36(int pe){
    // Each half has K8 and K8 stages, original terms lose at most
    // 2^(pe-2)-1, two carry losses <= 2^(pe-1)-1, two output losses <= 2^pe-1.
    // This dominates bound36<1> under the same empirical model.
    return 32*loss36(pe-2)+2*loss36(pe-1)+2*loss36(pe);
}
HD inline bool unique36(int d,uint32_t rem,uint32_t g,int64_t err,int period){
    int64_t distance=abs36(int64_t(d)*g-rem);
    return distance<=err&&distance+err<int64_t(period)*g;
}
HD inline int32_t residue_term36(const uint8_t* a,const uint8_t* b,int i,uint32_t low){
    Term t=product(a[i],b[i]);uint32_t z=((t.sig>>17)<<(t.exp+12))&low;
    return t.neg?-int32_t(z):int32_t(z);
}
struct Result36{uint32_t value;int path;int64_t error_bound;};
// MODE 0 single/64-bit quotient, 1 dual/64-bit quotient,
// 2 dual/scaled quotient, 3 single/scaled quotient,
// 4 single/scaled with peeled first residual.
// path 0 scalar, 1 coarse, 2 cheap sparse bound, 3 tight interval.
template<int MODE> HD inline Result36 replay36(const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,
    uint32_t prev,float f0,float f1,int d0,int d1){
    constexpr bool DUAL=MODE==1||MODE==2,SCALED=MODE>=2;
    ProductPlanes pp=add_planes(ap,bp);if(!pp.nz)return {prev,1,0};
    int pe=plane_max(pp);Term ct=carry(prev);int anchor=ct.sig?max36(pe,ct.exp):pe;
    int h=anchor-7;
    int64_t err=coarse36(pe);
    // The finite K<=4096 domain bounds h, but explicitly guard signed
    // residual accumulation and the quotient conversion.
    if(h<0||h>24)return {group(a,b,prev),0,err};
    uint32_t g=1u<<h,mask=h?plane_lt(pp,anchor-5):0;int32_t res=0;
    if constexpr(MODE==4){
        if(mask){int i=first32(mask);mask&=mask-1;res=residue_term36(a,b,i,g-1);}
    }
    while(mask){int i=first32(mask);mask&=mask-1;res+=residue_term36(a,b,i,g-1);}
    Quot36 z=quotient36<SCALED>(f0,f1,res,h);
    int d=delta36<DUAL>(z.q,res,h,d0,d1),path=1;
    constexpr int PERIOD=DUAL?64515:255;
    // The coarse bound is <=11*2^pe, and anchor>=pe.
    // Thus dual correction is unique even at the worst possible alignment.
    bool ok=unique36(d,z.rem,g,err,PERIOD);
    if constexpr(!DUAL){
        if(!ok){
            int c0=int((fbits36(f0)>>23)&255)-132,c1=int((fbits36(f1)>>23)&255)-132;
            // Collapse the two per-stage exponent masks to a single
            // conservative mask, avoiding five separate comparisons.
            err=int64_t(pop32(mask36(pp,pe-2)))*loss36(pe-2)+2*loss36(pe-1)+loss36(c0)+loss36(c1);
            path=2;ok=unique36(d,z.rem,g,err,PERIOD);
            if(!ok){err=bound36<1>(pp,pe,c0,c1);path=3;ok=unique36(d,z.rem,g,err,PERIOD);}
            // Centered correction is nearest to floor quotient, not
            // necessarily nearest to remainder; check adjacent lift if needed.
            if(!ok){int alt=d+(d<=0?PERIOD:-PERIOD);if(unique36(alt,z.rem,g,err,PERIOD)){d=alt;ok=true;}}
        }
    }
    if(!ok)return {group(a,b,prev),0,err};
    int64_t sum=z.q+d+aligned(ct,anchor);
#ifdef __CUDA_ARCH__
    return {finish_normal(sum,anchor),path,err};
#else
    return {finish_window(sum,anchor),path,err};
#endif
}
HD inline int64_t trunc36(int64_t x,int h){
    if(h<=0)return x;int64_t g=int64_t(1)<<h;return (x/g)*g;
}
template<bool NATIVE> static int64_t model36(const uint8_t* a,const uint8_t* b,int start,int length){
    int64_t acc=0;constexpr int step=NATIVE?16:8;
    for(int i=start;i<start+length;i+=step){
        int anchor=acc?expraw36(acc)-18:-139;int64_t raw[step];
        for(int j=0;j<step;++j){
            int u=fixed_fp8(a[i+j]),v=fixed_fp8(b[i+j]);raw[j]=int64_t(u)*v;
            if(raw[j]){
                int e=NATIVE?product(a[i+j],b[i+j]).exp:expraw36(u)+expraw36(v)-18;
                anchor=max36(anchor,e);
            }
        }
        int cut=anchor+(NATIVE?5:-6);int64_t z=trunc36(acc,cut);
        for(int j=0;j<step;++j)z+=trunc36(raw[j],cut);
        acc=trunc36(z,expraw36(z)-(NATIVE?13:23));
    }
    return acc;
}

bool cpu_gate36(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,int m,int n,int k){
    uint32_t rng=0x36f01ca7u;auto rnd=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;};
    unsigned long long groups=0,p[5][4]={},bad=0,bbad=0;
    for(int chain=0;chain<512;++chain){
        int r=rnd()%m,c=rnd()%n;uint32_t prev=0;
        for(int s=0;s<k/32;++s){
            uint8_t aa[32],bb[32];const uint8_t* ar=a.data()+size_t(r)*k+s*32,*br=b.data()+size_t(c)*k+s*32;
            if(chain>=256){for(int i=0;i<32;++i){unsigned x=rnd()&255,y=rnd()&255;if((x&127)==127)x^=1;if((y&127)==127)y^=1;
                if(chain>=384&&s%4==0){x=(i&1)?126:254;y=126;}if(chain>=448&&i%5==0)x=0;aa[i]=uint8_t(x);bb[i]=uint8_t(y);}ar=aa;br=bb;}
            int64_t raw=0;int d0=0,d1=0;
            for(int i=0;i<32;++i){int x=fixed_fp8(ar[i]),y=fixed_fp8(br[i]);raw+=int64_t(x)*y;d0+=digit36<255>(x)*digit36<255>(y);d1+=digit36<253>(x)*digit36<253>(y);}
            int64_t x=model36<false>(ar,br,0,16),y=model36<false>(ar,br,16,16);
            float f0=float(x)/262144.0f,f1=float(y)/262144.0f;
            auto ap=make_planes(ar),bp=make_planes(br);
            Result36 q[5]={replay36<0>(ar,br,ap,bp,prev,f0,f1,d0,d1),replay36<1>(ar,br,ap,bp,prev,f0,f1,d0,d1),
              replay36<2>(ar,br,ap,bp,prev,f0,f1,d0,d1),replay36<3>(ar,br,ap,bp,prev,f0,f1,d0,d1),replay36<4>(ar,br,ap,bp,prev,f0,f1,d0,d1)};
            uint32_t want=group(ar,br,prev);int64_t er=abs36(rawf36(f0)+rawf36(f1)-raw);
            for(int j=0;j<5;++j){bad+=q[j].value!=want;bbad+=er>q[j].error_bound;++p[j][q[j].path];}
            if(bad||bbad){std::printf("[V36_CPU_GATE] chain=%d group=%d oracle_bad=%llu bound_bad=%llu FAIL\n",chain,s,bad,bbad);return false;}
            prev=want;++groups;
        }
    }
    for(int j=0;j<5;++j)std::printf("[V36_CPU_GATE] mode=%d groups=%llu fallback=%llu coarse=%llu sparse=%llu tight=%llu oracle_bad=0 bound_bad=0 PASS\n",j,groups,p[j][0],p[j][1],p[j][2],p[j][3]);
    return true;
}
template<int R,int C,int MODE,int CHUNK,int PROFILE=0> __global__ void ada_scan36(
 const uint8_t* a,const uint8_t* b,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests,unsigned long long* stats){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR,P=(MODE==1||MODE==2)?2:1;
    __shared__ __align__(16) uint8_t src[ROWS][32];
    __shared__ __align__(16) uint16_t half[ROWS][32];
    __shared__ __align__(16) uint8_t enc[P][ROWS][32];
    __shared__ ExpPlanes ep[ROWS];
    __shared__ uint32_t table[256];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,ng=k/32;
    if(cb>=n/BR)return;
    for(int i=threadIdx.x;i<256;i+=W*32){
        int x=fixed_fp8(uint8_t(i));
        table[i]=uint32_t(half36(uint8_t(i)))|(uint32_t(uint8_t(digit36<255>(x)))<<16)
            |(uint32_t(uint8_t(digit36<253>(x)))<<24);
    }
    __syncthreads();
    uint32_t prev[4][4]={};unsigned long long st[9]={},tm[5]={};
    for(int s=0;s<ng;++s){
        unsigned long long tick=0;if constexpr(PROFILE==2)tick=clock64();
        int part=lane&7,sub=lane>>3;
        for(int row=warp*4+sub;row<ROWS;row+=W*4){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
            uint32_t x=factor_load4((ar?a:b)+size_t(idx)*k+s*32+4*part);
            *reinterpret_cast<uint32_t*>(&src[row][4*part])=x;
            uint32_t v[4];
#pragma unroll
            for(int i=0;i<4;++i)v[i]=table[uint8_t(x>>(8*i))];
            {
                *reinterpret_cast<uint32_t*>(&half[row][4*part])=uint32_t(uint16_t(v[0]))|(uint32_t(uint16_t(v[1]))<<16);
                *reinterpret_cast<uint32_t*>(&half[row][4*part+2])=uint32_t(uint16_t(v[2]))|(uint32_t(uint16_t(v[3]))<<16);
            }
#pragma unroll
            for(int p=0;p<P;++p){
                uint32_t q=0;
#pragma unroll
                for(int i=0;i<4;++i)q|=uint32_t(uint8_t(v[i]>>(16+8*p)))<<(8*i);
                *reinterpret_cast<uint32_t*>(&enc[p][row][4*part])=q;
            }
            uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
            uint32_t ex=(x>>3)&0x0f0f0f0fu,en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;ex|=(~en)&nz;
            ExpPlanes e{};
#pragma unroll
            for(int p=0;p<5;++p){
                uint32_t z=p==4?nz:((ex>>p)&nz&0x01010101u);
                z=((z*0x01020408u)>>24)<<(4*part);
                z|=__shfl_xor_sync(0xffffffffu,z,4,8);z|=__shfl_xor_sync(0xffffffffu,z,2,8);z|=__shfl_xor_sync(0xffffffffu,z,1,8);
                if(p==4)e.nz=z;else e.b[p]=z;
            }
            if(!part)ep[row]=e;
        }
        __syncthreads();
        if constexpr(PROFILE==2){if(!lane)tm[0]+=clock64()-tick;}
#pragma unroll
        for(int j=0;j<4;j+=CHUNK){
            if constexpr(PROFILE==2)tick=clock64();
            float f0[CHUNK][4]={},f1[CHUNK][4]={};
            int ds[P][CHUNK][4]={};
            {
                auto ap=&half[wr*16+g][2*t];auto a0=adj_a16(ap,32),a1=adj_a16(ap+16,32);
#pragma unroll
                for(int c=0;c<CHUNK;++c){
                    auto bp=&half[AR+wc*32+8*(j+c)+g][2*t];
                    adj_mma16(a0,adj_b16(bp),f0[c]);adj_mma16(a1,adj_b16(bp+16),f1[c]);
                }
            }
#pragma unroll
            for(int p=0;p<P;++p){
                auto af=adj_a8(&enc[p][wr*16+g][4*t],32);
#pragma unroll
                for(int c=0;c<CHUNK;++c)adj_mma8(af,adj_b8(&enc[p][AR+wc*32+8*(j+c)+g][4*t]),ds[p][c]);
            }
            if constexpr(PROFILE==2){if(!lane)tm[1]+=clock64()-tick;tick=clock64();}
#pragma unroll
            for(int c=0;c<CHUNK;++c)for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col=AR+wc*32+8*(j+c)+2*t+(q&1);
                uint32_t old=prev[j+c][q];
                int d1=0;if constexpr(P==2)d1=ds[1][c][q];
                auto z=replay36<MODE>(src[row],src[col],ep[row],ep[col],old,f0[c][q],f1[c][q],ds[0][c][q],d1);
                if constexpr(PROFILE==1){
                    int64_t raw=0;for(int i=0;i<32;++i)raw+=int64_t(fixed_fp8(src[row][i]))*fixed_fp8(src[col][i]);
                    int64_t er=abs36(rawf36(f0[c][q])+rawf36(f1[c][q])-raw);
                    ++st[0];++st[1+z.path];st[5]+=er>z.error_bound;
                    uint32_t want=group(src[row],src[col],old);st[6]+=z.value!=want;
                    st[7]=st[7]>uint64_t(er)?st[7]:uint64_t(er);
                    prev[j+c][q]=want;
                }else prev[j+c][q]=z.value;
            }
            if constexpr(PROFILE==2){if(!lane)tm[2]+=clock64()-tick;}
        }
        if constexpr(PROFILE==2)tick=clock64();
        __syncthreads();
        if constexpr(PROFILE==2){if(!lane)tm[3]+=clock64()-tick;}
    }
    if constexpr(PROFILE==1){for(int i=0;i<7;++i)atomicAdd(stats+i,st[i]);atomicMax(stats+7,st[7]);}
    else{
        unsigned long long end0=0;if constexpr(PROFILE==2)end0=clock64();
        finish30(prev,r0/16+wr,c0/32+wc,n,m,key,bound,count,hits,digests);
        if constexpr(PROFILE==2){if(!lane){tm[4]+=clock64()-end0;for(int i=0;i<5;++i)atomicAdd(stats+i,tm[i]);atomicAdd(stats+5,1ull);}}
    }
}
