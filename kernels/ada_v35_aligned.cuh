// SPDX-License-Identifier: ISC
// V35 model-bounded reconstruction in the *aligned* Blackwell domain.
// FP16 F24 K8 stages and FP8 F13 K16 stages are empirical sm89 models,
// not guarantees in PTX. All model-dependent candidates require independent
// device group diagnostics + full digest gate. No mainnet certification.
HD inline uint16_t half35(uint8_t x){
    unsigned sign=(x&128u)<<8,e=(x>>3)&15,m=x&7;
    return e?uint16_t(sign|((e+8)<<10)|(m<<7)):m==0?uint16_t(sign):
        m==1?uint16_t(sign|(6<<10)):m<4?uint16_t(sign|(7<<10)|((m-2)<<9)):uint16_t(sign|(8<<10)|((m-4)<<8));
}
template<int P> HD inline int mod35(int64_t x){int r=int(x%P);return r<0?r+P:r;}
template<int P> HD inline int digit35(int x){int r=x%P;return r>P/2?r-P:r<-P/2?r+P:r;}
HD inline int min35(int a,int b){return a<b?a:b;}
HD inline int max35(int a,int b){return a>b?a:b;}
HD inline int64_t loss35(int cut){return cut>0?(int64_t(1)<<cut)-1:0;}
HD inline int expraw35(int64_t x){
    uint64_t u=x<0?uint64_t(-x):uint64_t(x);if(!u)return -139;
    return (u>>32)?31+bits(uint32_t(u>>32)):bits(uint32_t(u))-1;
}
HD inline int64_t floor35(int64_t x,int h){
#ifdef __CUDA_ARCH__
    return x>>h;
#else
    int64_t g=int64_t(1)<<h;return x>=0?x/g:-((-x+g-1)/g);
#endif
}
HD inline uint32_t mask35(const ProductPlanes& pp,int cut){
    // fixed product = mantissa_product * 2^(effective exponent sum - 2)
    return cut>0?plane_lt(pp,cut+2):0;
}
template<int MODE> HD inline int64_t bound35(const ProductPlanes& pp,int pe,int f0cut,int f1cut){
    if constexpr(MODE==3){
        // First K16 anchor <= pe. Its |sum| < 64*2^pe, therefore
        // exponent <= pe+5. RZ E8M13 output grid <= 2^(pe+10).
        const uint32_t a=0x0000ffffu,b=0xffff0000u;
        int c0=pe+5,c1=pe+10,cc=pe+10;
        uint32_t l0=mask35(pp,c0),l1=mask35(pp,c1),lc=mask35(pp,cc);
        return int64_t(pop32(l0&a))*loss35(c0)+((lc&a)?loss35(cc):0)
             +int64_t(pop32(l1&b))*loss35(c1)+(mask35(pp,f0cut)?loss35(f0cut):0);
    }else{
        // Independent K16 halves, two K8 stages each. Use global product
        // exponent upper bound for both halves, including the possible
        // unnormalized E4M3 products (safe for normalized FP16 subnormals).
        int c0=pe-6,c1=pe-2,cc=pe-1;
        const uint32_t a=0x000000ffu,b=0x0000ff00u,c=0x00ff0000u,d=0xff000000u;
        uint32_t l0=mask35(pp,c0),l1=mask35(pp,c1),lc=mask35(pp,cc);
        int64_t e=int64_t(pop32(l0&(a|c)))*loss35(c0)+int64_t(pop32(l1&(b|d)))*loss35(c1);
        e+=((lc&a)?loss35(cc):0)+((lc&c)?loss35(cc):0);
        e+=(mask35(pp,f0cut)&0x0000ffffu)?loss35(f0cut):0;
        e+=(mask35(pp,f1cut)&0xffff0000u)?loss35(f1cut):0;
        return e;
    }
}
__device__ __constant__ uint32_t inv35_255[32]={1,128,64,32,16,8,4,2,1,128,64,32,16,8,4,2,1,128,64,32,16,8,4,2,1,128,64,32,16,8,4,2};
__device__ __constant__ uint32_t inv35_64515[32]={1,32258,16129,40322,20161,42338,21169,42842,21421,42968,21484,10742,5371,34943,49729,57122,28561,46538,23269,43892,21946,10973,37744,18872,9436,4718,2359,33437,48976,24488,12244,6122};
__device__ __constant__ uint32_t inv35_16193265[32]={1,8096633,12144949,14169107,15181186,7590593,11891929,14042597,15117931,15655598,7827799,12010532,6005266,3002633,9597949,12895607,14544436,7272218,3636109,9914687,13053976,6526988,3263494,1631747,8912506,4456253,10324759,13259012,6629506,3314753,9754009,12973637};
template<int P> HD inline uint32_t inverse35(int h){
#ifdef __CUDA_ARCH__
    if constexpr(P==255)return inv35_255[h];
    else if constexpr(P==64515)return inv35_64515[h];
    else return inv35_16193265[h];
#else
    uint32_t x=1;for(int i=0;i<h;++i)x=(x+((x&1)?P:0))/2;return x;
#endif
}
template<int MODE> HD inline uint32_t residue35(int d0,int d1,int d2,int64_t res,int h){
    uint32_t a=uint32_t(mod35<255>(int64_t(d0)-res));
    if constexpr(MODE==1)return (a*inverse35<255>(h))%255u;
    uint32_t b=uint32_t(mod35<253>(int64_t(d1)-res));
    uint32_t x=a+255u*uint32_t(mod35<253>(127*(int(b)-int(a))));
    if constexpr(MODE==2)return (x*inverse35<64515>(h))%64515u;
    uint32_t c=uint32_t(mod35<251>(int64_t(d2)-res));
    x+=64515u*uint32_t(mod35<251>(157*(int(c)-int(x%251u))));
    return uint32_t((uint64_t(x)*inverse35<16193265>(h))%16193265u);
}
struct Result35{uint32_t value;int path;int64_t error_bound;};
template<int MODE> HD inline Result35 replay35(const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,
    uint32_t prev,int64_t approx,int f0cut,int f1cut,int d0,int d1,int d2){
    ProductPlanes pp=add_planes(ap,bp);if(!pp.nz)return {prev,1,0};
    int pe=plane_max(pp);Term ct=carry(prev);int anchor=ct.sig?max35(pe,ct.exp):pe;
    int sh=anchor-7;int64_t err=bound35<MODE>(pp,pe,f0cut,f1cut);
    if(sh<0||sh>30)return {group(a,b,prev),0,err};
    uint32_t mask=sh?plane_lt(pp,anchor-5):0,low=(uint32_t(1)<<sh)-1u;
    int64_t res=0;
    while(mask){
        int i=first32(mask);mask&=mask-1;Term t=product(a[i],b[i]);
        uint32_t z=((t.sig>>17)<<(t.exp+12))&low;res+=t.neg?-int64_t(z):int64_t(z);
    }
    // Candidate interval in aligned units. No reliance on the nearest
    // heuristic: accept exactly ONE congruent integer in the interval.
    int64_t x=approx-res,lo=-floor35(-x+err,sh),hi=floor35(x+err,sh);
    if(lo>hi)return {group(a,b,prev),0,err};
    int64_t q=lo;int path=1;
    if(lo!=hi){
        if constexpr(MODE==0)return {group(a,b,prev),0,err};
        else{
            constexpr int P=MODE==1?255:MODE==2?64515:16193265;
            uint32_t r=residue35<MODE>(d0,d1,d2,res,sh);
            q=lo+mod35<P>(int64_t(r)-mod35<P>(lo));
            if(q>hi||q+P<=hi)return {group(a,b,prev),0,err};
            path=2;
        }
    }
    int64_t sum=q+aligned(ct,anchor);
#ifdef __CUDA_ARCH__
    return {finish_normal(sum,anchor),path,err};
#else
    return {finish_window(sum,anchor),path,err};
#endif
}
// Integer simulator for the empirical floating point accumulator model.
// Independent from the interval/CRT implementation.
HD inline int64_t trunc35(int64_t x,int h){
    if(h<=0)return x;int64_t g=int64_t(1)<<h;return (x/g)*g;
}
template<bool NATIVE> static int64_t model35(const uint8_t* a,const uint8_t* b,int start,int length){
    int64_t acc=0;constexpr int step=NATIVE?16:8;
    for(int i=start;i<start+length;i+=step){
        int anchor=acc?expraw35(acc)-18:-139;int64_t raw[step];
        for(int j=0;j<step;++j){
            int u=fixed_fp8(a[i+j]),v=fixed_fp8(b[i+j]);raw[j]=int64_t(u)*v;
            if(raw[j]){
                int e=NATIVE?product(a[i+j],b[i+j]).exp:expraw35(u)+expraw35(v)-18;
                anchor=max35(anchor,e);
            }
        }
        int cut=anchor+(NATIVE?5:-6);int64_t z=trunc35(acc,cut);
        for(int j=0;j<step;++j)z+=trunc35(raw[j],cut);
        acc=trunc35(z,expraw35(z)-(NATIVE?13:23));
    }
    return acc;
}
bool cpu_gate35(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,int m,int n,int k){
    uint32_t rng=0x3530a57du;auto rnd=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;};
    unsigned long long groups=0,paths[4][3]={},bounds_bad=0,bad=0;
    for(int chain=0;chain<512;++chain){
        int r=rnd()%m,c=rnd()%n;uint32_t prev=0;
        for(int s=0;s<k/32;++s){
            uint8_t ax[32],bx[32];const uint8_t* ar=a.data()+size_t(r)*k+s*32,*br=b.data()+size_t(c)*k+s*32;
            if(chain>=256){for(int i=0;i<32;++i){
                unsigned x=rnd()&255,y=rnd()&255;if((x&127)==127)x^=1;if((y&127)==127)y^=1;
                if(chain>=384&&s%4==0){x=(i&1)?126:254;y=126;}
                if(chain>=448&&i%5==0)x=0;ax[i]=uint8_t(x);bx[i]=uint8_t(y);
            }ar=ax;br=bx;}
            int64_t raw=0;int d0=0,d1=0,d2=0;
            for(int i=0;i<32;++i){int x=fixed_fp8(ar[i]),y=fixed_fp8(br[i]);raw+=int64_t(x)*y;
                d0+=digit35<255>(x)*digit35<255>(y);d1+=digit35<253>(x)*digit35<253>(y);d2+=digit35<251>(x)*digit35<251>(y);}
            auto ap=make_planes(ar),bp=make_planes(br);
            int64_t f0=model35<false>(ar,br,0,16),f1=model35<false>(ar,br,16,16),nf=model35<true>(ar,br,0,32);
            int c0=expraw35(f0)-23,c1=expraw35(f1)-23,nc=expraw35(nf)-13;
            Result35 q[4]={replay35<0>(ar,br,ap,bp,prev,f0+f1,c0,c1,d0,d1,d2),
                replay35<1>(ar,br,ap,bp,prev,f0+f1,c0,c1,d0,d1,d2),
                replay35<2>(ar,br,ap,bp,prev,f0+f1,c0,c1,d0,d1,d2),
                replay35<3>(ar,br,ap,bp,prev,nf,nc,0,d0,d1,d2)};
            uint32_t want=group(ar,br,prev);
            for(int j=0;j<4;++j){
                int64_t e=(j==3?nf:f0+f1)-raw;if(e<0)e=-e;
                bounds_bad+=e>q[j].error_bound;bad+=q[j].value!=want;paths[j][q[j].path]++;
            }
            if(bad||bounds_bad){std::printf("[V35_CPU_GATE] chain=%d group=%d oracle_bad=%llu bound_bad=%llu FAIL\n",chain,s,bad,bounds_bad);return false;}
            prev=want;++groups;
        }
    }
    for(int j=0;j<4;++j)std::printf("[V35_CPU_GATE] mode=%d groups=%llu fallback=%llu interval=%llu modulus=%llu oracle_bad=0 bound_bad=0 PASS\n",j,groups,paths[j][0],paths[j][1],paths[j][2]);
    return true;
}
__device__ __forceinline__ void fp8mma35(const AFrag& a,const BFrag& b,float* d){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a.v[0]),"r"(a.v[1]),"r"(a.v[2]),"r"(a.v[3]),"r"(b.v[0]),"r"(b.v[1]));
}
// Profile is a separate launch: exact raw and scalar group oracle for every
// sampled cell at every K32 boundary, not just final hashes.
template<int R,int C,int MODE,int CHUNK,bool PROFILE=false> __global__ void ada_scan35(
 const uint8_t* a,const uint8_t* b,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests,unsigned long long* stats){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR,P=MODE;
    __shared__ __align__(16) uint8_t src[ROWS][32];
    __shared__ __align__(16) uint16_t half[MODE==3?1:ROWS][32];
    __shared__ __align__(16) uint8_t enc[P?P:1][ROWS][32];
    __shared__ ExpPlanes ep[ROWS];
    __shared__ uint64_t table[256];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,ng=k/32;
    if(cb>=n/BR)return;
    for(int i=threadIdx.x;i<256;i+=W*32){
        int x=fixed_fp8(uint8_t(i));
        table[i]=uint64_t(half35(uint8_t(i)))|(uint64_t(uint8_t(digit35<255>(x)))<<16)
            |(uint64_t(uint8_t(digit35<253>(x)))<<24)|(uint64_t(uint8_t(digit35<251>(x)))<<32);
    }
    __syncthreads();
    uint32_t prev[4][4]={};unsigned long long st[7]={};
    for(int s=0;s<ng;++s){
        int part=lane&7,sub=lane>>3;
        for(int row=warp*4+sub;row<ROWS;row+=W*4){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
            uint32_t x=factor_load4((ar?a:b)+size_t(idx)*k+s*32+4*part);
            *reinterpret_cast<uint32_t*>(&src[row][4*part])=x;
            uint64_t v[4];
#pragma unroll
            for(int i=0;i<4;++i)v[i]=table[uint8_t(x>>(8*i))];
            if constexpr(MODE!=3){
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
#pragma unroll
        for(int j=0;j<4;j+=CHUNK){
            float f0[CHUNK][4]={},f1[CHUNK][4]={};
            int ds[3][CHUNK][4]={};
            if constexpr(MODE==3){
                auto af=adj_a8(&src[wr*16+g][4*t],32);
#pragma unroll
                for(int c=0;c<CHUNK;++c)fp8mma35(af,adj_b8(&src[AR+wc*32+8*(j+c)+g][4*t]),f0[c]);
            }else{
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
#pragma unroll
            for(int c=0;c<CHUNK;++c)for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col=AR+wc*32+8*(j+c)+2*t+(q&1);
                int64_t est=__float2ll_rn(f0[c][q]*262144.0f);
                if constexpr(MODE!=3)est+=__float2ll_rn(f1[c][q]*262144.0f);
                int c0=int((__float_as_uint(f0[c][q])>>23)&255)-(MODE==3?122:132);
                int c1=int((__float_as_uint(f1[c][q])>>23)&255)-132;
                uint32_t old=prev[j+c][q];
                auto z=replay35<MODE>(src[row],src[col],ep[row],ep[col],old,est,c0,c1,ds[0][c][q],ds[1][c][q],ds[2][c][q]);
                if constexpr(PROFILE){
                    int64_t raw=0;for(int i=0;i<32;++i)raw+=int64_t(fixed_fp8(src[row][i]))*fixed_fp8(src[col][i]);
                    int64_t er=est-raw;if(er<0)er=-er;
                    ++st[0];++st[1+z.path];st[4]+=er>z.error_bound;
                    uint32_t want=group(src[row],src[col],old);st[5]+=z.value!=want;
                    st[6]=st[6]>uint64_t(er)?st[6]:uint64_t(er);
                    // Keep every subsequent diagnostic aligned to independent oracle.
                    prev[j+c][q]=want;
                }else prev[j+c][q]=z.value;
            }
        }
        __syncthreads();
    }
    if constexpr(PROFILE){for(int i=0;i<6;++i)atomicAdd(stats+i,st[i]);atomicMax(stats+6,st[6]);}
    else finish30(prev,r0/16+wr,c0/32+wc,n,m,key,bound,count,hits,digests);
}
