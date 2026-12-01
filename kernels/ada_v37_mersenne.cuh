// SPDX-License-Identifier: ISC
// V37 direct aligned estimate and Mersenne CRT; empirical FP16 model, local-regtest only.
HD inline uint16_t half37(uint8_t x){
    unsigned sign=(x&128u)<<8,e=(x>>3)&15,m=x&7;
    return e?uint16_t(sign|((e+8)<<10)|(m<<7)):m==0?uint16_t(sign):
        m==1?uint16_t(sign|(6<<10)):m<4?uint16_t(sign|(7<<10)|((m-2)<<9)):uint16_t(sign|(8<<10)|((m-4)<<8));
}
template<int P> HD inline int mod37(int64_t x){int r=int(x%P);return r<0?r+P:r;}
template<int P> HD inline int digit37(int x){int r=x%P;return r>P/2?r-P:r<-P/2?r+P:r;}
HD inline int min37(int a,int b){return a<b?a:b;}
HD inline int max37(int a,int b){return a>b?a:b;}
HD inline int64_t loss37(int cut){return cut>0?(int64_t(1)<<cut)-1:0;}
HD inline int expraw37(int64_t x){
    uint64_t u=x<0?uint64_t(-x):uint64_t(x);if(!u)return -139;
    return (u>>32)?31+bits(uint32_t(u>>32)):bits(uint32_t(u))-1;
}
HD inline int64_t floor37(int64_t x,int h){
#ifdef __CUDA_ARCH__
    return x>>h;
#else
    int64_t g=int64_t(1)<<h;return x>=0?x/g:-((-x+g-1)/g);
#endif
}
HD inline uint32_t u255_37(uint32_t x){
    x=(x&65535u)+(x>>16);x=(x&255u)+(x>>8);x=(x&255u)+(x>>8);
    return x>=255u?x-255u:x;
}
HD inline int s255_37(int64_t x){
    uint64_t u=uint64_t(x);int r=int(u255_37(uint32_t(u))+u255_37(uint32_t(u>>32)))-(x<0);
    if(r<0)r+=255;return r>=255?r-255:r;
}
// Signed high word, 2^32 = 81 (mod 253).
HD inline int s253_37(int64_t x){
    uint64_t u=uint64_t(x);int hi=int32_t(u>>32);
    int r=(int(uint32_t(u)%253u)+(hi%253)*81)%253;
    return r<0?r+253:r;
}
HD inline int norm255_37(int r){return r<0?r+255:r>=255?r-255:r;}
HD inline int norm253_37(int r){return r<0?r+253:r>=253?r-253:r;}
HD inline int rot255_37(int r,int h){return int(((uint32_t(r)|(uint32_t(r)<<8))>>(h&7))&255u);}
__device__ __constant__ uint8_t inv253_37[32]={1,127,190,95,174,87,170,85,169,211,232,116,58,29,141,197,225,239,246,123,188,94,47,150,75,164,82,41,147,200,100,50};

HD inline int inv253get_37(int h){
#ifdef __CUDA_ARCH__
    return inv253_37[h];
#else
    int r=1;for(int i=0;i<h;++i)r=(r+((r&1)?253:0))/2;return r;
#endif
}
template<bool DUAL> HD inline int delta37(int64_t q,int32_t res,int h,int d0,int d1){
    int a=norm255_37(rot255_37(s255_37(int64_t(d0)-res),h)-s255_37(q));
    if constexpr(!DUAL)return a>127?a-255:a;
    int b=norm253_37((s253_37(int64_t(d1)-res)*inv253get_37(h))%253-s253_37(q));
    int x=a+255*mod37<253>(127*(b-a));
    return x>32257?x-64515:x;
}
HD inline int64_t abs37(int64_t x){return x<0?-x:x;}
HD inline uint32_t fbits37(float x){
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    uint32_t u;std::memcpy(&u,&x,4);return u;
#endif
}
HD inline float ffrom37(uint32_t u){
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float x;std::memcpy(&x,&u,4);return x;
#endif
}
HD inline int64_t rawf37(float x){
#ifdef __CUDA_ARCH__
    return __float2ll_rn(x*262144.0f);
#else
    return int64_t(x*262144.0f);
#endif
}
HD inline int64_t coarse37(int pe){
    // Each half has K8 and K8 stages, original terms lose at most
    // 2^(pe-2)-1, two carry losses <= 2^(pe-1)-1, two output losses <= 2^pe-1.
    // This dominates bound37<1> under the same empirical model.
    return 32*loss37(pe-2)+2*loss37(pe-1)+2*loss37(pe);
}
HD inline int32_t residue_term37(const uint8_t* a,const uint8_t* b,int i,uint32_t low){
    Term t=product(a[i],b[i]);uint32_t z=((t.sig>>17)<<(t.exp+12))&low;
    return t.neg?-int32_t(z):int32_t(z);
}

// 257 residues: E4M3 finite fixed integers never equal 138 (mod 257).
// Subtract 10, then signed [-128,127] covers every occurring residue.
// Recover original dot using row sums: (x-10)(y-10)+10(sumA+sumB)+3200.
HD inline int digit257_37(int x){
    int r=(x-10)%257;if(r>128)r-=257;if(r<-128)r+=257;return r;
}
HD inline int mod255fast37(int x){
    int r=(x&65535)+(x>>16);r=(r&255)+(r>>8);r=(r&255)+(r>>8);
    return r<0?r+255:r>=255?r-255:r;
}
HD inline int mod257fast37(int x){
    int r=(x&65535)+(x>>16);r=(r&255)-(r>>8);r=(r&255)-(r>>8);
    return r<0?r+257:r>=257?r-257:r;
}
HD inline int norm65535_37(int x){return x<0?x+65535:x>=65535?x-65535:x;}
HD inline int mod65535signed37(int x){return norm65535_37((x&65535)+(x>>16));}
HD inline int mod65535abs37(uint32_t x,bool neg){
    uint32_t r=(x&65535u)+(x>>16);r=(r&65535u)+(r>>16);
    if(r==65535u)r=0;return neg&&r?65535-int(r):int(r);
}
HD inline int crt65535_37(int d0,int d1){
    int a=mod255fast37(d0),b=mod257fast37(d1);
    int t=a-b;t=(t+((t&1)?257:0))/2;if(t<0)t+=257;
    return a+255*t;
}
HD inline int mersenne_delta37(uint32_t mag,bool neg,int32_t res,int h,int d0,int d1){
    uint32_t r=uint32_t(norm65535_37(crt65535_37(d0,d1)-mod65535signed37(res)));
    r=((r|(r<<16))>>(h&15))&65535u;
    int d=norm65535_37(int(r)-mod65535abs37(mag,neg));
    return d>32767?d-65535:d;
}
HD inline uint32_t maj37(uint32_t a,uint32_t b,uint32_t c){
#ifdef __CUDA_ARCH__
    uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0xe8;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;
#else
    return (a&b)|(a&c)|(b&c);
#endif
}
HD inline uint32_t xor37(uint32_t a,uint32_t b,uint32_t c){
#ifdef __CUDA_ARCH__
    uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0x96;":"=r"(r):"r"(a),"r"(b),"r"(c));return r;
#else
    return a^b^c;
#endif
}
HD inline int range37(const ExpPlanes& p){
    uint32_t lo=p.nz,hi=p.nz;int l=0,h=0;if(!lo)return 0;
#pragma unroll
    for(int i=3;i>=0;--i){
        uint32_t a=lo&~p.b[i],b=hi&p.b[i];
        if(a)lo=a;else l|=1<<i;
        if(b){hi=b;h|=1<<i;}
    }
    return l|(h<<8);
}
struct Prep37 {int anchor,pe,res,path;};
template<int MODE> HD inline Prep37 prep37(const uint8_t* a,const uint8_t* b,const ExpPlanes& ap,const ExpPlanes& bp,
 uint32_t prev,int arange,int brange){
    uint32_t active=ap.nz&bp.nz;if(!active)return {-139,-139,0,3};
    Term ct=carry(prev);int pe=-139,anchor=-139,path=1;bool carry_known=false;
    if constexpr(MODE==2||MODE==3||MODE==4){
        pe=(arange>>8)+(brange>>8)-14;
        carry_known=ct.sig&&ct.exp>=pe;
        if(carry_known){
            anchor=ct.exp;path=2;
            if((arange&255)+(brange&255)>=anchor-5)return {anchor,pe,0,path};
        }
    }
    uint32_t pp[5],c=0;
#pragma unroll
    for(int i=0;i<4;++i){uint32_t x=ap.b[i],y=bp.b[i];pp[i]=xor37(x,y,c);c=maj37(x,y,c);}
    pp[4]=c;
    if(!carry_known){
        uint32_t top=active;int mx=0;
#pragma unroll
        for(int i=4;i>=0;--i){uint32_t z=top&pp[i];bool take=z!=0;top=take?z:top;mx|=int(take)<<i;}
        pe=mx-14;anchor=ct.sig?max37(ct.exp,pe):pe;
    }
    int h=anchor-7;if(h<=0||h>24)return {anchor,pe,0,path};
    int threshold=anchor-5;uint32_t mask=0;
#pragma unroll
    for(int i=0;i<5;++i)mask=maj37(mask,~pp[i],0u-uint32_t((threshold>>i)&1));
    mask=threshold>30?active:mask&active;
    uint32_t low=(1u<<h)-1;int32_t res=0;
    if constexpr(MODE==4){
        // Predicated first candidate: all lanes do one load/multiply, then
        // mask away lanes with no residue. Exact tail for >1 candidates.
        int i=first32(mask?mask:1u);
        res=mask?residue_term37(a,b,i,low):0;mask&=mask-1;
    }
    while(mask){int i=first32(mask);mask&=mask-1;res+=residue_term37(a,b,i,low);}
    return {anchor,pe,res,path};
}
HD inline float sum37(float a,float b){
#ifdef __CUDA_ARCH__
    return __fadd_rn(a,b);
#else
    return a+b;
#endif
}
HD inline uint32_t uint_rz37(float x){
#ifdef __CUDA_ARCH__
    return __float2uint_rz(x);
#else
    return uint32_t(x);
#endif
}
HD inline int64_t bound37(int pe){
    // Independent V36 half estimates: <=11*2^pe in raw units.
    // Sum of 32 finite terms is <2^(pe+25), rounded FP32 addition
    // contributes at most 2^pe raw units (zero if pe<0 on integer lattice).
    return coarse37(pe)+(pe>=0?(int64_t(1)<<pe):0);
}
struct Result37 {uint32_t value;int path;int64_t error_bound;};
// 0: direct aligned estimate with old 255/253, 1: 255/257 Mersenne,
// 2: conservative carry/row range, 3: early prep, 4: predicated first.
template<int MODE> HD inline Result37 replay37(const uint8_t* a,const uint8_t* b,uint32_t prev,Prep37 p,
 float f0,float f1,int d0,int d1,int sumA,int sumB){
    if(p.path==3)return {prev,3,0};
    int h=p.anchor-7;int64_t err=bound37(p.pe);
    if(h<0||h>24)return {group(a,b,prev),0,err};
    float f=sum37(f0,f1),scaled=f*ffrom37(uint32_t(145-h)<<23);
    bool neg=scaled<0;float magf=neg?-scaled:scaled;
    if(!(magf<4294967296.0f))return {group(a,b,prev),0,err};
    uint32_t mag=uint_rz37(magf);int64_t q=neg?-int64_t(mag):int64_t(mag);
    int d;
    if constexpr(MODE==0)d=delta37<true>(q,p.res,h,d0,d1);
    else d=mersenne_delta37(mag,neg,p.res,h,d0,d1+10*(sumA+sumB)+3200);
    // No interval or wide raw quotient needed: |Q-q| <= 12*128+32+1
    // under the same empirical FP16 model. Both periods exceed twice 1569.
    // Guard the magnitude; retain exact scalar fallback for other domains.
    if(d< -1569||d>1569)return {group(a,b,prev),0,err};
    int64_t total=q+d+aligned(carry(prev),p.anchor);
#ifdef __CUDA_ARCH__
    return {finish_normal(total,p.anchor),p.path,err};
#else
    return {finish_window(total,p.anchor),p.path,err};
#endif
}
HD inline int64_t trunc37(int64_t x,int h){
    if(h<=0)return x;int64_t g=int64_t(1)<<h;return (x/g)*g;
}
template<bool NATIVE> static int64_t model37(const uint8_t* a,const uint8_t* b,int start,int length){
    int64_t acc=0;constexpr int step=NATIVE?16:8;
    for(int i=start;i<start+length;i+=step){
        int anchor=acc?expraw37(acc)-18:-139;int64_t raw[step];
        for(int j=0;j<step;++j){
            int u=fixed_fp8(a[i+j]),v=fixed_fp8(b[i+j]);raw[j]=int64_t(u)*v;
            if(raw[j]){
                int e=NATIVE?product(a[i+j],b[i+j]).exp:expraw37(u)+expraw37(v)-18;
                anchor=max37(anchor,e);
            }
        }
        int cut=anchor+(NATIVE?5:-6);int64_t z=trunc37(acc,cut);
        for(int j=0;j<step;++j)z+=trunc37(raw[j],cut);
        acc=trunc37(z,expraw37(z)-(NATIVE?13:23));
    }
    return acc;
}


bool cpu_gate37(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,int m,int n,int k){
    size_t pairs=0;
    for(int u=0;u<256;++u)if((u&127)!=127){
        int x=fixed_fp8(uint8_t(u)),dx=digit257_37(x);if(dx< -128||dx>127)return false;
        for(int v=0;v<256;++v)if((v&127)!=127){
            int y=fixed_fp8(uint8_t(v)),dy=digit257_37(y);
            int d0=digit37<255>(x)*digit37<255>(y),d1=(dx+10)*(dy+10);
            int64_t raw=int64_t(x)*y;
            if(crt65535_37(d0,d1)!=mod37<65535>(raw))return false;++pairs;
        }
    }
    uint32_t rng=0x37f01ca7u;auto rnd=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;};
    unsigned long long groups=0,p[5][4]={},bad=0,bbad=0;
    for(int chain=0;chain<768;++chain){
        int r=rnd()%m,c=rnd()%n;uint32_t prev=0;
        for(int s=0;s<k/32;++s){
            uint8_t aa[32],bb[32];const uint8_t* ar=a.data()+size_t(r)*k+s*32,*br=b.data()+size_t(c)*k+s*32;
            if(chain>=384){for(int i=0;i<32;++i){unsigned x=rnd()&255,y=rnd()&255;if((x&127)==127)x^=1;if((y&127)==127)y^=1;
                if(chain>=576&&s%4==0){x=(i&1)?126:254;y=126;}if(chain>=672&&i%5==0)x=0;aa[i]=uint8_t(x);bb[i]=uint8_t(y);}ar=aa;br=bb;}
            int64_t raw=0;int d0=0,d1=0,d2=0,sa=0,sb=0;
            for(int i=0;i<32;++i){int x=fixed_fp8(ar[i]),y=fixed_fp8(br[i]),u=digit257_37(x),v=digit257_37(y);
                raw+=int64_t(x)*y;d0+=digit37<255>(x)*digit37<255>(y);d1+=digit37<253>(x)*digit37<253>(y);d2+=u*v;sa+=u;sb+=v;}
            int64_t x=model37<false>(ar,br,0,16),y=model37<false>(ar,br,16,16);
            float f0=float(x)/262144.0f,f1=float(y)/262144.0f;
            auto ap=make_planes(ar),bp=make_planes(br);int ra=range37(ap),rb=range37(bp);
            Result37 q[5]={
                replay37<0>(ar,br,prev,prep37<0>(ar,br,ap,bp,prev,ra,rb),f0,f1,d0,d1,sa,sb),
                replay37<1>(ar,br,prev,prep37<1>(ar,br,ap,bp,prev,ra,rb),f0,f1,d0,d2,sa,sb),
                replay37<2>(ar,br,prev,prep37<2>(ar,br,ap,bp,prev,ra,rb),f0,f1,d0,d2,sa,sb),
                replay37<3>(ar,br,prev,prep37<3>(ar,br,ap,bp,prev,ra,rb),f0,f1,d0,d2,sa,sb),
                replay37<4>(ar,br,prev,prep37<4>(ar,br,ap,bp,prev,ra,rb),f0,f1,d0,d2,sa,sb)};
            uint32_t want=group(ar,br,prev);int64_t er=abs37(rawf37(sum37(f0,f1))-raw);
            for(int j=0;j<5;++j){bad+=q[j].value!=want;bbad+=er>q[j].error_bound;++p[j][q[j].path];}
            if(bad||bbad){std::printf("[V37_CPU_GATE] chain=%d group=%d oracle_bad=%llu bound_bad=%llu FAIL\n",chain,s,bad,bbad);return false;}
            prev=want;++groups;
        }
    }
    for(int j=0;j<5;++j)std::printf("[V37_CPU_GATE] mode=%d pairs=%zu groups=%llu fallback=%llu plane=%llu range=%llu empty=%llu oracle_bad=0 bound_bad=0 PASS\n",j,pairs,groups,p[j][0],p[j][1],p[j][2],p[j][3]);
    return true;
}
template<int R,int C,int MODE,int CHUNK,int PROFILE=0> __global__ void ada_scan37(
 const uint8_t* a,const uint8_t* b,int m,int n,int k,const uint32_t* key,const uint32_t* bound,
 uint32_t* count,uint32_t* hits,uint32_t* digests,unsigned long long* stats){
    constexpr int W=R*C,AR=16*R,BR=32*C,ROWS=AR+BR,P=2;
    __shared__ __align__(16) uint8_t src[ROWS][32];
    __shared__ __align__(16) uint16_t half[ROWS][32];
    __shared__ __align__(16) uint8_t enc[P][ROWS][32];
    __shared__ ExpPlanes ep[ROWS];
    __shared__ int rowsum[MODE==0?1:ROWS],ranges[MODE>=2?ROWS:1];
    __shared__ uint32_t table[256];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr;
    int r0=rb*AR,c0=cb*BR,wr=warp/C,wc=warp%C,ng=k/32;
    if(cb>=n/BR)return;
    for(int i=threadIdx.x;i<256;i+=W*32){
        int x=fixed_fp8(uint8_t(i));
        table[i]=uint32_t(half37(uint8_t(i)))|(uint32_t(uint8_t(digit37<255>(x)))<<16)
            |(uint32_t(uint8_t(MODE==0?digit37<253>(x):digit257_37(x)))<<24);
    }
    __syncthreads();
    uint32_t prev[4][4]={};unsigned long long st[9]={},tm[6]={};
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
                if constexpr(MODE!=0)if(p==1){
                    int z=__dp4a(int(q),0x01010101,0);
                    z+=__shfl_xor_sync(0xffffffffu,z,4,8);z+=__shfl_xor_sync(0xffffffffu,z,2,8);z+=__shfl_xor_sync(0xffffffffu,z,1,8);
                    if(!part)rowsum[row]=z;
                }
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
            if(!part){ep[row]=e;if constexpr(MODE>=2)ranges[row]=range37(e);}
        }
        __syncthreads();
        if constexpr(PROFILE==2){if(!lane)tm[0]+=clock64()-tick;}
#pragma unroll
        for(int j=0;j<4;j+=CHUNK){
            if constexpr(PROFILE==2)tick=clock64();
            Prep37 pre[CHUNK][4];
            if constexpr(MODE==3){
#pragma unroll
                for(int c=0;c<CHUNK;++c)for(int q=0;q<4;++q){
                    int row=wr*16+g+(q>=2?8:0),col=AR+wc*32+8*(j+c)+2*t+(q&1);
                    pre[c][q]=prep37<MODE>(src[row],src[col],ep[row],ep[col],prev[j+c][q],ranges[row],ranges[col]);
                }
                if constexpr(PROFILE==2){if(!lane)tm[5]+=clock64()-tick;tick=clock64();}
            }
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
                int sa=0,sb=0,ra=0,rb=0;
                if constexpr(MODE!=0){sa=rowsum[row];sb=rowsum[col];}
                if constexpr(MODE>=2){ra=ranges[row];rb=ranges[col];}
                Prep37 p;
                if constexpr(MODE==3)p=pre[c][q];else p=prep37<MODE>(src[row],src[col],ep[row],ep[col],old,ra,rb);
                auto z=replay37<MODE>(src[row],src[col],old,p,f0[c][q],f1[c][q],ds[0][c][q],ds[1][c][q],sa,sb);
                if constexpr(PROFILE==1){
                    int64_t raw=0;for(int i=0;i<32;++i)raw+=int64_t(fixed_fp8(src[row][i]))*fixed_fp8(src[col][i]);
                    int64_t er=abs37(rawf37(sum37(f0[c][q],f1[c][q]))-raw);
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
        if constexpr(PROFILE==2){if(!lane){tm[4]+=clock64()-end0;for(int i=0;i<6;++i)atomicAdd(stats+i,tm[i]);atomicAdd(stats+6,1ull);}}
    }
}
