// SPDX-License-Identifier: ISC
// Official V4 benchmark: independent dense jobs (16x16x1024). All input
// bytes, roots, keys and reference outputs originate from official zk-pow.
// One warp per 16x8 tile, two warps per job, no cross-job multiplication.
static constexpr int V4K=1024,V4R=16,V4REC=33954;
static constexpr int V4DIGEST=33888,V4BOUND=33920,V4POLICY=33952,V4ACCEPT=33953;
template<int W,bool NATIVE> __global__ void v4_batch_gemm(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,uint32_t* out,int jobs){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*W+threadIdx.x/32,job=tile/2,rows=jobs*16,ng=V4K/32;
    if(job>=jobs)return;
    int r=job*16,c=job*16+(tile&1)*8;
    uint32_t prev[4]={};float f[4]={};
    for(int s=0;s<ng;++s){
        if constexpr(NATIVE)crt_native_mma(a,b,rows,rows,V4K,r,c,32*s,lane,f);
        else{
            int64_t raw[4]={};
#pragma unroll
            for(int p=0;p<5;++p){
                auto af=adj_a8(ad+index15<5,1,16>(p,r+g,s,rows,ng)+4*t,32);
                auto bf=adj_b8(bd+index15<5,1,8>(p,c+g,s,rows,ng)+4*t);
                int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                for(int q=0;q<4;++q)raw[q]+=int64_t(d[q])*toom_weight14<64>(p);
            }
#pragma unroll
            for(int q=0;q<4;++q){
                int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
                prev[q]=replay13(a+size_t(row)*V4K+32*s,b+size_t(col)*V4K+32*s,
                       am[size_t(s)*rows+row].p,bm[size_t(s)*rows+col].p,prev[q],raw[q]);
            }
        }
    }
#pragma unroll
    for(int q=0;q<4;++q){
        int row=g+(q>=2?8:0),col=(tile&1)*8+2*t+(q&1);
        uint32_t v=NATIVE?__float_as_uint(f[q]):prev[q];
        out[size_t(job)*256+row*16+col]=(v&0x7fffffffu)?v:0u;
    }
}
HD inline bool v4_wins(const uint8_t* digest,const uint8_t* bound){
    for(int i=31;i>=0;--i)if(digest[i]!=bound[i])return digest[i]<bound[i];
    return true;
}
HD inline void v4_fold_hash(const uint32_t* mat,const uint8_t* key,uint8_t* msg,uint8_t* digest){
    uint32_t words[16]={},k[8],d[8];
    for(int i=0;i<8;++i)k[i]=uint32_t(key[4*i])|(uint32_t(key[4*i+1])<<8)|(uint32_t(key[4*i+2])<<16)|(uint32_t(key[4*i+3])<<24);
    for(int i=0;i<16;++i)for(int j=0;j<16;++j){
        uint32_t v=words[i]*0x9e3779b1u+mat[i*16+j];words[i]=(v<<13)|(v>>19);
    }
    for(int i=0;i<16;++i)for(int j=0;j<4;++j)msg[4*i+j]=uint8_t(words[i]>>(8*j));
    blake3_keyed64(k,words,d);
    for(int i=0;i<8;++i)for(int j=0;j<4;++j)digest[4*i+j]=uint8_t(d[i]>>(8*j));
}
__global__ void v4_jackpot(const uint32_t* mat,const uint8_t* keys,const uint8_t* bounds,uint8_t* result,uint8_t* msgs,int jobs){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=jobs)return;
    uint8_t digest[32],msg[64];v4_fold_hash(mat+size_t(id)*256,keys+32*id,msg,digest);
    uint8_t* r=result+size_t(id)*33;r[0]=v4_wins(digest,bounds+32*id);
    for(int i=0;i<32;++i)r[i+1]=digest[i];for(int i=0;i<64;++i)msgs[size_t(id)*64+i]=msg[i];
}

// V4.17: exact independent-job geometry; C=2 reuses A fragments across
// both halves of the 16x16 tile. No cross-job products.
template<int W,int C,int L,int B,bool BOUNDS> __global__ void v4_exact17(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,uint32_t* out,int jobs){
    constexpr int TILES=2/C;
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*W+threadIdx.x/32,job=tile/TILES,rows=jobs*16,ng=V4K/32;
    if(job>=jobs)return;
    int r=job*16,c=job*16+(tile%TILES)*8*C;
    uint32_t prev[C][4]={};
    for(int s=0;s<ng;++s){
        int64_t raw[C][4]={};
#pragma unroll
        for(int p=0;p<5;++p){
            auto af=adj_a8(ad+index15<5,L,16>(p,r+g,s,rows,ng)+4*t,32);
#pragma unroll
            for(int j=0;j<C;++j){
                auto bf=adj_b8(bd+index15<5,L,8>(p,c+8*j+g,s,rows,ng)+4*t);
                int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                for(int q=0;q<4;++q)raw[j][q]+=int64_t(d[q])*toom_weight14<B>(p);
            }
        }
#pragma unroll
        for(int j=0;j<C;++j)for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),col=c+8*j+2*t+(q&1);
            const uint8_t* ar=a+size_t(row)*V4K+32*s;
            const uint8_t* br=b+size_t(col)*V4K+32*s;
            const Meta15& aa=am[size_t(s)*rows+row];const Meta15& bb=bm[size_t(s)*rows+col];
            if constexpr(BOUNDS)prev[j][q]=bounded15(ar,br,aa,bb,prev[j][q],raw[j][q]);
            else prev[j][q]=replay13(ar,br,aa.p,bb.p,prev[j][q],raw[j][q]);
        }
    }
#pragma unroll
    for(int j=0;j<C;++j)for(int q=0;q<4;++q){
        int row=g+(q>=2?8:0),col=(tile%TILES)*8*C+8*j+2*t+(q&1);
        uint32_t v=prev[j][q];out[size_t(job)*256+row*16+col]=(v&0x7fffffffu)?v:0u;
    }
}
// Parallel fold: 16 lanes per candidate, independent rows folded in order.
// Only the first lane performs the unchanged BLAKE3 compression.
__global__ void v4_hash17(const uint32_t* mat,const uint8_t* keys,const uint8_t* bounds,
 uint8_t* result,uint8_t* msgs,int jobs){
    int i=blockIdx.x*blockDim.x+threadIdx.x,job=i/16,lane=threadIdx.x&31,row=lane&15;
    if(job>=jobs)return;
    uint32_t v=0;
#pragma unroll
    for(int j=0;j<16;++j){uint32_t x=v*0x9e3779b1u+mat[size_t(job)*256+row*16+j];v=(x<<13)|(x>>19);}
    unsigned mask=__activemask();
    uint32_t words[16];
#pragma unroll
    for(int j=0;j<16;++j)words[j]=__shfl_sync(mask,v,j,16);
    if(row==0){
        uint32_t k[8],d[8];const uint8_t* key=keys+size_t(job)*32;
#pragma unroll
        for(int j=0;j<8;++j)k[j]=uint32_t(key[4*j])|(uint32_t(key[4*j+1])<<8)|(uint32_t(key[4*j+2])<<16)|(uint32_t(key[4*j+3])<<24);
        // BLAKE3 permutes its message array in place. Save the original fold first.
#pragma unroll
        for(int j=0;j<16;++j)for(int x=0;x<4;++x)msgs[size_t(job)*64+j*4+x]=uint8_t(words[j]>>(8*x));
        blake3_keyed64(k,words,d);
        uint8_t* r=result+size_t(job)*33;uint8_t digest[32];
#pragma unroll
        for(int j=0;j<8;++j)for(int x=0;x<4;++x)digest[j*4+x]=uint8_t(d[j]>>(8*x));
        r[0]=v4_wins(digest,bounds+size_t(job)*32);
#pragma unroll
        for(int j=0;j<32;++j)r[j+1]=digest[j];
    }
}


// V4.18: packed table lookup and output-ordered encoding; all five
// evaluation bytes are identical to the exhaustively checked Toom LUT.
static std::vector<uint64_t> v4_pack18(const std::vector<uint8_t>& lut){
    std::vector<uint64_t> out(256);
    for(int i=0;i<256;++i)for(int p=0;p<5;++p)out[i]|=uint64_t(lut[5*i+p])<<(8*p);
    return out;
}
__device__ __forceinline__ ExpPlanes v4_planes18(uint8_t x){
    bool nz=(x&127)!=0;int e=(x>>3)&15;e=e?e:1;ExpPlanes q{};
    q.nz=__ballot_sync(0xffffffffu,nz);
#pragma unroll
    for(int p=0;p<4;++p)q.b[p]=__ballot_sync(0xffffffffu,nz&&(e&(1<<p)));
    return q;
}
template<int L,int T,bool SHARED,bool OUTPUT_ORDER> __global__ void v4_encode18(
 const uint8_t* in,const uint64_t* lut,uint8_t* out,Meta15* meta,int rows){
    __shared__ uint64_t table[SHARED?256:1];
    if constexpr(SHARED){
        for(int i=threadIdx.x;i<256;i+=blockDim.x)table[i]=lut[i];
        __syncthreads();
    }
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32,ng=V4K/32;
    if(id>=rows*ng)return;
    int row=OUTPUT_ORDER?id%rows:id/ng,s=OUTPUT_ORDER?id/rows:id%ng;
    uint8_t x=in[size_t(row)*V4K+s*32+lane];
    uint64_t v=SHARED?table[x]:__ldg(lut+x);
#pragma unroll
    for(int p=0;p<5;++p)out[index15<5,L,T>(p,row,s,rows,ng)+lane]=uint8_t(v>>(8*p));
    ExpPlanes q=v4_planes18(x);
    if(!lane)meta[size_t(s)*rows+row]={q,0,0}; // only replay13 uses this encoder
}
// V4.18: stage S K32 slices per job inside the CTA. No five-plane
// global write or read. All threads participate in both CTA barriers;
// inactive jobs still participate, and never read/write global operands.
template<int W,int J,int S,int B,bool RAW_SHARED> __global__ void v4_fused18(
 const uint8_t* a,const uint8_t* b,const uint64_t* lut,uint32_t* out,int jobs){
    static_assert(W%J==0&&W/J>=2&&32%S==0,"invalid job geometry");
    __shared__ uint64_t table[256];
    __shared__ __align__(16) uint8_t enc[J][S][5][32][32];
    __shared__ __align__(16) uint8_t source[RAW_SHARED?J:1][RAW_SHARED?S:1][RAW_SHARED?32:1][32];
    __shared__ ExpPlanes meta[J][S][32];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    constexpr int PER=W/J;
    int local=warp/PER,role=warp%PER,job=blockIdx.x*J+local;
    if(blockIdx.x*J>=jobs)return;
    for(int i=threadIdx.x;i<256;i+=blockDim.x)table[i]=lut[i];
    __syncthreads();
    uint32_t prev[4]={};
    for(int base=0;base<32;base+=S){
        for(int z=warp;z<J*S*32;z+=W){
            int j=z/(S*32),ss=(z/32)%S,row=z%32,jid=blockIdx.x*J+j;
            uint8_t x=0;
            if(jid<jobs){
                const uint8_t* in=row<16?a:b;
                x=in[(size_t(jid)*16+(row&15))*V4K+(base+ss)*32+lane];
            }
            uint64_t v=table[x];
#pragma unroll
            for(int p=0;p<5;++p)enc[j][ss][p][row][lane]=uint8_t(v>>(8*p));
            if constexpr(RAW_SHARED)source[j][ss][row][lane]=x;
            ExpPlanes q=v4_planes18(x);
            if(!lane)meta[j][ss][row]=q;
        }
        __syncthreads();
        if(job<jobs&&role<2){
#pragma unroll
            for(int ss=0;ss<S;++ss){
                int64_t raw[4]={};
#pragma unroll
                for(int p=0;p<5;++p){
                    auto af=adj_a8(&enc[local][ss][p][g][4*t],32);
                    auto bf=adj_b8(&enc[local][ss][p][16+role*8+g][4*t]);
                    int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                    for(int q=0;q<4;++q)raw[q]+=int64_t(d[q])*toom_weight14<B>(p);
                }
#pragma unroll
                for(int q=0;q<4;++q){
                    int row=g+(q>=2?8:0),col=role*8+2*t+(q&1);
                    const uint8_t* ar=a+(size_t(job)*16+row)*V4K+(base+ss)*32;
                    const uint8_t* br=b+(size_t(job)*16+col)*V4K+(base+ss)*32;
                    if constexpr(RAW_SHARED){ar=source[local][ss][row];br=source[local][ss][16+col];}
                    prev[q]=replay13(ar,br,meta[local][ss][row],meta[local][ss][16+col],prev[q],raw[q]);
                }
            }
        }
        __syncthreads();
    }
    if(job<jobs&&role<2){
#pragma unroll
        for(int q=0;q<4;++q){
            int row=g+(q>=2?8:0),col=role*8+2*t+(q&1);uint32_t v=prev[q];
            out[size_t(job)*256+row*16+col]=(v&0x7fffffffu)?v:0u;
        }
    }
}


// V4.19: job-private synchronization and vectorized FP8->five-plane
// conversion. Each job uses one warp (two column tiles) or a warp pair.
// No global encoded intermediate; identical full E4M3 values and replay.
template<int J,int C,int B,bool VECTOR,bool PAIR,bool RAW,bool GLOBAL_LUT>
__global__ void v4_local19(const uint8_t* a,const uint8_t* b,const uint64_t* lut,uint32_t* out,int jobs){
    constexpr int PER=2/C,W=J*PER;
    __shared__ uint64_t table[GLOBAL_LUT?1:256];
    __shared__ __align__(16) uint8_t enc[J][5][32][32];
    __shared__ __align__(16) uint8_t source[RAW?J:1][RAW?32:1][32];
    __shared__ ExpPlanes meta[J][32];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int local=warp/PER,role=warp%PER,job=blockIdx.x*J+local;
    if constexpr(!GLOBAL_LUT){
        for(int i=threadIdx.x;i<256;i+=blockDim.x)table[i]=lut[i];
        __syncthreads();
    }
    uint32_t prev[C][4]={};
    for(int s=0;s<32;++s){
        if constexpr(VECTOR){
            // Eight lanes per row, four adjacent input bytes per lane.
            // The lane's four exponent bits go to their exact K32 positions.
            int part=lane&7,sub=lane>>3;
            for(int row=role*4+sub;row<32;row+=PER*4){
                uint32_t x=0;
                if(job<jobs){
                    const uint8_t* in=row<16?a:b;
                    x=factor_load4(in+(size_t(job)*16+(row&15))*V4K+s*32+4*part);
                }
                uint64_t v[4];
                uint32_t bits[5]={};
#pragma unroll
                for(int i=0;i<4;++i){
                    uint8_t u=uint8_t(x>>(8*i));
                    v[i]=GLOBAL_LUT?__ldg(lut+u):table[u];
                    bool nz=(u&127)!=0;int e=(u>>3)&15;e=e?e:1;
                    uint32_t z=uint32_t(1)<<(4*part+i);
                    if(nz)bits[4]|=z;
#pragma unroll
                    for(int p=0;p<4;++p)if(nz&&(e&(1<<p)))bits[p]|=z;
                }
#pragma unroll
                for(int p=0;p<5;++p){
                    uint32_t q=0;
#pragma unroll
                    for(int i=0;i<4;++i)q|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
                    *reinterpret_cast<uint32_t*>(&enc[local][p][row][4*part])=q;
                    uint32_t m=bits[p];
                    m|=__shfl_xor_sync(0xffffffffu,m,4,8);
                    m|=__shfl_xor_sync(0xffffffffu,m,2,8);
                    m|=__shfl_xor_sync(0xffffffffu,m,1,8);
                    if(!part){if(p==4)meta[local][row].nz=m;else meta[local][row].b[p]=m;}
                }
                if constexpr(RAW)*reinterpret_cast<uint32_t*>(&source[local][row][4*part])=x;
            }
        }else{
            for(int row=role;row<32;row+=PER){
                uint8_t x=0;
                if(job<jobs){
                    const uint8_t* in=row<16?a:b;
                    x=in[(size_t(job)*16+(row&15))*V4K+s*32+lane];
                }
                uint64_t v=GLOBAL_LUT?__ldg(lut+x):table[x];
#pragma unroll
                for(int p=0;p<5;++p)enc[local][p][row][lane]=uint8_t(v>>(8*p));
                if constexpr(RAW)source[local][row][lane]=x;
                ExpPlanes q=v4_planes18(x);if(!lane)meta[local][row]=q;
            }
        }
        // Every warp/lane of each job executes both barriers even on tail jobs.
        if constexpr(PER==1)__syncwarp();
        else if constexpr(PAIR){int id=local+1;asm volatile("bar.sync %0, 64;"::"r"(id):"memory");}
        else __syncthreads();
        if(job<jobs){
            int64_t raw[C][4]={};
#pragma unroll
            for(int p=0;p<5;++p){
                auto af=adj_a8(&enc[local][p][g][4*t],32);
#pragma unroll
                for(int j=0;j<C;++j){
                    auto bf=adj_b8(&enc[local][p][16+(role*C+j)*8+g][4*t]);
                    int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                    for(int q=0;q<4;++q)raw[j][q]+=int64_t(d[q])*toom_weight14<B>(p);
                }
            }
#pragma unroll
            for(int j=0;j<C;++j)for(int q=0;q<4;++q){
                int row=g+(q>=2?8:0),col=(role*C+j)*8+2*t+(q&1);
                const uint8_t* ar=a+(size_t(job)*16+row)*V4K+s*32;
                const uint8_t* br=b+(size_t(job)*16+col)*V4K+s*32;
                if constexpr(RAW){ar=source[local][row];br=source[local][16+col];}
                prev[j][q]=replay13(ar,br,meta[local][row],meta[local][16+col],prev[j][q],raw[j][q]);
            }
        }
        if constexpr(PER==1)__syncwarp();
        else if constexpr(PAIR){int id=local+1;asm volatile("bar.sync %0, 64;"::"r"(id):"memory");}
        else __syncthreads();
    }
    if(job<jobs){
#pragma unroll
        for(int j=0;j<C;++j)for(int q=0;q<4;++q){
            int row=g+(q>=2?8:0),col=(role*C+j)*8+2*t+(q&1);uint32_t v=prev[j][q];
            out[size_t(job)*256+row*16+col]=(v&0x7fffffffu)?v:0u;
        }
    }
}


// Exhaustively check every possible byte in each of four positions, then
// every 4-byte mask pattern. The nibble gather is linear in disjoint bits.
static bool v4_meta20_gate(){
    for(unsigned x=0;x<256;++x){
        unsigned nz=(((x&127u)+127u)&128u)>>7;
        unsigned ex=(x>>3)&15u,en=((ex+127u)&128u)>>7;
        ex|=(~en)&nz;
        if(nz!=unsigned((x&127u)!=0)|| (nz&&ex!=(((x>>3)&15u)?((x>>3)&15u):1u)))return false;
    }
    for(unsigned m=0;m<16;++m){
        uint32_t q=0;
        for(int i=0;i<4;++i)q|=((m>>i)&1u)<<(8*i);
        if(((q*0x01020408u)>>24)!=m)return false;
    }
    return true;
}
template<int J,int C,int B,bool RAW,bool GLOBAL_LUT,int PAD,bool REDUCE,bool PACKED_META>
__global__ void v4_local20(const uint8_t* a,const uint8_t* b,const uint64_t* lut,uint32_t* out,int jobs){
    constexpr int PER=2/C,W=J*PER,STRIDE=32+PAD;
    __shared__ uint64_t table[GLOBAL_LUT?1:256];
    __shared__ __align__(16) uint8_t enc[J][5][32][STRIDE];
    __shared__ __align__(16) uint8_t source[RAW?J:1][RAW?32:1][STRIDE];
    __shared__ ExpPlanes meta[J][32];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int local=warp/PER,role=warp%PER,job=blockIdx.x*J+local;
    if constexpr(!GLOBAL_LUT){
        for(int i=threadIdx.x;i<256;i+=blockDim.x)table[i]=lut[i];
        __syncthreads();
    }
    uint32_t prev[C][4]={};
    for(int s=0;s<32;++s){
        // 8 lanes per row; vector input and vector shared stores.
        int part=lane&7,sub=lane>>3;
        for(int row=role*4+sub;row<32;row+=PER*4){
            uint32_t x=0;
            if(job<jobs){
                const uint8_t* in=row<16?a:b;
                x=factor_load4(in+(size_t(job)*16+(row&15))*V4K+s*32+4*part);
            }
            uint64_t v[4];
            uint32_t bits[5]={};
#pragma unroll
            for(int i=0;i<4;++i){
                uint8_t u=uint8_t(x>>(8*i));
                v[i]=GLOBAL_LUT?__ldg(lut+u):table[u];
                if constexpr(!PACKED_META){
                    bool nz=(u&127)!=0;int e=(u>>3)&15;e=e?e:1;
                    uint32_t z=uint32_t(1)<<(4*part+i);
                    if(nz)bits[4]|=z;
#pragma unroll
                    for(int p=0;p<4;++p)if(nz&&(e&(1<<p)))bits[p]|=z;
                }
            }
            if constexpr(PACKED_META){
                // In each byte, add 127 to magnitude: high bit is set iff
                // nonzero. No carry crosses a byte (maximum sum is 254).
                uint32_t nz=(((x&0x7f7f7f7fu)+0x7f7f7f7fu)&0x80808080u)>>7;
                uint32_t ex=(x>>3)&0x0f0f0f0fu;
                uint32_t en=((ex+0x7f7f7f7fu)&0x80808080u)>>7;
                ex|=(~en)&nz; // e=0 subnormal exponent becomes one
#pragma unroll
                for(int p=0;p<4;++p){
                    uint32_t q=(ex>>p)&nz&0x01010101u;
                    bits[p]=((q*0x01020408u)>>24)<<(4*part);
                }
                bits[4]=((nz*0x01020408u)>>24)<<(4*part);
            }
#pragma unroll
            for(int p=0;p<5;++p){
                uint32_t q=0;
#pragma unroll
                for(int i=0;i<4;++i)q|=uint32_t(uint8_t(v[i]>>(8*p)))<<(8*i);
                *reinterpret_cast<uint32_t*>(&enc[local][p][row][4*part])=q;
                uint32_t m=bits[p];
                if constexpr(REDUCE)m=__reduce_or_sync(0xffu<<(8*sub),m);
                else{
                    m|=__shfl_xor_sync(0xffffffffu,m,4,8);
                    m|=__shfl_xor_sync(0xffffffffu,m,2,8);
                    m|=__shfl_xor_sync(0xffffffffu,m,1,8);
                }
                if(!part){if(p==4)meta[local][row].nz=m;else meta[local][row].b[p]=m;}
            }
            if constexpr(RAW)*reinterpret_cast<uint32_t*>(&source[local][row][4*part])=x;
        }
        // Every warp/lane of each job executes both barriers even on tail jobs.
        if constexpr(PER==1)__syncwarp();
        else __syncthreads();
        if(job<jobs){
            int64_t raw[C][4]={};
#pragma unroll
            for(int p=0;p<5;++p){
                auto af=adj_a8(&enc[local][p][g][4*t],STRIDE);
#pragma unroll
                for(int j=0;j<C;++j){
                    auto bf=adj_b8(&enc[local][p][16+(role*C+j)*8+g][4*t]);
                    int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                    for(int q=0;q<4;++q)raw[j][q]+=int64_t(d[q])*toom_weight14<B>(p);
                }
            }
#pragma unroll
            for(int j=0;j<C;++j)for(int q=0;q<4;++q){
                int row=g+(q>=2?8:0),col=(role*C+j)*8+2*t+(q&1);
                const uint8_t* ar=a+(size_t(job)*16+row)*V4K+s*32;
                const uint8_t* br=b+(size_t(job)*16+col)*V4K+s*32;
                if constexpr(RAW){ar=source[local][row];br=source[local][16+col];}
                prev[j][q]=replay13(ar,br,meta[local][row],meta[local][16+col],prev[j][q],raw[j][q]);
            }
        }
        if constexpr(PER==1)__syncwarp();
        else __syncthreads();
    }
    if(job<jobs){
#pragma unroll
        for(int j=0;j<C;++j)for(int q=0;q<4;++q){
            int row=g+(q>=2?8:0),col=(role*C+j)*8+2*t+(q&1);uint32_t v=prev[j][q];
            out[size_t(job)*256+row*16+col]=(v&0x7fffffffu)?v:0u;
        }
    }
}

static int v4_bench(const std::string& dir,bool cpu_only,const std::string& results_dir=""){
    std::ifstream f(dir+"/jobs.bin",std::ios::binary);uint8_t prefix[12];
    f.read(reinterpret_cast<char*>(prefix),12);
    if(!f||std::memcmp(prefix,"PRLV4B01",8))throw std::runtime_error("invalid official V4 job bundle");
    int jobs=int(le(prefix+8));if(jobs<1||jobs>4096)throw std::runtime_error("invalid job count");
    std::vector<uint8_t> rec(size_t(jobs)*V4REC);
    f.read(reinterpret_cast<char*>(rec.data()),rec.size());
    if(size_t(f.gcount())!=rec.size()||f.peek()!=EOF)throw std::runtime_error("invalid record length");
    std::vector<uint8_t> a(size_t(jobs)*16*V4K),b(a.size()),keys(size_t(jobs)*32),bounds(keys.size());
    std::vector<uint32_t> ref(size_t(jobs)*256);
    int admissible=0,accepted=0;
    for(int i=0;i<jobs;++i){
        const uint8_t* z=rec.data()+size_t(i)*V4REC;
        std::memcpy(a.data()+size_t(i)*16*V4K,z,16*V4K);
        std::memcpy(b.data()+size_t(i)*16*V4K,z+16*V4K,16*V4K);
        for(int j=0;j<256;++j)ref[size_t(i)*256+j]=le(z+32768+4*j);
        std::memcpy(keys.data()+32*i,z+33792,32);std::memcpy(bounds.data()+32*i,z+V4BOUND,32);
        admissible+=z[V4POLICY];accepted+=z[V4ACCEPT];
    }
    size_t cpu_bad=0,cpu_hash_bad=0;
    for(int i=0;i<jobs;++i){
        uint32_t mat[256];uint8_t msg[64],digest[32];const uint8_t* z=rec.data()+size_t(i)*V4REC;
        for(int r=0;r<16;++r)for(int c=0;c<16;++c){
            uint32_t x=dot(a.data()+size_t(i*16+r)*V4K,b.data()+size_t(i*16+c)*V4K,V4K);
            mat[r*16+c]=x;cpu_bad+=x!=ref[size_t(i)*256+r*16+c];
        }
        v4_fold_hash(mat,keys.data()+32*i,msg,digest);
        cpu_hash_bad+=std::memcmp(msg,z+33824,64)!=0||std::memcmp(digest,z+V4DIGEST,32)!=0;
    }
    std::printf("[V4_CPU_GATE] jobs=%d policy_admissible=%d official_accepted=%d cells_bad=%zu jackpot_bad=%zu %s\n",jobs,admissible,accepted,cpu_bad,cpu_hash_bad,(cpu_bad||cpu_hash_bad)?"FAIL":"PASS");
    if(cpu_bad||cpu_hash_bad||!accepted)return 4;
    bool meta20=v4_meta20_gate();
    std::printf("[META20_CPU] packed_exponent_and_nibble_gate=%s\n",meta20?"PASS":"FAIL");
    if(!meta20)return 4;
    if(cpu_only)return 0;
    int count=0,tested=0;ck(cudaGetDeviceCount(&count));bool fail=false;
    auto lut=toom_table14<64>(),lut80=toom_table14<80>();
    auto packed=v4_pack18(lut),packed80=v4_pack18(lut80);
    for(int dev=0;dev<count;++dev){
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
        bool native=prop.major==12&&prop.minor==0;
        if(!native&&!(prop.major==8&&prop.minor==9))continue;
        ++tested;ck(cudaSetDevice(dev));
        Buffer<uint8_t> da(a.size()),db(b.size()),dk(keys.size()),dt(bounds.size()),la(lut.size());
        Buffer<uint8_t> ad(native?1:a.size()*5),bd(native?1:b.size()*5),result(size_t(jobs)*33),msgs(size_t(jobs)*64);
        Buffer<Meta15> am(native?1:a.size()/32),bm(native?1:b.size()/32);
        Buffer<uint32_t> out(ref.size());
        ck(cudaMemcpy(da.p,a.data(),a.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(db.p,b.data(),b.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dk.p,keys.data(),keys.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(dt.p,bounds.data(),bounds.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(la.p,lut.data(),lut.size(),cudaMemcpyHostToDevice));
        Buffer<uint64_t> lpack(packed.size()),lpack80(packed80.size());
        ck(cudaMemcpy(lpack.p,packed.data(),packed.size()*8,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(lpack80.p,packed80.data(),packed80.size()*8,cudaMemcpyHostToDevice));
        Buffer<uint8_t> l80(lut80.size());
        ck(cudaMemcpy(l80.p,lut80.data(),lut80.size(),cudaMemcpyHostToDevice));
        std::vector<uint32_t> got(ref.size());std::vector<uint8_t> gr(size_t(jobs)*33),gm(size_t(jobs)*64),best_result;
        Timer timer;
        auto measure=[&](auto&& fn){
            auto timed=[&](int reps){
                ck(cudaEventRecord(timer.a));for(int i=0;i<reps;++i)fn();ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
                float ms=0;ck(cudaEventElapsedTime(&ms,timer.a,timer.b));return ms/reps;
            };
            for(int i=0;i<3;++i)fn();ck(cudaDeviceSynchronize());
            float cal=timed(4);int reps=std::max(4,std::min(1000,int(100.0f/std::max(cal,0.0001f))));
            float ts[3]={timed(reps),timed(reps),timed(reps)};std::sort(ts,ts+3);if(ts[2]>1.15f*ts[0])std::printf("[TIMING_SPREAD20] device=%d min_ms=%.6f median_ms=%.6f max_ms=%.6f reps=%d\n",dev,ts[0],ts[1],ts[2],reps);return ts[1];
        };
        const char* best_name="";float best=1e30f;float best_encode=0,best_gemm=0,best_hash=0;bool best_fused=false;
        auto test=[&](const char* name,auto&& prep,auto&& gemm,auto&& hash,bool fused=false){
            auto launch=[&](){prep();gemm();hash();ck(cudaGetLastError());};
            launch();ck(cudaDeviceSynchronize());
            ck(cudaMemcpy(got.data(),out.p,got.size()*4,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(gr.data(),result.p,gr.size(),cudaMemcpyDeviceToHost));ck(cudaMemcpy(gm.data(),msgs.p,gm.size(),cudaMemcpyDeviceToHost));
            size_t bad=compare(got,ref,name,dev,V4K,16),hashbad=0,msgbad=0,digestbad=0,hitbad=0,hits=0,expected_accepted=0;
            for(int i=0;i<jobs;++i){
                const uint8_t* z=rec.data()+size_t(i)*V4REC;
                bool dbad=std::memcmp(gr.data()+size_t(i)*33+1,z+V4DIGEST,32)!=0;
                bool mbad=std::memcmp(gm.data()+size_t(i)*64,z+33824,64)!=0;
                digestbad+=dbad;msgbad+=mbad;hashbad+=dbad||mbad;
                bool h=gr[size_t(i)*33]!=0;hits+=h;hitbad+=h!=v4_wins(z+V4DIGEST,z+V4BOUND);
                expected_accepted+=h&&z[V4POLICY];
            }
            bool ok=!bad&&!hashbad&&!hitbad&&expected_accepted==size_t(accepted);
            std::printf("[V4_GPU_GATE] device=%d name=%s backend=%s cells_bad=%zu jackpot_bad=%zu hit_bad=%zu gpu_hits=%zu expected_official_accepted=%zu %s\n",dev,prop.name,name,bad,hashbad,hitbad,hits,expected_accepted,ok?"PASS":"FAIL");
            std::printf("[V4_FOLD20] device=%d backend=%s message_bad=%zu digest_bad=%zu\n",dev,name,msgbad,digestbad);
            if(!ok){fail=true;return;}
            float ms=measure(launch);
            // Stage times are measured independently, not an additive decomposition.
            float ep=(native||fused)?0:measure(prep);
            prep();ck(cudaDeviceSynchronize());float gp=measure(gemm);
            gemm();ck(cudaDeviceSynchronize());float hp=measure(hash);
            double rate=double(jobs)*1000.0/ms;
            std::printf("[V4_STAGE20] device=%d backend=%s encode_ms=%.6f gemm_or_fused_ms=%.6f jackpot_ms=%.6f full_ms=%.6f candidate_tiles_s=%.3f TMAC_s=%.6f fused=%d\n",dev,name,ep,gp,hp,ms,rate,rate*256*V4K/1e12,int(fused));
            if(ms<best){best=ms;best_name=name;best_result=gr;best_encode=ep;best_gemm=gp;best_hash=hp;best_fused=fused;}
        };
        auto serial_hash=[&](){v4_jackpot<<<(jobs+127)/128,128>>>(out.p,dk.p,dt.p,result.p,msgs.p,jobs);ck(cudaGetLastError());};
        auto parallel_hash=[&](){v4_hash17<<<(jobs*16+127)/128,128>>>(out.p,dk.p,dt.p,result.p,msgs.p,jobs);ck(cudaGetLastError());};
        if(native){
            test("NATIVE_FP8",[](){},[&](){v4_batch_gemm<4,true><<<(jobs*2+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,out.p,jobs);ck(cudaGetLastError());},serial_hash);
            test("NATIVE_FP8_MATCHED_HASH",[](){},[&](){v4_batch_gemm<4,true><<<(jobs*2+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash);
        }else{
            test("TOOM64_SLAB",[&](){
                encode15<5,1,16><<<(int(a.size())+127)/128,128>>>(da.p,la.p,ad.p,am.p,jobs*16,V4K);
                encode15<5,1,8><<<(int(b.size())+127)/128,128>>>(db.p,la.p,bd.p,bm.p,jobs*16,V4K);ck(cudaGetLastError());
            },[&](){v4_batch_gemm<4,false><<<(jobs*2+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,out.p,jobs);ck(cudaGetLastError());},serial_hash);
            test("TOOM64_TILE_16x16_8W",[&](){
                encode15<5,2,16><<<(int(a.size())+127)/128,128>>>(da.p,la.p,ad.p,am.p,jobs*16,V4K);
                encode15<5,2,8><<<(int(b.size())+127)/128,128>>>(db.p,la.p,bd.p,bm.p,jobs*16,V4K);ck(cudaGetLastError());
            },[&](){v4_exact17<8,2,2,64,false><<<(jobs*1+7)/8,256>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,out.p,jobs);ck(cudaGetLastError());},serial_hash);
            test("TOOM64_TILE_16x16_HASH",[&](){
                encode15<5,2,16><<<(int(a.size())+127)/128,128>>>(da.p,la.p,ad.p,am.p,jobs*16,V4K);
                encode15<5,2,8><<<(int(b.size())+127)/128,128>>>(db.p,la.p,bd.p,bm.p,jobs*16,V4K);ck(cudaGetLastError());
            },[&](){v4_exact17<4,2,2,64,false><<<(jobs*1+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash);
            test("FUSED18_4W_2J_1K32_64",[](){},[&](){v4_fused18<4,2,1,64,false><<<(jobs+1)/2,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("FUSED18_8W_2J_2K32_64_RAW_SHARED",[](){},[&](){v4_fused18<8,2,2,64,true><<<(jobs+1)/2,256>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("FUSED18_4W_1J_2K32_64_RAW_SHARED",[](){},[&](){v4_fused18<4,1,2,64,true><<<(jobs+0)/1,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL19_1J_16x8_VEC_SYNC_64",[](){},[&](){v4_local19<1,1,64,true,false,false,false><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL19_2J_16x8_VEC_SYNC_64",[](){},[&](){v4_local19<2,1,64,true,false,false,false><<<(jobs+1)/2,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL19_4J_16x16_VEC_SYNC_64",[](){},[&](){v4_local19<4,2,64,true,false,false,false><<<(jobs+3)/4,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL19_4J_16x16_VEC_SYNC_64_RAW",[](){},[&](){v4_local19<4,2,64,true,false,true,false><<<(jobs+3)/4,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P4_SHFL_BYTE_64",[](){},[&](){v4_local20<1,1,64,false,false,4,false,false><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P8_SHFL_BYTE_64",[](){},[&](){v4_local20<1,1,64,false,false,8,false,false><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P12_SHFL_BYTE_64",[](){},[&](){v4_local20<1,1,64,false,false,12,false,false><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P4_RED_BYTE_64",[](){},[&](){v4_local20<1,1,64,false,false,4,true,false><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P4_SHFL_BITS_64",[](){},[&](){v4_local20<1,1,64,false,false,4,false,true><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P4_RED_BITS_64",[](){},[&](){v4_local20<1,1,64,false,false,4,true,true><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P4_RED_BITS_64_RAW",[](){},[&](){v4_local20<1,1,64,true,false,4,true,true><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P4_RED_BITS_64_LDG",[](){},[&](){v4_local20<1,1,64,false,true,4,true,true><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_2J_16x8_P4_RED_BITS_64",[](){},[&](){v4_local20<2,1,64,false,false,4,true,true><<<(jobs+1)/2,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_2J_16x8_P4_RED_BITS_64_RAW",[](){},[&](){v4_local20<2,1,64,true,false,4,true,true><<<(jobs+1)/2,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_2J_16x8_P12_RED_BITS_64",[](){},[&](){v4_local20<2,1,64,false,false,12,true,true><<<(jobs+1)/2,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P4_RED_BITS_80",[](){},[&](){v4_local20<1,1,80,false,false,4,true,true><<<(jobs+0)/1,64>>>(da.p,db.p,lpack80.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_2J_16x16_P4_RED_BITS_64",[](){},[&](){v4_local20<2,2,64,false,false,4,true,true><<<(jobs+1)/2,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_4J_16x16_P4_RED_BITS_64_RAW",[](){},[&](){v4_local20<4,2,64,true,false,4,true,true><<<(jobs+3)/4,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_4J_16x16_P12_RED_BITS_64_RAW",[](){},[&](){v4_local20<4,2,64,true,false,12,true,true><<<(jobs+3)/4,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_4J_16x16_P4_RED_BITS_80_RAW",[](){},[&](){v4_local20<4,2,80,true,false,4,true,true><<<(jobs+3)/4,128>>>(da.p,db.p,lpack80.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL20_1J_16x8_P0_RED_BITS_64",[](){},[&](){v4_local20<1,1,64,false,false,0,true,true><<<(jobs+0)/1,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("LOCAL19_REPEAT",[](){},[&](){v4_local19<1,1,64,true,false,false,false><<<jobs,64>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            test("FUSED18_REPEAT",[](){},[&](){v4_fused18<4,2,1,64,false><<<(jobs+1)/2,128>>>(da.p,db.p,lpack.p,out.p,jobs);ck(cudaGetLastError());},parallel_hash,true);
            // Native SM89 is deliberately incompatible: performance denominator only.
            // Never eligible for the result file or official proof verification.
            auto ada_native=[&](){v4_batch_gemm<4,true><<<(jobs*2+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,out.p,jobs);parallel_hash();};
            float native_ms=measure(ada_native);
            auto native_serial=[&](){v4_batch_gemm<4,true><<<(jobs*2+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,out.p,jobs);serial_hash();};
            float native_serial_ms=measure(native_serial);
            std::printf("[ADA_NATIVE20_SERIAL] device=%d median_ms=%.6f TMAC_s=%.6f compatible=0 scope=diagnostic_only\n",dev,native_serial_ms,double(jobs)*256*V4K/(double(native_serial_ms)*1e9));
            std::printf("[ADA_NATIVE20] device=%d median_ms=%.6f TMAC_s=%.6f compatible=0 exact_ratio=%.6f goal=0.80 scope=same_job_native_gemm_jackpot\n",dev,native_ms,double(jobs)*256*V4K/(double(native_ms)*1e9),native_ms/best);
        }
        if(best_result.empty()){fail=true;continue;}
        std::string path=(results_dir.empty()?dir:results_dir)+"/gpu-"+std::to_string(dev)+".bin";
        std::ofstream output(path,std::ios::binary);output.write(reinterpret_cast<const char*>(best_result.data()),best_result.size());output.close();
        if(!output)throw std::runtime_error("cannot write "+path);
        double rate=double(jobs)*1000.0/best;
        std::printf("[V4_GPU_BENCH] device=%d name=%s backend=%s jobs=%d median_ms=%.6f candidate_tiles_s=%.3f TMAC_s=%.6f scope=preloaded_independent_jobs_encode_gemm_jackpot_only result=%s\n",
          dev,prop.name,best_name,jobs,best,rate,rate*256*V4K/1e12,path.c_str());
        std::printf("[V4_BEST_STAGE20] device=%d backend=%s encode_ms=%.6f gemm_or_fused_ms=%.6f jackpot_ms=%.6f fused=%d\n",dev,best_name,best_encode,best_gemm,best_hash,int(best_fused));
    }
    if(!tested)throw std::runtime_error("no SM89/SM120 GPU");
    return fail?3:0;
}
