template<int M> HD constexpr int sparse_width29(){return M==0||M==1||M>=5?7:M==4?9:10;}
template<int M> HD constexpr int sparse_bytes29(){return M==0||M==1?32:64;}
template<int M> HD inline int sparse_shift29(int mx){
    if constexpr(M==1||M==5)return 10;
    if constexpr(M==6)return 11;
    if constexpr(M==3)return 8;
    return high_shift(mx,sparse_width29<M>());
}
template<int M> HD inline int sparse_h29(int x,int sh){
    int h=high_limb(x,sh);if constexpr(M==1||M>=5){if(h>127)h=127;if(h< -127)h=-127;}return h;
}
template<int M> HD inline int sparse_l29(int x,int h,int sh){
    if constexpr(M<5)return 0;
    int r=x-h*(1<<sh),z=h+r;
    return r>=-127&&r<=127&&z>=-127&&z<=127?r:0;
}
template<int M> HD inline Sparse29 sparse_meta29_cpu(const uint8_t* p){
    int mx=0,ex=0;for(int i=0;i<32;++i){int x=fixed_fp8(p[i]);int ax=x<0?-x:x;if(ax>mx)mx=ax;if(x){int e=(p[i]>>3)&15;e=e?e:1;if(e>ex)ex=e;}}
    int sh=sparse_shift29<M>(mx);uint32_t miss=0,low=0;
    for(int i=0;i<32;++i){int x=fixed_fp8(p[i]),h=sparse_h29<M>(x,sh),l=sparse_l29<M>(x,h,sh);if(x!=h*(1<<sh)+l)miss|=uint32_t(1)<<i;if(l)low|=uint32_t(1)<<i;}
    return {make_planes(p),miss,low,sh,ex};
}
template<int M> __global__ void sparse_pack29(const uint8_t* in,uint8_t* packed,Sparse29* meta,int rows,int k){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32,ng=k/32;
    if(id>=rows*ng)return;
    int row=id/ng,s=id%ng;uint8_t u=in[32*size_t(id)+lane];int x=fixed_fp8(u);
    int maxval=__reduce_max_sync(0xffffffffu,x<0?-x:x),sh=sparse_shift29<M>(maxval),h=sparse_h29<M>(x,sh),l=sparse_l29<M>(x,h,sh);
    uint32_t miss=__ballot_sync(0xffffffffu,x!=h*(1<<sh)+l),low=__ballot_sync(0xffffffffu,l!=0);
    ExpPlanes p{};p.nz=__ballot_sync(0xffffffffu,x!=0);int e=(u>>3)&15;e=e?e:1;
#pragma unroll
    for(int j=0;j<4;++j)p.b[j]=__ballot_sync(0xffffffffu,x&&(e&(1<<j)));
    int hi=__reduce_max_sync(0xffffffffu,x?e:0);
    size_t pos=size_t(s)*rows+row;auto out=packed+pos*sparse_bytes29<M>();
    if constexpr(M==0||M==1)out[lane]=uint8_t(h);
    else if constexpr(M>=5){out[lane]=uint8_t(h);out[32+lane]=uint8_t(h+l);}
    else reinterpret_cast<uint16_t*>(out)[lane]=scaled_half_bits(h);
    if(!lane)meta[pos]={p,miss,low,sh,hi};
}
// Directly accumulate in the official anchor's integer units, not in the
// unscaled fixed-point lattice. Every omitted term is replaced EXACTLY by
// its individually truncated original product. The high-limb dot is an
// integer, never an approximate floating point accumulation.
template<int M> HD inline uint32_t sparse_finish29(const uint8_t* a,const uint8_t* b,const Sparse29& aa,const Sparse29& bb,uint32_t prev,int high,int extra){
    uint32_t active=aa.p.nz&bb.p.nz;if(!active)return prev;
    Term ct=carry(prev);int anchor=ct.sig?ct.exp:-139;
    if(anchor<aa.hi+bb.hi-14){int top=plane_max(add_planes(aa.p,bb.p));if(top>anchor)anchor=top;}
    int q=anchor-7,S=aa.shift+bb.shift,d=S-q;
    // Rare pathological carry/low-only groups use the original scalar
    // specification. Also bounds shift operations and signed intermediates.
    if(d<0||d>25)return group(a,b,prev);
    int64_t scale=int64_t(1)<<d,sum=int64_t(high)*scale+aligned(ct,anchor);
    uint32_t mask=aa.miss|bb.miss;
    int64_t cross_scale=0;
    if constexpr(M>=5){
        // z=h+l, zA*zB-hA*hB = cross+low*low. The low*low intersection
        // is explicitly corrected, not approximated. If cross lattice
        // is finer than the anchor, discard second dot for this cell and
        // restore ALL low terms from original bytes (exact fallback).
        int cross_shift=aa.shift-q;
        if(cross_shift>=0&&cross_shift<=25&&aa.shift==bb.shift){
            cross_scale=int64_t(1)<<cross_shift;
            sum+=int64_t(extra-high)*cross_scale;mask|=aa.low&bb.low;
        }else mask|=aa.low|bb.low;
    }
    mask&=active;
    while(mask){
        int i=first32(mask);mask&=mask-1;
        int x=fixed_fp8(a[i]),y=fixed_fp8(b[i]),ha=sparse_h29<M>(x,aa.shift),hb=sparse_h29<M>(y,bb.shift);
        int hh=ha*hb;int64_t base=int64_t(hh)*scale;
        if constexpr(M>=5)if(cross_scale){
            int za=ha+sparse_l29<M>(x,ha,aa.shift),zb=hb+sparse_l29<M>(y,hb,bb.shift);
            base+=int64_t(za*zb-hh)*cross_scale;
        }
        sum+=aligned(product(a[i],b[i]),anchor)-base;
    }
#ifdef __CUDA_ARCH__
    return finish_normal(sum,anchor);
#else
    return finish_window(sum,anchor);
#endif
}
template<int M> static bool sparse_gate29(const std::vector<uint8_t>& reala,const std::vector<uint8_t>& realb){
    if(reala.size()<4096||realb.size()<4096)return false;
    uint32_t state=0x1f2e3d4cu;auto rng=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
    const int trials=1536;uint64_t miss=0,low=0,cells=0,extra_use=0,fallback=0;
    for(int trial=0;trial<trials;++trial){
        uint8_t a[32],b[32];uint32_t prev=0,ref=0;
        for(int g=0;g<128;++g){
            for(int i=0;i<32;++i){
                if(trial<768){
                    // Real official quantized rows, same K32 offset; vary
                    // rows between K4096 dots and retain true carry chain.
                    size_t ra=size_t(trial*37)%(reala.size()/4096),rb=size_t(trial*61)%(realb.size()/4096);
                    a[i]=reala[ra*4096+g*32+i];b[i]=realb[rb*4096+g*32+i];
                }else{
                    uint8_t x=uint8_t(rng()),y=uint8_t(rng());if((x&127)==127)x^=1;if((y&127)==127)y^=1;
                    if(trial%7==0){x=uint8_t(rng()&7);y=uint8_t(rng()&7);}
                    if(trial%7==1){x=uint8_t((rng()&128)|126);y=uint8_t((rng()&128)|126);}
                    if(trial%7==2){x=uint8_t((rng()&135)|32);y=uint8_t((rng()&135)|104);}
                    if(trial%7==3){x=uint8_t((rng()&135)|104);y=uint8_t((rng()&135)|32);}
                    if(trial%7==4){x=uint8_t((rng()&135)|32);y=uint8_t((rng()&135)|32);}
                    if(trial%7==5){y=x^128;}
                    a[i]=x;b[i]=y;
                }
            }
            auto aa=sparse_meta29_cpu<M>(a),bb=sparse_meta29_cpu<M>(b);
            int high=0,z=0;
            for(int i=0;i<32;++i){
                int x=fixed_fp8(a[i]),y=fixed_fp8(b[i]),ha=sparse_h29<M>(x,aa.shift),hb=sparse_h29<M>(y,bb.shift);
                if(std::abs(ha)>((1<<sparse_width29<M>())-1)||std::abs(hb)>((1<<sparse_width29<M>())-1))return false;
                int za=ha+sparse_l29<M>(x,ha,aa.shift),zb=hb+sparse_l29<M>(y,hb,bb.shift);
                if(M>=5&&(std::abs(za)>127||std::abs(zb)>127))return false;
                high+=ha*hb;z+=za*zb;
            }
            auto pp=add_planes(aa.p,bb.p);Term ct=carry(prev);int anchor=plane_max(pp);if(ct.sig&&ct.exp>anchor)anchor=ct.exp;
            int q=anchor-7,d=aa.shift+bb.shift-q;
            if(trial<768){
                ++cells;miss+=pop32((aa.miss|bb.miss)&pp.nz);low+=pop32((aa.low|bb.low)&pp.nz);
                fallback+=d<0||d>25;
                if(M>=5&&q<=aa.shift&&q>=aa.shift-25&&d>=0&&d<=25)++extra_use;
            }
            prev=sparse_finish29<M>(a,b,aa,bb,prev,high,z);ref=group(a,b,ref);
            if(prev!=ref&&((prev|ref)&0x7fffffffu)){
                std::printf("[SPARSE29_CPU_GATE] mode=%d trial=%d group=%d got=%08x expected=%08x FAIL\n",M,trial,g,prev,ref);return false;
            }
        }
    }
    std::printf("[SPARSE29_CPU_GATE] mode=%d checked_groups=%d real_groups=%llu miss_pct=%.5f low_pct=%.5f scalar_fallback_pct=%.5f dual_active_pct=%.5f PASS\n",M,trials*128,(unsigned long long)cells,100.0*miss/(32.0*cells),100.0*low/(32.0*cells),100.0*fallback/cells,100.0*extra_use/cells);
    return true;
}
template<int R,int C,int SPLIT,int M> __global__ void ada_sparse29(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,const Sparse29* am,const Sparse29* bm,
 int m,int n,int k,const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests){
    constexpr int W=R*C*SPLIT,AR=16*R,BR=32*C,ROWS=AR+BR,J=4/SPLIT,BYTES=sparse_bytes29<M>();
    static_assert(W<=8&&(SPLIT==1||SPLIT==2||SPLIT==4),"sparse geometry");
    __shared__ __align__(16) uint8_t enc[ROWS][BYTES],src[ROWS][32];
    __shared__ Sparse29 meta[ROWS];
    __shared__ uint32_t cells[SPLIT==1?1:R*C*512];
    int lane=threadIdx.x&31,warp=threadIdx.x/32,g=lane>>2,t=lane&3;
    int nr=m/AR,rb=blockIdx.x%nr,cb=blockIdx.x/nr,wr=(warp/SPLIT)/C,wc=(warp/SPLIT)%C,part_warp=warp%SPLIT;
    int r0=rb*AR,c0=cb*BR,tr=r0/16+wr,tc=c0/32+wc,ng=k/32;
    if(cb>=n/BR)return;
    uint32_t prev[J][4]={};
    for(int s=0;s<ng;++s){
        for(int i=threadIdx.x;i<ROWS*(BYTES/4);i+=W*32){
            int row=i/(BYTES/4),part=i%(BYTES/4);bool ar=row<AR;int idx=ar?r0+row:c0+row-AR,rows=ar?m:n;
            *reinterpret_cast<uint32_t*>(&enc[row][4*part])=factor_load4((ar?ad:bd)+(size_t(s)*rows+idx)*BYTES+4*part);
        }
        for(int i=threadIdx.x;i<ROWS*8;i+=W*32){
            int row=i/8,part=i%8;bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;
            *reinterpret_cast<uint32_t*>(&src[row][4*part])=factor_load4((ar?a:b)+size_t(idx)*k+32*s+4*part);
        }
        for(int row=threadIdx.x;row<ROWS;row+=W*32){
            bool ar=row<AR;int idx=ar?r0+row:c0+row-AR;meta[row]=(ar?am:bm)[size_t(s)*(ar?m:n)+idx];
        }
        __syncthreads();
        // Replay each 16x8 fragment immediately to limit register lifetime.
#pragma unroll
        for(int j=0;j<J;++j){
            int cj=(part_warp*J+j)*8;int h[4]={},z[4]={};
            if constexpr(M==0||M==1||M>=5){
                auto af=adj_a8(&enc[wr*16+g][4*t],BYTES);
                auto bf=adj_b8(&enc[AR+wc*32+cj+g][4*t]);adj_mma8(af,bf,h);
                if constexpr(M>=5){
                    auto az=adj_a8(&enc[wr*16+g][32+4*t],BYTES);
                    auto bz=adj_b8(&enc[AR+wc*32+cj+g][32+4*t]);adj_mma8(az,bz,z);
                }
            }else{
                auto ap=reinterpret_cast<const uint16_t*>(&enc[wr*16+g][0]),bp=reinterpret_cast<const uint16_t*>(&enc[AR+wc*32+cj+g][0]);
                auto a0=adj_a16(ap+2*t,32);auto b0=adj_b16(bp+2*t);
                auto a1=adj_a16(ap+16+2*t,32);auto b1=adj_b16(bp+16+2*t);
                float f[4]={},f2[4]={};adj_mma16(a0,b0,f);
                // WIDTH9: 32*511^2 <2^24, so chained sum is exact.
                // WIDTH10: 16*1023^2 <2^24; two independent halves.
                if constexpr(M==4)adj_mma16(a1,b1,f);else adj_mma16(a1,b1,f2);
#pragma unroll
                for(int q=0;q<4;++q)h[q]=__float2int_rz(f[q])+(M==4?0:__float2int_rz(f2[q]));
            }
#pragma unroll
            for(int q=0;q<4;++q){
                int row=wr*16+g+(q>=2?8:0),col=AR+wc*32+cj+2*t+(q&1);
                prev[j][q]=sparse_finish29<M>(src[row],src[col],meta[row],meta[col],prev[j][q],h[q],z[q]);
            }
        }
        __syncthreads();
    }
    uint32_t words[16];
    if constexpr(SPLIT==1){
        uint32_t lo=0,hi=0;
#pragma unroll
        for(int j=0;j<4;++j)for(int v=0;v<4;++v){
            if(t==v){lo=scan_fold21(scan_fold21(lo,prev[j][0]),prev[j][1]);hi=scan_fold21(scan_fold21(hi,prev[j][2]),prev[j][3]);}
            lo=__shfl_sync(0xffffffffu,lo,v,4);hi=__shfl_sync(0xffffffffu,hi,v,4);
        }
#pragma unroll
        for(int i=0;i<8;++i){words[i]=__shfl_sync(0xffffffffu,lo,4*i);words[8+i]=__shfl_sync(0xffffffffu,hi,4*i);}
    }else{
#pragma unroll
        for(int j=0;j<J;++j)for(int q=0;q<4;++q){
            int row=g+(q>=2?8:0),col=(part_warp*J+j)*8+2*t+(q&1);
            cells[(warp/SPLIT)*512+row*32+col]=prev[j][q];
        }
        __syncthreads();
        if(part_warp!=0)return;
        uint32_t f=0;if(lane<16){
#pragma unroll
            for(int x=0;x<32;++x)f=scan_fold21(f,cells[(warp/SPLIT)*512+lane*32+x]);
        }
#pragma unroll
        for(int i=0;i<16;++i)words[i]=__shfl_sync(0xffffffffu,f,i);
    }
    if(lane==0){
        uint32_t d[8],kk[8];for(int i=0;i<8;++i)kk[i]=key[i];blake3_keyed64(kk,words,d);
        size_t id=size_t(tr)*(n/32)+tc;
        if(digests)for(int i=0;i<8;++i)digests[id*8+i]=d[i];
        bool ok=true;for(int i=7;i>=0;--i){if(d[i]>bound[i]){ok=false;break;}if(d[i]<bound[i])break;}
        if(ok){uint32_t x=atomicAdd(count,1u);if(x<uint32_t((m/16)*(n/32)))hits[x]=(uint32_t(tr)<<16)|uint32_t(tc);}
    }
}


bool sparse_all_gate29(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b){return sparse_gate29<0>(a,b)&&sparse_gate29<1>(a,b)&&sparse_gate29<2>(a,b)&&sparse_gate29<3>(a,b)&&sparse_gate29<4>(a,b)&&sparse_gate29<5>(a,b)&&sparse_gate29<6>(a,b);}
