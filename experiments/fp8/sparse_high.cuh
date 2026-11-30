__global__ void crt2_encode(const uint8_t* in,uint8_t* residues,uint16_t* half,ExpPlanes* ep,int size){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=size/32)return;
    int i=32*id+lane;uint8_t v=in[i];int x=fixed_fp8(v);
residues[i]=uint8_t(residue_byte<251>(x));residues[size+i]=uint8_t(residue_byte<253>(x));
    unsigned sign=(v&128u)<<8,e=(v>>3)&15,m=v&7;
    uint16_t h=e?uint16_t(sign|((e+8)<<10)|(m<<7)):m==0?uint16_t(sign):m==1?uint16_t(sign|(6<<10)):m<4?uint16_t(sign|(7<<10)|((m-2)<<9)):uint16_t(sign|(8<<10)|((m-4)<<8));
    half[i]=h;
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,x!=0);int ex=e?int(e):1;
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,x&&(ex&(1<<j)));
    if(!lane)ep[id]=q;
}

// Alpha 0.11: exact high-limb dot plus sparse operand remainder correction.
// Unlike approximate CRT, INT8 high limbs and scalar correction have an
// integer identity for all finite E4M3 inputs. No data are filtered.
struct SparseMeta { uint32_t mask; int shift; };
HD inline int high_limb(int x,int shift){int v=x<0?-x:x;v>>=shift;return x<0?-v:v;}
HD inline int high_shift(int maxval,int width){int w=bits(uint32_t(maxval));return w>width?w-width:0;}
HD inline SparseMeta sparse_meta_cpu(const uint8_t* x,int width){
    int ma=0;for(int i=0;i<32;++i){int v=fixed_fp8(x[i]);v=v<0?-v:v;if(v>ma)ma=v;}
    int sh=high_shift(ma,width);uint32_t mask=0;
    for(int i=0;i<32;++i){int v=fixed_fp8(x[i]);if(v!=high_limb(v,sh)*int(1u<<sh))mask|=uint32_t(1)<<i;}
    return {mask,sh};
}
HD inline int64_t sparse_restore(const uint8_t* a,const uint8_t* b,SparseMeta am,SparseMeta bm,int64_t high){
    int64_t scale=int64_t(1)<<(am.shift+bm.shift),raw=high*scale;
    uint32_t mask=am.mask|bm.mask;
    while(mask){
        int i=first32(mask);mask&=mask-1;
        int x=fixed_fp8(a[i]),y=fixed_fp8(b[i]);
        int u=high_limb(x,am.shift),v=high_limb(y,bm.shift);
        raw+=int64_t(x)*y-int64_t(u)*v*scale;
    }
    return raw;
}
static bool sparse_cpu_gate(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    int ng=k/32;auto ap=host_planes(a),bp=host_planes(b);
    bool ok=true;
    for(int width: {7,9,10}){
        std::vector<SparseMeta> am(ap.size()),bm(bp.size());
        for(size_t i=0;i<am.size();++i)am[i]=sparse_meta_cpu(a.data()+32*i,width);
        for(size_t i=0;i<bm.size();++i)bm[i]=sparse_meta_cpu(b.data()+32*i,width);
        uint64_t candidates=0,groups=0,empty=0;size_t bad=0;
        for(int r=0;r<m;++r)for(int c=0;c<n;++c){
            uint32_t prev=0;
            for(int s=0;s<ng;++s){
                size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
                auto aa=am[ai],bb=bm[bi];const uint8_t* ar=a.data()+32*ai;const uint8_t* br=b.data()+32*bi;
                int64_t high=0;
                for(int i=0;i<32;++i)high+=int64_t(high_limb(fixed_fp8(ar[i]),aa.shift))*high_limb(fixed_fp8(br[i]),bb.shift);
                int64_t raw=sparse_restore(ar,br,aa,bb,high);
                bad+=raw!=fixed_dot32(ar,br);
                uint32_t mask=aa.mask|bb.mask;candidates+=pop32(mask);empty+=!mask;++groups;
                prev=plane_replay(ar,br,ap[ai],bp[bi],prev,raw);
            }
            bad+=((prev&0x7fffffffu)?prev:0u)!=ref[size_t(r)*n+c];
        }
        std::printf("[SPARSE_CPU] shape=%s width=%d bad=%zu groups=%llu candidate_pct=%.6f empty_pct=%.6f %s\n",shape,width,bad,(unsigned long long)groups,100.0*candidates/(32.0*groups),100.0*empty/groups,bad?"FAIL":"PASS");
        ok=ok&&!bad;
    }
    return ok;
}
template<int WIDTH> __global__ void sparse_encode(const uint8_t* in,uint8_t* hi,uint16_t* hh,SparseMeta* meta,ExpPlanes* ep,int size){
    int lane=threadIdx.x&31,id=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(id>=size/32)return;
    int i=32*id+lane;uint8_t x=in[i];int v=fixed_fp8(x);
    int ma=__reduce_max_sync(0xffffffffu,v<0?-v:v),shift=high_shift(ma,WIDTH),h=high_limb(v,shift);
    uint32_t mask=__ballot_sync(0xffffffffu,v!=h*int(1u<<shift));
    if constexpr(WIDTH==7)hi[i]=uint8_t(h);
    else hh[i]=scaled_half_bits(h);
    ExpPlanes q{};q.nz=__ballot_sync(0xffffffffu,v!=0);int e=(x>>3)&15;e=e?e:1;
#pragma unroll
    for(int j=0;j<4;++j)q.b[j]=__ballot_sync(0xffffffffu,v&&(e&(1<<j)));
    if(!lane){meta[id]={mask,shift};ep[id]=q;}
}
template<int WARPS,int WIDTH> __global__ void sparse_high_kernel(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,const uint16_t* ah,const uint16_t* bh,
 const SparseMeta* am,const SparseMeta* bm,const ExpPlanes* ap,const ExpPlanes* bp,uint32_t* out,int m,int n,int k,
 unsigned long long* stats){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*WARPS+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=tile/(n/8)*16,c=tile%(n/8)*8,ng=k/32;
    uint32_t prev[4]={};unsigned long long bad=0,checked=0;
    for(int s=0;s<ng;++s){
        int32_t h[4]={};
        if constexpr(WIDTH==7){
            asym_mma(ad,bd,m,n,k,r,c,s*32,lane,0,0,h);
        }else{
            const uint16_t* ar=ah+size_t(r+g)*k;const uint16_t* br=bh+size_t(c+g)*k;
            float x[4]={},y[4]={};
            mma_half(x,ar,ar+8*k,br,s*32+2*t);mma_half(y,ar,ar+8*k,br,s*32+16+2*t);
#pragma unroll
            for(int q=0;q<4;++q)h[q]=__float2int_rz(x[q])+__float2int_rz(y[q]);
        }
#pragma unroll
        for(int q=0;q<4;++q){
            int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
            size_t ai=size_t(row)*ng+s,bi=size_t(col)*ng+s;
            int64_t raw=sparse_restore(a+32*ai,b+32*bi,am[ai],bm[bi],h[q]);
            if(stats&&(m*n<=40960||((row*n+col)&31)==0)){bad+=raw!=fixed_dot32(a+32*ai,b+32*bi);++checked;}
            prev[q]=plane_replay(a+32*ai,b+32*bi,ap[ai],bp[bi],prev[q],raw);
        }
    }
    int i=(r+g)*n+c+2*t;
#pragma unroll
    for(int q=0;q<4;++q)out[i+(q>=2?8*n:0)+(q&1)]=(prev[q]&0x7fffffffu)?prev[q]:0u;
    if(stats&&checked){if(bad)atomicAdd(stats,bad);atomicAdd(stats+1,checked);}
}
