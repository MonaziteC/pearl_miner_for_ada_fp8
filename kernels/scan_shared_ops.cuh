#pragma once
HD inline uint32_t scan_fold21(uint32_t x,uint32_t v){
    if(!(v&0x7fffffffu))v=0;
    x=x*0x9e3779b1u+v;return (x<<13)|(x>>19);
}
template<int B> HD inline int weight_hi28(int i){
    const int h[5]={B==64?31:61,B==64?-31:-62,B==64?-10:-20,B==64?11:21,B==64?3967:9748};
    return h[i];
}
template<int B> HD inline int weight_lo28(int i){return toom_weight14<B>(i)-4096*weight_hi28<B>(i);}
__device__ __forceinline__ void finish30(uint32_t (&prev)[4][4],int tr,int tc,int n,int m,
 const uint32_t* key,const uint32_t* bound,uint32_t* count,uint32_t* hits,uint32_t* digests){
    int lane=threadIdx.x&31,t=lane&3;
    uint32_t lo=0,hi=0;
#pragma unroll
    for(int j=0;j<4;++j)for(int v=0;v<4;++v){
        if(t==v){lo=scan_fold21(scan_fold21(lo,prev[j][0]),prev[j][1]);hi=scan_fold21(scan_fold21(hi,prev[j][2]),prev[j][3]);}
        lo=__shfl_sync(0xffffffffu,lo,v,4);hi=__shfl_sync(0xffffffffu,hi,v,4);
    }
    uint32_t words[16];
#pragma unroll
    for(int i=0;i<8;++i){words[i]=__shfl_sync(0xffffffffu,lo,4*i);words[8+i]=__shfl_sync(0xffffffffu,hi,4*i);}
    if(lane==0){
        uint32_t d[8],kk[8];for(int i=0;i<8;++i)kk[i]=key[i];blake3_keyed64(kk,words,d);
        size_t id=size_t(tr)*(n/32)+tc;
        if(digests)for(int i=0;i<8;++i)digests[id*8+i]=d[i];
        bool ok=true;for(int i=7;i>=0;--i){if(d[i]>bound[i]){ok=false;break;}if(d[i]<bound[i])break;}
        if(ok){uint32_t x=atomicAdd(count,1u);if(x<uint32_t((m/16)*(n/32)))hits[x]=(uint32_t(tr)<<16)|uint32_t(tc);}
    }
}
