#include "../../kernels/ada_v69_b.h"
#include <array>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
namespace {
int fixed(unsigned x){
    const int e=(x>>3)&15,m=x&7;
    const int mag=e?((8+m)<<(e-1)):m;
    return x&128?-mag:mag;
}
int s8(unsigned u){return int(u)-(u>=128?256:0);}
uint64_t packed_weights(unsigned u){
    const int v=std::abs(fixed(u));int best=128,best_sum=100000,qbest[5]={};
    const int h0=v/4096;
    for(int h=h0-3;h<=h0+3;++h){
        const int m0=(v-h*4096)/64;
        for(int m=m0-3;m<=m0+3;++m){
            const int l=v-m*64-h*4096, a[5]={l,l+m+h,l-m+h,l+2*m+4*h,h};
            int top=0,sum=0;
            for(int i:a){top=std::max(top,std::abs(i));sum+=std::abs(i);}
            if(top<best||(top==best&&sum<best_sum)){best=top;best_sum=sum;std::copy_n(a,5,qbest);}
        }
    }
    assert(best<=127);
    uint64_t w=0;
    for(int p=0;p<5;++p)w|=uint64_t(uint8_t((u&128)?-qbest[p]:qbest[p]))<<(p*8);
    return w;
}
unsigned sample(int t,int s,int r,int k){
    return ((t*31+s*13+r*7+k*43)^(t+s*r+k/2))&255;
}
}
int main(){
    constexpr int tiles=160,windows=128;
    uint64_t pairs=0,bytes=0,copies=0;
    std::array<uint64_t,256> lut{};
    for(unsigned i=0;i<256;++i)if((i&127)!=127)lut[i]=packed_weights(i);
    for(unsigned a=0;a<256;++a)if((a&127)!=127)
      for(unsigned b=0;b<256;++b)if((b&127)!=127){
        int64_t total=0;const int wt[]={126945,-128960,-41664,43680,16248960};
        for(int p=0;p<5;++p)total+=int64_t(wt[p])*s8(unsigned((lut[a]>>(8*p))&255))*s8(unsigned((lut[b]>>(8*p))&255));
        assert(total==int64_t(fixed(a))*fixed(b));++pairs;
      }
    bool covered[5][64][32]{};
    bool raw[64][32]{};
    for(int t=0;t<256;++t)for(int j=0;j<3;++j){
        const int i=t+j*256;
        if(i>=v69::chunks)continue;
        const int pp=v69::dma_plane(i),rr=v69::dma_row(i),k0=v69::dma_byte(i);
        assert(pp<5&&rr<64&&(k0==0||k0==16));
        for(int x=k0;x<k0+16;++x){assert(!covered[pp][rr][x]);covered[pp][rr][x]=true;}
        ++copies;
    }
    for(int t=0;t<128;++t)for(int x=16*(t&1);x<16*(t&1)+16;++x){
        assert(!raw[t/2][x]);raw[t/2][x]=true;
    }
    for(int tile=0;tile<tiles;++tile)for(int s=0;s<windows;++s){
        uint32_t words[5*64*8]={};
        const auto base=v69::coeff(tile,windows,s,0,0,0);
        for(int j=0;j<2;++j)for(int t=0;t<256;++t){
            const int pos=t+j*256,r=pos/8,k=4*(pos%8);
            for(int p=0;p<5;++p){
                const size_t at=v69::coeff(tile,windows,s,p,r,k);
                assert(!(at&3)&&at>=base&&at+4<=base+5*64*32);
                words[(at-base)/4]=v69::pack4(lut[sample(tile,s,r,k)],lut[sample(tile,s,r,k+1)],
                    lut[sample(tile,s,r,k+2)],lut[sample(tile,s,r,k+3)],p);
            }
        }
        const unsigned char* packed=reinterpret_cast<const unsigned char*>(words);
        for(int p=0;p<5;++p)for(int r=0;r<64;++r)for(int k=0;k<32;++k){
            const auto at=p*64*32+r*32+k;
            const auto x=(lut[sample(tile,s,r,k)]>>(8*p))&255;
            assert(covered[p][r][k]&&raw[r][k]&&packed[at]==x);
            ++bytes;
        }
    }
    bool tiles_seen[32000]{};
    for(unsigned cta=0;cta<4000;++cta)for(unsigned warp=0;warp<8;++warp){
        const unsigned tid=warp*32;
        const unsigned r=(cta%25)*4+tid/64,c=(cta/25)*2+((tid/32)&1u);
        const unsigned old_r=(cta%25)*4+warp/2,old_c=(cta/25)*2+warp%2;
        const unsigned id=r*320+c;
        assert(r==old_r&&c==old_c&&id<32000&&!tiles_seen[id]);tiles_seen[id]=true;
    }
    for(bool seen:tiles_seen)assert(seen);
    assert(bytes==v69::coeff_bytes&&pairs==64516&&copies==640);
    std::printf("V69_B_DMA_LAYOUT finite_pairs=%llu coefficient_bytes=%llu coeff_copies=%llu raw_copies=128 PASS\n",
        (unsigned long long)pairs,(unsigned long long)bytes,(unsigned long long)copies);
}
