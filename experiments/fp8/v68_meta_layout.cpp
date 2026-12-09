#include "../../kernels/ada_v68_meta.h"
#include <cassert>
#include <cstdio>

static uint8_t code(int id,int s,int k){
    uint32_t h=(uint32_t(id)*0x9e3779b9u)^(uint32_t(s)*0x85ebca6bu)^(uint32_t(k)*0xc2b2ae35u);
    h=(h^(h>>15))*0x27d4eb2du; return uint8_t(h^(h>>20));
}
static unsigned ex(uint8_t q){
    const unsigned e=(q>>3)&15u;
    return !(q&127u)?0u:e?e:1u;
}
static uint32_t mask(int id,int s,int p){
    uint32_t z=0;
    for(int k=0;k<32;++k){
        unsigned e=ex(code(id,s,k));
        z|=uint32_t(p==4?e!=0:((e>>p)&1))<<k;
    }
    return z;
}
int main(){
    constexpr int windows=128;
    uint64_t covered=0;unsigned cols=160;
    // Cover all 25 A / 160 B tiles and all K32 offsets; each physical stage
    // transfers a distinct full interval. Use counters instead of a large raw buffer.
    for(int t=0;t<185;++t)for(int s=0;s<windows;++s){
        const bool a=t<25;const int tile=a?t:t-25;
        uint32_t d[320]={};
        bool seen[320]={};
        const size_t base=(size_t(tile)*windows+s)*320u;
        for(int r=0;r<64;++r)for(int p=0;p<5;++p){
            size_t at=(p==4?v68_nz_word(tile,windows,s,r):v68_record_word(tile,windows,s,r,p))-base;
            assert(at<320&&!seen[at]);seen[at]=true;
            d[at]=mask(t*64+r,s,p);
        }
        for(int r=0;r<64;++r)for(int p=0;p<5;++p){
            const size_t at=p==4?256+r:4*r+p;
            assert(seen[at]&&d[at]==mask(t*64+r,s,p));++covered;
        }
        unsigned used[640]={};
        for(unsigned lane=0;lane<cols;++lane){
            const unsigned row=lane<128?lane:(lane-128)*4;
            const bool a_src=row<64;
            if(a_src!=a)continue;
            const size_t at=lane<128?v68_record_word(tile,windows,s,row&63u,0):v68_nz_word(tile,windows,s,row&63u);
            assert(at%4==0&&at>=base&&at+4<=base+320);
            const unsigned to=lane<128?row*4:512+row;
            for(unsigned v=0;v<4;++v)assert(++used[to+v]==1);
        }
        assert((a?used[0]:used[256])==1);
    }
    unsigned all[640]={};
    for(unsigned lane=0;lane<cols;++lane){
        unsigned r=lane<128?lane:(lane-128)*4, to=lane<128?r*4:512+r;
        for(unsigned v=0;v<4;++v)++all[to+v];
    }
    for(unsigned v:all)assert(v==1);
    assert(covered==7577600ull);
    std::printf("V68_LAYOUT masks=%llu CTA_copy_words=640 bytes_per_source_row=20 PASS\n",(unsigned long long)covered);
}
