// Production A-side slot geometry, portable and correctness-only.
#include "../../kernels/ada_v66_prefetch.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
int main(){
    constexpr int m=1600,k=4096,ng=k/32;
    std::vector<uint8_t> a(m*k);
    uint32_t x=191111;
    for(auto &b:a){x^=x<<13;x^=x>>17;x^=x<<5;b=uint8_t(x);}
    unsigned long covered=0;
    for(int row0=0;row0<m;row0+=64){
        std::array<std::array<uint8_t,v66::bank_bytes>,2> banks{};
        auto write=[&](int s){
            assert(0<=s&&s<ng);
            auto &dst=banks[v66::bank(s)];
            std::array<unsigned,v66::bank_bytes> seen{};
            for(int t=0;t<v66::issuers;++t){
                assert(v66::row(t)<v66::rows);
                const size_t to=v66::offset(t),from=size_t(row0+v66::row(t))*k+s*32+v66::half(t);
                assert(to%16==0&&from%16==0&&from+16<=a.size()&&to+16<=dst.size());
                std::copy_n(&a[from],16,&dst[to]);
                for(unsigned j=0;j<16;++j)++seen[to+j];
            }
            assert(std::all_of(seen.begin(),seen.end(),[](unsigned count){return count==1;}));
        };
        write(0);
        for(int s=0;s<ng;++s){
            const auto &now=banks[v66::bank(s)];
            const auto before=now;
            if(v66::next(s,ng))write(s+1);
            else assert(s==ng-1);
            assert(now==before);
            for(int rr=0;rr<v66::rows;++rr){
                assert(std::equal(now.begin()+32*rr,now.begin()+32*(rr+1),a.begin()+size_t(row0+rr)*k+s*32));
                covered+=32;
            }
        }
    }
    assert(covered==3276800ul);
    std::printf("V66_LAYOUT production A window bytes=%lu all CTA origins and K32 offsets; disjoint active/next and no final read PASS\n",covered);
}
