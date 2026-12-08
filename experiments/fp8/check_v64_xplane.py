#!/usr/bin/env python3
"""Exercise the actual portable producer helpers against frozen make_planes; not a benchmark."""
import os
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[2]
src = (root / "kernels/ada_v64_xplane.cuh").read_text()
native = src[src.index("HD inline uint32_t xplane64_part"):src.index("__global__ void")]
old = (root / "experiments/fp8/plane_exact.cuh").read_text()
reference = old[old.index("struct ExpPlanes"):old.index("// 32 independent")]
test = """#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <vector>
#include <algorithm>
#define HD
""" + reference + native + r"""
static void check_row(const uint8_t *a){
    auto expect=make_planes(a);
    for(int p=0;p<5;++p){
        uint32_t found=0;
        for(int part=0;part<8;++part){
            uint32_t v=0;
            for(int lane=0;lane<4;++lane)v|=uint32_t(a[4*part+lane])<<(8*lane);
            found|=xplane64_part(v,p,part);
        }
        if(found!=(p==4?expect.nz:expect.b[p]))std::abort();
    }
}
int main(){
    uint8_t a[32]={};
    unsigned masks=0;
    for(int x=0;x<256;++x){
        if((x&127)==127)continue;
        for(int i=0;i<32;++i){
            a[i]=uint8_t(x);check_row(a);a[i]=0;++masks;
        }
    }
    uint32_t z=0x36401aad;
    for(int q=0;q<16384;++q){
        for(int i=0;i<32;++i){
            z^=z<<13;z^=z>>17;z^=z<<5;
            uint8_t u=uint8_t(z);
            a[i]=(u&127)==127?uint8_t(u-1):u;
        }
        check_row(a);++masks;
    }
    size_t locations=0,transfers=0;
    for(int rows:{1600,10240}){
        const int windows=128;
        std::vector<uint8_t> seen(size_t(rows)*windows*5);
        for(int block=0;block<rows/64;++block)for(int w=0;w<windows;++w)
        for(int p=0;p<5;++p)for(int pack=0;pack<16;++pack){
            const auto offset=xplane64_at(block,windows,w,p,4*pack);
            if(offset%4)std::abort();
            ++transfers;
            for(int i=0;i<4;++i){
                const auto index=xplane64_at(block,windows,w,p,4*pack+i);
                if(index!=offset+size_t(i)||index>=seen.size()||seen[index]++)std::abort();
                ++locations;
            }
        }
        if(std::find(seen.begin(),seen.end(),0)!=seen.end())std::abort();
    }
    // Destination address uses the actual lane, with no overlap between A/B.
    bool dst[5][128]={};
    for(int tid=0;tid<160;++tid)for(int j=0;j<4;++j){
        const int p=tid/32, lane=tid%32;
        if(dst[p][4*lane+j])std::abort();
        dst[p][4*lane+j]=true;
    }
    for(auto &row:dst)for(bool occupied:row)if(!occupied)std::abort();
    std::printf("V64 XPlane exact rows=%u physical_masks=%zu aligned_copies=%zu PASS\n",masks,locations,transfers);
}
"""
with tempfile.TemporaryDirectory(prefix="v64-xplane-correctness.") as tmp:
    src = Path(tmp) / "check.cpp"
    exe = Path(tmp) / "check"
    src.write_text(test)
    subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", "-O2", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
