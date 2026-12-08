#include "../../kernels/ada_v65_layout.h"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>

int main(){
    std::vector<int> visits(v65::tiles);
    int checked=0;
    std::vector<uint32_t> synthetic_old,actual_halves;
    for(int tile=0;tile<v65::tiles;++tile){
        if(tile%23==0||tile==v65::tiles-1)synthetic_old.push_back((v65::row(tile)<<16)|v65::column(tile));
    }
    for(int h=0;h<2;++h)for(int i=0;i<v65::half_tiles;++i){
        const int global=v65::global_tile(h,i);
        assert(global>=0&&global<v65::tiles&&visits[global]++==0);
        const unsigned local=((i/v65::half_cols)<<16)|(i%v65::half_cols);
        assert(v65::valid_local_hit(local));
        assert(v65::global_hit(h,local)==uint32_t(v65::packed_tile(h,i)));
        const int row=v65::row(global),col=v65::column(global);
        assert(global==row*v65::cols+col&&row*16+16<=v65::m&&col*32+32<=v65::n);
        assert((row+1)*v65::strip_a<=size_t(v65::m)*v65::k);
        assert((col+1)*v65::strip_b<=size_t(v65::n)*v65::k);
        assert(col*32==h*v65::half_n+32*(i%v65::half_cols));
        if(global%23==0||global==v65::tiles-1)actual_halves.push_back(v65::global_hit(h,local));
        ++checked;
    }
    std::sort(actual_halves.begin(),actual_halves.end());
    assert(actual_halves==synthetic_old);
    assert(!v65::valid_local_hit(v65::half_cols));
    assert(!v65::valid_local_hit(v65::rtiles<<16));
    assert(std::all_of(visits.begin(),visits.end(),[](int n){return n==1;}));
    size_t xplane_rows=0;
    for(int slab=0;slab<2;++slab){
        for(int r=0;r<v65::half_n;r+=64)for(int w=0;w<128;++w){
            const auto local=(size_t(r/64)*128+w)*5*64;
            const auto old=(size_t((slab*v65::half_n+r)/64)*128+w)*5*64;
            assert(v65::b_mask_offset(slab)+local==old);
            ++xplane_rows;
        }
    }
    std::cout<<"V65 production geometry "<<checked<<" unique tiles, "<<synthetic_old.size()
             <<" reordered hit IDs, "<<xplane_rows<<" full XPlane B windows PASS\n";
}
