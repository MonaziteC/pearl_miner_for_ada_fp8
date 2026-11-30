#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v30_hybrid.cuh"
const void* scan_lookup_30(const char* name){
    if(!std::strcmp(name,"ada_direct30<4,false,false,true>"))return reinterpret_cast<const void*>(ada_direct30<4,false,false,true>);
    if(!std::strcmp(name,"ada_direct30<4,true,false,true>"))return reinterpret_cast<const void*>(ada_direct30<4,true,false,true>);
    if(!std::strcmp(name,"ada_direct30<8,false,true,true>"))return reinterpret_cast<const void*>(ada_direct30<8,false,true,true>);
    if(!std::strcmp(name,"ada_direct30<8,true,true,true>"))return reinterpret_cast<const void*>(ada_direct30<8,true,true,true>);
    if(!std::strcmp(name,"ada_hybrid30<1,2,false,false,true,false,true>"))return reinterpret_cast<const void*>(ada_hybrid30<1,2,false,false,true,false,true>);
    if(!std::strcmp(name,"ada_hybrid30<2,2,false,false,false,true,true>"))return reinterpret_cast<const void*>(ada_hybrid30<2,2,false,false,false,true,true>);
    if(!std::strcmp(name,"ada_hybrid30<2,2,false,false,true,false,true>"))return reinterpret_cast<const void*>(ada_hybrid30<2,2,false,false,true,false,true>);
    if(!std::strcmp(name,"ada_hybrid30<2,2,true,false,true,true,true>"))return reinterpret_cast<const void*>(ada_hybrid30<2,2,true,false,true,true,true>);
    if(!std::strcmp(name,"ada_hybrid30<2,4,false,true,true,true,true>"))return reinterpret_cast<const void*>(ada_hybrid30<2,4,false,true,true,true,true>);
    if(!std::strcmp(name,"ada_hybrid30<3,2,false,false,true,false,true>"))return reinterpret_cast<const void*>(ada_hybrid30<3,2,false,false,true,false,true>);
    if(!std::strcmp(name,"ada_hybrid30<3,3,false,false,true,true,true>"))return reinterpret_cast<const void*>(ada_hybrid30<3,3,false,false,true,true,true>);
    if(!std::strcmp(name,"ada_hybrid30<3,3,false,true,true,true,false>"))return reinterpret_cast<const void*>(ada_hybrid30<3,3,false,true,true,true,false>);
    if(!std::strcmp(name,"ada_hybrid30<3,3,false,true,true,true,true>"))return reinterpret_cast<const void*>(ada_hybrid30<3,3,false,true,true,true,true>);
    if(!std::strcmp(name,"ada_hybrid30<3,3,true,true,true,true,true>"))return reinterpret_cast<const void*>(ada_hybrid30<3,3,true,true,true,true,true>);
    if(!std::strcmp(name,"encode30_half"))return reinterpret_cast<const void*>(encode30_half);
    if(!std::strcmp(name,"lab30<0>"))return reinterpret_cast<const void*>(lab30<0>);
    if(!std::strcmp(name,"lab30<1>"))return reinterpret_cast<const void*>(lab30<1>);
    if(!std::strcmp(name,"lab30<2>"))return reinterpret_cast<const void*>(lab30<2>);
    if(!std::strcmp(name,"units30<0>"))return reinterpret_cast<const void*>(units30<0>);
    if(!std::strcmp(name,"units30<1>"))return reinterpret_cast<const void*>(units30<1>);
    if(!std::strcmp(name,"units30<2>"))return reinterpret_cast<const void*>(units30<2>);
    if(!std::strcmp(name,"units30<3>"))return reinterpret_cast<const void*>(units30<3>);
    if(!std::strcmp(name,"units30<4>"))return reinterpret_cast<const void*>(units30<4>);
    return nullptr;
}
