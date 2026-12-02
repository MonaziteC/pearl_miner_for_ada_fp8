// V45 keeps the SCAN32 baseline and adds exact radix-4096 split-accumulator candidates.
#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v32_warp.cuh"
const void* scan_lookup_32(const char* name){
    if(!std::strcmp(name,"ada_scan32<4,2,4,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,4,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,5,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,5,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,8,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,8,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,9,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,9,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,10,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,10,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,13,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,13,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,14,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,14,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,15,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,15,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,16,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,16,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,17,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,17,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,19,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,19,false,6>);
    if(!std::strcmp(name,"ada_scan32<2,2,16,false>"))return reinterpret_cast<const void*>(ada_scan32<2,2,16,false>);
    if(!std::strcmp(name,"ada_scan32<2,2,17,false>"))return reinterpret_cast<const void*>(ada_scan32<2,2,17,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,13,false,7>"))return reinterpret_cast<const void*>(ada_scan32<4,2,13,false,7>);
    if(!std::strcmp(name,"ada_scan32<4,2,13,false,4>"))return reinterpret_cast<const void*>(ada_scan32<4,2,13,false,4>);
    if(!std::strcmp(name,"ada_scan32<4,2,13,false,2>"))return reinterpret_cast<const void*>(ada_scan32<4,2,13,false,2>);
    if(!std::strcmp(name,"ada_scan32<4,2,13,false,0>"))return reinterpret_cast<const void*>(ada_scan32<4,2,13,false,0>);
    if(!std::strcmp(name,"ada_scan32<4,2,13,false,5>"))return reinterpret_cast<const void*>(ada_scan32<4,2,13,false,5>);
    if(!std::strcmp(name,"ada_scan32<4,2,13,false,3>"))return reinterpret_cast<const void*>(ada_scan32<4,2,13,false,3>);
    if(!std::strcmp(name,"ada_scan32<4,2,13,false,1>"))return reinterpret_cast<const void*>(ada_scan32<4,2,13,false,1>);
    if(!std::strcmp(name,"ada_scan32<4,2,16,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,16,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,16,false,7>"))return reinterpret_cast<const void*>(ada_scan32<4,2,16,false,7>);
    if(!std::strcmp(name,"ada_scan32<4,2,16,false,3>"))return reinterpret_cast<const void*>(ada_scan32<4,2,16,false,3>);
    if(!std::strcmp(name,"ada_scan32<4,2,16,false,5>"))return reinterpret_cast<const void*>(ada_scan32<4,2,16,false,5>);
    if(!std::strcmp(name,"ada_scan32<4,2,16,false,1>"))return reinterpret_cast<const void*>(ada_scan32<4,2,16,false,1>);
    if(!std::strcmp(name,"ada_scan32<4,2,11,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,11,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,12,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,12,false>);
    return nullptr;
}
