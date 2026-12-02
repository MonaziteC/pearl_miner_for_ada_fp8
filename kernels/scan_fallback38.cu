// V56 exact production controls plus isolated low-register Replay46 stage profiling.
#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v32_warp.cuh"
const void* scan_lookup_32(const char* name){
    if(!std::strcmp(name,"ada_scan32<4,2,4,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,4,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,0>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,0>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,1>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,1>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,2>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,2>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,3>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,3>);
    return nullptr;
}
