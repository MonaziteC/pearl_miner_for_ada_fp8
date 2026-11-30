#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v32_warp.cuh"
const void* scan_lookup_32(const char* name){
    if(!std::strcmp(name,"ada_scan32<2,2,2,false>"))return reinterpret_cast<const void*>(ada_scan32<2,2,2,false>);
    if(!std::strcmp(name,"ada_scan32<2,4,0,false>"))return reinterpret_cast<const void*>(ada_scan32<2,4,0,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,0,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,0,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,0,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,0,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,1,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,1,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,2,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,2,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,3,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,3,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,4,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,4,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,5,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,5,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,6,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,6,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,7,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,7,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,8,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,8,false>);
    return nullptr;
}
