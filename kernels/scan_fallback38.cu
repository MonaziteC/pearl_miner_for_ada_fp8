// V44 keeps the SCAN32 baseline plus isolated replay and wide-MAD candidates.
#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v32_warp.cuh"
const void* scan_lookup_32(const char* name){
    if(!std::strcmp(name,"ada_scan32<4,2,4,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,4,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,5,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,5,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,8,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,8,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,9,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,9,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,10,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,10,false>);
    return nullptr;
}
