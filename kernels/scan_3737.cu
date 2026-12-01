#include "scan_common.cuh"
#include "ada_v37_mersenne.cuh"
const void* scan_lookup_37(const char* name){
    if(!std::strcmp(name,"ada_scan37<4,2,0,1,0>"))return reinterpret_cast<const void*>(ada_scan37<4,2,0,1,0>);
    if(!std::strcmp(name,"ada_scan37<4,2,0,1,1>"))return reinterpret_cast<const void*>(ada_scan37<4,2,0,1,1>);
    if(!std::strcmp(name,"ada_scan37<4,2,0,1,2>"))return reinterpret_cast<const void*>(ada_scan37<4,2,0,1,2>);
    if(!std::strcmp(name,"ada_scan37<4,2,1,1,0>"))return reinterpret_cast<const void*>(ada_scan37<4,2,1,1,0>);
    if(!std::strcmp(name,"ada_scan37<4,2,1,1,1>"))return reinterpret_cast<const void*>(ada_scan37<4,2,1,1,1>);
    if(!std::strcmp(name,"ada_scan37<4,2,1,1,2>"))return reinterpret_cast<const void*>(ada_scan37<4,2,1,1,2>);
    if(!std::strcmp(name,"ada_scan37<4,2,2,1,0>"))return reinterpret_cast<const void*>(ada_scan37<4,2,2,1,0>);
    if(!std::strcmp(name,"ada_scan37<4,2,2,1,1>"))return reinterpret_cast<const void*>(ada_scan37<4,2,2,1,1>);
    if(!std::strcmp(name,"ada_scan37<4,2,2,1,2>"))return reinterpret_cast<const void*>(ada_scan37<4,2,2,1,2>);
    if(!std::strcmp(name,"ada_scan37<4,2,3,1,0>"))return reinterpret_cast<const void*>(ada_scan37<4,2,3,1,0>);
    if(!std::strcmp(name,"ada_scan37<4,2,3,1,1>"))return reinterpret_cast<const void*>(ada_scan37<4,2,3,1,1>);
    if(!std::strcmp(name,"ada_scan37<4,2,3,1,2>"))return reinterpret_cast<const void*>(ada_scan37<4,2,3,1,2>);
    if(!std::strcmp(name,"ada_scan37<4,2,4,1,0>"))return reinterpret_cast<const void*>(ada_scan37<4,2,4,1,0>);
    if(!std::strcmp(name,"ada_scan37<4,2,4,1,1>"))return reinterpret_cast<const void*>(ada_scan37<4,2,4,1,1>);
    if(!std::strcmp(name,"ada_scan37<4,2,4,1,2>"))return reinterpret_cast<const void*>(ada_scan37<4,2,4,1,2>);
    if(!std::strcmp(name,"ada_scan37<4,2,1,2,0>"))return reinterpret_cast<const void*>(ada_scan37<4,2,1,2,0>);
    if(!std::strcmp(name,"ada_scan37<4,2,1,2,1>"))return reinterpret_cast<const void*>(ada_scan37<4,2,1,2,1>);
    if(!std::strcmp(name,"ada_scan37<4,2,1,2,2>"))return reinterpret_cast<const void*>(ada_scan37<4,2,1,2,2>);
    if(!std::strcmp(name,"ada_scan37<4,1,1,1,0>"))return reinterpret_cast<const void*>(ada_scan37<4,1,1,1,0>);
    if(!std::strcmp(name,"ada_scan37<4,1,1,1,1>"))return reinterpret_cast<const void*>(ada_scan37<4,1,1,1,1>);
    if(!std::strcmp(name,"ada_scan37<4,1,1,1,2>"))return reinterpret_cast<const void*>(ada_scan37<4,1,1,1,2>);
    return nullptr;
}
