#include "scan_common.cuh"
#include "ada_v36_correct.cuh"
const void* scan_lookup_36(const char* name){
    if(!std::strcmp(name,"ada_scan36<4,2,0,1,0>"))return reinterpret_cast<const void*>(ada_scan36<4,2,0,1,0>);
    if(!std::strcmp(name,"ada_scan36<4,2,0,1,1>"))return reinterpret_cast<const void*>(ada_scan36<4,2,0,1,1>);
    if(!std::strcmp(name,"ada_scan36<4,2,0,1,2>"))return reinterpret_cast<const void*>(ada_scan36<4,2,0,1,2>);
    if(!std::strcmp(name,"ada_scan36<4,2,1,1,0>"))return reinterpret_cast<const void*>(ada_scan36<4,2,1,1,0>);
    if(!std::strcmp(name,"ada_scan36<4,2,1,1,1>"))return reinterpret_cast<const void*>(ada_scan36<4,2,1,1,1>);
    if(!std::strcmp(name,"ada_scan36<4,2,1,1,2>"))return reinterpret_cast<const void*>(ada_scan36<4,2,1,1,2>);
    if(!std::strcmp(name,"ada_scan36<4,2,2,1,0>"))return reinterpret_cast<const void*>(ada_scan36<4,2,2,1,0>);
    if(!std::strcmp(name,"ada_scan36<4,2,2,1,1>"))return reinterpret_cast<const void*>(ada_scan36<4,2,2,1,1>);
    if(!std::strcmp(name,"ada_scan36<4,2,2,1,2>"))return reinterpret_cast<const void*>(ada_scan36<4,2,2,1,2>);
    if(!std::strcmp(name,"ada_scan36<4,2,3,1,0>"))return reinterpret_cast<const void*>(ada_scan36<4,2,3,1,0>);
    if(!std::strcmp(name,"ada_scan36<4,2,3,1,1>"))return reinterpret_cast<const void*>(ada_scan36<4,2,3,1,1>);
    if(!std::strcmp(name,"ada_scan36<4,2,3,1,2>"))return reinterpret_cast<const void*>(ada_scan36<4,2,3,1,2>);
    if(!std::strcmp(name,"ada_scan36<4,2,4,1,0>"))return reinterpret_cast<const void*>(ada_scan36<4,2,4,1,0>);
    if(!std::strcmp(name,"ada_scan36<4,2,4,1,1>"))return reinterpret_cast<const void*>(ada_scan36<4,2,4,1,1>);
    if(!std::strcmp(name,"ada_scan36<4,2,4,1,2>"))return reinterpret_cast<const void*>(ada_scan36<4,2,4,1,2>);
    if(!std::strcmp(name,"ada_scan36<4,2,3,2,0>"))return reinterpret_cast<const void*>(ada_scan36<4,2,3,2,0>);
    if(!std::strcmp(name,"ada_scan36<4,2,3,2,1>"))return reinterpret_cast<const void*>(ada_scan36<4,2,3,2,1>);
    if(!std::strcmp(name,"ada_scan36<4,2,3,2,2>"))return reinterpret_cast<const void*>(ada_scan36<4,2,3,2,2>);
    if(!std::strcmp(name,"ada_scan36<4,1,3,1,0>"))return reinterpret_cast<const void*>(ada_scan36<4,1,3,1,0>);
    if(!std::strcmp(name,"ada_scan36<4,1,3,1,1>"))return reinterpret_cast<const void*>(ada_scan36<4,1,3,1,1>);
    if(!std::strcmp(name,"ada_scan36<4,1,3,1,2>"))return reinterpret_cast<const void*>(ada_scan36<4,1,3,1,2>);
    return nullptr;
}
