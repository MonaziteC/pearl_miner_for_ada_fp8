#include "scan_common.cuh"
#include "ada_v35_aligned.cuh"
const void* scan_lookup_35(const char* name){
    if(!std::strcmp(name,"ada_scan35<4,2,0,1,false>"))return reinterpret_cast<const void*>(ada_scan35<4,2,0,1,false>);
    if(!std::strcmp(name,"ada_scan35<4,2,1,1,false>"))return reinterpret_cast<const void*>(ada_scan35<4,2,1,1,false>);
    if(!std::strcmp(name,"ada_scan35<4,2,1,2,false>"))return reinterpret_cast<const void*>(ada_scan35<4,2,1,2,false>);
    if(!std::strcmp(name,"ada_scan35<4,2,2,1,false>"))return reinterpret_cast<const void*>(ada_scan35<4,2,2,1,false>);
    if(!std::strcmp(name,"ada_scan35<4,1,1,2,false>"))return reinterpret_cast<const void*>(ada_scan35<4,1,1,2,false>);
    if(!std::strcmp(name,"ada_scan35<4,2,3,1,false>"))return reinterpret_cast<const void*>(ada_scan35<4,2,3,1,false>);
    if(!std::strcmp(name,"ada_scan35<4,2,3,2,false>"))return reinterpret_cast<const void*>(ada_scan35<4,2,3,2,false>);
    if(!std::strcmp(name,"ada_scan35<4,2,0,1,true>"))return reinterpret_cast<const void*>(ada_scan35<4,2,0,1,true>);
    if(!std::strcmp(name,"ada_scan35<4,2,1,1,true>"))return reinterpret_cast<const void*>(ada_scan35<4,2,1,1,true>);
    if(!std::strcmp(name,"ada_scan35<4,2,2,1,true>"))return reinterpret_cast<const void*>(ada_scan35<4,2,2,1,true>);
    if(!std::strcmp(name,"ada_scan35<4,2,3,1,true>"))return reinterpret_cast<const void*>(ada_scan35<4,2,3,1,true>);
    return nullptr;
}
