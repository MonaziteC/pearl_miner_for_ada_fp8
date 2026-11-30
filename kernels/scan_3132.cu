#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v31_replay.cuh"
const void* scan_lookup_31(const char* name){
    if(!std::strcmp(name,"ada_fused31<2,2,4,1,false,false>"))return reinterpret_cast<const void*>(ada_fused31<2,2,4,1,false,false>);
    if(!std::strcmp(name,"ada_fused31<2,2,5,0,false,false>"))return reinterpret_cast<const void*>(ada_fused31<2,2,5,0,false,false>);
    if(!std::strcmp(name,"ada_fused31<2,4,4,1,false,false>"))return reinterpret_cast<const void*>(ada_fused31<2,4,4,1,false,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,0,0,false,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,0,0,false,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,1,0,false,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,1,0,false,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,1,1,false,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,1,1,false,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,2,1,false,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,2,1,false,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,3,1,false,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,3,1,false,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,4,1,false,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,4,1,false,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,4,1,false,true>"))return reinterpret_cast<const void*>(ada_fused31<4,2,4,1,false,true>);
    if(!std::strcmp(name,"ada_fused31<4,2,4,1,true,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,4,1,true,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,4,2,false,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,4,2,false,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,4,3,false,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,4,3,false,false>);
    if(!std::strcmp(name,"ada_fused31<4,2,5,0,false,false>"))return reinterpret_cast<const void*>(ada_fused31<4,2,5,0,false,false>);
    if(!std::strcmp(name,"encode31<false>"))return reinterpret_cast<const void*>(encode31<false>);
    if(!std::strcmp(name,"encode31<true>"))return reinterpret_cast<const void*>(encode31<true>);
    if(!std::strcmp(name,"lab31_raw"))return reinterpret_cast<const void*>(lab31_raw);
    if(!std::strcmp(name,"lab31_replay<-1,false>"))return reinterpret_cast<const void*>(lab31_replay<-1,false>);
    if(!std::strcmp(name,"lab31_replay<0,false>"))return reinterpret_cast<const void*>(lab31_replay<0,false>);
    if(!std::strcmp(name,"lab31_replay<0,true>"))return reinterpret_cast<const void*>(lab31_replay<0,true>);
    if(!std::strcmp(name,"lab31_replay<1,false>"))return reinterpret_cast<const void*>(lab31_replay<1,false>);
    if(!std::strcmp(name,"lab31_replay<1,true>"))return reinterpret_cast<const void*>(lab31_replay<1,true>);
    if(!std::strcmp(name,"lab31_replay<2,false>"))return reinterpret_cast<const void*>(lab31_replay<2,false>);
    if(!std::strcmp(name,"lab31_replay<2,true>"))return reinterpret_cast<const void*>(lab31_replay<2,true>);
    if(!std::strcmp(name,"lab31_replay<3,false>"))return reinterpret_cast<const void*>(lab31_replay<3,false>);
    if(!std::strcmp(name,"lab31_replay<3,true>"))return reinterpret_cast<const void*>(lab31_replay<3,true>);
    if(!std::strcmp(name,"lab31_replay<4,false>"))return reinterpret_cast<const void*>(lab31_replay<4,false>);
    if(!std::strcmp(name,"lab31_replay<4,true>"))return reinterpret_cast<const void*>(lab31_replay<4,true>);
    if(!std::strcmp(name,"lab31_replay<5,false>"))return reinterpret_cast<const void*>(lab31_replay<5,false>);
    if(!std::strcmp(name,"lab31_replay<5,true>"))return reinterpret_cast<const void*>(lab31_replay<5,true>);
    return nullptr;
}
