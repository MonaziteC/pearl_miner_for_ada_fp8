#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_scan_base.cuh"
const void* scan_lookup_base(const char* name){
    if(!std::strcmp(name,"ada_adaptive27<1,1>"))return reinterpret_cast<const void*>(ada_adaptive27<1,1>);
    if(!std::strcmp(name,"ada_adaptive27<2,1>"))return reinterpret_cast<const void*>(ada_adaptive27<2,1>);
    if(!std::strcmp(name,"ada_adaptive27<2,2>"))return reinterpret_cast<const void*>(ada_adaptive27<2,2>);
    if(!std::strcmp(name,"ada_adaptive27<4,2>"))return reinterpret_cast<const void*>(ada_adaptive27<4,2>);
    if(!std::strcmp(name,"ada_scan21<16,64,2,false,false>"))return reinterpret_cast<const void*>(ada_scan21<16,64,2,false,false>);
    if(!std::strcmp(name,"ada_scan21<4,64,2,false,false>"))return reinterpret_cast<const void*>(ada_scan21<4,64,2,false,false>);
    if(!std::strcmp(name,"ada_scan21<8,64,1,false,false>"))return reinterpret_cast<const void*>(ada_scan21<8,64,1,false,false>);
    if(!std::strcmp(name,"ada_scan21<8,64,2,false,false>"))return reinterpret_cast<const void*>(ada_scan21<8,64,2,false,false>);
    if(!std::strcmp(name,"ada_scan21<8,64,2,false,true>"))return reinterpret_cast<const void*>(ada_scan21<8,64,2,false,true>);
    if(!std::strcmp(name,"ada_scan21<8,64,2,true,false>"))return reinterpret_cast<const void*>(ada_scan21<8,64,2,true,false>);
    if(!std::strcmp(name,"ada_scan21<8,80,2,false,false>"))return reinterpret_cast<const void*>(ada_scan21<8,80,2,false,false>);
    if(!std::strcmp(name,"ada_scan22<1,4,64,false,false,false,false>"))return reinterpret_cast<const void*>(ada_scan22<1,4,64,false,false,false,false>);
    if(!std::strcmp(name,"ada_scan22<1,4,64,true,false,false,false>"))return reinterpret_cast<const void*>(ada_scan22<1,4,64,true,false,false,false>);
    if(!std::strcmp(name,"ada_scan22<2,2,64,false,false,false,false>"))return reinterpret_cast<const void*>(ada_scan22<2,2,64,false,false,false,false>);
    if(!std::strcmp(name,"ada_scan22<2,2,64,false,true,true,true>"))return reinterpret_cast<const void*>(ada_scan22<2,2,64,false,true,true,true>);
    if(!std::strcmp(name,"ada_scan22<2,2,64,true,false,false,false>"))return reinterpret_cast<const void*>(ada_scan22<2,2,64,true,false,false,false>);
    if(!std::strcmp(name,"ada_scan22<2,2,64,true,true,false,false,false,true>"))return reinterpret_cast<const void*>(ada_scan22<2,2,64,true,true,false,false,false,true>);
    if(!std::strcmp(name,"ada_scan22<2,2,64,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan22<2,2,64,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan22<2,2,64,true,true,false,true>"))return reinterpret_cast<const void*>(ada_scan22<2,2,64,true,true,false,true>);
    if(!std::strcmp(name,"ada_scan22<2,2,64,true,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan22<2,2,64,true,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan22<2,2,64,true,true,true,false,true>"))return reinterpret_cast<const void*>(ada_scan22<2,2,64,true,true,true,false,true>);
    if(!std::strcmp(name,"ada_scan22<2,2,80,true,true,false,false,false,true>"))return reinterpret_cast<const void*>(ada_scan22<2,2,80,true,true,false,false,false,true>);
    if(!std::strcmp(name,"ada_scan22<2,2,80,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan22<2,2,80,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan22<2,2,80,true,true,true,true,true>"))return reinterpret_cast<const void*>(ada_scan22<2,2,80,true,true,true,true,true>);
    if(!std::strcmp(name,"ada_scan22<2,4,64,false,false,true,false>"))return reinterpret_cast<const void*>(ada_scan22<2,4,64,false,false,true,false>);
    if(!std::strcmp(name,"ada_scan22<2,4,64,true,false,false,false>"))return reinterpret_cast<const void*>(ada_scan22<2,4,64,true,false,false,false>);
    if(!std::strcmp(name,"ada_scan22<2,4,64,true,true,false,false,false,true>"))return reinterpret_cast<const void*>(ada_scan22<2,4,64,true,true,false,false,false,true>);
    if(!std::strcmp(name,"ada_scan22<2,4,64,true,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan22<2,4,64,true,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan22<2,4,64,true,true,true,false,true>"))return reinterpret_cast<const void*>(ada_scan22<2,4,64,true,true,true,false,true>);
    if(!std::strcmp(name,"ada_scan22<4,2,64,false,true,true,false>"))return reinterpret_cast<const void*>(ada_scan22<4,2,64,false,true,true,false>);
    if(!std::strcmp(name,"ada_scan22<4,2,64,true,true,false,false,false,true>"))return reinterpret_cast<const void*>(ada_scan22<4,2,64,true,true,false,false,false,true>);
    if(!std::strcmp(name,"ada_scan22<4,2,64,true,true,false,false,true,true>"))return reinterpret_cast<const void*>(ada_scan22<4,2,64,true,true,false,false,true,true>);
    if(!std::strcmp(name,"ada_scan22<4,2,64,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan22<4,2,64,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan22<4,2,64,true,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan22<4,2,64,true,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan22<4,2,64,true,true,true,false,true>"))return reinterpret_cast<const void*>(ada_scan22<4,2,64,true,true,true,false,true>);
    if(!std::strcmp(name,"ada_scan22<4,2,80,true,true,false,false,false,true>"))return reinterpret_cast<const void*>(ada_scan22<4,2,80,true,true,false,false,false,true>);
    if(!std::strcmp(name,"ada_scan22<4,2,80,true,true,true,true,true>"))return reinterpret_cast<const void*>(ada_scan22<4,2,80,true,true,true,true,true>);
    if(!std::strcmp(name,"ada_scan24<1,1,64,2,false,true,true,false>"))return reinterpret_cast<const void*>(ada_scan24<1,1,64,2,false,true,true,false>);
    if(!std::strcmp(name,"ada_scan24<1,1,64,2,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan24<1,1,64,2,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan24<1,1,64,4,false,true,true,false>"))return reinterpret_cast<const void*>(ada_scan24<1,1,64,4,false,true,true,false>);
    if(!std::strcmp(name,"ada_scan24<1,1,64,4,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan24<1,1,64,4,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan24<1,2,64,2,false,true,true,false>"))return reinterpret_cast<const void*>(ada_scan24<1,2,64,2,false,true,true,false>);
    if(!std::strcmp(name,"ada_scan24<1,2,64,2,true,false,false,true>"))return reinterpret_cast<const void*>(ada_scan24<1,2,64,2,true,false,false,true>);
    if(!std::strcmp(name,"ada_scan24<1,2,64,2,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan24<1,2,64,2,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan24<1,2,80,2,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan24<1,2,80,2,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan24<2,1,64,2,false,true,true,false>"))return reinterpret_cast<const void*>(ada_scan24<2,1,64,2,false,true,true,false>);
    if(!std::strcmp(name,"ada_scan24<2,1,64,2,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan24<2,1,64,2,true,true,false,false>);
    if(!std::strcmp(name,"ada_scan24<2,1,80,2,true,true,false,false,true>"))return reinterpret_cast<const void*>(ada_scan24<2,1,80,2,true,true,false,false,true>);
    if(!std::strcmp(name,"ada_scan24<2,2,64,2,false,true,true,false>"))return reinterpret_cast<const void*>(ada_scan24<2,2,64,2,false,true,true,false>);
    if(!std::strcmp(name,"ada_scan24<2,2,64,2,true,true,false,false,true>"))return reinterpret_cast<const void*>(ada_scan24<2,2,64,2,true,true,false,false,true>);
    if(!std::strcmp(name,"ada_scan24<2,2,64,2,true,true,false,false>"))return reinterpret_cast<const void*>(ada_scan24<2,2,64,2,true,true,false,false>);
    return nullptr;
}
