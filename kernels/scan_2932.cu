#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v29_sparse.cuh"
const void* scan_lookup_29(const char* name){
    if(!std::strcmp(name,"ada_sparse29<2,2,1,0>"))return reinterpret_cast<const void*>(ada_sparse29<2,2,1,0>);
    if(!std::strcmp(name,"ada_sparse29<2,2,2,0>"))return reinterpret_cast<const void*>(ada_sparse29<2,2,2,0>);
    if(!std::strcmp(name,"ada_sparse29<2,2,2,2>"))return reinterpret_cast<const void*>(ada_sparse29<2,2,2,2>);
    if(!std::strcmp(name,"ada_sparse29<2,2,2,4>"))return reinterpret_cast<const void*>(ada_sparse29<2,2,2,4>);
    if(!std::strcmp(name,"ada_sparse29<2,2,2,5>"))return reinterpret_cast<const void*>(ada_sparse29<2,2,2,5>);
    if(!std::strcmp(name,"ada_sparse29<2,2,2,6>"))return reinterpret_cast<const void*>(ada_sparse29<2,2,2,6>);
    if(!std::strcmp(name,"ada_sparse29<4,2,1,0>"))return reinterpret_cast<const void*>(ada_sparse29<4,2,1,0>);
    if(!std::strcmp(name,"ada_sparse29<4,2,1,1>"))return reinterpret_cast<const void*>(ada_sparse29<4,2,1,1>);
    if(!std::strcmp(name,"ada_sparse29<4,2,1,2>"))return reinterpret_cast<const void*>(ada_sparse29<4,2,1,2>);
    if(!std::strcmp(name,"ada_sparse29<4,2,1,3>"))return reinterpret_cast<const void*>(ada_sparse29<4,2,1,3>);
    if(!std::strcmp(name,"ada_sparse29<4,2,1,5>"))return reinterpret_cast<const void*>(ada_sparse29<4,2,1,5>);
    if(!std::strcmp(name,"ada_sparse29<4,2,1,6>"))return reinterpret_cast<const void*>(ada_sparse29<4,2,1,6>);
    if(!std::strcmp(name,"sparse_pack29<0>"))return reinterpret_cast<const void*>(sparse_pack29<0>);
    if(!std::strcmp(name,"sparse_pack29<1>"))return reinterpret_cast<const void*>(sparse_pack29<1>);
    if(!std::strcmp(name,"sparse_pack29<2>"))return reinterpret_cast<const void*>(sparse_pack29<2>);
    if(!std::strcmp(name,"sparse_pack29<3>"))return reinterpret_cast<const void*>(sparse_pack29<3>);
    if(!std::strcmp(name,"sparse_pack29<4>"))return reinterpret_cast<const void*>(sparse_pack29<4>);
    if(!std::strcmp(name,"sparse_pack29<5>"))return reinterpret_cast<const void*>(sparse_pack29<5>);
    if(!std::strcmp(name,"sparse_pack29<6>"))return reinterpret_cast<const void*>(sparse_pack29<6>);
    return nullptr;
}
