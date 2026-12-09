// V60 diagnostics: retain MODE18 and profile the exact packed K8 warp-uniform grid.
#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v32_warp.cuh"
const void* scan_lookup_32(const char* name){
    if(!std::strcmp(name,"ada_scan32<4,2,4,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,4,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,22,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,22,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,2>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,2>);
    if(!std::strcmp(name,"ada_scan32<4,2,22,false,6,false,-1,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,22,false,6,false,-1,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,-1,false,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,-1,false,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,-1,false,true,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,-1,false,true,true>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6,false,-1,false,true,true,true>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6,false,-1,false,true,true,true>);
    if(!std::strcmp(name,"ada_scan32_b_dma<4,2,18,false,6,false,-1,false,true,true,false,true>"))
        return reinterpret_cast<const void*>(ada_scan32_b_dma<4,2,18,false,6,false,-1,false,true,true,false,true>);
    if(!std::strcmp(name,"xplane69_b_pack"))return reinterpret_cast<const void*>(xplane69_b_pack);
    if(!std::strcmp(name,"xplane69_meta_pack"))return reinterpret_cast<const void*>(xplane68_pack);
    if(!std::strcmp(name,"xplane64_pack"))return reinterpret_cast<const void*>(xplane64_pack);
    return nullptr;
}
