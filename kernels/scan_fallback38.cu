// V57 exact controls: retain MODE18 and add one-hit scheduling on exact Replay46 residue46.
#include "scan_common.cuh"
#include "scan_abi.cuh"
#include "ada_v32_warp.cuh"
const void* scan_lookup_32(const char* name){
    if(!std::strcmp(name,"ada_scan32<4,2,4,false>"))return reinterpret_cast<const void*>(ada_scan32<4,2,4,false>);
    if(!std::strcmp(name,"ada_scan32<4,2,18,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,18,false,6>);
    if(!std::strcmp(name,"ada_scan32<4,2,20,false,6>"))return reinterpret_cast<const void*>(ada_scan32<4,2,20,false,6>);
    return nullptr;
}
