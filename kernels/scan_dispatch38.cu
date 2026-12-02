#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_host_api.cuh"
#include "scan_abi.cuh"
bool cpu_gate32(const std::vector<uint8_t>&,const std::vector<uint8_t>&,int,int,int);
const void* scan_lookup_38(const char*);
extern "C" int pm_f780_pack(const void*,void*,int,int,int,void*);
extern "C" int pm_f780_launch(const void*,const void*,int,int,int,const void*,const void*,void*,void*,int,void*,int,void*,void*);
static const void* scan_ref32(const char* name){
    const void* p=nullptr;if((p=scan_lookup_32(name))||(p=scan_lookup_38(name)))return p;
    throw std::runtime_error(std::string("unregistered release CUDA kernel: ")+name);
}
inline void* scan_arg32(std::nullptr_t){return nullptr;}
template<class T> inline T scan_arg32(T a){return a;}
template<class... T> static void scan_launch32(const void* fn,dim3 grid,dim3 block,T... args){
    auto v=std::make_tuple(scan_arg32(args)...);
    std::apply([&](auto&... a){void* ptrs[]={static_cast<void*>(&a)...};ck(cudaLaunchKernel(fn,grid,block,ptrs,0,nullptr));},v);
}
template<class... T> static void scan_launch32_on(const void* fn,dim3 grid,dim3 block,cudaStream_t stream,T... args){
    auto v=std::make_tuple(scan_arg32(args)...);
    std::apply([&](auto&... a){void* ptrs[]={static_cast<void*>(&a)...};ck(cudaLaunchKernel(fn,grid,block,ptrs,0,stream));},v);
}
template<int B> static bool weight_gate28(const std::vector<uint8_t>& lut){
    int maxabs=0;for(auto x:lut)maxabs=std::max(maxabs,std::abs(signbyte14(x)));
    int64_t dotbound=int64_t(32)*maxabs*maxabs,lo=0,hi=0;
    for(int i=0;i<5;++i){lo+=int64_t(std::abs(weight_lo28<B>(i)))*dotbound;hi+=int64_t(std::abs(weight_hi28<B>(i)))*dotbound;}
    if(lo>2147483647ll||hi>2147483647ll)return false;
    for(int a=0;a<256;++a)if((a&127)!=127)for(int b=0;b<256;++b)if((b&127)!=127){
        int l=0,h=0;
        for(int i=0;i<5;++i){int x=signbyte14(lut[a*5+i])*signbyte14(lut[b*5+i]);l+=x*weight_lo28<B>(i);h+=x*weight_hi28<B>(i);}
        if(int64_t(l)+4096ll*h!=int64_t(fixed_fp8(uint8_t(a)))*fixed_fp8(uint8_t(b)))return false;
    }
    std::printf("[WEIGHT28_GATE] radix=%d maxabs=%d lo_bound=%lld hi_bound=%lld finite_pairs=64516 PASS\n",B,maxabs,(long long)lo,(long long)hi);
    return true;
}
#include "ada_v38_release.cuh"
