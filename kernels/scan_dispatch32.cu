#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_host_api.cuh"
#include "scan_abi.cuh"
const void* scan_lookup_35(const char*);
const void* scan_lookup_36(const char*);
const void* scan_lookup_37(const char*);
bool cpu_gate37(const std::vector<uint8_t>&,const std::vector<uint8_t>&,int,int,int);
bool cpu_gate36(const std::vector<uint8_t>&,const std::vector<uint8_t>&,int,int,int);
bool cpu_gate35(const std::vector<uint8_t>&,const std::vector<uint8_t>&,int,int,int);
bool cpu_gate34(const std::vector<uint8_t>&,const std::vector<uint8_t>&,int,int,int);
bool cpu_gate32(const std::vector<uint8_t>&,const std::vector<uint8_t>&,int,int,int);
extern "C" int pm_f780_pack(const void*,void*,int,int,int,void*);
extern "C" int pm_f780_launch(const void*,const void*,int,int,int,const void*,const void*,void*,void*,int,void*,int,void*,void*);
static const void* scan_ref32(const char* name){
    const void* p=nullptr;
    if((p=scan_lookup_base(name))||(p=scan_lookup_29(name))||(p=scan_lookup_30(name))||(p=scan_lookup_31(name))||(p=scan_lookup_32(name))||(p=scan_lookup_35(name))||(p=scan_lookup_36(name))||(p=scan_lookup_37(name)))return p;
    throw std::runtime_error(std::string("unregistered CUDA kernel: ")+name);
}
inline void* scan_arg32(std::nullptr_t){return nullptr;}
template<class T> inline T scan_arg32(T a){return a;}
template<class... T> static void scan_launch32(const void* fn,dim3 grid,dim3 block,T... args){
    auto v=std::make_tuple(scan_arg32(args)...);
    std::apply([&](auto&... a){void* ptrs[]={static_cast<void*>(&a)...};ck(cudaLaunchKernel(fn,grid,block,ptrs,0,nullptr));},v);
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
static void exponent28(const std::vector<uint8_t>& a,const char* side){
    uint64_t hist[16]={},span[15]={},fits=0,groups=0,zero=0,small=0;
    for(size_t at=0;at<a.size();at+=32){
        int lo=16,hi=0,common=0,mx=0;
        for(int j=0;j<32;++j){uint8_t u=a[at+j];int x=std::abs(fixed_fp8(u)),e=(u>>3)&15;hist[e]++;if(!x){zero++;continue;}
            e=e?e:1;lo=std::min(lo,e);hi=std::max(hi,e);common|=x;mx=std::max(mx,x);}
        int sh=0;if(common)while(!(common&(1<<sh)))++sh;
        int sp=hi?hi-lo:0;span[sp]++;groups++;fits+=(mx>>sh)<=7680;small+=sp<=9;
    }
    std::printf("[EXP28] side=%s groups=%llu zeros=%llu span_le9=%llu exact_shift_fit=%llu hist_exp=",side,(unsigned long long)groups,(unsigned long long)zero,(unsigned long long)small,(unsigned long long)fits);
    for(int i=0;i<16;++i)std::printf("%s%llu",i?",":"",(unsigned long long)hist[i]);
    std::printf(" span_hist=");for(int i=0;i<15;++i)std::printf("%s%llu",i?",":"",(unsigned long long)span[i]);std::printf("\n");
}
#include "ada_v4_scan.cuh"
