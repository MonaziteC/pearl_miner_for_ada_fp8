// SPDX-License-Identifier: ISC
// Alpha 0.1: offline only, finite E4M3, zero carry-in, K divisible by 32.
// B200 arithmetic specification: pearl fp8-scheme, zk-pow/src/v4/api/utils.rs.
// Host BLAKE3 compression adapted from this repository's kernels/f780.cu.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <stdexcept>

#define HD __host__ __device__
struct Term { uint32_t sig; int exp; bool neg; };
HD inline Term product(uint8_t a, uint8_t b) {
    int ea=(a>>3)&15, eb=(b>>3)&15;
    unsigned sa=(a&7)+(ea?8:0), sb=(b&7)+(eb?8:0);
    return { (sa*sb)<<17, (ea?ea:1)+(eb?eb:1)-14, bool((a^b)&128) };
}
HD inline Term carry(uint32_t u) {
    int e=(u>>23)&255;
    return {(u&0x7fffff)|(e?0x800000u:0u), (e?e:1)-127, bool(u>>31)};
}
HD inline int bits(uint32_t x) {
#ifdef __CUDA_ARCH__
    return 32-__clz(x);
#else
    int n=0; while(x){++n;x>>=1;} return n;
#endif
}
HD inline int64_t aligned(Term t,int anchor) {
    int d=anchor-t.exp;
    if(!t.sig || d>=32) return 0;
    uint32_t s=(t.sig<<2)>>d;
    return t.neg?-int64_t(s):int64_t(s);
}
// The protocol uses the unnormalized product exponent and truncates EACH term.
// Its 26-bit window is normalized before conversion to FP32 toward zero.
HD inline uint32_t group(const uint8_t* a,const uint8_t* b,uint32_t prev) {
    Term c=carry(prev);
    int anchor=c.sig?c.exp:-139;
    for(int i=0;i<32;++i){Term p=product(a[i],b[i]); if(p.sig&&p.exp>anchor)anchor=p.exp;}
    int64_t sum=aligned(c,anchor);
    for(int i=0;i<32;++i)sum+=aligned(product(a[i],b[i]),anchor);
    if(!sum)return 0;
    uint32_t sign=sum<0?0x80000000u:0;
    uint32_t s=uint32_t(sum<0?-sum:sum);
    int w=bits(s), e=anchor+w-26;
    s=w>26?s>>(w-26):s<<(26-w);
    if(e< -126){int d=-126-e;s=d>=32?0:s>>d;e=-126;}
    s>>=2;
    if(!s)return sign;
    unsigned ef=unsigned(e+127-((s&0x800000u)?0:1));
    return sign|((ef&255u)<<23)|(s&0x7fffffu);
}
HD inline uint32_t dot(const uint8_t* a,const uint8_t* b,int k){
    uint32_t c=0;for(int s=0;s<k;s+=32)c=group(a+s,b+s,c);
    return (c&0x7fffffffu)?c:0u;
}
__global__ void exact_kernel(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k,int stride){
    int id=int(blockIdx.x*blockDim.x+threadIdx.x);
    if(id<m*n)out[id]=dot(a+size_t(id/n)*stride,b+size_t(id%n)*stride,k);
}
__device__ inline uint32_t load4(const uint8_t* p){
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
__global__ void native_kernel(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k,int stride){
    int lane=threadIdx.x, g=lane>>2,t=lane&3;
    int r=(blockIdx.x/(n/8))*16, col=(blockIdx.x%(n/8))*8;
    const uint8_t* a0=a+size_t(r+g)*stride;
    const uint8_t* a1=a+size_t(r+g+8)*stride;
    const uint8_t* b0=b+size_t(col+g)*stride;
    float c0=0,c1=0,c2=0,c3=0;
    for(int s=0;s<k;s+=32){
        int p=s+4*t;
        uint32_t x0=load4(a0+p),x1=load4(a1+p),x2=load4(a0+p+16),x3=load4(a1+p+16);
        uint32_t y0=load4(b0+p),y1=load4(b0+p+16);
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3):"r"(x0),"r"(x1),"r"(x2),"r"(x3),"r"(y0),"r"(y1));
    }
    int i=(r+g)*n+col+2*t;
    out[i]=__float_as_uint(c0);out[i+1]=__float_as_uint(c1);
    out[i+8*n]=__float_as_uint(c2);out[i+8*n+1]=__float_as_uint(c3);
}
// ---- BLAKE3 single-block keyed compression ----
inline uint32_t rotr(uint32_t x, int n) { return ((x >> n) | (x << (32 - n))); }
inline void G(uint32_t *s, int a, int b, int c, int d, uint32_t mx, uint32_t my) {
  s[a] = s[a] + s[b] + mx; s[d] = rotr(s[d] ^ s[a], 16);
  s[c] = s[c] + s[d];      s[b] = rotr(s[b] ^ s[c], 12);
  s[a] = s[a] + s[b] + my; s[d] = rotr(s[d] ^ s[a], 8);
  s[c] = s[c] + s[d];      s[b] = rotr(s[b] ^ s[c], 7);
}
inline void blake3_keyed64(const uint32_t *key, uint32_t *m, uint32_t *out) {
  const uint32_t IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
  uint32_t s[16];
  for (int i = 0; i < 8; ++i) s[i] = key[i];
  s[8] = IV[0]; s[9] = IV[1]; s[10] = IV[2]; s[11] = IV[3];
  s[12] = 0; s[13] = 0; s[14] = 64; s[15] = 1 | 2 | 8 | 16;  // CHUNK_START|CHUNK_END|ROOT|KEYED_HASH
  constexpr int P[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
  for (int r = 0; r < 7; ++r) {
    G(s, 0, 4, 8, 12, m[0], m[1]); G(s, 1, 5, 9, 13, m[2], m[3]);
    G(s, 2, 6, 10, 14, m[4], m[5]); G(s, 3, 7, 11, 15, m[6], m[7]);
    G(s, 0, 5, 10, 15, m[8], m[9]); G(s, 1, 6, 11, 12, m[10], m[11]);
    G(s, 2, 7, 8, 13, m[12], m[13]); G(s, 3, 4, 9, 14, m[14], m[15]);
    if (r < 6) {
      uint32_t t[16];
      for (int i = 0; i < 16; ++i) t[i] = m[P[i]];
      for (int i = 0; i < 16; ++i) m[i] = t[i];
    }
  }
  for (int i = 0; i < 8; ++i) out[i] = s[i] ^ s[i + 8];
}


static std::vector<uint8_t> read(const std::string& path,size_t expected){
    std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open "+path);
    std::vector<uint8_t> v(expected);f.read(reinterpret_cast<char*>(v.data()),expected);
    if(size_t(f.gcount())!=expected||f.peek()!=EOF)throw std::runtime_error("incorrect fixture length "+path+" expected="+std::to_string(expected)+" read="+std::to_string(f.gcount()));
    return v;
}
static uint32_t le(const uint8_t* p){
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
static size_t tickets(const std::vector<uint32_t>& out,const std::vector<uint8_t>& key,const std::vector<uint8_t>& want,int m,int n){
    uint32_t k[8];for(int i=0;i<8;++i)k[i]=le(key.data()+4*i);
    size_t bad=0;
    for(int tr=0;tr<m/16;++tr)for(int tc=0;tc<n/32;++tc){
        uint32_t msg[16]={},d[8];
        for(int r=0;r<16;++r)for(int c=0;c<32;++c){
            uint32_t x=msg[r]*0x9e3779b1u+out[(tr*16+r)*n+tc*32+c];msg[r]=(x<<13)|(x>>19);
        }
        blake3_keyed64(k,msg,d);
        size_t off=(tr*(n/32)+tc)*32;bool ok=true;
        for(int j=0;j<8;++j)ok=ok&&(d[j]==le(want.data()+off+4*j));
        bad+=!ok;
    }
    return bad;
}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buffer{
    T* p=nullptr;explicit Buffer(size_t n){ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Buffer(){if(p)cudaFree(p);} Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
struct Timer{
    cudaEvent_t a{},b{};Timer(){ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));}
    ~Timer(){cudaEventDestroy(a);cudaEventDestroy(b);}
};
static size_t compare(const std::vector<uint32_t>& got,const std::vector<uint32_t>& ref,const char* name,int dev,int k,int n){
    size_t bad=0;for(size_t i=0;i<ref.size();++i)if(got[i]!=ref[i]){
        if(bad==0)std::printf("[FIRST_DIFF] device=%d backend=%s K=%d row=%zu col=%zu expected=%08x got=%08x\n",dev,name,k,i/n,i%n,ref[i],got[i]);++bad;
    }return bad;
}
int main(int argc,char** argv){
 try{
    bool cpu_only=false;std::string dir="testdata/fp8";
    for(int i=1;i<argc;++i){std::string arg=argv[i];if(arg=="--cpu-only")cpu_only=true;else if(arg=="--fixture"&&i+1<argc)dir=argv[++i];else throw std::runtime_error("usage: fp8-probe [--cpu-only] [--fixture DIR]");}
    constexpr int M=160,N=256,K=1024;
    auto a=read(dir+"/a.bin",M*K),b=read(dir+"/b.bin",N*K),key=read(dir+"/jkey.bin",32),want=read(dir+"/tickets.bin",80*32);
    for(auto* v:{&a,&b})for(uint8_t x:*v)if((x&127)==127)throw std::runtime_error("nonfinite FP8 input");
    std::printf("[VERSION] alpha=0.1.1 scope=offline-only fixture=1dd75a52 M=%d N=%d K=%d\n",M,N,K);
    const int ks[]={32,128,1024}; std::vector<uint32_t> ref[3];
    for(int z=0;z<3;++z){
        int k=ks[z];ref[z].resize(M*N);auto t=std::chrono::steady_clock::now();
        for(int r=0;r<M;++r)for(int c=0;c<N;++c)ref[z][r*N+c]=dot(a.data()+r*K,b.data()+c*K,k);
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
        std::printf("[CPU] K=%d cells=%d ms=%.3f\n",k,M*N,ms);
    }
    size_t tb=tickets(ref[2],key,want,M,N);
    std::printf("[GATE] CPU_B200 fixture_tickets=%zu/80 %s\n",80-tb,tb?"FAIL":"PASS");
    if(tb)return 2;if(cpu_only)return 0;
    int count=0;ck(cudaGetDeviceCount(&count));int tested=0;bool fail=false;
    for(int dev=0;dev<count;++dev){
        cudaDeviceProp p{};ck(cudaGetDeviceProperties(&p,dev));
        if(!((p.major==8&&p.minor==9)||(p.major==12&&p.minor==0)))continue;
        ++tested;ck(cudaSetDevice(dev));
        std::printf("[DEVICE] ordinal=%d name=%s sm=%d%d multiprocessors=%d\n",dev,p.name,p.major,p.minor,p.multiProcessorCount);
        Buffer<uint8_t> da(a.size()),db(b.size());Buffer<uint32_t> dc(M*N);
        ck(cudaMemcpy(da.p,a.data(),a.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(db.p,b.data(),b.size(),cudaMemcpyHostToDevice));
        Timer timer;std::vector<uint32_t> got(M*N);
        for(int z=0;z<3;++z)for(int mode=0;mode<2;++mode){
            int k=ks[z];const char* name=mode?"NATIVE_FP8":"CUDA_B200_EXACT";
            auto launch=[&](){if(mode)native_kernel<<<(M/16)*(N/8),32>>>(da.p,db.p,dc.p,M,N,k,K);else exact_kernel<<<(M*N+127)/128,128>>>(da.p,db.p,dc.p,M,N,k,K);ck(cudaGetLastError());};
            launch();ck(cudaDeviceSynchronize());ck(cudaEventRecord(timer.a));
            for(int rep=0;rep<20;++rep)launch();ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
            float ms=0;ck(cudaEventElapsedTime(&ms,timer.a,timer.b));ms/=20;
            ck(cudaMemcpy(got.data(),dc.p,got.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
            size_t bad=compare(got,ref[z],name,dev,k,N);
            size_t badtickets=z==2?tickets(got,key,want,M,N):0;
            bool must_match=!mode||p.major==12;
            if(must_match&&(bad||badtickets))fail=true;
            std::printf("[SUMMARY] device=%d backend=%s K=%d match=%zu/%d mismatch=%zu ms=%.6f TMAC_s=%.6f tickets_bad=%zu tickets_checked=%d status=%s\n",
                dev,name,k,got.size()-bad,M*N,bad,ms,double(M)*N*k/(double(ms)*1e9),badtickets,z==2?80:0,(bad||badtickets)?(must_match?"FAIL":"EXPECTED_OR_DIAGNOSTIC_MISMATCH"):"PASS");
        }
    }
    if(!tested)throw std::runtime_error("no SM89/SM120 GPU found");
    return fail?3:0;
 }catch(const std::exception& e){std::fprintf(stderr,"[ERROR] %s\n",e.what());return 1;}
}
