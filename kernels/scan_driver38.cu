#include "scan_common.cuh"
#include "scan_runtime.cuh"
#include "scan_host_api.cuh"
#include "ada_v65_mode.h"
#include <iostream>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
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


__global__ void noise38_exact(const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,uint32_t* out,int m,int n){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*4+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;int r=tile/(n/8)*16,c=tile%(n/8)*8;
    int64_t raw[4]={};
#pragma unroll
    for(int p=0;p<5;++p){
        auto af=adj_a8(ad+index15<5,2,16>(p,r+g,0,m,1)+4*t,32);
        auto bf=adj_b8(bd+index15<5,2,8>(p,c+g,0,n,1)+4*t);
        int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
        for(int q=0;q<4;++q){int64_t z;int w=toom_weight14<64>(p);
            asm("mad.wide.s32 %0,%1,%2,%3;":"=l"(z):"r"(d[q]),"r"(w),"l"(raw[q]));raw[q]=z;}
    }
#pragma unroll
    for(int q=0;q<4;++q){
        int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
        uint32_t v=bounded15(a+size_t(row)*32,b+size_t(col)*32,am[row],bm[col],0,raw[q]);
        out[size_t(row)*n+col]=(v&0x7fffffffu)?v:0u;
    }
}
static int noise_loop25(int dev){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    const int maxm=2560,n=4096;bool native=prop.major==12;
    Buffer<uint8_t> a(maxm*32),b(n*32),ad(maxm*32*5),bd(n*32*5),lut(256*5);
    Buffer<Meta15> am(maxm),bm(n);Buffer<uint32_t> out(size_t(maxm)*n);
    auto table=toom_table14<64>();ck(cudaMemcpy(lut.p,table.data(),table.size(),cudaMemcpyHostToDevice));
    std::vector<uint8_t> ea(maxm*32),fb(n*32),last_f;
    std::vector<uint32_t> host(size_t(maxm)*n);
    for(;;){
        uint32_t m=0;if(std::fread(&m,4,1,stdin)!=1){if(std::feof(stdin))return 0;throw std::runtime_error("noise header");}
        if(!m)return 0;
        if(m>uint32_t(maxm)||m%16)throw std::runtime_error("noise shape");
        if(std::fread(ea.data(),1,m*32,stdin)!=m*32||std::fread(fb.data(),1,n*32,stdin)!=n*32)throw std::runtime_error("noise input truncated");
        ck(cudaMemcpy(a.p,ea.data(),m*32,cudaMemcpyHostToDevice));
        bool cached=last_f==fb;
        if(!cached){ck(cudaMemcpy(b.p,fb.data(),n*32,cudaMemcpyHostToDevice));last_f=fb;}
        if(native){
            native_kernel<<<(m/16)*(n/8),32>>>(a.p,b.p,out.p,m,n,32,32);
        }else{
            scan_encode15<5,2,16><<<(m*32+127)/128,128>>>(a.p,lut.p,ad.p,am.p,m,32);
            if(!cached)scan_encode15<5,2,8><<<(n*32+127)/128,128>>>(b.p,lut.p,bd.p,bm.p,n,32);
            noise38_exact<<<((m/16)*(n/8)+3)/4,128>>>(a.p,b.p,ad.p,bd.p,am.p,bm.p,out.p,m,n);
        }
        ck(cudaGetLastError());ck(cudaMemcpy(host.data(),out.p,size_t(m)*n*4,cudaMemcpyDeviceToHost));
        // Deterministic exact reference spot check on each noise matrix.
        for(int i=0;i<64;++i){size_t z=size_t(i)*(size_t(m)*n-1)/63;uint32_t ref=dot(ea.data()+z/n*32,fb.data()+z%n*32,32),got=host[z];if((got&0x7fffffffu)==0)got=0;if(got!=ref)throw std::runtime_error("GPU noise exact sample mismatch");}
        if(std::fwrite(host.data(),4,size_t(m)*n,stdout)!=size_t(m)*n||std::fflush(stdout))throw std::runtime_error("noise output failed");
        std::fprintf(stderr,"[NOISE25_GPU] device=%d rows=%u cols=%d cached_F=%d exact_samples=64 PASS\n",dev,m,n,int(cached));
    }
}
__host__ __device__ inline uint8_t encode_fp8_host26(uint32_t u){
    uint32_t bits=u&0x7fffffffu,sign=(u>>24)&128;int e=int(bits>>23)-127;uint32_t mag;
    if(e< -6){
#ifdef __CUDA_ARCH__
        mag=__float2uint_rn(__uint_as_float(bits)*512.0f);
#else
        float v;std::memcpy(&v,&bits,4);mag=uint32_t(std::nearbyint(v*512.0f));
#endif
    }else{
        uint32_t exp=e+7,mant=(bits&0x7fffff)>>20,rem=bits&0xfffff;
        if(rem>0x80000u||(rem==0x80000u&&(mant&1))){if(++mant==8){mant=0;++exp;}}
        mag=(exp>15||(exp==15&&mant>=7))?126:((exp<<3)|mant);
    }return uint8_t(sign|mag);
}
__global__ void quant26(const uint8_t* raw,const uint32_t* row,const uint32_t* noise,uint8_t* out,int m,int n){
    size_t g=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(g>=size_t(m)*n/4)return;
    size_t i=g*4,r=i/n;float a=__uint_as_float(row[r*3]),b=__uint_as_float(row[r*3+1]);uint32_t meta=row[r*3+2];
    float z[4];uint8_t q[4];
#pragma unroll
    for(int j=0;j<4;++j){z[j]=__fmaf_rn(b,__uint_as_float(noise[i+j]),__fmul_rn(a,float(int8_t(raw[i+j]))));q[j]=encode_fp8_host26(__float_as_uint(z[j]));}
    bool coin=((__float_as_uint(z[0])>>8)&127)<112;
#pragma unroll
    for(int j=0;j<4;++j)out[i+j]=(coin&&(q[j]&127)<(meta&255))?uint8_t((q[j]&128)|((meta>>8)<<3)|(q[j]&7)|1):q[j];
}
__global__ void quant_samples27(const uint8_t* q,uint8_t* samples,size_t cells){
    int i=threadIdx.x;if(i<64){size_t at=(size_t(i/4)*(cells/4-1)/15)*4+i%4;samples[i]=q[at];}
}
static constexpr unsigned payload_algorithm_version=65u;

static int gpu_loop26(int dev,bool online_ada=false){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    if(online_ada&&(prop.major!=8||prop.minor!=9))throw std::runtime_error("online miner requires an Ada SM89 device; no fallback");
    const bool receipt_overlap=online_ada&&ada_v65_overlap();
    if(receipt_overlap&&prop.asyncEngineCount<1)throw std::runtime_error("V65 trial needs a CUDA copy engine");
    if(online_ada)std::fprintf(stderr,"[ADA_V65_RECEIPT_MODE] requested=%s\n",receipt_overlap?"overlap":"sync");
    const int maxm=10240,n=4096;bool native=prop.major==12;
    Buffer<uint8_t> a(maxm*32),b(n*32),ad(maxm*32*5),bd(n*32*5),lut(256*5);
    Buffer<uint8_t> raw(size_t(maxm)*n),quant(size_t(maxm)*n);Buffer<uint32_t> rows(size_t(maxm)*3);
    Buffer<Meta15> am(maxm),bm(n);Buffer<uint32_t> out(size_t(maxm)*n);
    auto table=toom_table14<64>();ck(cudaMemcpy(lut.p,table.data(),table.size(),cudaMemcpyHostToDevice));
    std::vector<uint8_t> ea(maxm*32),fb(n*32),last_f;
    std::vector<uint8_t> hr(size_t(maxm)*n),hq(size_t(maxm)*n);std::vector<uint32_t> meta(size_t(maxm)*3);
    std::string mode=online_ada?"ADA_ONLINE18_ADMIT":"AUTO";char cmd[32768];
    std::map<unsigned,ResidentJob27> jobs;
    std::shared_ptr<Buffer<uint8_t>> current_b;
    Buffer<uint8_t> qsample(64);
    std::fprintf(stderr,"[GPU_CONTEXT26] device=%d single_context=1\n",dev);
    while(std::fgets(cmd,sizeof(cmd),stdin)){
        std::string line(cmd);while(!line.empty()&&(line.back()=='\n'||line.back()=='\r'))line.pop_back();
        if(line=="STOP")return 0;
        if(online_ada&&line=="P 0"){
            if(std::fwrite("ADAPONL1",1,8,stdout)!=8)throw std::runtime_error("online capability handshake write failed");
            const unsigned fields[]={1,payload_algorithm_version,1600,10240,4096,16,32,7};
            for(unsigned value:fields)for(unsigned j=0;j<4;++j)
                if(std::fputc((value>>(8*j))&255,stdout)==EOF)throw std::runtime_error("online capability handshake write failed");
            continue;
        }
        if(online_ada&&line.rfind("D ",0)==0){
            const auto seq=std::stoul(line.substr(2));
            if(jobs.erase(seq)!=1)throw std::runtime_error("stale resident sequence missing");
            std::fputc(0xa7,stdout);continue;
        }
        if(line.rfind("F ",0)==0){
            unsigned seq=std::stoul(line.substr(2));auto& j=jobs.at(seq);
            if(!j.a||!current_b)throw std::runtime_error("job operands missing");
            j.b=current_b;std::fputc(0xa7,stdout);continue;
        }
        if(line.rfind("B ",0)==0){
            unsigned count=std::stoul(line.substr(2));if(!count||count>8)throw std::runtime_error("bad batch count");
            std::vector<std::pair<unsigned,std::string>> batch;
            for(unsigned i=0;i<count;++i){
                if(!std::fgets(cmd,sizeof(cmd),stdin))throw std::runtime_error("truncated scan batch");
                std::string arg(cmd);while(!arg.empty()&&(arg.back()=='\n'||arg.back()=='\r'))arg.pop_back();
                auto sep=arg.find(' ');if(sep==std::string::npos)throw std::runtime_error("batch frame");
                batch.emplace_back(std::stoul(arg.substr(0,sep)),arg.substr(sep+1));
            }
            std::printf("[GPU_BATCH28] device=%d independent_jobs=%u\n",dev,count);
            if(mode=="AUTO"||mode=="ADA_ONLINE18_ADMIT"){
                if(batch.size()!=1)throw std::runtime_error("calibration batch size");
                auto& item=batch[0];int rc=production_scan21(item.second,false,item.second,dev,mode,&jobs.at(item.first));if(rc)return rc;
                std::ifstream in(item.second+"/worker-stats.txt");if(!(in>>mode))throw std::runtime_error("worker stats missing");
                if(online_ada&&mode!="SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR"&&mode!="SCAN32_4x2_V64_XPLANE")throw std::runtime_error("online exact MODE18/V64 admission failed");
            }else{
                int rc=receipt_overlap?queue_batch65(batch,jobs,dev,mode):queue_batch28(batch,jobs,dev,mode);
                if(rc)return rc;
            }
            for(auto& item:batch)jobs.erase(item.first);
            std::printf(online_ada?"[ADA_DONE_V1] %s\n":"[GPU_DONE25] %s\n",mode.c_str());continue;
        }
        unsigned m=0,seq=0,cal=0;
        if(std::sscanf(line.c_str(),"Q %u %u %u",&m,&seq,&cal)!=3)throw std::runtime_error("bad GPU27 command");
        size_t cells=size_t(m)*n;
        if(!m||m>uint32_t(maxm)||m%16)throw std::runtime_error("noise shape");
        if(std::fread(ea.data(),1,m*32,stdin)!=m*32||std::fread(fb.data(),1,n*32,stdin)!=n*32)throw std::runtime_error("noise input truncated");
        if(std::fread(hr.data(),1,cells,stdin)!=cells||std::fread(meta.data(),4,m*3,stdin)!=m*3)throw std::runtime_error("quant input truncated");
        ck(cudaMemcpy(raw.p,hr.data(),cells,cudaMemcpyHostToDevice));ck(cudaMemcpy(rows.p,meta.data(),m*12,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(a.p,ea.data(),m*32,cudaMemcpyHostToDevice));
        bool cached=last_f==fb;
        if(!cached){ck(cudaMemcpy(b.p,fb.data(),n*32,cudaMemcpyHostToDevice));last_f=fb;}
        if(native){
            native_kernel<<<(m/16)*(n/8),32>>>(a.p,b.p,out.p,m,n,32,32);
        }else{
            scan_encode15<5,2,16><<<(m*32+127)/128,128>>>(a.p,lut.p,ad.p,am.p,m,32);
            if(!cached)scan_encode15<5,2,8><<<(n*32+127)/128,128>>>(b.p,lut.p,bd.p,bm.p,n,32);
            noise38_exact<<<((m/16)*(n/8)+3)/4,128>>>(a.p,b.p,ad.p,bd.p,am.p,bm.p,out.p,m,n);
        }
        ck(cudaGetLastError());
        std::shared_ptr<Buffer<uint8_t>> store;
        if(receipt_overlap){
            // The exact same quant kernel writes the retained lease allocation.
            // Keep the original quant samples and all ACK/freshness ordering.
            store=std::make_shared<Buffer<uint8_t>>(cells);
            quant26<<<(cells/4+255)/256,256>>>(raw.p,rows.p,out.p,store->p,m,n);ck(cudaGetLastError());
        }else{
            quant26<<<(cells/4+255)/256,256>>>(raw.p,rows.p,out.p,quant.p,m,n);ck(cudaGetLastError());
            store=std::make_shared<Buffer<uint8_t>>(cells);
            ck(cudaMemcpyAsync(store->p,quant.p,cells,cudaMemcpyDeviceToDevice));
        }
        quant_samples27<<<1,64>>>(store->p,qsample.p,cells);ck(cudaGetLastError());
        uint8_t check[64];ck(cudaMemcpy(check,qsample.p,64,cudaMemcpyDeviceToHost));
        if(cal)ck(cudaMemcpy(hq.data(),store->p,cells,cudaMemcpyDeviceToHost));
        if(m==1600){if(jobs.count(seq))throw std::runtime_error("duplicate A");jobs[seq].a=store;}
        else if(m==10240){current_b=store;}
        else throw std::runtime_error("unexpected operand size");
        // Check 64 cells against independent scalar exact noise and host FP8 rounding.
        for(int z=0;z<16;++z){
            size_t i=(size_t(z)*(cells/4-1)/15)*4,r=i/n;float av,bv;std::memcpy(&av,&meta[r*3],4);std::memcpy(&bv,&meta[r*3+1],4);
            float f[4];for(int j=0;j<4;++j){uint32_t u=dot(ea.data()+r*32,fb.data()+((i+j)%n)*32,32);float v;std::memcpy(&v,&u,4);f[j]=std::fma(bv,v,av*float(int8_t(hr[i+j])));}
            uint32_t cb;std::memcpy(&cb,&f[0],4);bool coin=((cb>>8)&127)<112;
            for(int j=0;j<4;++j){uint32_t u;std::memcpy(&u,&f[j],4);uint8_t q=encode_fp8_host26(u);uint32_t mt=meta[r*3+2];
                uint8_t want=(coin&&(q&127)<(mt&255))?uint8_t((q&128)|((mt>>8)<<3)|(q&7)|1):q;
                if(want!=check[z*4+j])throw std::runtime_error("GPU quant26 exact sample mismatch");}
        }
        if(cal){if(std::fwrite(hq.data(),1,cells,stdout)!=cells)throw std::runtime_error("quant calibration output failed");}else if(std::fputc(0xa7,stdout)==EOF)throw std::runtime_error("quant ack failed");if(std::fflush(stdout))throw std::runtime_error("quant flush failed");
        std::fprintf(stderr,"[QUANT26_GPU] device=%d rows=%u cols=%d cached_F=%d exact_cells=64 PASS\n",dev,m,n,int(cached));
    }return 0;
}

extern "C" __declspec(dllexport) unsigned int pm_payload_abi_version(void){return 1u;}
extern "C" __declspec(dllexport) unsigned int pm_payload_algorithm_version(void){return payload_algorithm_version;}
extern "C" __declspec(dllexport) int pm_payload_run(int argc,char** argv){
 std::setvbuf(stdout,nullptr,_IONBF,0);std::setvbuf(stderr,nullptr,_IONBF,0);
 try{
    if(argc==3&&std::string(argv[1])=="--gpu-loop-online89")return gpu_loop26(std::stoi(argv[2]),true);
    if(argc==3&&std::string(argv[1])=="--gpu-loop26")return gpu_loop26(std::stoi(argv[2]));
    if(argc==3&&std::string(argv[1])=="--noise-loop25")return noise_loop25(std::stoi(argv[2]));
    if(argc==3&&std::string(argv[1])=="--scan-loop25"){
        int dev=std::stoi(argv[2]);std::string dir,mode="AUTO";
        while(std::getline(std::cin,dir)&&!dir.empty()){
            int rc=production_scan21(dir,false,dir,dev,mode);
            if(rc)return rc;
            std::ifstream in(dir+"/worker-stats.txt");if(!(in>>mode))throw std::runtime_error("worker stats missing");
            std::printf("[GPU_DONE25] %s\n",mode.c_str());
        }
        return 0;
    }
    if(argc==2&&std::string(argv[1])=="--list-gpus"){int dc=0;ck(cudaGetDeviceCount(&dc));for(int i=0;i<dc;++i){cudaDeviceProp d{};ck(cudaGetDeviceProperties(&d,i));if((d.major==8&&d.minor==9)||(d.major==12&&d.minor==0))std::printf("GPU23 ordinal=%d name=%s sm=%d%d\n",i,d.name,d.major,d.minor);}return 0;}
    if(argc==6&&std::string(argv[1])=="--scan-worker")return production_scan21(argv[2],false,argv[3],std::stoi(argv[4]),argv[5]);
    if(argc==4&&std::string(argv[1])=="--scan")return production_scan21(argv[2],false,argv[3]);
    if(argc==3&&std::string(argv[1])=="--scan-cpu")return production_scan21(argv[2],true,"");
    throw std::runtime_error("V60 release supports --list-gpus, --scan-cpu, --scan, --scan-worker, --gpu-loop26, --noise-loop25, --scan-loop25 only");
 }catch(const std::exception& e){std::fprintf(stderr,"[ERROR] %s\n",e.what());return 1;}
}
