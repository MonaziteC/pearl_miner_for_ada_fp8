// SPDX-License-Identifier: ISC
// Official V4 benchmark: independent dense jobs (16x16x1024). All input
// bytes, roots, keys and reference outputs originate from official zk-pow.
// One warp per 16x8 tile, two warps per job, no cross-job multiplication.
static constexpr int V4K=1024,V4R=16,V4REC=33954;
static constexpr int V4DIGEST=33888,V4BOUND=33920,V4POLICY=33952,V4ACCEPT=33953;
template<int W,bool NATIVE> __global__ void v4_batch_gemm(
 const uint8_t* a,const uint8_t* b,const uint8_t* ad,const uint8_t* bd,
 const Meta15* am,const Meta15* bm,uint32_t* out,int jobs){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3;
    int tile=blockIdx.x*W+threadIdx.x/32,job=tile/2,rows=jobs*16,ng=V4K/32;
    if(job>=jobs)return;
    int r=job*16,c=job*16+(tile&1)*8;
    uint32_t prev[4]={};float f[4]={};
    for(int s=0;s<ng;++s){
        if constexpr(NATIVE)crt_native_mma(a,b,rows,rows,V4K,r,c,32*s,lane,f);
        else{
            int64_t raw[4]={};
#pragma unroll
            for(int p=0;p<5;++p){
                auto af=adj_a8(ad+index15<5,1,16>(p,r+g,s,rows,ng)+4*t,32);
                auto bf=adj_b8(bd+index15<5,1,8>(p,c+g,s,rows,ng)+4*t);
                int d[4]={};adj_mma8(af,bf,d);
#pragma unroll
                for(int q=0;q<4;++q)raw[q]+=int64_t(d[q])*toom_weight14<64>(p);
            }
#pragma unroll
            for(int q=0;q<4;++q){
                int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
                prev[q]=replay13(a+size_t(row)*V4K+32*s,b+size_t(col)*V4K+32*s,
                       am[size_t(s)*rows+row].p,bm[size_t(s)*rows+col].p,prev[q],raw[q]);
            }
        }
    }
#pragma unroll
    for(int q=0;q<4;++q){
        int row=g+(q>=2?8:0),col=(tile&1)*8+2*t+(q&1);
        uint32_t v=NATIVE?__float_as_uint(f[q]):prev[q];
        out[size_t(job)*256+row*16+col]=(v&0x7fffffffu)?v:0u;
    }
}
HD inline bool v4_wins(const uint8_t* digest,const uint8_t* bound){
    for(int i=31;i>=0;--i)if(digest[i]!=bound[i])return digest[i]<bound[i];
    return true;
}
HD inline void v4_fold_hash(const uint32_t* mat,const uint8_t* key,uint8_t* msg,uint8_t* digest){
    uint32_t words[16]={},k[8],d[8];
    for(int i=0;i<8;++i)k[i]=uint32_t(key[4*i])|(uint32_t(key[4*i+1])<<8)|(uint32_t(key[4*i+2])<<16)|(uint32_t(key[4*i+3])<<24);
    for(int i=0;i<16;++i)for(int j=0;j<16;++j){
        uint32_t v=words[i]*0x9e3779b1u+mat[i*16+j];words[i]=(v<<13)|(v>>19);
    }
    for(int i=0;i<16;++i)for(int j=0;j<4;++j)msg[4*i+j]=uint8_t(words[i]>>(8*j));
    blake3_keyed64(k,words,d);
    for(int i=0;i<8;++i)for(int j=0;j<4;++j)digest[4*i+j]=uint8_t(d[i]>>(8*j));
}
__global__ void v4_jackpot(const uint32_t* mat,const uint8_t* keys,const uint8_t* bounds,uint8_t* result,uint8_t* msgs,int jobs){
    int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=jobs)return;
    uint8_t digest[32],msg[64];v4_fold_hash(mat+size_t(id)*256,keys+32*id,msg,digest);
    uint8_t* r=result+size_t(id)*33;r[0]=v4_wins(digest,bounds+32*id);
    for(int i=0;i<32;++i)r[i+1]=digest[i];for(int i=0;i<64;++i)msgs[size_t(id)*64+i]=msg[i];
}
static int v4_bench(const std::string& dir,bool cpu_only,const std::string& results_dir=""){
    std::ifstream f(dir+"/jobs.bin",std::ios::binary);uint8_t prefix[12];
    f.read(reinterpret_cast<char*>(prefix),12);
    if(!f||std::memcmp(prefix,"PRLV4B01",8))throw std::runtime_error("invalid official V4 job bundle");
    int jobs=int(le(prefix+8));if(jobs<1||jobs>4096)throw std::runtime_error("invalid job count");
    std::vector<uint8_t> rec(size_t(jobs)*V4REC);
    f.read(reinterpret_cast<char*>(rec.data()),rec.size());
    if(size_t(f.gcount())!=rec.size()||f.peek()!=EOF)throw std::runtime_error("invalid record length");
    std::vector<uint8_t> a(size_t(jobs)*16*V4K),b(a.size()),keys(size_t(jobs)*32),bounds(keys.size());
    std::vector<uint32_t> ref(size_t(jobs)*256);
    int admissible=0,accepted=0;
    for(int i=0;i<jobs;++i){
        const uint8_t* z=rec.data()+size_t(i)*V4REC;
        std::memcpy(a.data()+size_t(i)*16*V4K,z,16*V4K);
        std::memcpy(b.data()+size_t(i)*16*V4K,z+16*V4K,16*V4K);
        for(int j=0;j<256;++j)ref[size_t(i)*256+j]=le(z+32768+4*j);
        std::memcpy(keys.data()+32*i,z+33792,32);std::memcpy(bounds.data()+32*i,z+V4BOUND,32);
        admissible+=z[V4POLICY];accepted+=z[V4ACCEPT];
    }
    size_t cpu_bad=0,cpu_hash_bad=0;
    for(int i=0;i<jobs;++i){
        uint32_t mat[256];uint8_t msg[64],digest[32];const uint8_t* z=rec.data()+size_t(i)*V4REC;
        for(int r=0;r<16;++r)for(int c=0;c<16;++c){
            uint32_t x=dot(a.data()+size_t(i*16+r)*V4K,b.data()+size_t(i*16+c)*V4K,V4K);
            mat[r*16+c]=x;cpu_bad+=x!=ref[size_t(i)*256+r*16+c];
        }
        v4_fold_hash(mat,keys.data()+32*i,msg,digest);
        cpu_hash_bad+=std::memcmp(msg,z+33824,64)!=0||std::memcmp(digest,z+V4DIGEST,32)!=0;
    }
    std::printf("[V4_CPU_GATE] jobs=%d policy_admissible=%d official_accepted=%d cells_bad=%zu jackpot_bad=%zu %s\n",jobs,admissible,accepted,cpu_bad,cpu_hash_bad,(cpu_bad||cpu_hash_bad)?"FAIL":"PASS");
    if(cpu_bad||cpu_hash_bad||!accepted)return 4;
    if(cpu_only)return 0;
    int count=0,tested=0;ck(cudaGetDeviceCount(&count));bool fail=false;
    auto lut=toom_table14<64>();
    for(int dev=0;dev<count;++dev){
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
        bool native=prop.major==12&&prop.minor==0;
        if(!native&&!(prop.major==8&&prop.minor==9))continue;
        ++tested;ck(cudaSetDevice(dev));
        Buffer<uint8_t> da(a.size()),db(b.size()),dk(keys.size()),dt(bounds.size()),la(lut.size());
        Buffer<uint8_t> ad(native?1:a.size()*5),bd(native?1:b.size()*5),result(size_t(jobs)*33),msgs(size_t(jobs)*64);
        Buffer<Meta15> am(native?1:a.size()/32),bm(native?1:b.size()/32);
        Buffer<uint32_t> out(ref.size());
        ck(cudaMemcpy(da.p,a.data(),a.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(db.p,b.data(),b.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dk.p,keys.data(),keys.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(dt.p,bounds.data(),bounds.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(la.p,lut.data(),lut.size(),cudaMemcpyHostToDevice));
        auto launch=[&](){
            if(native)v4_batch_gemm<4,true><<<(jobs*2+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,out.p,jobs);
            else{
                encode15<5,1,16><<<(int(a.size())+127)/128,128>>>(da.p,la.p,ad.p,am.p,jobs*16,V4K);
                encode15<5,1,8><<<(int(b.size())+127)/128,128>>>(db.p,la.p,bd.p,bm.p,jobs*16,V4K);
                v4_batch_gemm<4,false><<<(jobs*2+3)/4,128>>>(da.p,db.p,ad.p,bd.p,am.p,bm.p,out.p,jobs);
            }
            v4_jackpot<<<(jobs+127)/128,128>>>(out.p,dk.p,dt.p,result.p,msgs.p,jobs);
            ck(cudaGetLastError());
        };
        launch();ck(cudaDeviceSynchronize());
        std::vector<uint32_t> got(ref.size());std::vector<uint8_t> gr(size_t(jobs)*33),gm(size_t(jobs)*64);
        ck(cudaMemcpy(got.data(),out.p,got.size()*4,cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(gr.data(),result.p,gr.size(),cudaMemcpyDeviceToHost));ck(cudaMemcpy(gm.data(),msgs.p,gm.size(),cudaMemcpyDeviceToHost));
        size_t bad=compare(got,ref,"OFFICIAL_V4",dev,V4K,16),hashbad=0,hitbad=0,hits=0,expected_accepted=0;
        for(int i=0;i<jobs;++i){
            const uint8_t* z=rec.data()+size_t(i)*V4REC;
            hashbad+=std::memcmp(gr.data()+size_t(i)*33+1,z+V4DIGEST,32)!=0||std::memcmp(gm.data()+size_t(i)*64,z+33824,64)!=0;
            bool h=gr[size_t(i)*33]!=0;hits+=h;hitbad+=h!=v4_wins(z+V4DIGEST,z+V4BOUND);
            expected_accepted+=h&&z[V4POLICY];
        }
        bool ok=!bad&&!hashbad&&!hitbad&&expected_accepted==size_t(accepted);
        std::printf("[V4_GPU_GATE] device=%d name=%s backend=%s cells_bad=%zu jackpot_bad=%zu hit_bad=%zu gpu_hits=%zu expected_official_accepted=%zu %s\n",dev,prop.name,native?"NATIVE_FP8":"TOOM64_SLAB",bad,hashbad,hitbad,hits,expected_accepted,ok?"PASS":"FAIL");
        if(!ok){fail=true;continue;}
        std::string path=(results_dir.empty()?dir:results_dir)+"/gpu-"+std::to_string(dev)+".bin";
        std::ofstream g(path,std::ios::binary);g.write(reinterpret_cast<const char*>(gr.data()),gr.size());g.close();
        if(!g)throw std::runtime_error("cannot write "+path);
        for(int i=0;i<4;++i)launch();ck(cudaDeviceSynchronize());
        Timer timer;auto timed=[&](int reps){
            ck(cudaEventRecord(timer.a));for(int i=0;i<reps;++i)launch();ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
            float ms=0;ck(cudaEventElapsedTime(&ms,timer.a,timer.b));return ms/reps;
        };
        float cal=timed(4);int reps=std::max(4,std::min(1000,int(150.0f/std::max(cal,0.0001f))));
        float ts[3]={timed(reps),timed(reps),timed(reps)};std::sort(ts,ts+3);
        double rate=double(jobs)*1000.0/ts[1];
        std::printf("[V4_GPU_BENCH] device=%d name=%s backend=%s jobs=%d median_ms=%.6f candidate_tiles_s=%.3f TMAC_s=%.6f scope=preloaded_independent_jobs_encode_gemm_jackpot_only result=%s\n",
            dev,prop.name,native?"NATIVE_FP8":"TOOM64_SLAB",jobs,ts[1],rate,rate*256*V4K/1e12,path.c_str());
    }
    if(!tested)throw std::runtime_error("no SM89/SM120 GPU");
    return fail?3:0;
}
