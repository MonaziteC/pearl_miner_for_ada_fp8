struct ScanBuffers25{
    Buffer<uint8_t> da,db,ad,bd;
    Buffer<Meta15> am,bm;Buffer<uint32_t> dk,dt,count,hits,dig;
    Buffer<uint64_t> p64;Timer timer,split_timer;
    std::unique_ptr<Buffer<uint32_t>> pa41,pb41;
    Buffer<uint32_t> fallback41{1};
    void ensure41(size_t a,size_t b){if(!pa41)pa41=std::make_unique<Buffer<uint32_t>>(a/32*29);if(!pb41)pb41=std::make_unique<Buffer<uint32_t>>(b/32*29);}
    std::vector<uint8_t> last_b;std::shared_ptr<Buffer<uint8_t>> last_b27;std::string packed_mode;
    ScanBuffers25(size_t a,size_t b,int tiles,bool sm120,int m,int n,int k):
      da(a),db(b),ad(sm120?a:1),bd(sm120?b:1),am(1),bm(1),
      dk(8),dt(8),count(1),hits(tiles),dig(size_t(tiles)*8),p64(256){}
};
static void pack41(const uint8_t* src,uint32_t* dst,size_t bytes){int groups=int(bytes/32);scan_launch32(scan_ref32("prepack41"),(groups*8+255)/256,256,src,dst,groups);ck(cudaGetLastError());}
int production_scan21(const std::string& dir,bool cpu,const std::string& results,int selected,const std::string& mode,const ResidentJob27* job){
    auto params=read(dir+"/params.bin",84);
    if(std::memcmp(params.data(),"PRLSCN01",8))throw std::runtime_error("bad production bundle");
    int m=int(le(params.data()+8)),n=int(le(params.data()+12)),k=int(le(params.data()+16));
    if(m!=1600||(n!=2560&&n!=10240)||k!=4096)throw std::runtime_error("unexpected production shape");
    int tiles=(m/16)*(n/32),mac_blocks=(m/160)*(n/256);
    bool live=job!=nullptr;
    bool calibration=mode=="AUTO";
    std::vector<uint8_t> a,b;
    size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    if(!live||calibration){a=read(dir+"/a.bin",asize);b=read(dir+"/b.bin",bsize);}
    if(live&&(!job->a||!job->b))throw std::runtime_error("resident job missing operand");
    std::ifstream sf(dir+"/samples.bin",std::ios::binary|std::ios::ate);auto sz=sf.tellg();if(sz!=72&&sz!=576)throw std::runtime_error("bad sample length");sf.close();
    int ns=int(sz)/36;auto samples=read(dir+"/samples.bin",size_t(ns)*36);
    bool deferred=selected>=0&&mode!="AUTO"&&ns==2&&std::ifstream(dir+"/deferred26.flag").good();
    for(auto* v:{&a,&b})for(uint8_t x:*v)if((x&127)==127)throw std::runtime_error("nonfinite FP8");
    uint32_t key[8],bound[8];for(int i=0;i<8;++i){key[i]=le(params.data()+20+4*i);bound[i]=le(params.data()+52+4*i);}
    auto reference=[&](uint32_t id,uint32_t* d){
        int r=int(id/(n/32))*16,c=int(id%(n/32))*32;uint32_t msg[16]={};
        for(int i=0;i<16;++i)for(int j=0;j<32;++j)msg[i]=scan_fold21(msg[i],dot(a.data()+size_t(r+i)*k,b.data()+size_t(c+j)*k,k));
        blake3_keyed64(key,msg,d);
    };
    int bad=0;int cpu_samples=(selected>=0&&mode!="AUTO")?0:ns;for(int i=0;i<cpu_samples;++i){auto z=samples.data()+36*i;uint32_t d[8];reference(le(z),d);for(int j=0;j<8;++j)bad+=d[j]!=le(z+4+4*j);}
    std::printf("[SCAN_CPU_GATE] M=%d N=%d K=%d tiles=%d samples=%d word_bad=%d %s\n",m,n,k,tiles,cpu_samples,bad,cpu_samples?(bad?"FAIL":"PASS"):"SKIP_REDUNDANT_CPU_GPU_GATE_RETAINED");
    if(bad)return 4;
    if(cpu)return cpu_gate32(a,b,m,n,k)&&weight_gate28<64>(toom_table14<64>())?0:4;
    if(calibration){
        std::printf("[V41_RELEASE] exact_fallbacks=2 native_grid_candidates=3 legacy_cuda_objects=0 direct_h_crt3=1\n");
        std::printf("[V42_RELEASE] adaptive_cta_layouts=3 arithmetic=V41_exact_h_crt3 prepack=resident exact_digest_gate=all_tiles auto_select=1\n");
        std::printf("[V44_RELEASE] baseline=SCAN32_4x2_CHUNK2 candidates=onehit;mad_wide;onehit_mad all_tile_digest=1 auto_select=1\n");
        std::printf("[V45_RELEASE] baseline=SCAN32_4x2_CHUNK2 candidates=split32;split32_onehit radix=4096 exact_int32_bounds=1 all_tile_digest=1 auto_select=1\n");
        std::printf("[V46_RELEASE] baseline=SCAN32_4x2_CHUNK2_ONEHIT_MAD candidates=residue;residue_redux;redux exact_digest_gate=all_tiles auto_select=1\n");
        std::printf("[V47_RELEASE] focus=register_pressure_and_shared_footprint candidates=4x2_residue_single;4x2_onehitmad_single;2x2_residue_single;2x2_onehitmad_single all_tile_digest=1 auto_select=1\n");
        std::printf("[V48_RELEASE] paired_output=retained resource_ablation=metadata;raw_cache;lut_cache schedule_control=serial_full all_tile_digest=1 auto_select=1\n");
        std::printf("[V49_RELEASE] arithmetic=MODE16_replay46 schedule=single_output resource_ablation=compact_meta;raw_cache;lut_cache same_schedule=1 all_tile_digest=1 auto_select=1\n");
        std::printf("[V50_RELEASE] arithmetic=paired_MODE18_split32_replay46;paired_MODE19_dual_MAD_replay46 schedule_sweep=default;2;4;8_cuda_streams all_tile_digest=1 auto_select=1\n");
    }
    int dc=0,tested=0;ck(cudaGetDeviceCount(&dc));bool fail=false;bool single=selected>=0&&mode!="AUTO";
    std::vector<uint32_t> cross;
    static const auto pk64=v4_pack18(toom_table14<64>());
    for(int dev=0;dev<dc;++dev){
        if(selected>=0&&dev!=selected)continue;
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
        bool native=prop.major==12&&prop.minor==0;
        if(!native&&!(prop.major==8&&prop.minor==9))continue;
        if(!native&&calibration&&(!cpu_gate32(a,b,m,n,k)||!weight_gate28<64>(toom_table14<64>())))return 4;
        ++tested;ck(cudaSetDevice(dev));
        static std::unique_ptr<ScanBuffers25> resident;
        std::unique_ptr<ScanBuffers25> transient;
        bool fresh=selected<0||!resident;
        if(selected<0)transient=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native,m,n,k);
        else if(!resident)resident=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native,m,n,k);
        auto& z=selected<0?*transient:*resident;
        auto &da=z.da,&db=z.db,&ad=z.ad,&bd=z.bd;
        auto &am=z.am,&bm=z.bm;auto &dk=z.dk,&dt=z.dt,&count=z.count,&hits=z.hits,&dig=z.dig;
        auto &p64=z.p64;
        bool same_b=selected>=0&&(live?z.last_b27==job->b:z.last_b==b);
        bool reuse_b=single&&same_b&&z.packed_mode==mode;
        if(fresh)ck(cudaMemcpy(p64.p,pk64.data(),pk64.size()*8,cudaMemcpyHostToDevice));
        if(live){
            ck(cudaMemcpyAsync(da.p,job->a->p,asize,cudaMemcpyDeviceToDevice));
            if(!same_b){ck(cudaMemcpyAsync(db.p,job->b->p,bsize,cudaMemcpyDeviceToDevice));z.last_b27=job->b;z.packed_mode.clear();}
        }else{
            ck(cudaMemcpy(da.p,a.data(),asize,cudaMemcpyHostToDevice));
            if(!same_b){ck(cudaMemcpy(db.p,b.data(),bsize,cudaMemcpyHostToDevice));z.last_b=b;z.packed_mode.clear();}
        }
        ck(cudaMemcpy(dk.p,key,32,cudaMemcpyHostToDevice));ck(cudaMemcpy(dt.p,bound,32,cudaMemcpyHostToDevice));
        std::printf("[GPU_CACHE27] device=%d resident=%d reused_B_upload=%d reused_B_pack=%d device_inputs=%d\n",dev,int(!fresh),int(same_b),int(reuse_b),int(live));
        std::vector<uint32_t> got(size_t(tiles)*8),bestdig,besthits;
        float best=1e30f;const char* bestname="";
        auto &timer=z.timer,&split_timer=z.split_timer;
        auto measure=[&](auto&& f){
            f();ck(cudaDeviceSynchronize());
            float times[3];
            for(int i=0;i<3;++i){ck(cudaEventRecord(timer.a));f();ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));ck(cudaEventElapsedTime(times+i,timer.a,timer.b));}
            std::sort(times,times+3);return times[1];
        };

        auto eligible=[&](const char* name,auto fn,int threads){
            if(single&&mode!=name)return false;
            cudaFuncAttributes at{};int occ=0;
            cudaError_t err=cudaFuncGetAttributes(&at,fn);
            if(err==cudaSuccess&&threads<=at.maxThreadsPerBlock)
                err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,fn,threads,0);
            if(err!=cudaSuccess||threads>at.maxThreadsPerBlock||occ<1){
                std::printf("[SCAN_SKIP24] device=%d backend=%s threads=%d max_threads=%d regs=%d shared=%zu local=%zu active_cta=%d reason=%s\n",dev,name,threads,at.maxThreadsPerBlock,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,occ,err==cudaSuccess?"resource_limit":cudaGetErrorString(err));
                cudaGetLastError();if(single)fail=true;return false;
            }
            std::printf("[SCAN_RESOURCE24] device=%d backend=%s threads=%d regs=%d shared=%zu local=%zu active_cta=%d\n",dev,name,threads,at.numRegs,at.sharedSizeBytes,at.localSizeBytes,occ);
            return true;
        };
        auto test=[&](const char* name,auto&& prep,auto&& scan,bool fused=false){
            if(single&&mode!=name)return;
            const std::string candidate_name(name);
            bool scan32_candidate=candidate_name=="SCAN32_4x2_CHUNK2_ONEHIT"||candidate_name=="SCAN32_4x2_CHUNK2_MAD"||candidate_name=="SCAN32_4x2_CHUNK2_ONEHIT_MAD"||candidate_name=="SCAN32_4x2_CHUNK2_SPLIT32"||candidate_name=="SCAN32_4x2_CHUNK2_SPLIT32_ONEHIT"||candidate_name=="SCAN32_4x2_CHUNK2_RESIDUE"||candidate_name=="SCAN32_4x2_CHUNK2_RESIDUE_REDUX"||candidate_name=="SCAN32_4x2_CHUNK2_REDUX"||candidate_name=="SCAN32_4x2_CHUNK2_RESIDUE_SINGLE"||candidate_name=="SCAN32_4x2_CHUNK2_ONEHITMAD_SINGLE"||candidate_name=="SCAN32_2x2_CHUNK2_RESIDUE_SINGLE"||candidate_name=="SCAN32_2x2_CHUNK2_ONEHITMAD_SINGLE"||candidate_name.rfind("SCAN32_4x2_V48_",0)==0||candidate_name.rfind("SCAN32_4x2_V49_",0)==0||candidate_name=="SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR"||candidate_name=="SCAN32_4x2_V50_DUAL_MAD_RESIDUE_PAIR";
            bool experimental=scan32_candidate||candidate_name.rfind("SCAN39_",0)==0||candidate_name.rfind("SCAN40_",0)==0||candidate_name.rfind("SCAN41_",0)==0||candidate_name.rfind("SCAN42_",0)==0;
            try{
            auto run=[&](bool validation){ck(cudaMemsetAsync(count.p,0,4));scan(validation?dig.p:nullptr);ck(cudaGetLastError());};
            ck(cudaMemsetAsync(dig.p,0xff,size_t(tiles)*8*sizeof(uint32_t)));
            ck(cudaEventRecord(timer.a));prep();ck(cudaEventRecord(split_timer.a));run(true);ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));
            float once=0,once_pack=0,once_scan=0;
            ck(cudaEventElapsedTime(&once,timer.a,timer.b));ck(cudaEventElapsedTime(&once_pack,timer.a,split_timer.a));ck(cudaEventElapsedTime(&once_scan,split_timer.a,timer.b));
            ck(cudaMemcpy(got.data(),dig.p,got.size()*4,cudaMemcpyDeviceToHost));
            uint32_t c=0;ck(cudaMemcpy(&c,count.p,4,cudaMemcpyDeviceToHost));
            if(c>uint32_t(tiles))throw std::runtime_error("hit overflow");
            std::vector<uint32_t> hh(c);if(c)ck(cudaMemcpy(hh.data(),hits.p,4*c,cudaMemcpyDeviceToHost));
            std::vector<uint32_t> expected;
            int errors=0;
            for(int i=0;i<ns;++i){auto z=samples.data()+36*i;auto id=le(z);if(id>=uint32_t(tiles))throw std::runtime_error("bad sample id");if(!deferred)for(int j=0;j<8;++j)errors+=got[size_t(id)*8+j]!=le(z+4+4*j);}
            for(int id=0;id<tiles;++id){bool ok=true;for(int j=7;j>=0;--j){auto v=got[size_t(id)*8+j];if(v>bound[j]){ok=false;break;}if(v<bound[j])break;}if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));}
            std::sort(hh.begin(),hh.end());std::sort(expected.begin(),expected.end());
            if(hh!=expected)++errors;
            if(!bestdig.empty()&&got!=bestdig)++errors;
            if(!cross.empty()&&got!=cross)++errors;
            std::printf("[SCAN_GATE] device=%d backend=%s digest_samples=%d deferred_samples=%d all_tiles=%d hits=%u mismatch=%d %s\n",dev,name,deferred?0:ns,deferred?ns:0,tiles,c,errors,errors?"FAIL":"PASS");
            if(std::string(name).rfind("SCAN41_",0)==0||std::string(name).rfind("SCAN42_",0)==0){
                uint32_t fb=0;ck(cudaMemcpy(&fb,z.fallback41.p,4,cudaMemcpyDeviceToHost));
                const char* tag=std::string(name).rfind("SCAN42_",0)==0?"NATIVE42":"NATIVE41";
                std::printf("[%s_FALLBACK] backend=%s groups=%u total_groups=%llu conditional_model=F13_K16\n",tag,name,fb,(unsigned long long)m*n*(k/32));
            }
            if(experimental&&!bestdig.empty()){
                unsigned mismatch_tiles=0,mismatch_words=0;
                for(int id=0;id<tiles;++id){
                    unsigned badwords=0;for(int j=0;j<8;++j)badwords+=got[size_t(id)*8+j]!=bestdig[size_t(id)*8+j];
                    mismatch_tiles+=badwords!=0;mismatch_words+=badwords;
                }
                const char* tag=scan32_candidate?"SCAN32_CANDIDATE_DIGEST":(std::string(name).rfind("SCAN42_",0)==0?"NATIVE42":"NATIVE41");
                std::printf("[%s] backend=%s checked_tiles=%d bad_tiles=%u bad_words=%u\n",tag,name,tiles,mismatch_tiles,mismatch_words);
            }
            if(experimental&&(errors||(calibration&&bestdig.empty()))){
                float gp=measure([&](){run(true);});
                const char* tag=scan32_candidate?"SCAN32_CANDIDATE_DIAGNOSTIC":"NATIVE41_DIAGNOSTIC";
                std::printf("[%s] device=%d backend=%s scan_ms=%.6f raw_TMAC_s=%.6f digest_errors=%d eligible=0 NOT_MINING\n",tag,dev,name,gp,double(m)*n*k/(gp*1e9),errors);
                if(single)fail=true;return;
            }
            if(errors){fail=true;return;}
            float ep=fused?0:once_pack,gp=once_scan,full=once;
            if(!single){ep=fused?0.0f:measure(prep);gp=measure([&](){run(true);});full=measure([&](){prep();run(true);});run(false);ck(cudaDeviceSynchronize());}
            std::printf("[SCAN_FRESH24] device=%d backend=%s pack_ms=%.6f scan_digest_ms=%.6f full_ms=%.6f\n",dev,name,once_pack,once_scan,once);
            // Re-read production-mode hits to ensure digest-disabled scan has same decisions.
            uint32_t c2=0;ck(cudaMemcpy(&c2,count.p,4,cudaMemcpyDeviceToHost));
            if(c2!=c){if(!single&&experimental&&!bestdig.empty()){std::printf("[SCAN31_REJECT] backend=%s reason=hit_count\n",name);return;}fail=true;return;}
            std::vector<uint32_t> hh2(c2);if(c2)ck(cudaMemcpy(hh2.data(),hits.p,4*c2,cudaMemcpyDeviceToHost));std::sort(hh2.begin(),hh2.end());
            if(hh2!=hh){if(!single&&experimental&&!bestdig.empty()){std::printf("[SCAN31_REJECT] backend=%s reason=hit_set\n",name);return;}fail=true;return;}
            std::printf("[SCAN_STAGE] device=%d backend=%s M=%d N=%d K=%d pack_ms=%.6f scan_ms=%.6f full_ms=%.6f scan_TMAC_s=%.6f full_TMAC_s=%.6f tiles_s=%.3f fused=%d\n",dev,name,m,n,k,ep,gp,full,gp>0?double(m)*n*k/(gp*1e9):0.0,double(m)*n*k/(full*1e9),1000.0*tiles/full,int(fused));
            if(full<best){best=full;bestname=name;bestdig=got;besthits=hh;}
            }catch(const std::runtime_error& ex){
                std::string why=ex.what();
                if(why.find("too many resources requested for launch")==std::string::npos)throw;
                cudaGetLastError();ck(cudaDeviceSynchronize());
                std::printf("[SCAN_SKIP24] device=%d backend=%s reason=launch_resource_limit\n",dev,name);
                if(single||native)fail=true;
            }
        };
        if(native){
            test("F780_NATIVE", [&](){ck(cudaError_t(pm_f780_pack(da.p,ad.p,m,k,0,nullptr)));if(!reuse_b)ck(cudaError_t(pm_f780_pack(db.p,bd.p,n,k,1,nullptr)));},
              [&](uint32_t* d){ck(cudaError_t(pm_f780_launch(ad.p,bd.p,m,n,k,dk.p,dt.p,count.p,hits.p,tiles,d,0,nullptr,nullptr)));});
        }else{
            if(eligible("SCAN32_4x2_CHUNK2_PRED",scan_ref32("ada_scan32<4,2,5,false>"),256))test("SCAN32_4x2_CHUNK2_PRED",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,5,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2",scan_ref32("ada_scan32<4,2,4,false>"),256))test("SCAN32_4x2_CHUNK2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,4,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);

            if(eligible("SCAN32_4x2_CHUNK2_ONEHIT",scan_ref32("ada_scan32<4,2,8,false>"),256))
                test("SCAN32_4x2_CHUNK2_ONEHIT",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,8,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_MAD",scan_ref32("ada_scan32<4,2,9,false>"),256))
                test("SCAN32_4x2_CHUNK2_MAD",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,9,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_ONEHIT_MAD",scan_ref32("ada_scan32<4,2,10,false>"),256))
                test("SCAN32_4x2_CHUNK2_ONEHIT_MAD",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,10,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_RESIDUE",scan_ref32("ada_scan32<4,2,13,false>"),256))
                test("SCAN32_4x2_CHUNK2_RESIDUE",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,13,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_RESIDUE_REDUX",scan_ref32("ada_scan32<4,2,14,false>"),256))
                test("SCAN32_4x2_CHUNK2_RESIDUE_REDUX",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,14,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_REDUX",scan_ref32("ada_scan32<4,2,15,false>"),256))
                test("SCAN32_4x2_CHUNK2_REDUX",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,15,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_RESIDUE_SINGLE",scan_ref32("ada_scan32<4,2,16,false>"),256))
                test("SCAN32_4x2_CHUNK2_RESIDUE_SINGLE",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,16,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_ONEHITMAD_SINGLE",scan_ref32("ada_scan32<4,2,17,false>"),256))
                test("SCAN32_4x2_CHUNK2_ONEHITMAD_SINGLE",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,17,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_2x2_CHUNK2_RESIDUE_SINGLE",scan_ref32("ada_scan32<2,2,16,false>"),128))
                test("SCAN32_2x2_CHUNK2_RESIDUE_SINGLE",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<2,2,16,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_2x2_CHUNK2_ONEHITMAD_SINGLE",scan_ref32("ada_scan32<2,2,17,false>"),128))
                test("SCAN32_2x2_CHUNK2_ONEHITMAD_SINGLE",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<2,2,17,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            // V48: keep MODE13's paired-output arithmetic path and vary one resource axis at a time.
            if(eligible("SCAN32_4x2_V48_META_ONLY",scan_ref32("ada_scan32<4,2,13,false,7>"),256))
                test("SCAN32_4x2_V48_META_ONLY",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,13,false,7>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V48_RAW_BYPASS",scan_ref32("ada_scan32<4,2,13,false,4>"),256))
                test("SCAN32_4x2_V48_RAW_BYPASS",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,13,false,4>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V48_LUT_GLOBAL",scan_ref32("ada_scan32<4,2,13,false,2>"),256))
                test("SCAN32_4x2_V48_LUT_GLOBAL",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,13,false,2>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V48_RAW_LUT_GLOBAL",scan_ref32("ada_scan32<4,2,13,false,0>"),256))
                test("SCAN32_4x2_V48_RAW_LUT_GLOBAL",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,13,false,0>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V48_META_RAW_BYPASS",scan_ref32("ada_scan32<4,2,13,false,5>"),256))
                test("SCAN32_4x2_V48_META_RAW_BYPASS",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,13,false,5>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V48_META_LUT_GLOBAL",scan_ref32("ada_scan32<4,2,13,false,3>"),256))
                test("SCAN32_4x2_V48_META_LUT_GLOBAL",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,13,false,3>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V48_ALL_RESOURCE_PAIR",scan_ref32("ada_scan32<4,2,13,false,1>"),256))
                test("SCAN32_4x2_V48_ALL_RESOURCE_PAIR",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,13,false,1>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            // Same V46 resources and arithmetic, but force V47's single-output schedule.
            if(eligible("SCAN32_4x2_V48_SERIAL_FULL",scan_ref32("ada_scan32<4,2,16,false,6>"),256))
                test("SCAN32_4x2_V48_SERIAL_FULL",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,16,false,6>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            // V49: same MODE16 arithmetic and single-output schedule; nested 2x2 raw/LUT ablation.
            if(eligible("SCAN32_4x2_V49_SERIAL_META_ONLY",scan_ref32("ada_scan32<4,2,16,false,7>"),256))
                test("SCAN32_4x2_V49_SERIAL_META_ONLY",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,16,false,7>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V49_SERIAL_META_RAW_CACHED_LUT_GLOBAL",scan_ref32("ada_scan32<4,2,16,false,3>"),256))
                test("SCAN32_4x2_V49_SERIAL_META_RAW_CACHED_LUT_GLOBAL",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,16,false,3>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V49_SERIAL_META_RAW_BYPASS_SHARED_LUT",scan_ref32("ada_scan32<4,2,16,false,5>"),256))
                test("SCAN32_4x2_V49_SERIAL_META_RAW_BYPASS_SHARED_LUT",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,16,false,5>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V49_SERIAL_META_RAW_BYPASS_GLOBAL_LUT",scan_ref32("ada_scan32<4,2,16,false,1>"),256))
                test("SCAN32_4x2_V49_SERIAL_META_RAW_BYPASS_GLOBAL_LUT",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,16,false,1>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            // V50: paired-output schedule held constant; vary only exact Toom accumulation strategy.
            if(eligible("SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR",scan_ref32("ada_scan32<4,2,18,false,6>"),256))
                test("SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,18,false,6>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_V50_DUAL_MAD_RESIDUE_PAIR",scan_ref32("ada_scan32<4,2,19,false,6>"),256))
                test("SCAN32_4x2_V50_DUAL_MAD_RESIDUE_PAIR",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,19,false,6>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);

            if(eligible("SCAN32_4x2_CHUNK2_SPLIT32",scan_ref32("ada_scan32<4,2,11,false>"),256))
                test("SCAN32_4x2_CHUNK2_SPLIT32",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,11,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_SPLIT32_ONEHIT",scan_ref32("ada_scan32<4,2,12,false>"),256))
                test("SCAN32_4x2_CHUNK2_SPLIT32_ONEHIT",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,12,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);

            if(eligible("SCAN39_FP8_GRID253",scan_ref32("ada_scan39_grid<4,2,0>"),256))test("SCAN39_FP8_GRID253",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan39_grid<4,2,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            // V40 tests a 128x32 CTA tile: double reuse of the much larger B operand across row warps while preserving the exact V39 FP8/correction math.
            if(eligible("SCAN40_FP8_GRID253_8x1",scan_ref32("ada_scan39_grid<8,1,0>"),256))test("SCAN40_FP8_GRID253_8x1",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan39_grid<8,1,0>"),((m+127)/128)*(n/32),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN41_FP8_H_CRT3_PREPACK",scan_ref32("ada_scan41_h<4,2>"),256)){
                z.ensure41(asize,bsize);
                test("SCAN41_FP8_H_CRT3_PREPACK",[&](){pack41(da.p,z.pa41->p,asize);if(!reuse_b)pack41(db.p,z.pb41->p,bsize);},
                  [&](uint32_t* d){ck(cudaMemsetAsync(z.fallback41.p,0,4));scan_launch32(scan_ref32("ada_scan41_h<4,2>"),(m/64)*(n/64),256,da.p,db.p,z.pa41->p,z.pb41->p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.fallback41.p);ck(cudaGetLastError());});
            }
            // V42: same V41 FP8+CRT3 arithmetic, smaller CTA shapes. The all-tile digest gate
            // rejects any layout that changes a single output; AUTO keeps the fastest valid layout.
            auto prep42=[&](){z.ensure41(asize,bsize);pack41(da.p,z.pa41->p,asize);if(!reuse_b)pack41(db.p,z.pb41->p,bsize);};
            if(eligible("SCAN42_FP8_H_CRT3_PREPACK_4x1",scan_ref32("ada_scan42_h<4,1>"),128))
                test("SCAN42_FP8_H_CRT3_PREPACK_4x1",prep42,[&](uint32_t* d){ck(cudaMemsetAsync(z.fallback41.p,0,4));scan_launch32(scan_ref32("ada_scan42_h<4,1>"),(m/64)*(n/32),128,da.p,db.p,z.pa41->p,z.pb41->p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.fallback41.p);ck(cudaGetLastError());});
            if(eligible("SCAN42_FP8_H_CRT3_PREPACK_2x2",scan_ref32("ada_scan42_h<2,2>"),128))
                test("SCAN42_FP8_H_CRT3_PREPACK_2x2",prep42,[&](uint32_t* d){ck(cudaMemsetAsync(z.fallback41.p,0,4));scan_launch32(scan_ref32("ada_scan42_h<2,2>"),(m/32)*(n/64),128,da.p,db.p,z.pa41->p,z.pb41->p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.fallback41.p);ck(cudaGetLastError());});
            if(eligible("SCAN42_FP8_H_CRT3_PREPACK_2x1",scan_ref32("ada_scan42_h<2,1>"),64))
                test("SCAN42_FP8_H_CRT3_PREPACK_2x1",prep42,[&](uint32_t* d){ck(cudaMemsetAsync(z.fallback41.p,0,4));scan_launch32(scan_ref32("ada_scan42_h<2,1>"),(m/32)*(n/32),64,da.p,db.p,z.pa41->p,z.pb41->p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.fallback41.p);ck(cudaGetLastError());});
            if(single&&eligible("SCAN39_FP8_GRID257",scan_ref32("ada_scan39_grid<4,2,1>"),256))test("SCAN39_FP8_GRID257",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan39_grid<4,2,1>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(single&&eligible("SCAN39_FP8_GRID255",scan_ref32("ada_scan39_grid<4,2,2>"),256))test("SCAN39_FP8_GRID255",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan39_grid<4,2,2>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(single&&eligible("SCAN39_FP8_GRID253_4x1",scan_ref32("ada_scan39_grid<4,1,0>"),128))test("SCAN39_FP8_GRID253_4x1",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan39_grid<4,1,0>"),(m/64)*(n/32),128,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);

        }
        if(bestdig.empty()){fail=true;continue;}
        if(single)z.packed_mode=mode;else z.packed_mode.clear();
        if(selected>=0){std::ofstream stats(results+"/worker-stats.txt");stats.precision(10);stats<<bestname<<" "<<best<<"\n";if(!stats)throw std::runtime_error("write worker stats failed");}
        if(cross.empty())cross=bestdig;
        std::string file=results+"/gpu-"+std::to_string(dev)+".bin";std::ofstream o(file,std::ios::binary);
        auto put=[&](uint32_t v){char q[4];for(int j=0;j<4;++j)q[j]=char(v>>(8*j));o.write(q,4);};
        for(uint32_t v:besthits){uint32_t id=(v>>16)*(n/32)+(v&65535u);put(id);for(int i=0;i<8;++i)put(bestdig[size_t(id)*8+i]);}
        o.close();if(!o)throw std::runtime_error("write hits failed");
        if(deferred){
            std::ofstream sampleout(results+"/gpu-samples.bin",std::ios::binary);
            auto wr=[&](uint32_t v){char b[4];for(int j=0;j<4;++j)b[j]=char(v>>(8*j));sampleout.write(b,4);};
            for(int i=0;i<ns;++i){auto id=le(samples.data()+36*i);wr(id);for(int j=0;j<8;++j)wr(bestdig[size_t(id)*8+j]);}
            sampleout.close();if(!sampleout)throw std::runtime_error("sample write failed");
            if(live){
                std::ofstream strips(results+"/gpu-strips.bin",std::ios::binary);
                std::vector<uint8_t> tmp(size_t(32)*k);
                for(int i=0;i<ns;++i){
                    auto id=le(samples.data()+36*i);int tr=id/(n/32),tc=id%(n/32);
                    ck(cudaMemcpy(tmp.data(),job->a->p+size_t(tr)*16*k,size_t(16)*k,cudaMemcpyDeviceToHost));
                    strips.write(reinterpret_cast<char*>(tmp.data()),size_t(16)*k);
                    ck(cudaMemcpy(tmp.data(),job->b->p+size_t(tc)*32*k,size_t(32)*k,cudaMemcpyDeviceToHost));
                    strips.write(reinterpret_cast<char*>(tmp.data()),size_t(32)*k);
                }
                strips.close();if(!strips)throw std::runtime_error("sample strips write failed");
            }
        }
        std::printf("[SCAN_BEST] device=%d name=%s backend=%s full_ms=%.6f full_TMAC_s=%.6f hits=%zu scope=preloaded_shared_job_pack_and_scan result=%s\n",dev,prop.name,bestname,best,double(m)*n*k/(best*1e9),besthits.size(),file.c_str());
    }
    if(tested==2&&!fail)std::printf("[SCAN_CROSS] all_tile_digests=%d PASS\n",tiles);
    return fail||!tested?3:0;
}


// Queue independent jobs with separate output buffers. The same default
// stream orders reused scratch encoding and kernels, without a host wait
// between jobs. Input ownership remains alive until the final fence.
struct Params28{uint32_t key[8],bound[8];};
__global__ void params28(Params28 x,uint32_t* key,uint32_t* bound,uint32_t* count){
    int i=threadIdx.x;if(i<8){key[i]=x.key[i];bound[i]=x.bound[i];}if(!i)*count=0;
}
struct BatchSlot28{
    Buffer<uint32_t> key,bound,count,hits,dig;
    Timer time,split;
    std::vector<uint8_t> samples;
    std::string dir;Params28 params{};
    cudaStream_t stream=nullptr;bool owns_stream=false;
    BatchSlot28(int tiles):key(8),bound(8),count(1),hits(tiles),dig(size_t(tiles)*8){}
    ~BatchSlot28(){if(owns_stream&&stream)cudaStreamDestroy(stream);}
};
int queue_batch28(const std::vector<std::pair<unsigned,std::string>>& batch,const std::map<unsigned,ResidentJob27>& jobs,int dev,const std::string& mode){
    constexpr int m=1600,n=10240,k=4096,tiles=(m/16)*(n/32),mac_blocks=(m/160)*(n/256);
    constexpr size_t asize=size_t(m)*k,bsize=size_t(n)*k;
    if(batch.empty()||batch.size()>8||mode=="AUTO")throw std::runtime_error("bad queued batch");
    ck(cudaSetDevice(dev));cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
    bool native=prop.major==12;
    static std::unique_ptr<ScanBuffers25> cache;
    static std::vector<std::unique_ptr<BatchSlot28>> slots;
    if(!cache){
        cache=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native,m,n,k);
        auto p64=v4_pack18(toom_table14<64>());ck(cudaMemcpy(cache->p64.p,p64.data(),p64.size()*8,cudaMemcpyHostToDevice));
        for(int i=0;i<8;++i)slots.push_back(std::make_unique<BatchSlot28>(tiles));
    }
    auto& z=*cache;
    if(mode=="SCAN41_FP8_H_CRT3_PREPACK"||mode.rfind("SCAN42_FP8_H_CRT3_PREPACK_",0)==0)z.ensure41(asize,bsize);
    const bool sweep50=!native&&mode.rfind("SCAN32_",0)==0;
    const unsigned sweep_round=batch.front().first/8;
    const unsigned sweep_streams[6]={1,2,4,8,4,2};
    const unsigned stream_count=sweep50?sweep_streams[std::min<unsigned>(sweep_round,5)]:1;
    if(stream_count>1){
        for(unsigned i=0;i<stream_count;++i){
            auto& slot=*slots[i];
            if(!slot.owns_stream){ck(cudaStreamCreateWithFlags(&slot.stream,cudaStreamNonBlocking));slot.owns_stream=true;}
        }
    }
    const char* schedule=stream_count==1?"serial_default":stream_count==2?"cuda_streams_2":stream_count==4?"cuda_streams_4":"cuda_streams_8";
    std::printf("[SCHED50_BEGIN] device=%d first_seq=%u backend=%s policy=%s streams=%u jobs=%zu\n",dev,batch.front().first,mode.c_str(),schedule,stream_count,batch.size());
    auto started=std::chrono::steady_clock::now();
    // Read all metadata before enqueuing, so no filesystem or console work
    // occurs between kernel submissions.
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];slot.dir=batch[i].second;
        auto p=read(slot.dir+"/params.bin",84);slot.samples=read(slot.dir+"/samples.bin",72);
        if(std::memcmp(p.data(),"PRLSCN01",8)||le(p.data()+8)!=m||le(p.data()+12)!=n||le(p.data()+16)!=k||!std::ifstream(slot.dir+"/deferred26.flag").good())throw std::runtime_error("bad queued job metadata");
        for(int j=0;j<8;++j){slot.params.key[j]=le(p.data()+20+4*j);slot.params.bound[j]=le(p.data()+52+4*j);}
        for(int j=0;j<2;++j)if(le(slot.samples.data()+36*j)>=tiles)throw std::runtime_error("queued sample out of range");
    }
    Timer total;
    ck(cudaEventRecord(total.a));
    if(stream_count>1)for(unsigned i=0;i<stream_count;++i)ck(cudaStreamWaitEvent(slots[i]->stream,total.a,0));
    unsigned b_reuse=0;
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);if(!job.a||!job.b)throw std::runtime_error("missing resident operands");
        auto ap=job.a->p,bp=job.b->p;
        bool reuse_b=z.last_b27==job.b&&z.packed_mode==mode;b_reuse+=reuse_b;
        cudaStream_t stream=stream_count>1?slots[i%stream_count]->stream:nullptr;
        ck(cudaEventRecord(slot.time.a,stream));
        params28<<<1,32,0,stream>>>(slot.params,slot.key.p,slot.bound.p,slot.count.p);ck(cudaGetLastError());
        // Flat dispatch avoids MSVC C1061 after CUDA host-stub expansion.
        do {
        if(mode=="F780_NATIVE"){
            ck(cudaError_t(pm_f780_pack(ap,z.ad.p,m,k,0,nullptr)));
            if(!reuse_b)ck(cudaError_t(pm_f780_pack(bp,z.bd.p,n,k,1,nullptr)));
            ck(cudaEventRecord(slot.split.a,stream));
            ck(cudaError_t(pm_f780_launch(z.ad.p,z.bd.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,tiles,slot.dig.p,0,nullptr,nullptr)));
            break;
        }
        if(mode=="SCAN32_4x2_CHUNK2"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,4,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK2_PRED"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,5,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_4x2_CHUNK2_ONEHIT"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,8,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_4x2_CHUNK2_MAD"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,9,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_4x2_CHUNK2_ONEHIT_MAD"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,10,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_4x2_CHUNK2_RESIDUE"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,13,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_4x2_CHUNK2_RESIDUE_REDUX"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,14,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_4x2_CHUNK2_REDUX"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,15,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_4x2_CHUNK2_RESIDUE_SINGLE"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,16,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_4x2_CHUNK2_ONEHITMAD_SINGLE"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,17,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_2x2_CHUNK2_RESIDUE_SINGLE"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<2,2,16,false>"),(m/32)*(n/64),128,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
         if(mode=="SCAN32_2x2_CHUNK2_ONEHITMAD_SINGLE"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<2,2,17,false>"),(m/32)*(n/64),128,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V48_META_ONLY"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,13,false,7>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V48_RAW_BYPASS"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,13,false,4>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V48_LUT_GLOBAL"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,13,false,2>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V48_RAW_LUT_GLOBAL"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,13,false,0>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V48_META_RAW_BYPASS"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,13,false,5>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V48_META_LUT_GLOBAL"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,13,false,3>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V48_ALL_RESOURCE_PAIR"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,13,false,1>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V48_SERIAL_FULL"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,16,false,6>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V49_SERIAL_META_ONLY"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,16,false,7>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V49_SERIAL_META_RAW_CACHED_LUT_GLOBAL"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,16,false,3>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V49_SERIAL_META_RAW_BYPASS_SHARED_LUT"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,16,false,5>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V49_SERIAL_META_RAW_BYPASS_GLOBAL_LUT"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,16,false,1>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}

        if(mode=="SCAN32_4x2_V50_SPLIT32_RESIDUE_PAIR"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,18,false,6>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,tiles,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_V50_DUAL_MAD_RESIDUE_PAIR"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,19,false,6>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,tiles,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK2_SPLIT32"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,11,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK2_SPLIT32_ONEHIT"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan32<4,2,12,false>"),(m/64)*(n/64),256,stream,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN39_FP8_GRID253"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan39_grid<4,2,0>"),(m/64)*(n/64),256,stream,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN40_FP8_GRID253_8x1"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan39_grid<8,1,0>"),((m+127)/128)*(n/32),256,stream,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN41_FP8_H_CRT3_PREPACK"){
            pack41(ap,z.pa41->p,asize);if(!reuse_b)pack41(bp,z.pb41->p,bsize);
            ck(cudaEventRecord(slot.split.a,stream));
            scan_launch32_on(scan_ref32("ada_scan41_h<4,2>"),(m/64)*(n/64),256,stream,ap,bp,z.pa41->p,z.pb41->p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,(uint32_t*)nullptr);
            ck(cudaGetLastError());break;
        }
        if(mode=="SCAN42_FP8_H_CRT3_PREPACK_4x1"){
            pack41(ap,z.pa41->p,asize);if(!reuse_b)pack41(bp,z.pb41->p,bsize);
            ck(cudaEventRecord(slot.split.a,stream));
            scan_launch32_on(scan_ref32("ada_scan42_h<4,1>"),(m/64)*(n/32),128,stream,ap,bp,z.pa41->p,z.pb41->p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,(uint32_t*)nullptr);
            ck(cudaGetLastError());break;
        }
        if(mode=="SCAN42_FP8_H_CRT3_PREPACK_2x2"){
            pack41(ap,z.pa41->p,asize);if(!reuse_b)pack41(bp,z.pb41->p,bsize);
            ck(cudaEventRecord(slot.split.a,stream));
            scan_launch32_on(scan_ref32("ada_scan42_h<2,2>"),(m/32)*(n/64),128,stream,ap,bp,z.pa41->p,z.pb41->p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,(uint32_t*)nullptr);
            ck(cudaGetLastError());break;
        }
        if(mode=="SCAN42_FP8_H_CRT3_PREPACK_2x1"){
            pack41(ap,z.pa41->p,asize);if(!reuse_b)pack41(bp,z.pb41->p,bsize);
            ck(cudaEventRecord(slot.split.a,stream));
            scan_launch32_on(scan_ref32("ada_scan42_h<2,1>"),(m/32)*(n/32),64,stream,ap,bp,z.pa41->p,z.pb41->p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,(uint32_t*)nullptr);
            ck(cudaGetLastError());break;
        }
        if(mode=="SCAN39_FP8_GRID257"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan39_grid<4,2,1>"),(m/64)*(n/64),256,stream,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN39_FP8_GRID255"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan39_grid<4,2,2>"),(m/64)*(n/64),256,stream,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN39_FP8_GRID253_4x1"){ck(cudaEventRecord(slot.split.a,stream));scan_launch32_on(scan_ref32("ada_scan39_grid<4,1,0>"),(m/64)*(n/32),128,stream,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        throw std::runtime_error("unmapped calibrated backend: "+mode);
        } while(false);
        ck(cudaEventRecord(slot.time.b,stream));z.last_b27=job.b;z.packed_mode=mode;
    }
    if(stream_count>1)for(size_t i=0;i<batch.size();++i)ck(cudaStreamWaitEvent(nullptr,slots[i]->time.b,0));
    ck(cudaEventRecord(total.b));ck(cudaEventSynchronize(total.b));
    float total_ms=0;ck(cudaEventElapsedTime(&total_ms,total.a,total.b));
    auto submitted=std::chrono::steady_clock::now();
    std::vector<uint32_t> digest(size_t(tiles)*8);
    std::vector<uint8_t> strip(size_t(32)*k);
    double job_ms_sum=0.0;
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);
        float ms=0,scan=0,pack=0;ck(cudaEventElapsedTime(&ms,slot.time.a,slot.time.b));ck(cudaEventElapsedTime(&scan,slot.split.a,slot.time.b));ck(cudaEventElapsedTime(&pack,slot.time.a,slot.split.a));job_ms_sum+=ms;
        ck(cudaMemcpy(digest.data(),slot.dig.p,digest.size()*4,cudaMemcpyDeviceToHost));
        uint32_t cnt=0;ck(cudaMemcpy(&cnt,slot.count.p,4,cudaMemcpyDeviceToHost));if(cnt>tiles)throw std::runtime_error("queued hit overflow");
        std::vector<uint32_t> hits(cnt),expected;
        if(cnt)ck(cudaMemcpy(hits.data(),slot.hits.p,4*cnt,cudaMemcpyDeviceToHost));
        for(int id=0;id<tiles;++id){
            bool ok=true;for(int j=7;j>=0;--j){uint32_t x=digest[size_t(id)*8+j];if(x>slot.params.bound[j]){ok=false;break;}if(x<slot.params.bound[j])break;}
            if(ok)expected.push_back((uint32_t(id/(n/32))<<16)|uint32_t(id%(n/32)));
        }
        std::sort(hits.begin(),hits.end());std::sort(expected.begin(),expected.end());
        if(hits!=expected)throw std::runtime_error("queued digest/hit mismatch");
        auto write32=[](std::ofstream& f,uint32_t x){char b[4];for(int j=0;j<4;++j)b[j]=char(x>>(8*j));f.write(b,4);};
        std::ofstream o(slot.dir+"/gpu-"+std::to_string(dev)+".bin",std::ios::binary),sample(slot.dir+"/gpu-samples.bin",std::ios::binary),strips(slot.dir+"/gpu-strips.bin",std::ios::binary);
        for(uint32_t h:hits){uint32_t id=(h>>16)*(n/32)+(h&65535);write32(o,id);for(int j=0;j<8;++j)write32(o,digest[size_t(id)*8+j]);}
        for(int j=0;j<2;++j){
            uint32_t id=le(slot.samples.data()+36*j);write32(sample,id);for(int z=0;z<8;++z)write32(sample,digest[size_t(id)*8+z]);
            ck(cudaMemcpy(strip.data(),job.a->p+size_t(id/(n/32))*16*k,size_t(16)*k,cudaMemcpyDeviceToHost));strips.write(reinterpret_cast<char*>(strip.data()),16*k);
            ck(cudaMemcpy(strip.data(),job.b->p+size_t(id%(n/32))*32*k,size_t(32)*k,cudaMemcpyDeviceToHost));strips.write(reinterpret_cast<char*>(strip.data()),32*k);
        }
        o.close();sample.close();strips.close();if(!o||!sample||!strips)throw std::runtime_error("queued output write failed");
        std::ofstream stats(slot.dir+"/worker-stats.txt");stats.precision(10);stats<<mode<<" "<<ms<<"\n";stats.close();if(!stats)throw std::runtime_error("queued stats write failed");
        std::printf("[SCAN_QUEUE28] device=%d seq=%u backend=%s pack_ms=%.6f scan_ms=%.6f full_ms=%.6f full_TMAC_s=%.6f hits=%u all_digest_decisions=PASS deferred_samples=2\n",dev,batch[i].first,mode.c_str(),pack,scan,ms,double(m)*n*k/(ms*1e9),cnt);
    }
    double collect=std::chrono::duration<double>(std::chrono::steady_clock::now()-submitted).count();
    double wall=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::printf("[QUEUE_BATCH28] device=%d jobs=%zu B_pack_reuse=%u gpu_span_ms=%.6f collect_s=%.6f wall_s=%.6f\n",dev,batch.size(),b_reuse,total_ms,collect,wall);
    if(sweep50){
        struct SchedAgg50{unsigned batches=0,jobs=0;double gpu_ms=0.0,job_ms=0.0,wall_s=0.0;};
        static SchedAgg50 agg[4]{};
        const unsigned si=stream_count==1?0:stream_count==2?1:stream_count==4?2:3;
        ++agg[si].batches;agg[si].jobs+=unsigned(batch.size());agg[si].gpu_ms+=total_ms;agg[si].job_ms+=job_ms_sum;agg[si].wall_s+=wall;
        std::printf("[SCHED50] device=%d first_seq=%u policy=%s streams=%u jobs=%zu gpu_span_ms=%.6f job_ms_sum=%.6f overlap_ratio=%.4f jobs_per_s=%.3f host_wall_s=%.6f\n",
            dev,batch.front().first,schedule,stream_count,batch.size(),total_ms,job_ms_sum,total_ms>0?job_ms_sum/total_ms:0.0,total_ms>0?1000.0*batch.size()/total_ms:0.0,wall);
        if(batch.front().first>=41){
            const char* names[4]={"serial_default","cuda_streams_2","cuda_streams_4","cuda_streams_8"};
            for(unsigned j=0;j<4;++j)if(agg[j].batches)
                std::printf("[SCHED50_SUMMARY] device=%d policy=%s batches=%u jobs=%u gpu_span_ms=%.6f job_ms_sum=%.6f jobs_per_s=%.3f overlap_ratio=%.4f\n",
                    dev,names[j],agg[j].batches,agg[j].jobs,agg[j].gpu_ms,agg[j].job_ms,agg[j].gpu_ms>0?1000.0*agg[j].jobs/agg[j].gpu_ms:0.0,agg[j].gpu_ms>0?agg[j].job_ms/agg[j].gpu_ms:0.0);
        }
    }
    return 0;
}
