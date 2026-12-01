struct ScanBuffers25{
    Buffer<uint8_t> da,db,ad,bd,l64,l80;
    Buffer<Meta15> am,bm;Buffer<Meta31> am31,bm31;Buffer<Sparse29> am29,bm29;Buffer<uint32_t> dk,dt,count,hits,dig,adapt_stats;
    Buffer<uint64_t> p64,p80;Timer timer,split_timer;
    std::vector<uint8_t> last_b;std::shared_ptr<Buffer<uint8_t>> last_b27;std::string packed_mode;
    ScanBuffers25(size_t a,size_t b,int tiles,bool native):da(a),db(b),ad(a*(native?1:6)),bd(b*(native?1:6)),l64(1280),l80(1280),am(native?1:a/32),bm(native?1:b/32),am31(native?1:a/32),bm31(native?1:b/32),am29(native?1:a/32),bm29(native?1:b/32),dk(8),dt(8),count(1),hits(tiles),dig(size_t(tiles)*8),adapt_stats(2),p64(256),p80(256){}
};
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
    if(cpu){
        bool ok=cpu_gate37(a,b,m,n,k)&&cpu_gate36(a,b,m,n,k)&&cpu_gate35(a,b,m,n,k)&&cpu_gate34(a,b,m,n,k)&&cpu_gate32(a,b,m,n,k)&&cpu_gate31(a,b,m,n,k)&&arithmetic30_cpu()&&digit_gate27()&&weight_gate28<64>(toom_table14<64>())&&weight_gate28<80>(toom_table14<80>());
        ok=sparse_all_gate29(a,b)&&ok;
        return ok?0:4;
    }
    if(calibration){exponent28(a,"A");exponent28(b,"B");}
    int dc=0,tested=0;ck(cudaGetDeviceCount(&dc));bool fail=false;bool single=selected>=0&&mode!="AUTO";
    std::vector<uint32_t> cross;
    static const auto lut=toom_table14<64>(),lut80=toom_table14<80>();
    static const auto pk64=v4_pack18(lut),pk80=v4_pack18(lut80);
    for(int dev=0;dev<dc;++dev){
        if(selected>=0&&dev!=selected)continue;
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
        bool native=prop.major==12&&prop.minor==0;
        if(!native&&!(prop.major==8&&prop.minor==9))continue;
        if(!native&&calibration){
            bool ok=cpu_gate37(a,b,m,n,k)&&cpu_gate36(a,b,m,n,k)&&cpu_gate35(a,b,m,n,k)&&cpu_gate34(a,b,m,n,k)&&cpu_gate32(a,b,m,n,k)&&cpu_gate31(a,b,m,n,k)&&arithmetic30_cpu()&&sparse_all_gate29(a,b);
            if(!ok)return 4;
        }
        ++tested;ck(cudaSetDevice(dev));
        static std::unique_ptr<ScanBuffers25> resident;
        std::unique_ptr<ScanBuffers25> transient;
        bool fresh=selected<0||!resident;
        if(selected<0)transient=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native);
        else if(!resident)resident=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native);
        auto& z=selected<0?*transient:*resident;
        auto &da=z.da,&db=z.db,&ad=z.ad,&bd=z.bd,&l64=z.l64,&l80=z.l80;
        auto &am=z.am,&bm=z.bm;auto &dk=z.dk,&dt=z.dt,&count=z.count,&hits=z.hits,&dig=z.dig;
        auto &p64=z.p64,&p80=z.p80;
        bool same_b=selected>=0&&(live?z.last_b27==job->b:z.last_b==b);
        bool reuse_b=single&&same_b&&z.packed_mode==mode;
        if(fresh){
            ck(cudaMemcpy(p64.p,pk64.data(),pk64.size()*8,cudaMemcpyHostToDevice));ck(cudaMemcpy(p80.p,pk80.data(),pk80.size()*8,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(l64.p,lut.data(),lut.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(l80.p,lut80.data(),lut80.size(),cudaMemcpyHostToDevice));
        }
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
            if(live&&calibration&&!native){
                std::string candidate(name);
                if(candidate.rfind("SCAN37_",0)!=0&&candidate!="SCAN32_4x2_CHUNK2"&&candidate!="SCAN32_4x2_CHUNK2_PRED"&&candidate!="SCAN32_4x2_CHUNK"&&candidate!="SCAN31_4x2_META_EXP"&&candidate!="SCAN22_4x2_FUSED_64_RAW"&&candidate!="SCAN22_2x2_FUSED_64_RAW"&&candidate!="SCAN24_2x2_S2_FUSED_64_RAW"&&candidate!="SCAN28_2x2_S2_64_I32"){
                    std::printf("[SCAN32_PRUNE] device=%d backend=%s reason=previously_slower\n",dev,name);return;
                }
            }
            try{
            auto run=[&](bool validation){ck(cudaMemsetAsync(count.p,0,4));scan(validation?dig.p:nullptr);ck(cudaGetLastError());};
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
            if(errors){
                // A new candidate is eligible only if its whole calibration
                // digest set matches the retained official-compatible baseline.
                if(!single&&(std::string(name).rfind("SCAN29_",0)==0||std::string(name).rfind("SCAN30_",0)==0||std::string(name).rfind("SCAN31_",0)==0||std::string(name).rfind("SCAN32_",0)==0||std::string(name).rfind("SCAN34_",0)==0||std::string(name).rfind("SCAN35_",0)==0||std::string(name).rfind("SCAN36_",0)==0||std::string(name).rfind("SCAN37_",0)==0)&&!bestdig.empty()){
                    std::printf("[SCAN29_REJECT] device=%d backend=%s reason=exact_digest_gate\n",dev,name);return;
                }
                fail=true;return;
            }
            float ep=fused?0:once_pack,gp=once_scan,full=once;
            if(!single){ep=fused?0.0f:measure(prep);gp=measure([&](){run(true);});full=measure([&](){prep();run(true);});run(false);ck(cudaDeviceSynchronize());}
            std::printf("[SCAN_FRESH24] device=%d backend=%s pack_ms=%.6f scan_digest_ms=%.6f full_ms=%.6f\n",dev,name,once_pack,once_scan,once);
            // Re-read production-mode hits to ensure digest-disabled scan has same decisions.
            uint32_t c2=0;ck(cudaMemcpy(&c2,count.p,4,cudaMemcpyDeviceToHost));
            if(c2!=c){if(!single&&(std::string(name).rfind("SCAN31_",0)==0||std::string(name).rfind("SCAN32_",0)==0||std::string(name).rfind("SCAN34_",0)==0||std::string(name).rfind("SCAN35_",0)==0||std::string(name).rfind("SCAN36_",0)==0||std::string(name).rfind("SCAN37_",0)==0)&&!bestdig.empty()){std::printf("[SCAN31_REJECT] backend=%s reason=hit_count\n",name);return;}fail=true;return;}
            std::vector<uint32_t> hh2(c2);if(c2)ck(cudaMemcpy(hh2.data(),hits.p,4*c2,cudaMemcpyDeviceToHost));std::sort(hh2.begin(),hh2.end());
            if(hh2!=hh){if(!single&&(std::string(name).rfind("SCAN31_",0)==0||std::string(name).rfind("SCAN32_",0)==0||std::string(name).rfind("SCAN34_",0)==0||std::string(name).rfind("SCAN35_",0)==0||std::string(name).rfind("SCAN36_",0)==0||std::string(name).rfind("SCAN37_",0)==0)&&!bestdig.empty()){std::printf("[SCAN31_REJECT] backend=%s reason=hit_set\n",name);return;}fail=true;return;}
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
            if(eligible("ADA_TOOM64_SLAB_8W",scan_ref32("ada_scan21<8,64,1,false,false>"),8*32)) test("ADA_TOOM64_SLAB_8W",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());}, 
              [&](uint32_t* d){scan_launch32(scan_ref32("ada_scan21<8,64,1,false,false>"),mac_blocks,8*32,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());});
            if(eligible("ADA_TOOM64_TILE_8W",scan_ref32("ada_scan21<8,64,2,false,false>"),8*32)) test("ADA_TOOM64_TILE_8W",[&](){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());}, 
              [&](uint32_t* d){scan_launch32(scan_ref32("ada_scan21<8,64,2,false,false>"),mac_blocks,8*32,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());});
            if(eligible("ADA_TOOM64_TILE_4W",scan_ref32("ada_scan21<4,64,2,false,false>"),4*32)) test("ADA_TOOM64_TILE_4W",[&](){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());}, 
              [&](uint32_t* d){scan_launch32(scan_ref32("ada_scan21<4,64,2,false,false>"),mac_blocks,4*32,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());});
            if(eligible("ADA_TOOM64_TILE_16W",scan_ref32("ada_scan21<16,64,2,false,false>"),16*32)) test("ADA_TOOM64_TILE_16W",[&](){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());}, 
              [&](uint32_t* d){scan_launch32(scan_ref32("ada_scan21<16,64,2,false,false>"),mac_blocks,16*32,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());});
            if(eligible("ADA_TOOM80_TILE_8W",scan_ref32("ada_scan21<8,80,2,false,false>"),8*32)) test("ADA_TOOM80_TILE_8W",[&](){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(da.p,l80.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(db.p,l80.p,bd.p,bm.p,n,k);ck(cudaGetLastError());}, 
              [&](uint32_t* d){scan_launch32(scan_ref32("ada_scan21<8,80,2,false,false>"),mac_blocks,8*32,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());});
            if(eligible("ADA_TOOM64_TILE_BOUNDS",scan_ref32("ada_scan21<8,64,2,true,false>"),8*32)) test("ADA_TOOM64_TILE_BOUNDS",[&](){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());}, 
              [&](uint32_t* d){scan_launch32(scan_ref32("ada_scan21<8,64,2,true,false>"),mac_blocks,8*32,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());});
            if(eligible("ADA_TOOM64_TILE_MAD",scan_ref32("ada_scan21<8,64,2,false,true>"),8*32)) test("ADA_TOOM64_TILE_MAD",[&](){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());}, 
              [&](uint32_t* d){scan_launch32(scan_ref32("ada_scan21<8,64,2,false,true>"),mac_blocks,8*32,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());});

            if(eligible("SCAN22_1x4_SLAB_64",scan_ref32("ada_scan22<1,4,64,false,false,false,false>"),128))
            test("SCAN22_1x4_SLAB_64",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<1,4,64,false,false,false,false>"),(m/16)*(n/128),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_2x2_SLAB_64",scan_ref32("ada_scan22<2,2,64,false,false,false,false>"),128))
            test("SCAN22_2x2_SLAB_64",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,64,false,false,false,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_2x4_SLAB_64_BOUNDS",scan_ref32("ada_scan22<2,4,64,false,false,true,false>"),256))
            test("SCAN22_2x4_SLAB_64_BOUNDS",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,4,64,false,false,true,false>"),(m/32)*(n/128),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_4x2_SLAB_64_RAW_BOUNDS",scan_ref32("ada_scan22<4,2,64,false,true,true,false>"),256))
            test("SCAN22_4x2_SLAB_64_RAW_BOUNDS",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<4,2,64,false,true,true,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_2x2_SLAB_64_RAW_BOUNDS_MAD",scan_ref32("ada_scan22<2,2,64,false,true,true,true>"),128))
            test("SCAN22_2x2_SLAB_64_RAW_BOUNDS_MAD",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,64,false,true,true,true>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN22_1x4_FUSED_64",scan_ref32("ada_scan22<1,4,64,true,false,false,false>"),128))
            test("SCAN22_1x4_FUSED_64",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<1,4,64,true,false,false,false>"),(m/16)*(n/128),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x2_FUSED_64",scan_ref32("ada_scan22<2,2,64,true,false,false,false>"),128))
            test("SCAN22_2x2_FUSED_64",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,64,true,false,false,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x2_FUSED_64_RAW",scan_ref32("ada_scan22<2,2,64,true,true,false,false>"),128))
            test("SCAN22_2x2_FUSED_64_RAW",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,false,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x4_FUSED_64",scan_ref32("ada_scan22<2,4,64,true,false,false,false>"),256))
            test("SCAN22_2x4_FUSED_64",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,4,64,true,false,false,false>"),(m/32)*(n/128),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_4x2_FUSED_64_RAW",scan_ref32("ada_scan22<4,2,64,true,true,false,false>"),256))
            test("SCAN22_4x2_FUSED_64_RAW",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x2_FUSED_80_RAW",scan_ref32("ada_scan22<2,2,80,true,true,false,false>"),128))
            test("SCAN22_2x2_FUSED_80_RAW",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,80,true,true,false,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN22_2x2_FUSED_64_RAW_MAD",scan_ref32("ada_scan22<2,2,64,true,true,false,true>"),128))
            test("SCAN22_2x2_FUSED_64_RAW_MAD",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,false,true>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);

            if(eligible("SCAN24_1x1_S2_SLAB_64_RAW_BOUNDS",scan_ref32("ada_scan24<1,1,64,2,false,true,true,false>"),64))test("SCAN24_1x1_S2_SLAB_64_RAW_BOUNDS",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<1,1,64,2,false,true,true,false>"),(m/16)*(n/32),64,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_1x1_S4_SLAB_64_RAW_BOUNDS",scan_ref32("ada_scan24<1,1,64,4,false,true,true,false>"),128))test("SCAN24_1x1_S4_SLAB_64_RAW_BOUNDS",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<1,1,64,4,false,true,true,false>"),(m/16)*(n/32),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_2x1_S2_SLAB_64_RAW_BOUNDS",scan_ref32("ada_scan24<2,1,64,2,false,true,true,false>"),128))test("SCAN24_2x1_S2_SLAB_64_RAW_BOUNDS",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<2,1,64,2,false,true,true,false>"),(m/32)*(n/32),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_1x2_S2_SLAB_64_RAW_BOUNDS",scan_ref32("ada_scan24<1,2,64,2,false,true,true,false>"),128))test("SCAN24_1x2_S2_SLAB_64_RAW_BOUNDS",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<1,2,64,2,false,true,true,false>"),(m/16)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_2x2_S2_SLAB_64_RAW_BOUNDS",scan_ref32("ada_scan24<2,2,64,2,false,true,true,false>"),256))test("SCAN24_2x2_S2_SLAB_64_RAW_BOUNDS",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<2,2,64,2,false,true,true,false>"),(m/32)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN24_1x1_S2_FUSED_64_RAW",scan_ref32("ada_scan24<1,1,64,2,true,true,false,false>"),64))test("SCAN24_1x1_S2_FUSED_64_RAW",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<1,1,64,2,true,true,false,false>"),(m/16)*(n/32),64,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_1x1_S4_FUSED_64_RAW",scan_ref32("ada_scan24<1,1,64,4,true,true,false,false>"),128))test("SCAN24_1x1_S4_FUSED_64_RAW",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<1,1,64,4,true,true,false,false>"),(m/16)*(n/32),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_2x1_S2_FUSED_64_RAW",scan_ref32("ada_scan24<2,1,64,2,true,true,false,false>"),128))test("SCAN24_2x1_S2_FUSED_64_RAW",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<2,1,64,2,true,true,false,false>"),(m/32)*(n/32),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_1x2_S2_FUSED_64_RAW",scan_ref32("ada_scan24<1,2,64,2,true,true,false,false>"),128))test("SCAN24_1x2_S2_FUSED_64_RAW",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<1,2,64,2,true,true,false,false>"),(m/16)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_2x2_S2_FUSED_64_RAW",scan_ref32("ada_scan24<2,2,64,2,true,true,false,false>"),256))test("SCAN24_2x2_S2_FUSED_64_RAW",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<2,2,64,2,true,true,false,false>"),(m/32)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_1x2_S2_FUSED_64_MAD",scan_ref32("ada_scan24<1,2,64,2,true,false,false,true>"),128))test("SCAN24_1x2_S2_FUSED_64_MAD",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<1,2,64,2,true,false,false,true>"),(m/16)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN24_1x2_S2_FUSED_80_RAW",scan_ref32("ada_scan24<1,2,80,2,true,true,false,false>"),128))test("SCAN24_1x2_S2_FUSED_80_RAW",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<1,2,80,2,true,true,false,false>"),(m/16)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);

            if(eligible("SCAN27_4x2_FUSED_64_BOUNDS",scan_ref32("ada_scan22<4,2,64,true,true,true,false,false>"),256))test("SCAN27_4x2_FUSED_64_BOUNDS",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,true,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN27_2x2_FUSED_64_BOUNDS",scan_ref32("ada_scan22<2,2,64,true,true,true,false,false>"),128))test("SCAN27_2x2_FUSED_64_BOUNDS",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,true,false,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN27_2x4_FUSED_64_BOUNDS",scan_ref32("ada_scan22<2,4,64,true,true,true,false,false>"),256))test("SCAN27_2x4_FUSED_64_BOUNDS",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,4,64,true,true,true,false,false>"),(m/32)*(n/128),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN27_4x2_BCACHE_64_BOUNDS",scan_ref32("ada_scan22<4,2,64,true,true,true,false,true>"),256))test("SCAN27_4x2_BCACHE_64_BOUNDS",[&](){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,true,false,true>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN27_2x2_BCACHE_64_BOUNDS",scan_ref32("ada_scan22<2,2,64,true,true,true,false,true>"),128))test("SCAN27_2x2_BCACHE_64_BOUNDS",[&](){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,true,false,true>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN27_2x4_BCACHE_64_BOUNDS",scan_ref32("ada_scan22<2,4,64,true,true,true,false,true>"),256))test("SCAN27_2x4_BCACHE_64_BOUNDS",[&](){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,4,64,true,true,true,false,true>"),(m/32)*(n/128),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN27_4x2_BCACHE_80_BOUNDS_MAD",scan_ref32("ada_scan22<4,2,80,true,true,true,true,true>"),256))test("SCAN27_4x2_BCACHE_80_BOUNDS_MAD",[&](){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l80.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<4,2,80,true,true,true,true,true>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN27_2x2_BCACHE_80_BOUNDS_MAD",scan_ref32("ada_scan22<2,2,80,true,true,true,true,true>"),128))test("SCAN27_2x2_BCACHE_80_BOUNDS_MAD",[&](){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l80.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,80,true,true,true,true,true>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);

            if(eligible("SCAN27_1x1_ADAPT3_5",scan_ref32("ada_adaptive27<1,1>"),32)){
                ck(cudaMemset(z.adapt_stats.p,0,8));
                test("SCAN27_1x1_ADAPT3_5",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_adaptive27<1,1>"),(m/16)*(n/32),32,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.adapt_stats.p);ck(cudaGetLastError());},true);
                uint32_t st[2];ck(cudaMemcpy(st,z.adapt_stats.p,8,cudaMemcpyDeviceToHost));
                std::printf("[ADAPT27] backend=SCAN27_1x1_ADAPT3_5 fast_groups=%u total_groups=%u fast_pct=%.3f\n",st[0],st[1],st[1]?100.0*st[0]/st[1]:0.0);
            }
            if(eligible("SCAN27_2x1_ADAPT3_5",scan_ref32("ada_adaptive27<2,1>"),64)){
                ck(cudaMemset(z.adapt_stats.p,0,8));
                test("SCAN27_2x1_ADAPT3_5",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_adaptive27<2,1>"),(m/32)*(n/32),64,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.adapt_stats.p);ck(cudaGetLastError());},true);
                uint32_t st[2];ck(cudaMemcpy(st,z.adapt_stats.p,8,cudaMemcpyDeviceToHost));
                std::printf("[ADAPT27] backend=SCAN27_2x1_ADAPT3_5 fast_groups=%u total_groups=%u fast_pct=%.3f\n",st[0],st[1],st[1]?100.0*st[0]/st[1]:0.0);
            }
            if(eligible("SCAN27_2x2_ADAPT3_5",scan_ref32("ada_adaptive27<2,2>"),128)){
                ck(cudaMemset(z.adapt_stats.p,0,8));
                test("SCAN27_2x2_ADAPT3_5",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_adaptive27<2,2>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.adapt_stats.p);ck(cudaGetLastError());},true);
                uint32_t st[2];ck(cudaMemcpy(st,z.adapt_stats.p,8,cudaMemcpyDeviceToHost));
                std::printf("[ADAPT27] backend=SCAN27_2x2_ADAPT3_5 fast_groups=%u total_groups=%u fast_pct=%.3f\n",st[0],st[1],st[1]?100.0*st[0]/st[1]:0.0);
            }
            if(eligible("SCAN27_4x2_ADAPT3_5",scan_ref32("ada_adaptive27<4,2>"),256)){
                ck(cudaMemset(z.adapt_stats.p,0,8));
                test("SCAN27_4x2_ADAPT3_5",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_adaptive27<4,2>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,z.adapt_stats.p);ck(cudaGetLastError());},true);
                uint32_t st[2];ck(cudaMemcpy(st,z.adapt_stats.p,8,cudaMemcpyDeviceToHost));
                std::printf("[ADAPT27] backend=SCAN27_4x2_ADAPT3_5 fast_groups=%u total_groups=%u fast_pct=%.3f\n",st[0],st[1],st[1]?100.0*st[0]/st[1]:0.0);
            }

            if(eligible("SCAN28_4x2_FUSED_64_I32",scan_ref32("ada_scan22<4,2,64,true,true,false,false,false,true>"),256))test("SCAN28_4x2_FUSED_64_I32",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,false,false,false,true>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_2x2_FUSED_64_I32",scan_ref32("ada_scan22<2,2,64,true,true,false,false,false,true>"),128))test("SCAN28_2x2_FUSED_64_I32",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,false,false,false,true>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_2x4_FUSED_64_I32",scan_ref32("ada_scan22<2,4,64,true,true,false,false,false,true>"),256))test("SCAN28_2x4_FUSED_64_I32",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,4,64,true,true,false,false,false,true>"),(m/32)*(n/128),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_4x2_FUSED_80_I32",scan_ref32("ada_scan22<4,2,80,true,true,false,false,false,true>"),256))test("SCAN28_4x2_FUSED_80_I32",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<4,2,80,true,true,false,false,false,true>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_2x2_FUSED_80_I32",scan_ref32("ada_scan22<2,2,80,true,true,false,false,false,true>"),128))test("SCAN28_2x2_FUSED_80_I32",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<2,2,80,true,true,false,false,false,true>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_4x2_BCACHE_64_I32",scan_ref32("ada_scan22<4,2,64,true,true,false,false,true,true>"),256))test("SCAN28_4x2_BCACHE_64_I32",[&](){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,false,false,true,true>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN28_2x2_S2_64_I32",scan_ref32("ada_scan24<2,2,64,2,true,true,false,false,true>"),256))test("SCAN28_2x2_S2_64_I32",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<2,2,64,2,true,true,false,false,true>"),(m/32)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN28_2x1_S2_80_I32",scan_ref32("ada_scan24<2,1,80,2,true,true,false,false,true>"),128))test("SCAN28_2x1_S2_80_I32",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan24<2,1,80,2,true,true,false,false,true>"),(m/32)*(n/32),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p80.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);


            if(calibration&&!live){
                constexpr int jobs30=256;
                Buffer<int64_t> raw30buf(size_t(jobs30)*(k/32)*512);Buffer<uint32_t> sink30(jobs30*32);
                scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);
                scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());
                float a30=measure([&](){scan_launch32(scan_ref32("lab30<0>"),jobs30/4,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,raw30buf.p,sink30.p,jobs30);ck(cudaGetLastError());});
                float b30=measure([&](){scan_launch32(scan_ref32("lab30<1>"),jobs30/4,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,raw30buf.p,sink30.p,jobs30);ck(cudaGetLastError());});
                Buffer<unsigned long long> spans30(jobs30*3);
                std::vector<unsigned long long> clocks30(jobs30*3);
                auto units_report=[&](int mode30,float ms){
                    ck(cudaMemcpy(clocks30.data(),spans30.p,clocks30.size()*sizeof(unsigned long long),cudaMemcpyDeviceToHost));
                    double sums[3]={};int ns30[3]={};double overlap=0;int overlaps=0;
                    for(int t=0;t<jobs30;++t){
                        int role=int(clocks30[t*3+2]);if(role<0||role>2)throw std::runtime_error("LAB30 invalid role");
                        sums[role]+=double(clocks30[t*3+1]-clocks30[t*3]);++ns30[role];
                    }
                    if(mode30>=3)for(int t=0;t<jobs30;t+=4){
                        auto lo=std::max(clocks30[t*3],clocks30[(t+2)*3]);
                        auto hi=std::min(clocks30[t*3+1],clocks30[(t+2)*3+1]);
                        auto den=std::min(clocks30[t*3+1]-clocks30[t*3],clocks30[(t+2)*3+1]-clocks30[(t+2)*3]);
                        if(den){overlap+=hi>lo?double(hi-lo)/den:0.0;++overlaps;}
                    }
                    std::printf("[LAB30_UNITS] mode=%d wall_ms=%.6f i8_warps=%d i8_mean_cycles=%.1f fp8_warps=%d fp8_mean_cycles=%.1f replay_warps=%d replay_mean_cycles=%.1f overlap_pct=%.2f diagnostic_only=1\n",mode30,ms,ns30[0],ns30[0]?sums[0]/ns30[0]:0,ns30[1],ns30[1]?sums[1]/ns30[1]:0,ns30[2],ns30[2]?sums[2]/ns30[2]:0,overlaps?100.0*overlap/overlaps:0.0);
                };
#define UNIT30(MODE) units_report(MODE,measure([&](){scan_launch32(scan_ref32("units30<" #MODE ">"),jobs30/4,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,raw30buf.p,sink30.p,spans30.p,jobs30);ck(cudaGetLastError());}))
                UNIT30(0);UNIT30(1);UNIT30(2);UNIT30(3);UNIT30(4);
#undef UNIT30
                scan_launch32(scan_ref32("encode30_half"),(int(asize)+127)/128,128,da.p,ad.p,am.p,m,k);
                scan_launch32(scan_ref32("encode30_half"),(int(bsize)+127)/128,128,db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());
                float c30=measure([&](){scan_launch32(scan_ref32("lab30<2>"),jobs30/4,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,raw30buf.p,sink30.p,jobs30);ck(cudaGetLastError());});
                std::printf("[LAB30] tiles=%d k=%d toom_export_ms=%.6f replay_import_ms=%.6f half_raw_ms=%.6f diagnostic_only=1\n",jobs30,k,a30,b30,c30);
            }
            bool lab_ok31[6]={true,true,true,true,true,true};

            if(calibration&&!live){
                constexpr int jobs31=8192;
                Buffer<int64_t> raw31buf(size_t(jobs31)*(k/32));Buffer<uint32_t> out31(jobs31);
                Buffer<Stats31> stats31(1);std::vector<uint32_t> ref31(jobs31),got31(jobs31);
                scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);
                scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);
                scan_launch32(scan_ref32("lab31_raw"),jobs31/128,128,da.p,db.p,m,n,k,jobs31,raw31buf.p);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
                float base31=measure([&](){scan_launch32(scan_ref32("lab31_replay<-1,false>"),jobs31/128,128,da.p,db.p,z.am31.p,z.bm31.p,m,n,k,jobs31,raw31buf.p,out31.p,nullptr);ck(cudaGetLastError());});
                ck(cudaMemcpy(ref31.data(),out31.p,jobs31*4,cudaMemcpyDeviceToHost));
                std::printf("[LAB31_BASE] chains=%d groups=%d replay13_ms=%.6f diagnostic_only=1\n",jobs31,jobs31*(k/32),base31);
#define LAB31(M) { \
                float ms=measure([&](){scan_launch32(scan_ref32("lab31_replay<" #M ",false>"),jobs31/128,128,da.p,db.p,z.am31.p,z.bm31.p,m,n,k,jobs31,raw31buf.p,out31.p,nullptr);ck(cudaGetLastError());}); \
                ck(cudaMemcpy(got31.data(),out31.p,jobs31*4,cudaMemcpyDeviceToHost));bool equal=got31==ref31; \
                ck(cudaMemset(stats31.p,0,sizeof(Stats31)));scan_launch32(scan_ref32("lab31_replay<" #M ",true>"),jobs31/128,128,da.p,db.p,z.am31.p,z.bm31.p,m,n,k,jobs31,raw31buf.p,out31.p,stats31.p);ck(cudaGetLastError()); \
                Stats31 st{};ck(cudaMemcpy(&st,stats31.p,sizeof(st),cudaMemcpyDeviceToHost)); \
                std::printf("[LAB31] mode=%d groups=%llu empty=%llu carry_anchor=%llu no_candidates=%llu candidates=%llu nonzero=%llu narrow=%llu oracle_bad=%llu final_equal=%d replay_ms=%.6f speedup=%.4f diagnostic_only=1\n",M,st.groups,st.empty,st.carry_anchor,st.no_residue,st.candidates,st.nonzero,st.narrow,st.bad,int(equal),ms,ms>0?base31/ms:0); \
                if(st.bad||!equal){std::printf("[LAB31_REJECT] mode=%d reason=oracle_mismatch\n",M);lab_ok31[M]=false;} \
                }
                LAB31(0);LAB31(1);LAB31(2);LAB31(3);LAB31(4);LAB31(5);
#undef LAB31
            }
            if(lab_ok31[0]&&eligible("SCAN31_4x2_CARRY",scan_ref32("ada_fused31<4,2,0,0,false,false>"),256))test("SCAN31_4x2_CARRY",[&](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,0,0,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(lab_ok31[1]&&eligible("SCAN31_4x2_NARROW_EXP",scan_ref32("ada_fused31<4,2,1,0,false,false>"),256))test("SCAN31_4x2_NARROW_EXP",[&](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,1,0,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(lab_ok31[5]&&eligible("SCAN31_4x2_NARROW_I32",scan_ref32("ada_fused31<4,2,5,0,false,false>"),256))test("SCAN31_4x2_NARROW_I32",[&](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,5,0,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(lab_ok31[5]&&eligible("SCAN31_2x2_NARROW_I32",scan_ref32("ada_fused31<2,2,5,0,false,false>"),128))test("SCAN31_2x2_NARROW_I32",[&](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<2,2,5,0,false,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(lab_ok31[1]&&eligible("SCAN31_4x2_META_EXP",scan_ref32("ada_fused31<4,2,1,1,false,false>"),256))test("SCAN31_4x2_META_EXP",[&](){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,1,1,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[2]&&eligible("SCAN31_4x2_META_TZ_MIN",scan_ref32("ada_fused31<4,2,2,1,false,false>"),256))test("SCAN31_4x2_META_TZ_MIN",[&](){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,2,1,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[3]&&eligible("SCAN31_4x2_META_TZ_EXACT",scan_ref32("ada_fused31<4,2,3,1,false,false>"),256))test("SCAN31_4x2_META_TZ_EXACT",[&](){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,3,1,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_META_TZ_I32",scan_ref32("ada_fused31<4,2,4,1,false,false>"),256))test("SCAN31_4x2_META_TZ_I32",[&](){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,4,1,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_2x2_META_TZ_I32",scan_ref32("ada_fused31<2,2,4,1,false,false>"),128))test("SCAN31_2x2_META_TZ_I32",[&](){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<2,2,4,1,false,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_BPACK_TZ_I32",scan_ref32("ada_fused31<4,2,4,2,false,false>"),256))test("SCAN31_4x2_BPACK_TZ_I32",[&](){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<true>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,4,2,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_ABPACK_TZ_I32",scan_ref32("ada_fused31<4,2,4,3,false,false>"),256))test("SCAN31_4x2_ABPACK_TZ_I32",[&](){scan_launch32(scan_ref32("encode31<true>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<true>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,4,3,false,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_META_TZ_MAD",scan_ref32("ada_fused31<4,2,4,1,true,false>"),256))test("SCAN31_4x2_META_TZ_MAD",[&](){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,4,1,true,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_4x2_META_TZ_SPLIT",scan_ref32("ada_fused31<4,2,4,1,false,true>"),256))test("SCAN31_4x2_META_TZ_SPLIT",[&](){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<4,2,4,1,false,true>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(lab_ok31[4]&&eligible("SCAN31_2x4_META_TZ_I32",scan_ref32("ada_fused31<2,4,4,1,false,false>"),256))test("SCAN31_2x4_META_TZ_I32",[&](){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,da.p,l64.p,ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,db.p,l64.p,bd.p,z.bm31.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_fused31<2,4,4,1,false,false>"),(m/32)*(n/128),256,da.p,db.p,ad.p,bd.p,z.am31.p,z.bm31.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(calibration&&!bestdig.empty()){
                const int blocks32=std::min(64,(m/64)*(n/64));Buffer<WarpStats32> st32(1);
                ck(cudaMemset(st32.p,0,sizeof(WarpStats32)));ck(cudaMemset(count.p,0,4));
                scan_launch32(scan_ref32("ada_scan32<4,2,0,true>"),blocks32,256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,dig.p,st32.p);
                ck(cudaGetLastError());ck(cudaDeviceSynchronize());WarpStats32 q{};
                ck(cudaMemcpy(&q,st32.p,sizeof(q),cudaMemcpyDeviceToHost));ck(cudaMemcpy(got.data(),dig.p,got.size()*4,cudaMemcpyDeviceToHost));
                int bad32=0;
                for(int block=0;block<blocks32;++block)for(int wr=0;wr<4;++wr)for(int wc=0;wc<2;++wc){
                    int tr=(block%(m/64))*4+wr,tc=(block/(m/64))*2+wc;size_t id=size_t(tr)*(n/32)+tc;
                    for(int w=0;w<8;++w)bad32+=got[id*8+w]!=bestdig[id*8+w];
                }
                std::printf("[WARP32] blocks=%d warp_calls=%llu all_clear=%llu mixed=%llu all_residue=%llu lanes_residue=%llu loop_max_sum=%llu carry_all=%llu carry_lanes=%llu digest_bad=%d diagnostic_only=1 %s\n",blocks32,q.calls,q.all_clear,q.mixed,q.all_residue,q.lanes_residue,q.loop_max_sum,q.carry_all,q.carry_lanes,bad32,bad32?"FAIL":"PASS");
                if(bad32)throw std::runtime_error("V32 warp diagnostic digest mismatch");
            }
            if(calibration&&!live&&!bestdig.empty()){
                Buffer<unsigned long long> st34(8);ck(cudaMemset(st34.p,0,8*sizeof(unsigned long long)));
                scan_launch32(scan_ref32("lab34_native"),64,32,da.p,db.p,m,n,k,st34.p);
                ck(cudaDeviceSynchronize());unsigned long long v34[8]={};ck(cudaMemcpy(v34,st34.p,sizeof(v34),cudaMemcpyDeviceToHost));
                std::printf("[LAB34_NATIVE] cells=%llu raw_bad=%llu crt_bad=%llu carry_bad=%llu high9_bad=%llu max_raw_err=%llu err_ge128=%llu err_ge32640=%llu diagnostic_only=1\n",v34[0],v34[1],v34[2],v34[3],v34[4],v34[5],v34[6],v34[7]);
            }
            if(eligible("SCAN32_4x2_CHUNK2",scan_ref32("ada_scan32<4,2,4,false>"),256))test("SCAN32_4x2_CHUNK2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,4,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_PRED",scan_ref32("ada_scan32<4,2,5,false>"),256))test("SCAN32_4x2_CHUNK2_PRED",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,5,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_PRED_MOD",scan_ref32("ada_scan32<4,2,6,false>"),256))test("SCAN32_4x2_CHUNK2_PRED_MOD",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,6,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_ONEHIT",scan_ref32("ada_scan32<4,2,7,false>"),256))test("SCAN32_4x2_ONEHIT",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,7,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK2_ONEHIT",scan_ref32("ada_scan32<4,2,8,false>"),256))test("SCAN32_4x2_CHUNK2_ONEHIT",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,8,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_PRED",scan_ref32("ada_scan32<4,2,0,false>"),256))test("SCAN32_4x2_PRED",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,0,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_PRED_MOD",scan_ref32("ada_scan32<4,2,1,false>"),256))test("SCAN32_4x2_PRED_MOD",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,1,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK",scan_ref32("ada_scan32<4,2,2,false>"),256))test("SCAN32_4x2_CHUNK",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,2,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_4x2_CHUNK_PRED_MOD",scan_ref32("ada_scan32<4,2,3,false>"),256))test("SCAN32_4x2_CHUNK_PRED_MOD",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<4,2,3,false>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_2x2_CHUNK",scan_ref32("ada_scan32<2,2,2,false>"),128))test("SCAN32_2x2_CHUNK",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<2,2,2,false>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN32_2x4_PRED",scan_ref32("ada_scan32<2,4,0,false>"),256))test("SCAN32_2x4_PRED",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan32<2,4,0,false>"),(m/32)*(n/128),256,da.p,db.p,ad.p,bd.p,am.p,bm.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            struct Lab37{const char* name;const char* check;const char* timing;int r,c;};
            const Lab37 labs37[]={
                {"SCAN37_4x2_EST253","ada_scan37<4,2,0,1,1>","ada_scan37<4,2,0,1,2>",4,2},
                {"SCAN37_4x2_MERSENNE","ada_scan37<4,2,1,1,1>","ada_scan37<4,2,1,1,2>",4,2},
                {"SCAN37_4x2_MERSENNE_RANGE","ada_scan37<4,2,2,1,1>","ada_scan37<4,2,2,1,2>",4,2},
                {"SCAN37_4x2_MERSENNE_EARLY","ada_scan37<4,2,3,1,1>","ada_scan37<4,2,3,1,2>",4,2},
                {"SCAN37_4x2_MERSENNE_MASKED","ada_scan37<4,2,4,1,1>","ada_scan37<4,2,4,1,2>",4,2},
                {"SCAN37_4x2_MERSENNE_C2","ada_scan37<4,2,1,2,1>","ada_scan37<4,2,1,2,2>",4,2},
                {"SCAN37_4x1_MERSENNE","ada_scan37<4,1,1,1,1>","ada_scan37<4,1,1,1,2>",4,1}
            };
            bool lab_ok37[7]={};
            if((calibration||single)&&!native){
                Buffer<unsigned long long> st37(8);
                for(int i37=0;i37<7;++i37){
                    const auto& v=labs37[i37];if(single&&mode!=v.name)continue;
                    int blocks=std::min(4,(m/(16*v.r))*(n/(32*v.c))),threads=v.r*v.c*32;
                    ck(cudaMemset(st37.p,0,8*sizeof(unsigned long long)));
                    scan_launch32(scan_ref32(v.check),blocks,threads,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,nullptr,st37.p);
                    ck(cudaDeviceSynchronize());unsigned long long a37[8]={};ck(cudaMemcpy(a37,st37.p,sizeof(a37),cudaMemcpyDeviceToHost));
                    lab_ok37[i37]=a37[0]>0&&a37[5]==0&&a37[6]==0;
                    std::printf("[LAB37] backend=%s groups=%llu fallback=%llu plane=%llu range=%llu empty=%llu bound_bad=%llu oracle_bad=%llu max_raw_error=%llu %s\n",v.name,a37[0],a37[1],a37[2],a37[3],a37[4],a37[5],a37[6],a37[7],lab_ok37[i37]?"PASS":"REJECT");
                    if(!lab_ok37[i37])continue;
                    ck(cudaMemset(st37.p,0,8*sizeof(unsigned long long)));ck(cudaMemset(count.p,0,4));
                    scan_launch32(scan_ref32(v.timing),blocks,threads,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,nullptr,st37.p);
                    ck(cudaDeviceSynchronize());ck(cudaMemcpy(a37,st37.p,sizeof(a37),cudaMemcpyDeviceToHost));
                    std::printf("[TIME37] backend=%s warps=%llu pack_barrier_cycles=%llu mma_cycles=%llu replay_cycles=%llu tail_barrier_cycles=%llu finish_cycles=%llu early_prep_cycles=%llu diagnostic_only=1\n",v.name,a37[6],a37[0],a37[1],a37[2],a37[3],a37[4],a37[5]);
                }
            }
            if(lab_ok37[0]&&eligible("SCAN37_4x2_EST253",scan_ref32("ada_scan37<4,2,0,1,0>"),256))test("SCAN37_4x2_EST253",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan37<4,2,0,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok37[1]&&eligible("SCAN37_4x2_MERSENNE",scan_ref32("ada_scan37<4,2,1,1,0>"),256))test("SCAN37_4x2_MERSENNE",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan37<4,2,1,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok37[2]&&eligible("SCAN37_4x2_MERSENNE_RANGE",scan_ref32("ada_scan37<4,2,2,1,0>"),256))test("SCAN37_4x2_MERSENNE_RANGE",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan37<4,2,2,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok37[3]&&eligible("SCAN37_4x2_MERSENNE_EARLY",scan_ref32("ada_scan37<4,2,3,1,0>"),256))test("SCAN37_4x2_MERSENNE_EARLY",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan37<4,2,3,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok37[4]&&eligible("SCAN37_4x2_MERSENNE_MASKED",scan_ref32("ada_scan37<4,2,4,1,0>"),256))test("SCAN37_4x2_MERSENNE_MASKED",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan37<4,2,4,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok37[5]&&eligible("SCAN37_4x2_MERSENNE_C2",scan_ref32("ada_scan37<4,2,1,2,0>"),256))test("SCAN37_4x2_MERSENNE_C2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan37<4,2,1,2,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok37[6]&&eligible("SCAN37_4x1_MERSENNE",scan_ref32("ada_scan37<4,1,1,1,0>"),128))test("SCAN37_4x1_MERSENNE",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan37<4,1,1,1,0>"),(m/64)*(n/32),128,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            struct Lab36{const char* name;const char* check;const char* timing;int r,c;};
            const Lab36 labs36[]={
                {"SCAN36_4x2_SINGLE_FAST","ada_scan36<4,2,0,1,1>","ada_scan36<4,2,0,1,2>",4,2},
                {"SCAN36_4x2_DUAL_FAST","ada_scan36<4,2,1,1,1>","ada_scan36<4,2,1,1,2>",4,2},
                {"SCAN36_4x2_DUAL_SCALED","ada_scan36<4,2,2,1,1>","ada_scan36<4,2,2,1,2>",4,2},
                {"SCAN36_4x2_SINGLE_SCALED","ada_scan36<4,2,3,1,1>","ada_scan36<4,2,3,1,2>",4,2},
                {"SCAN36_4x2_SINGLE_PEELED","ada_scan36<4,2,4,1,1>","ada_scan36<4,2,4,1,2>",4,2},
                {"SCAN36_4x2_SINGLE_SCALED_C2","ada_scan36<4,2,3,2,1>","ada_scan36<4,2,3,2,2>",4,2},
                {"SCAN36_4x1_SINGLE_SCALED","ada_scan36<4,1,3,1,1>","ada_scan36<4,1,3,1,2>",4,1}
            };
            bool lab_ok36[7]={};
            if(((calibration&&!live)||(single&&mode.rfind("SCAN36_",0)==0))&&!native){
                Buffer<unsigned long long> st36(8);
                for(int i36=0;i36<7;++i36){
                    const auto& v=labs36[i36];if(single&&mode!=v.name)continue;
                    int blocks=std::min(4,(m/(16*v.r))*(n/(32*v.c))),threads=v.r*v.c*32;
                    ck(cudaMemset(st36.p,0,8*sizeof(unsigned long long)));
                    scan_launch32(scan_ref32(v.check),blocks,threads,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,nullptr,st36.p);
                    ck(cudaDeviceSynchronize());unsigned long long a36[8]={};ck(cudaMemcpy(a36,st36.p,sizeof(a36),cudaMemcpyDeviceToHost));
                    lab_ok36[i36]=a36[0]>0&&a36[5]==0&&a36[6]==0;
                    std::printf("[LAB36] backend=%s groups=%llu fallback=%llu coarse=%llu sparse=%llu tight=%llu bound_bad=%llu oracle_bad=%llu max_raw_error=%llu %s\n",v.name,a36[0],a36[1],a36[2],a36[3],a36[4],a36[5],a36[6],a36[7],lab_ok36[i36]?"PASS":"REJECT");
                    if(!lab_ok36[i36])continue;
                    ck(cudaMemset(st36.p,0,8*sizeof(unsigned long long)));ck(cudaMemset(count.p,0,4));
                    scan_launch32(scan_ref32(v.timing),blocks,threads,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,nullptr,st36.p);
                    ck(cudaDeviceSynchronize());ck(cudaMemcpy(a36,st36.p,sizeof(a36),cudaMemcpyDeviceToHost));
                    std::printf("[TIME36] backend=%s warps=%llu pack_barrier_cycles=%llu mma_cycles=%llu replay_cycles=%llu tail_barrier_cycles=%llu finish_cycles=%llu diagnostic_only=1\n",v.name,a36[5],a36[0],a36[1],a36[2],a36[3],a36[4]);
                }
            }
            if(lab_ok36[0]&&eligible("SCAN36_4x2_SINGLE_FAST",scan_ref32("ada_scan36<4,2,0,1,0>"),256))test("SCAN36_4x2_SINGLE_FAST",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan36<4,2,0,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok36[1]&&eligible("SCAN36_4x2_DUAL_FAST",scan_ref32("ada_scan36<4,2,1,1,0>"),256))test("SCAN36_4x2_DUAL_FAST",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan36<4,2,1,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok36[2]&&eligible("SCAN36_4x2_DUAL_SCALED",scan_ref32("ada_scan36<4,2,2,1,0>"),256))test("SCAN36_4x2_DUAL_SCALED",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan36<4,2,2,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok36[3]&&eligible("SCAN36_4x2_SINGLE_SCALED",scan_ref32("ada_scan36<4,2,3,1,0>"),256))test("SCAN36_4x2_SINGLE_SCALED",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan36<4,2,3,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok36[4]&&eligible("SCAN36_4x2_SINGLE_PEELED",scan_ref32("ada_scan36<4,2,4,1,0>"),256))test("SCAN36_4x2_SINGLE_PEELED",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan36<4,2,4,1,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok36[5]&&eligible("SCAN36_4x2_SINGLE_SCALED_C2",scan_ref32("ada_scan36<4,2,3,2,0>"),256))test("SCAN36_4x2_SINGLE_SCALED_C2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan36<4,2,3,2,0>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok36[6]&&eligible("SCAN36_4x1_SINGLE_SCALED",scan_ref32("ada_scan36<4,1,3,1,0>"),128))test("SCAN36_4x1_SINGLE_SCALED",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan36<4,1,3,1,0>"),(m/64)*(n/32),128,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            bool lab_ok35[4]={false,false,false,false};
            if(((calibration&&!live)||(single&&mode.rfind("SCAN35_",0)==0))&&!native){
                Buffer<unsigned long long> st35(7);
                int blocks35=std::min(4,(m/64)*(n/64));
                const char* labs35[]={"ada_scan35<4,2,0,1,true>","ada_scan35<4,2,1,1,true>","ada_scan35<4,2,2,1,true>","ada_scan35<4,2,3,1,true>"};
                for(int mode35=0;mode35<4;++mode35){
                    ck(cudaMemset(st35.p,0,7*sizeof(unsigned long long)));
                    scan_launch32(scan_ref32(labs35[mode35]),blocks35,256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,nullptr,st35.p);
                    ck(cudaDeviceSynchronize());unsigned long long v35[7]={};ck(cudaMemcpy(v35,st35.p,sizeof(v35),cudaMemcpyDeviceToHost));
                    lab_ok35[mode35]=v35[0]>0&&v35[4]==0&&v35[5]==0;
                    std::printf("[LAB35] mode=%d groups=%llu fallback=%llu interval=%llu modulus=%llu bound_bad=%llu oracle_bad=%llu max_raw_error=%llu diagnostic_only=1 %s\n",mode35,v35[0],v35[1],v35[2],v35[3],v35[4],v35[5],v35[6],lab_ok35[mode35]?"PASS":"REJECT");
                }
            }
            if(lab_ok35[0]&&eligible("SCAN35_4x2_FP16_INTERVAL",scan_ref32("ada_scan35<4,2,0,1,false>"),256))test("SCAN35_4x2_FP16_INTERVAL",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan35<4,2,0,1,false>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok35[1]&&eligible("SCAN35_4x2_FP16_MOD255",scan_ref32("ada_scan35<4,2,1,1,false>"),256))test("SCAN35_4x2_FP16_MOD255",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan35<4,2,1,1,false>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok35[1]&&eligible("SCAN35_4x2_FP16_MOD255_C2",scan_ref32("ada_scan35<4,2,1,2,false>"),256))test("SCAN35_4x2_FP16_MOD255_C2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan35<4,2,1,2,false>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok35[2]&&eligible("SCAN35_4x2_FP16_DUAL",scan_ref32("ada_scan35<4,2,2,1,false>"),256))test("SCAN35_4x2_FP16_DUAL",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan35<4,2,2,1,false>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok35[1]&&eligible("SCAN35_4x1_FP16_MOD255_C2",scan_ref32("ada_scan35<4,1,1,2,false>"),128))test("SCAN35_4x1_FP16_MOD255_C2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan35<4,1,1,2,false>"),(m/64)*(n/32),128,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok35[3]&&eligible("SCAN35_4x2_FP8_TRIPLE",scan_ref32("ada_scan35<4,2,3,1,false>"),256))test("SCAN35_4x2_FP8_TRIPLE",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan35<4,2,3,1,false>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(lab_ok35[3]&&eligible("SCAN35_4x2_FP8_TRIPLE_C2",scan_ref32("ada_scan35<4,2,3,2,false>"),256))test("SCAN35_4x2_FP8_TRIPLE_C2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan35<4,2,3,2,false>"),(m/64)*(n/64),256,da.p,db.p,m,n,k,dk.p,dt.p,count.p,hits.p,d,nullptr);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x2_ROWPACK_CHUNK2",scan_ref32("ada_scan34<4,2,0,2>"),256))test("SCAN34_4x2_ROWPACK_CHUNK2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,2,0,2>"),(m/64)*(n/64),256,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x2_ROWPACK_CHUNK4",scan_ref32("ada_scan34<4,2,0,4>"),256))test("SCAN34_4x2_ROWPACK_CHUNK4",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,2,0,4>"),(m/64)*(n/64),256,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x1_ROWPACK_CHUNK2",scan_ref32("ada_scan34<4,1,0,2>"),128))test("SCAN34_4x1_ROWPACK_CHUNK2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,1,0,2>"),(m/64)*(n/32),128,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x2_FP16_RADIX512",scan_ref32("ada_scan34<4,2,1,1>"),256))test("SCAN34_4x2_FP16_RADIX512",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,2,1,1>"),(m/64)*(n/64),256,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x2_FP16_RADIX512_C2",scan_ref32("ada_scan34<4,2,1,2>"),256))test("SCAN34_4x2_FP16_RADIX512_C2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,2,1,2>"),(m/64)*(n/64),256,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x1_FP16_RADIX512_C2",scan_ref32("ada_scan34<4,1,1,2>"),128))test("SCAN34_4x1_FP16_RADIX512_C2",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,1,1,2>"),(m/64)*(n/32),128,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x2_HIGH8",scan_ref32("ada_scan34<4,2,2,2>"),256))test("SCAN34_4x2_HIGH8",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,2,2,2>"),(m/64)*(n/64),256,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x2_HIGH9",scan_ref32("ada_scan34<4,2,3,2>"),256))test("SCAN34_4x2_HIGH9",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,2,3,2>"),(m/64)*(n/64),256,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x2_HIGH9_C1",scan_ref32("ada_scan34<4,2,3,1>"),256))test("SCAN34_4x2_HIGH9_C1",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,2,3,1>"),(m/64)*(n/64),256,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN34_4x1_HIGH9",scan_ref32("ada_scan34<4,1,3,2>"),128))test("SCAN34_4x1_HIGH9",[](){},[&](uint32_t* d){scan_launch32(scan_ref32("ada_scan34<4,1,3,2>"),(m/64)*(n/32),128,da.p,db.p,p64.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},true);
            if(eligible("SCAN30_DIRECT_I8_4W",scan_ref32("ada_direct30<4,false,false,true>"),128))test("SCAN30_DIRECT_I8_4W",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_direct30<4,false,false,true>"),(tiles+3)/4,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_DIRECT_I8_PREF_8W",scan_ref32("ada_direct30<8,false,true,true>"),256))test("SCAN30_DIRECT_I8_PREF_8W",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_direct30<8,false,true,true>"),(tiles+7)/8,256,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_DIRECT_F16_4W",scan_ref32("ada_direct30<4,true,false,true>"),128))test("SCAN30_DIRECT_F16_4W",[&](){scan_launch32(scan_ref32("encode30_half"),(int(asize)+127)/128,128,da.p,ad.p,am.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode30_half"),(int(bsize)+127)/128,128,db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_direct30<4,true,false,true>"),(tiles+3)/4,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_DIRECT_F16_PREF_8W",scan_ref32("ada_direct30<8,true,true,true>"),256))test("SCAN30_DIRECT_F16_PREF_8W",[&](){scan_launch32(scan_ref32("encode30_half"),(int(asize)+127)/128,128,da.p,ad.p,am.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode30_half"),(int(bsize)+127)/128,128,db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_direct30<8,true,true,true>"),(tiles+7)/8,256,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB11_D2",scan_ref32("ada_hybrid30<1,2,false,false,true,false,true>"),64))test("SCAN30_HYB11_D2",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<1,2,false,false,true,false,true>"),(tiles+0)/1,64,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB12_D2",scan_ref32("ada_hybrid30<2,2,false,false,true,false,true>"),96))test("SCAN30_HYB12_D2",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<2,2,false,false,true,false,true>"),(tiles+1)/2,96,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D2",scan_ref32("ada_hybrid30<3,2,false,false,true,false,true>"),128))test("SCAN30_HYB13_D2",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<3,2,false,false,true,false,true>"),(tiles+2)/3,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D3_COMPACT",scan_ref32("ada_hybrid30<3,3,false,false,true,true,true>"),128))test("SCAN30_HYB13_D3_COMPACT",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<3,3,false,false,true,true,true>"),(tiles+2)/3,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D3_PREF",scan_ref32("ada_hybrid30<3,3,false,true,true,true,true>"),128))test("SCAN30_HYB13_D3_PREF",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<3,3,false,true,true,true,true>"),(tiles+2)/3,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D3_ORDERED",scan_ref32("ada_hybrid30<3,3,false,true,true,true,false>"),128))test("SCAN30_HYB13_D3_ORDERED",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<3,3,false,true,true,true,false>"),(tiles+2)/3,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB12_D4_COMPACT",scan_ref32("ada_hybrid30<2,4,false,true,true,true,true>"),96))test("SCAN30_HYB12_D4_COMPACT",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<2,4,false,true,true,true,true>"),(tiles+1)/2,96,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB12_D2_F16",scan_ref32("ada_hybrid30<2,2,true,false,true,true,true>"),96))test("SCAN30_HYB12_D2_F16",[&](){scan_launch32(scan_ref32("encode30_half"),(int(asize)+127)/128,128,da.p,ad.p,am.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode30_half"),(int(bsize)+127)/128,128,db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<2,2,true,false,true,true,true>"),(tiles+1)/2,96,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB13_D3_F16_PREF",scan_ref32("ada_hybrid30<3,3,true,true,true,true,true>"),128))test("SCAN30_HYB13_D3_F16_PREF",[&](){scan_launch32(scan_ref32("encode30_half"),(int(asize)+127)/128,128,da.p,ad.p,am.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode30_half"),(int(bsize)+127)/128,128,db.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<3,3,true,true,true,true,true>"),(tiles+2)/3,128,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN30_HYB12_D2_REPLAY",scan_ref32("ada_hybrid30<2,2,false,false,false,true,true>"),96))test("SCAN30_HYB12_D2_REPLAY",[&](){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(da.p,l64.p,ad.p,am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(db.p,l64.p,bd.p,bm.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_hybrid30<2,2,false,false,false,true,true>"),(tiles+1)/2,96,da.p,db.p,ad.p,bd.p,am.p,bm.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_I8_DYN7",scan_ref32("ada_sparse29<4,2,1,0>"),256))test("SCAN29_4x2_S1_I8_DYN7",[&](){scan_launch32(scan_ref32("sparse_pack29<0>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<0>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<4,2,1,0>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S1_I8_DYN7",scan_ref32("ada_sparse29<2,2,1,0>"),128))test("SCAN29_2x2_S1_I8_DYN7",[&](){scan_launch32(scan_ref32("sparse_pack29<0>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<0>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<2,2,1,0>"),(m/32)*(n/64),128,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_I8_DYN7",scan_ref32("ada_sparse29<2,2,2,0>"),256))test("SCAN29_2x2_S2_I8_DYN7",[&](){scan_launch32(scan_ref32("sparse_pack29<0>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<0>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<2,2,2,0>"),(m/32)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_I8_FIXED10",scan_ref32("ada_sparse29<4,2,1,1>"),256))test("SCAN29_4x2_S1_I8_FIXED10",[&](){scan_launch32(scan_ref32("sparse_pack29<1>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<1>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<4,2,1,1>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_DUAL10",scan_ref32("ada_sparse29<4,2,1,5>"),256))test("SCAN29_4x2_S1_DUAL10",[&](){scan_launch32(scan_ref32("sparse_pack29<5>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<5>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<4,2,1,5>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_DUAL10",scan_ref32("ada_sparse29<2,2,2,5>"),256))test("SCAN29_2x2_S2_DUAL10",[&](){scan_launch32(scan_ref32("sparse_pack29<5>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<5>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<2,2,2,5>"),(m/32)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_DUAL11",scan_ref32("ada_sparse29<4,2,1,6>"),256))test("SCAN29_4x2_S1_DUAL11",[&](){scan_launch32(scan_ref32("sparse_pack29<6>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<6>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<4,2,1,6>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_DUAL11",scan_ref32("ada_sparse29<2,2,2,6>"),256))test("SCAN29_2x2_S2_DUAL11",[&](){scan_launch32(scan_ref32("sparse_pack29<6>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<6>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<2,2,2,6>"),(m/32)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_F16_DYN10",scan_ref32("ada_sparse29<4,2,1,2>"),256))test("SCAN29_4x2_S1_F16_DYN10",[&](){scan_launch32(scan_ref32("sparse_pack29<2>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<2>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<4,2,1,2>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_F16_DYN10",scan_ref32("ada_sparse29<2,2,2,2>"),256))test("SCAN29_2x2_S2_F16_DYN10",[&](){scan_launch32(scan_ref32("sparse_pack29<2>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<2>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<2,2,2,2>"),(m/32)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_4x2_S1_F16_FIXED8",scan_ref32("ada_sparse29<4,2,1,3>"),256))test("SCAN29_4x2_S1_F16_FIXED8",[&](){scan_launch32(scan_ref32("sparse_pack29<3>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<3>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<4,2,1,3>"),(m/64)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);
            if(eligible("SCAN29_2x2_S2_F16_DYN9",scan_ref32("ada_sparse29<2,2,2,4>"),256))test("SCAN29_2x2_S2_F16_DYN9",[&](){scan_launch32(scan_ref32("sparse_pack29<4>"),(int(asize)+127)/128,128,da.p,ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<4>"),(int(bsize)+127)/128,128,db.p,bd.p,z.bm29.p,n,k);ck(cudaGetLastError());},[&](uint32_t* d){scan_launch32(scan_ref32("ada_sparse29<2,2,2,4>"),(m/32)*(n/64),256,da.p,db.p,ad.p,bd.p,z.am29.p,z.bm29.p,m,n,k,dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());},false);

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
    BatchSlot28(int tiles):key(8),bound(8),count(1),hits(tiles),dig(size_t(tiles)*8){}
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
        cache=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native);
        auto l64=toom_table14<64>(),l80=toom_table14<80>();auto p64=v4_pack18(l64),p80=v4_pack18(l80);
        ck(cudaMemcpy(cache->l64.p,l64.data(),l64.size(),cudaMemcpyHostToDevice));ck(cudaMemcpy(cache->l80.p,l80.data(),l80.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(cache->p64.p,p64.data(),p64.size()*8,cudaMemcpyHostToDevice));ck(cudaMemcpy(cache->p80.p,p80.data(),p80.size()*8,cudaMemcpyHostToDevice));
        for(int i=0;i<8;++i)slots.push_back(std::make_unique<BatchSlot28>(tiles));
    }
    auto& z=*cache;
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
    unsigned b_reuse=0;
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);if(!job.a||!job.b)throw std::runtime_error("missing resident operands");
        auto ap=job.a->p,bp=job.b->p;
        bool reuse_b=z.last_b27==job.b&&z.packed_mode==mode;b_reuse+=reuse_b;
        ck(cudaEventRecord(slot.time.a));
        params28<<<1,32>>>(slot.params,slot.key.p,slot.bound.p,slot.count.p);ck(cudaGetLastError());
        // Flat dispatch avoids MSVC C1061 after CUDA host-stub expansion.
        do {
        if(mode=="F780_NATIVE"){
            ck(cudaError_t(pm_f780_pack(ap,z.ad.p,m,k,0,nullptr)));
            if(!reuse_b)ck(cudaError_t(pm_f780_pack(bp,z.bd.p,n,k,1,nullptr)));
            ck(cudaEventRecord(slot.split.a));
            ck(cudaError_t(pm_f780_launch(z.ad.p,z.bd.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,tiles,slot.dig.p,0,nullptr,nullptr)));
            break;
        }
        if(mode=="SCAN22_1x4_SLAB_64"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<1,4,64,false,false,false,false>"),(m/16)*(n/128),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_SLAB_64"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,64,false,false,false,false>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x4_SLAB_64_BOUNDS"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,4,64,false,false,true,false>"),(m/32)*(n/128),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_4x2_SLAB_64_RAW_BOUNDS"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<4,2,64,false,true,true,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_SLAB_64_RAW_BOUNDS_MAD"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,64,false,true,true,true>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_1x4_FUSED_64"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<1,4,64,true,false,false,false>"),(m/16)*(n/128),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_FUSED_64"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,64,true,false,false,false>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,false,false>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x4_FUSED_64"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,4,64,true,false,false,false>"),(m/32)*(n/128),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_4x2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_FUSED_80_RAW"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,80,true,true,false,false>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN22_2x2_FUSED_64_RAW_MAD"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,false,true>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x1_S2_SLAB_64_RAW_BOUNDS"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<1,1,64,2,false,true,true,false>"),(m/16)*(n/32),64,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x1_S4_SLAB_64_RAW_BOUNDS"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<1,1,64,4,false,true,true,false>"),(m/16)*(n/32),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_2x1_S2_SLAB_64_RAW_BOUNDS"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<2,1,64,2,false,true,true,false>"),(m/32)*(n/32),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x2_S2_SLAB_64_RAW_BOUNDS"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<1,2,64,2,false,true,true,false>"),(m/16)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_2x2_S2_SLAB_64_RAW_BOUNDS"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<2,2,64,2,false,true,true,false>"),(m/32)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x1_S2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<1,1,64,2,true,true,false,false>"),(m/16)*(n/32),64,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x1_S4_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<1,1,64,4,true,true,false,false>"),(m/16)*(n/32),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_2x1_S2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<2,1,64,2,true,true,false,false>"),(m/32)*(n/32),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x2_S2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<1,2,64,2,true,true,false,false>"),(m/16)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_2x2_S2_FUSED_64_RAW"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<2,2,64,2,true,true,false,false>"),(m/32)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x2_S2_FUSED_64_MAD"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<1,2,64,2,true,false,false,true>"),(m/16)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN24_1x2_S2_FUSED_80_RAW"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<1,2,80,2,true,true,false,false>"),(m/16)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_4x2_FUSED_64_BOUNDS"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,true,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x2_FUSED_64_BOUNDS"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,true,false,false>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x4_FUSED_64_BOUNDS"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,4,64,true,true,true,false,false>"),(m/32)*(n/128),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_4x2_BCACHE_64_BOUNDS"){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,true,false,true>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x2_BCACHE_64_BOUNDS"){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,true,false,true>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x4_BCACHE_64_BOUNDS"){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,4,64,true,true,true,false,true>"),(m/32)*(n/128),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_4x2_BCACHE_80_BOUNDS_MAD"){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l80.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<4,2,80,true,true,true,true,true>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x2_BCACHE_80_BOUNDS_MAD"){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l80.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,80,true,true,true,true,true>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_1x1_ADAPT3_5"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_adaptive27<1,1>"),(m/16)*(n/32),32,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x1_ADAPT3_5"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_adaptive27<2,1>"),(m/32)*(n/32),64,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_2x2_ADAPT3_5"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_adaptive27<2,2>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN27_4x2_ADAPT3_5"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_adaptive27<4,2>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_4x2_FUSED_64_I32"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,false,false,false,true>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x2_FUSED_64_I32"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,64,true,true,false,false,false,true>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x4_FUSED_64_I32"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,4,64,true,true,false,false,false,true>"),(m/32)*(n/128),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_4x2_FUSED_80_I32"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<4,2,80,true,true,false,false,false,true>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x2_FUSED_80_I32"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<2,2,80,true,true,false,false,false,true>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_4x2_BCACHE_64_I32"){if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan22<4,2,64,true,true,false,false,true,true>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x2_S2_64_I32"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<2,2,64,2,true,true,false,false,true>"),(m/32)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN28_2x1_S2_80_I32"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan24<2,1,80,2,true,true,false,false,true>"),(m/32)*(n/32),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p80.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_SLAB_8W"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan21<8,64,1,false,false>"),mac_blocks,256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_8W"){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan21<8,64,2,false,false>"),mac_blocks,256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_4W"){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan21<4,64,2,false,false>"),mac_blocks,128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_16W"){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan21<16,64,2,false,false>"),mac_blocks,512,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM80_TILE_8W"){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l80.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l80.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan21<8,80,2,false,false>"),mac_blocks,256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_BOUNDS"){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan21<8,64,2,true,false>"),mac_blocks,256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="ADA_TOOM64_TILE_MAD"){scan_encode15<5,2,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,2,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan21<8,64,2,false,true>"),mac_blocks,256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN37_4x2_EST253"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan37<4,2,0,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN37_4x2_MERSENNE"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan37<4,2,1,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN37_4x2_MERSENNE_RANGE"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan37<4,2,2,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN37_4x2_MERSENNE_EARLY"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan37<4,2,3,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN37_4x2_MERSENNE_MASKED"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan37<4,2,4,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN37_4x2_MERSENNE_C2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan37<4,2,1,2,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN37_4x1_MERSENNE"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan37<4,1,1,1,0>"),(m/64)*(n/32),128,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN36_4x2_SINGLE_FAST"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan36<4,2,0,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN36_4x2_DUAL_FAST"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan36<4,2,1,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN36_4x2_DUAL_SCALED"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan36<4,2,2,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN36_4x2_SINGLE_SCALED"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan36<4,2,3,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN36_4x2_SINGLE_PEELED"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan36<4,2,4,1,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN36_4x2_SINGLE_SCALED_C2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan36<4,2,3,2,0>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN36_4x1_SINGLE_SCALED"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan36<4,1,3,1,0>"),(m/64)*(n/32),128,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN35_4x2_FP16_INTERVAL"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan35<4,2,0,1,false>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN35_4x2_FP16_MOD255"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan35<4,2,1,1,false>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN35_4x2_FP16_MOD255_C2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan35<4,2,1,2,false>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN35_4x2_FP16_DUAL"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan35<4,2,2,1,false>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN35_4x1_FP16_MOD255_C2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan35<4,1,1,2,false>"),(m/64)*(n/32),128,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN35_4x2_FP8_TRIPLE"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan35<4,2,3,1,false>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN35_4x2_FP8_TRIPLE_C2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan35<4,2,3,2,false>"),(m/64)*(n/64),256,ap,bp,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x2_ROWPACK_CHUNK2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,2,0,2>"),(m/64)*(n/64),256,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x2_ROWPACK_CHUNK4"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,2,0,4>"),(m/64)*(n/64),256,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x1_ROWPACK_CHUNK2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,1,0,2>"),(m/64)*(n/32),128,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x2_FP16_RADIX512"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,2,1,1>"),(m/64)*(n/64),256,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x2_FP16_RADIX512_C2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,2,1,2>"),(m/64)*(n/64),256,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x1_FP16_RADIX512_C2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,1,1,2>"),(m/64)*(n/32),128,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x2_HIGH8"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,2,2,2>"),(m/64)*(n/64),256,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x2_HIGH9"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,2,3,2>"),(m/64)*(n/64),256,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x2_HIGH9_C1"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,2,3,1>"),(m/64)*(n/64),256,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN34_4x1_HIGH9"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan34<4,1,3,2>"),(m/64)*(n/32),128,ap,bp,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,4,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK2_PRED"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,5,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK2_PRED_MOD"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,6,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_ONEHIT"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,7,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK2_ONEHIT"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,8,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_PRED"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,0,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_PRED_MOD"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,1,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,2,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK_PRED_MOD"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,3,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_2x2_CHUNK"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<2,2,2,false>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_2x4_PRED"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<2,4,0,false>"),(m/32)*(n/128),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_CARRY"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,0,0,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_NARROW_EXP"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,1,0,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_NARROW_I32"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,5,0,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_2x2_NARROW_I32"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<2,2,5,0,false,false>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_EXP"){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,1,1,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_MIN"){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,2,1,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_EXACT"){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,3,1,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_I32"){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,4,1,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_2x2_META_TZ_I32"){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<2,2,4,1,false,false>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_BPACK_TZ_I32"){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<true>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,4,2,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_ABPACK_TZ_I32"){scan_launch32(scan_ref32("encode31<true>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<true>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,4,3,false,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_MAD"){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,4,1,true,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_4x2_META_TZ_SPLIT"){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<4,2,4,1,false,true>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN31_2x4_META_TZ_I32"){scan_launch32(scan_ref32("encode31<false>"),(int(asize)+127)/128,128,ap,z.l64.p,z.ad.p,z.am31.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode31<false>"),(int(bsize)+127)/128,128,bp,z.l64.p,z.bd.p,z.bm31.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_fused31<2,4,4,1,false,false>"),(m/32)*(n/128),256,ap,bp,z.ad.p,z.bd.p,z.am31.p,z.bm31.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_DIRECT_I8_4W"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_direct30<4,false,false,true>"),(tiles+3)/4,128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_DIRECT_I8_PREF_8W"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_direct30<8,false,true,true>"),(tiles+7)/8,256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_DIRECT_F16_4W"){scan_launch32(scan_ref32("encode30_half"),(int(asize)+127)/128,128,ap,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode30_half"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_direct30<4,true,false,true>"),(tiles+3)/4,128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_DIRECT_F16_PREF_8W"){scan_launch32(scan_ref32("encode30_half"),(int(asize)+127)/128,128,ap,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode30_half"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_direct30<8,true,true,true>"),(tiles+7)/8,256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB11_D2"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<1,2,false,false,true,false,true>"),(tiles+0)/1,64,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB12_D2"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<2,2,false,false,true,false,true>"),(tiles+1)/2,96,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D2"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<3,2,false,false,true,false,true>"),(tiles+2)/3,128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D3_COMPACT"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<3,3,false,false,true,true,true>"),(tiles+2)/3,128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D3_PREF"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<3,3,false,true,true,true,true>"),(tiles+2)/3,128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D3_ORDERED"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<3,3,false,true,true,true,false>"),(tiles+2)/3,128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB12_D4_COMPACT"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<2,4,false,true,true,true,true>"),(tiles+1)/2,96,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB12_D2_F16"){scan_launch32(scan_ref32("encode30_half"),(int(asize)+127)/128,128,ap,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode30_half"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<2,2,true,false,true,true,true>"),(tiles+1)/2,96,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB13_D3_F16_PREF"){scan_launch32(scan_ref32("encode30_half"),(int(asize)+127)/128,128,ap,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("encode30_half"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<3,3,true,true,true,true,true>"),(tiles+2)/3,128,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN30_HYB12_D2_REPLAY"){scan_encode15<5,1,16><<<(int(asize)+127)/128,128>>>(ap,z.l64.p,z.ad.p,z.am.p,m,k);if(!reuse_b)scan_encode15<5,1,8><<<(int(bsize)+127)/128,128>>>(bp,z.l64.p,z.bd.p,z.bm.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_hybrid30<2,2,false,false,false,true,true>"),(tiles+1)/2,96,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_I8_DYN7"){scan_launch32(scan_ref32("sparse_pack29<0>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<0>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<4,2,1,0>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S1_I8_DYN7"){scan_launch32(scan_ref32("sparse_pack29<0>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<0>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<2,2,1,0>"),(m/32)*(n/64),128,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_I8_DYN7"){scan_launch32(scan_ref32("sparse_pack29<0>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<0>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<2,2,2,0>"),(m/32)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_I8_FIXED10"){scan_launch32(scan_ref32("sparse_pack29<1>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<1>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<4,2,1,1>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_DUAL10"){scan_launch32(scan_ref32("sparse_pack29<5>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<5>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<4,2,1,5>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_DUAL10"){scan_launch32(scan_ref32("sparse_pack29<5>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<5>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<2,2,2,5>"),(m/32)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_DUAL11"){scan_launch32(scan_ref32("sparse_pack29<6>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<6>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<4,2,1,6>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_DUAL11"){scan_launch32(scan_ref32("sparse_pack29<6>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<6>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<2,2,2,6>"),(m/32)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_F16_DYN10"){scan_launch32(scan_ref32("sparse_pack29<2>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<2>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<4,2,1,2>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_F16_DYN10"){scan_launch32(scan_ref32("sparse_pack29<2>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<2>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<2,2,2,2>"),(m/32)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_4x2_S1_F16_FIXED8"){scan_launch32(scan_ref32("sparse_pack29<3>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<3>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<4,2,1,3>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        if(mode=="SCAN29_2x2_S2_F16_DYN9"){scan_launch32(scan_ref32("sparse_pack29<4>"),(int(asize)+127)/128,128,ap,z.ad.p,z.am29.p,m,k);if(!reuse_b)scan_launch32(scan_ref32("sparse_pack29<4>"),(int(bsize)+127)/128,128,bp,z.bd.p,z.bm29.p,n,k);ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_sparse29<2,2,2,4>"),(m/32)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am29.p,z.bm29.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);ck(cudaGetLastError());break;}
        throw std::runtime_error("unmapped calibrated backend: "+mode);
        } while(false);
        ck(cudaEventRecord(slot.time.b));z.last_b27=job.b;z.packed_mode=mode;
    }
    ck(cudaEventRecord(total.b));ck(cudaEventSynchronize(total.b));
    float total_ms=0;ck(cudaEventElapsedTime(&total_ms,total.a,total.b));
    auto submitted=std::chrono::steady_clock::now();
    std::vector<uint32_t> digest(size_t(tiles)*8);
    std::vector<uint8_t> strip(size_t(32)*k);
    for(size_t i=0;i<batch.size();++i){
        auto& slot=*slots[i];const auto& job=jobs.at(batch[i].first);
        float ms=0,scan=0,pack=0;ck(cudaEventElapsedTime(&ms,slot.time.a,slot.time.b));ck(cudaEventElapsedTime(&scan,slot.split.a,slot.time.b));ck(cudaEventElapsedTime(&pack,slot.time.a,slot.split.a));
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
    return 0;
}
