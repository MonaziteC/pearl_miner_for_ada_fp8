struct ScanBuffers25{
    Buffer<uint8_t> da,db,ad,bd,ha,hb;
    Buffer<Meta15> am,bm;Buffer<ExpPlanes> ea,eb;Buffer<SparseMeta> sma,smb;
    Buffer<uint32_t> dk,dt,count,hits,dig;
    Buffer<uint64_t> p64;Timer timer,split_timer;
    std::vector<uint8_t> last_b;std::shared_ptr<Buffer<uint8_t>> last_b27;std::string packed_mode;
    ScanBuffers25(size_t a,size_t b,int tiles,bool sm120,int m,int n,int k):
      da(a),db(b),ad(sm120?a:3*a),bd(sm120?b:3*b),ha(a),hb(b),am(1),bm(1),
      ea(size_t(m)*(k/32)),eb(size_t(n)*(k/32)),
      sma(size_t(m)*(k/32)),smb(size_t(n)*(k/32)),
      dk(8),dt(8),count(1),hits(tiles),dig(size_t(tiles)*8),p64(256){}
};
static bool sparse_cpu_gate38(const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,
    const std::vector<uint32_t>& ref,int m,int n,int k,const char* shape){
    auto ap=std::vector<ExpPlanes>(a.size()/32),bp=std::vector<ExpPlanes>(b.size()/32);
    for(size_t i=0;i<ap.size();++i)ap[i]=make_planes(a.data()+32*i);
    for(size_t i=0;i<bp.size();++i)bp[i]=make_planes(b.data()+32*i);
    int ng=k/32;bool ok=true;
    for(int width:{7,9,10}){
        std::vector<SparseMeta> am(ap.size()),bm(bp.size());
        for(size_t i=0;i<am.size();++i)am[i]=sparse_meta_cpu(a.data()+32*i,width);
        for(size_t i=0;i<bm.size();++i)bm[i]=sparse_meta_cpu(b.data()+32*i,width);
        size_t bad=0;uint64_t candidates=0,groups=0,empty=0;
        for(int r=0;r<m;++r)for(int c=0;c<n;++c){
            uint32_t prev=0;
            for(int s=0;s<ng;++s){
                size_t ai=size_t(r)*ng+s,bi=size_t(c)*ng+s;
                const uint8_t* ar=a.data()+32*ai;const uint8_t* br=b.data()+32*bi;
                int64_t truth=0,high=0;
                for(int j=0;j<32;++j){
                    int x=fixed_fp8(ar[j]),y=fixed_fp8(br[j]);
                    truth+=int64_t(x)*y;
                    high+=int64_t(high_limb(x,am[ai].shift))*high_limb(y,bm[bi].shift);
                }
                int64_t raw=sparse_restore(ar,br,am[ai],bm[bi],high);
                bad+=raw!=truth;uint32_t mask=am[ai].mask|bm[bi].mask;
                candidates+=pop32(mask);empty+=!mask;++groups;
                prev=plane_replay(ar,br,ap[ai],bp[bi],prev,raw);
            }
            bad+=((prev&0x7fffffffu)?prev:0u)!=ref[size_t(r)*n+c];
        }
        std::printf("[SPARSE_CPU38] shape=%s width=%d bad=%zu groups=%llu candidate_pct=%.6f empty_pct=%.6f %s\n",
            shape,width,bad,(unsigned long long)groups,100.0*candidates/(32.0*groups),100.0*empty/groups,bad?"FAIL":"PASS");
        ok=ok&&!bad;
    }
    return ok;
}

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
    if(calibration)std::printf("[V38_RELEASE] exact_fallbacks=2 exact_sparse_candidates=1 legacy_cuda_objects=0\n");
    int dc=0,tested=0;ck(cudaGetDeviceCount(&dc));bool fail=false;bool single=selected>=0&&mode!="AUTO";
    std::vector<uint32_t> cross;
    static const auto pk64=v4_pack18(toom_table14<64>());
    for(int dev=0;dev<dc;++dev){
        if(selected>=0&&dev!=selected)continue;
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,dev));
        bool native=prop.major==12&&prop.minor==0;
        if(!native&&!(prop.major==8&&prop.minor==9))continue;
        if(!native&&calibration&&!cpu_gate32(a,b,m,n,k))return 4;
        ++tested;ck(cudaSetDevice(dev));
        static std::unique_ptr<ScanBuffers25> resident;
        std::unique_ptr<ScanBuffers25> transient;
        bool fresh=selected<0||!resident;
        if(selected<0)transient=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native,m,n,k);
        else if(!resident)resident=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native,m,n,k);
        auto& z=selected<0?*transient:*resident;
        auto &da=z.da,&db=z.db,&ad=z.ad,&bd=z.bd;
        auto &am=z.am,&bm=z.bm;auto &ea=z.ea,&eb=z.eb;auto &sma=z.sma,&smb=z.smb;auto &ha=z.ha,&hb=z.hb;auto &dk=z.dk,&dt=z.dt,&count=z.count,&hits=z.hits,&dig=z.dig;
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
        bool sparse_gate38_ok=false;
        auto test=[&](const char* name,auto&& prep,auto&& scan,bool fused=false){
            if(single&&mode!=name)return;
            bool experimental=std::string(name).rfind("SCAN38_",0)==0;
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
            if(experimental&&!bestdig.empty()){
                unsigned mismatch_tiles=0,mismatch_words=0;
                for(int id=0;id<tiles;++id){
                    unsigned badwords=0;for(int j=0;j<8;++j)badwords+=got[size_t(id)*8+j]!=bestdig[size_t(id)*8+j];
                    mismatch_tiles+=badwords!=0;mismatch_words+=badwords;
                }
                std::printf("[NATIVE38_DIGEST] backend=%s checked_tiles=%d bad_tiles=%u bad_words=%u\n",name,tiles,mismatch_tiles,mismatch_words);
            }
            if(experimental&&(!sparse_gate38_ok||errors||(calibration&&bestdig.empty()))){
                float gp=measure([&](){run(true);});
                std::printf("[SCAN38_DIAGNOSTIC] device=%d backend=%s scan_ms=%.6f raw_TMAC_s=%.6f digest_errors=%d arithmetic_gate=%d eligible=0 NOT_MINING\n",dev,name,gp,double(m)*n*k/(gp*1e9),errors,int(sparse_gate38_ok));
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

            if(calibration||mode.rfind("SCAN38_",0)==0){
                constexpr int sm=64,sn=64,stress_tiles=(sm/16)*(sn/32);
                std::vector<uint8_t> sa(size_t(sm)*k),sb(size_t(sn)*k);
                uint32_t rng=0x38af176du;auto rnd=[&](){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;};
                for(int side=0;side<2;++side){auto& v=side?sb:sa;
                    for(size_t i=0;i<v.size();++i){unsigned x=rnd()&255;if((x&127)==127)x^=1;int row=int(i/k),j=int(i%k);
                        if(row>=16&&row<32&&j/32%4==0)x=side?126:((j&1)?126:254);
                        if(row>=32&&row<48&&j%5==0)x=0;
                        if(row>=48&&j%7==0)x=side?1:126;v[i]=uint8_t(x);
                    }
                }
                std::vector<uint32_t> dotref(size_t(sm)*sn);
                for(int r=0;r<sm;++r)for(int c=0;c<sn;++c)
                    dotref[size_t(r)*sn+c]=dot(sa.data()+size_t(r)*k,sb.data()+size_t(c)*k,k);
                bool cpu_ok=sparse_cpu_gate38(sa,sb,dotref,sm,sn,k,"V38.2_SPARSE7");
                Buffer<uint8_t> ga(sa.size()),gb(sb.size()),gha(sa.size()),ghb(sb.size());
                Buffer<SparseMeta> gsma(sa.size()/32),gsmb(sb.size()/32);
                Buffer<ExpPlanes> gsea(sa.size()/32),gseb(sb.size()/32);
                Buffer<uint32_t> gd(size_t(stress_tiles)*8),gh(stress_tiles),gc(1);
                ck(cudaMemcpy(ga.p,sa.data(),sa.size(),cudaMemcpyHostToDevice));
                ck(cudaMemcpy(gb.p,sb.data(),sb.size(),cudaMemcpyHostToDevice));
                scan_launch32(scan_ref32("sparse_encode<7>"),(int(sa.size())/32+3)/4,128,ga.p,gha.p,gsma.p,gsea.p,int(sa.size()));
                scan_launch32(scan_ref32("sparse_encode<7>"),(int(sb.size())/32+3)/4,128,gb.p,ghb.p,gsmb.p,gseb.p,int(sb.size()));
                ck(cudaGetLastError());ck(cudaMemset(gc.p,0,4));
                scan_launch32(scan_ref32("ada_scan38_sparse7<4>"),(stress_tiles+3)/4,128,
                    ga.p,gb.p,gha.p,ghb.p,gsma.p,gsmb.p,gsea.p,gseb.p,sm,sn,k,
                    dk.p,dt.p,gc.p,gh.p,gd.p);ck(cudaGetLastError());ck(cudaDeviceSynchronize());
                std::vector<uint32_t> gotstress(size_t(stress_tiles)*8),expectedstress(size_t(stress_tiles)*8);
                ck(cudaMemcpy(gotstress.data(),gd.p,gotstress.size()*4,cudaMemcpyDeviceToHost));
                for(int id=0;id<stress_tiles;++id){
                    int rr=(id/(sn/32))*16,cc=(id%(sn/32))*32;uint32_t msg[16]={};
                    for(int i=0;i<16;++i)for(int j=0;j<32;++j)
                        msg[i]=scan_fold21(msg[i],dot(sa.data()+size_t(rr+i)*k,sb.data()+size_t(cc+j)*k,k));
                    blake3_keyed64(key,msg,expectedstress.data()+size_t(id)*8);
                }
                uint32_t nh=0;ck(cudaMemcpy(&nh,gc.p,4,cudaMemcpyDeviceToHost));
                bool gpu_ok=gotstress==expectedstress&&nh<=uint32_t(stress_tiles);
                if(nh<=uint32_t(stress_tiles)){
                    std::vector<uint32_t> actualhits(nh);if(nh)ck(cudaMemcpy(actualhits.data(),gh.p,4*nh,cudaMemcpyDeviceToHost));
                    std::vector<uint32_t> expectedhits;
                    for(int id=0;id<stress_tiles;++id){bool ok=true;for(int j=7;j>=0;--j){uint32_t v=expectedstress[size_t(id)*8+j];if(v>bound[j]){ok=false;break;}if(v<bound[j])break;}
                        if(ok)expectedhits.push_back((uint32_t(id/(sn/32))<<16)|uint32_t(id%(sn/32)));
                    }
                    std::sort(actualhits.begin(),actualhits.end());std::sort(expectedhits.begin(),expectedhits.end());
                    gpu_ok=gpu_ok&&actualhits==expectedhits;
                }
                sparse_gate38_ok=cpu_ok&&gpu_ok;
                std::printf("[SPARSE38_GATE] fixture=stress cpu=%d gpu=%d tiles=%d hits=%u eligible=%d %s\n",
                    int(cpu_ok),int(gpu_ok),stress_tiles,nh,int(sparse_gate38_ok),sparse_gate38_ok?"PASS":"REJECT");
            }
            if(eligible("SCAN38_SPARSE7_16x32",scan_ref32("ada_scan38_sparse7<4>"),128))
                test("SCAN38_SPARSE7_16x32",[&](){
                    int ab=m*k,bb=n*k;
                    scan_launch32(scan_ref32("sparse_encode<7>"),(ab/32+3)/4,128,da.p,ha.p,sma.p,ea.p,ab);
                    if(!reuse_b)scan_launch32(scan_ref32("sparse_encode<7>"),(bb/32+3)/4,128,db.p,hb.p,smb.p,eb.p,bb);
                    ck(cudaGetLastError());
                },[&](uint32_t* d){
                    scan_launch32(scan_ref32("ada_scan38_sparse7<4>"),(tiles+3)/4,128,
                        da.p,db.p,ha.p,hb.p,sma.p,smb.p,ea.p,eb.p,m,n,k,
                        dk.p,dt.p,count.p,hits.p,d);ck(cudaGetLastError());
                });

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
        cache=std::make_unique<ScanBuffers25>(asize,bsize,tiles,native,m,n,k);
        auto p64=v4_pack18(toom_table14<64>());ck(cudaMemcpy(cache->p64.p,p64.data(),p64.size()*8,cudaMemcpyHostToDevice));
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
        if(mode=="SCAN32_4x2_CHUNK2"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,4,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN32_4x2_CHUNK2_PRED"){ck(cudaEventRecord(slot.split.a));scan_launch32(scan_ref32("ada_scan32<4,2,5,false>"),(m/64)*(n/64),256,ap,bp,z.ad.p,z.bd.p,z.am.p,z.bm.p,z.p64.p,m,n,k,slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p,nullptr);ck(cudaGetLastError());break;}
        if(mode=="SCAN38_SPARSE7_16x32"){
            int ab=int(asize),bb=int(bsize);
            scan_launch32(scan_ref32("sparse_encode<7>"),(ab/32+3)/4,128,ap,z.ha.p,z.sma.p,z.ea.p,ab);
            if(!reuse_b)scan_launch32(scan_ref32("sparse_encode<7>"),(bb/32+3)/4,128,bp,z.hb.p,z.smb.p,z.eb.p,bb);
            ck(cudaGetLastError());ck(cudaEventRecord(slot.split.a));
            scan_launch32(scan_ref32("ada_scan38_sparse7<4>"),(tiles+3)/4,128,
                ap,bp,z.ha.p,z.hb.p,z.sma.p,z.smb.p,z.ea.p,z.eb.p,m,n,k,
                slot.key.p,slot.bound.p,slot.count.p,slot.hits.p,slot.dig.p);
            ck(cudaGetLastError());break;
        }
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
