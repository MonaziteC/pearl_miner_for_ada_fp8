// SPDX-License-Identifier: ISC
// One owner, one compute stream, one CUDA transfer stream. No extra work lease.
// Included only by the production dispatcher after the V64 sidecar functions.
#include "ada_v65_layout.h"
#include "ada_v65_mode.h"

template<class T> struct V65Pinned{
    T* p=nullptr;
    explicit V65Pinned(size_t n){ck(cudaMallocHost(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~V65Pinned(){if(p)cudaFreeHost(p);}
    V65Pinned(const V65Pinned&)=delete;V65Pinned& operator=(const V65Pinned&)=delete;
};
struct V65Stream{
    cudaStream_t s{};
    V65Stream(){ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));}
    ~V65Stream(){if(s)cudaStreamDestroy(s);}
    V65Stream(const V65Stream&)=delete;V65Stream& operator=(const V65Stream&)=delete;
};
struct V65Event{
    cudaEvent_t e{};
    V65Event(){ck(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));}
    ~V65Event(){if(e)cudaEventDestroy(e);}
    V65Event(const V65Event&)=delete;V65Event& operator=(const V65Event&)=delete;
};
struct V65Half{
    Buffer<uint32_t> digest{size_t(v65::half_tiles)*8},hits{v65::half_tiles},count{1};
    V65Pinned<uint32_t> h_digest{size_t(v65::half_tiles)*8},h_hits{v65::half_tiles},h_count{1};
    V65Event made,copied;
    Timer kernel,transfer;
};
struct V65Slot{
    const int device;
    V65Stream compute,copy;
    V65Event input_ready,samples_ready;
    Timer prep,strips;
    Timer epoch;
    V65Half half[2];
    Buffer<uint32_t> key{8},bound{8};
    Buffer<uint64_t> lut{256};
    V65Pinned<uint8_t> h_strips{2*v65::sample_bytes};
    explicit V65Slot(int dev,const std::vector<uint64_t>& table):device(dev){
        ck(cudaMemcpy(lut.p,table.data(),table.size()*sizeof(uint64_t),cudaMemcpyHostToDevice));
    }
};
struct V65Receipt{
    std::vector<uint32_t> digest,hits;
    const uint8_t* strips=nullptr; // valid up to the next B request on this owner
    double enqueue_ms=0,wait0_ms=0,verify0_ms=0,wait1_ms=0,verify1_ms=0;
    double prep_ms=0,strips_ms=0,kernel0_ms=0,kernel1_ms=0,async_copy_interval_ms=0;
    bool rebuilt_b=false;
};
static V65Slot& v65_slot(int dev){
    static std::unique_ptr<V65Slot> slot;
    if(!slot){
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop,dev));
        if(prop.major!=8||prop.minor!=9||prop.asyncEngineCount<1)
            throw std::runtime_error("V65 overlap requires SM89 with a CUDA copy engine");
        slot=std::make_unique<V65Slot>(dev,pack59_lut());
    }
    if(slot->device!=dev)throw std::runtime_error("V65 overlap slot belongs to another device");
    return *slot;
}
static void v65_collect_half(const V65Half& z,int slab,const uint32_t* bound,V65Receipt& out,bool with_digest){
    const uint32_t count=*z.h_count.p;
    if(count>v65::half_tiles)throw std::runtime_error("V65 hit overflow");
    std::vector<uint32_t> hits,expected;
    hits.reserve(count);expected.reserve(count);
    for(uint32_t i=0;i<count;++i){
        const uint32_t hit=z.h_hits.p[i];
        if(!v65::valid_local_hit(hit))throw std::runtime_error("V65 local hit out of range");
        hits.push_back(v65::global_hit(slab,hit));
    }
    if(with_digest)for(int i=0;i<v65::half_tiles;++i){
        const uint32_t* got=z.h_digest.p+size_t(i)*8;
        bool ok=true;
        for(int j=7;j>=0;--j){if(got[j]>bound[j]){ok=false;break;}if(got[j]<bound[j])break;}
        if(ok)expected.push_back(v65::packed_tile(slab,i));
        std::copy_n(got,8,out.digest.data()+size_t(v65::global_tile(slab,i))*8);
    }
    std::sort(hits.begin(),hits.end());
    if((with_digest&&hits!=expected)||std::adjacent_find(hits.begin(),hits.end())!=hits.end())
        throw std::runtime_error("V65 full digest/hit mismatch or duplicate");
    out.hits.insert(out.hits.end(),hits.begin(),hits.end());
}
static V65Receipt v65_receipt(const ResidentJob27& job,int dev,const uint32_t* key,const uint32_t* bound,
                             const uint32_t (&sample)[2],bool with_digest=true){
    using clock=std::chrono::steady_clock;
    auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
    if(!job.a||!job.b||sample[0]>=v65::tiles||sample[1]>=v65::tiles)
        throw std::runtime_error("V65 receipt lost exact operand/sample identity");
    auto& z=v65_slot(dev);
    auto& xp=xplane64_buffers(dev);
    auto onset=clock::now();
    V65Receipt out;
    if(with_digest)out.digest.resize(size_t(v65::tiles)*8);
    const auto ap=job.a->p,bp=job.b->p;
    try{
        ck(cudaMemcpy(z.key.p,key,32,cudaMemcpyHostToDevice));
        ck(cudaMemcpy(z.bound.p,bound,32,cudaMemcpyHostToDevice));
        ck(cudaEventRecord(z.epoch.a));
        ck(cudaEventRecord(z.input_ready.e));  // raw Q/F operands are complete and immutable
        ck(cudaStreamWaitEvent(z.copy.s,z.input_ready.e,0));
        ck(cudaEventRecord(z.strips.a,z.copy.s));
        for(int i=0;i<2;++i){
            auto dst=z.h_strips.p+size_t(i)*v65::sample_bytes;
            ck(cudaMemcpyAsync(dst,ap+size_t(v65::row(sample[i]))*v65::strip_a,v65::strip_a,cudaMemcpyDeviceToHost,z.copy.s));
            ck(cudaMemcpyAsync(dst+v65::strip_a,bp+size_t(v65::column(sample[i]))*v65::strip_b,v65::strip_b,cudaMemcpyDeviceToHost,z.copy.s));
        }
        ck(cudaEventRecord(z.strips.b,z.copy.s));
        ck(cudaEventRecord(z.samples_ready.e,z.copy.s));
        ck(cudaEventRecord(z.prep.a));
        xplane64_a(xp,ap);out.rebuilt_b=xplane64_b(xp,job.b);
        ck(cudaEventRecord(z.prep.b));
        ck(cudaStreamWaitEvent(z.compute.s,z.prep.b,0));
        for(int i=0;i<2;++i){
            auto& h=z.half[i];
            ck(cudaMemsetAsync(h.count.p,0,sizeof(uint32_t),z.compute.s));
            ck(cudaMemsetAsync(h.hits.p,0,size_t(v65::half_tiles)*sizeof(uint32_t),z.compute.s));
            ck(cudaEventRecord(h.kernel.a,z.compute.s));
            // Both halves launch the existing byte-identical V64 XPlane kernel.
            scan_launch32_on(scan_ref32(ADA_V64_FN),(v65::m/64)*(v65::half_n/64),256,z.compute.s,
                ap,bp+size_t(i)*v65::half_n*v65::k,
                reinterpret_cast<const uint8_t*>(xp.a.p),
                reinterpret_cast<const uint8_t*>(xp.b.p+v65::b_mask_offset(i)),
                nullptr,nullptr,z.lut.p,v65::m,v65::half_n,v65::k,z.key.p,z.bound.p,h.count.p,h.hits.p,with_digest?h.digest.p:nullptr,nullptr,nullptr);
            ck(cudaGetLastError());
            ck(cudaEventRecord(h.kernel.b,z.compute.s));
            ck(cudaEventRecord(h.made.e,z.compute.s));
            ck(cudaStreamWaitEvent(z.copy.s,h.made.e,0));
            ck(cudaEventRecord(h.transfer.a,z.copy.s));
            if(with_digest)ck(cudaMemcpyAsync(h.h_digest.p,h.digest.p,size_t(v65::half_tiles)*32,cudaMemcpyDeviceToHost,z.copy.s));
            ck(cudaMemcpyAsync(h.h_count.p,h.count.p,sizeof(uint32_t),cudaMemcpyDeviceToHost,z.copy.s));
            ck(cudaMemcpyAsync(h.h_hits.p,h.hits.p,size_t(v65::half_tiles)*4,cudaMemcpyDeviceToHost,z.copy.s));
            ck(cudaEventRecord(h.transfer.b,z.copy.s));
            ck(cudaEventRecord(h.copied.e,z.copy.s));
        }
        auto submit=clock::now();
        ck(cudaEventSynchronize(z.half[0].copied.e));
        auto first=clock::now();
        v65_collect_half(z.half[0],0,bound,out,with_digest);
        auto checked=clock::now();
        ck(cudaEventSynchronize(z.half[1].copied.e));
        ck(cudaEventSynchronize(z.samples_ready.e));
        auto second=clock::now();
        v65_collect_half(z.half[1],1,bound,out,with_digest);
        std::sort(out.hits.begin(),out.hits.end()); // original packed lexical order
        out.strips=z.h_strips.p;
        out.enqueue_ms=ms(onset,submit);out.wait0_ms=ms(submit,first);out.verify0_ms=ms(first,checked);
        out.wait1_ms=ms(checked,second);out.verify1_ms=ms(second,clock::now());
        float tm=0;
        ck(cudaEventElapsedTime(&tm,z.prep.a,z.prep.b));out.prep_ms=tm;
        ck(cudaEventElapsedTime(&tm,z.strips.a,z.strips.b));out.strips_ms=tm;
        ck(cudaEventElapsedTime(&tm,z.half[0].kernel.a,z.half[0].kernel.b));out.kernel0_ms=tm;
        ck(cudaEventElapsedTime(&tm,z.half[1].kernel.a,z.half[1].kernel.b));out.kernel1_ms=tm;
        auto point=[&](cudaEvent_t e){float v=0;ck(cudaEventElapsedTime(&v,z.epoch.a,e));return v;};
        const auto c0=point(z.half[0].transfer.a),c1=point(z.half[0].transfer.b);
        const auto k0=point(z.half[1].kernel.a),k1=point(z.half[1].kernel.b);
        out.async_copy_interval_ms=std::max(0.0f,std::min(c1,k1)-std::max(c0,k0));
    }catch(...){
        // Fail closed and release the outstanding GPU reads before raw
        // resident references can be dropped. The original host IO watchdog
        // still bounds the whole B request including cleanup.
        (void)cudaDeviceSynchronize();
        throw;
    }
    return out;
}
