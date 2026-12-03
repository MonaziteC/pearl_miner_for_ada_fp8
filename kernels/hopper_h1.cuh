#pragma once
// Offline only: Hopper K32 14-bit atom, K128 reset + FP32 RNE promotion.
__device__ __forceinline__ int h1_align(Term p,int a){
    int d=a-p.exp;if(!p.sig||d>=32)return 0;
    int v=int((p.sig>>10)>>d);return p.neg?-v:v;
}
__device__ __forceinline__ uint32_t h1_norm(int s,int a){
    if(!s)return 0;uint32_t mag=uint32_t(s<0?-s:s);
    int w=32-__clz(mag),e=a+w-14;
    mag=w>14?mag>>(w-14):mag<<(14-w);
    return (s<0?0x80000000u:0u)|(uint32_t(e+127)<<23)|((mag<<10)&0x7fffffu);
}
__global__ void h1_exact(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k){
    int lane=threadIdx.x&31,cell=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(cell>=m*n)return;
    const uint8_t* ar=a+size_t(cell/n)*k,*br=b+size_t(cell%n)*k;
    uint32_t local=0;float total=0;
    for(int s=0;s<k;s+=32){
        Term p=product(ar[s+lane],br[s+lane]),ct=carry(local);
        int mx=__reduce_max_sync(0xffffffffu,p.sig?p.exp:-139);
        if(ct.sig&&ct.exp>mx)mx=ct.exp;
        int v=h1_align(p,mx);if(lane==0)v+=h1_align(ct,mx);
        local=h1_norm(__reduce_add_sync(0xffffffffu,v),mx);
        if((s&127)==96||s+32==k){total=__fadd_rn(total,__uint_as_float(local));local=0;}
    }
    if(lane==0)out[cell]=total==0.0f?0u:__float_as_uint(total);
}
__global__ void h1_native(const uint8_t* a,const uint8_t* b,uint32_t* out,int m,int n,int k){
    int lane=threadIdx.x&31,g=lane>>2,t=lane&3,tile=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(tile>=(m/16)*(n/8))return;
    int r=tile/(n/8)*16,c=tile%(n/8)*8;float z[4]={},total[4]={};
    for(int s=0;s<k;s+=32){
        auto af=adj_a8(a+size_t(r+g)*k+s+4*t,k);auto bf=adj_b8(b+size_t(c+g)*k+s+4*t);
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
         : "+f"(z[0]),"+f"(z[1]),"+f"(z[2]),"+f"(z[3]):"r"(af.v[0]),"r"(af.v[1]),"r"(af.v[2]),"r"(af.v[3]),"r"(bf.v[0]),"r"(bf.v[1]));
        if((s&127)==96||s+32==k){
#pragma unroll
            for(int q=0;q<4;++q){total[q]=__fadd_rn(total[q],z[q]);z[q]=0;}
        }
    }
#pragma unroll
    for(int q=0;q<4;++q){int row=r+g+(q>=2?8:0),col=c+2*t+(q&1);
        out[size_t(row)*n+col]=total[q]==0.0f?0u:__float_as_uint(total[q]);}
}
// Independent scalar oracle using binary scaling rather than integer GPU shifts.
static uint32_t h1_host_dot(const uint8_t* a,const uint8_t* b,int k){
    float local=0,total=0;
    for(int s=0;s<k;s+=32){
        uint32_t cb;std::memcpy(&cb,&local,4);
        int anchor=local==0?-139:int((cb>>23)&255)-127;double p[32];
        for(int i=0;i<32;++i){
            unsigned x=a[s+i],y=b[s+i],ex=(x>>3)&15,ey=(y>>3)&15;
            unsigned mx=(x&7)+(ex?8:0),my=(y&7)+(ey?8:0);
            int e=int(ex?ex:1)+int(ey?ey:1)-14;
            p[i]=std::ldexp(double(mx*my),e-6)*(((x^y)&128)?-1.0:1.0);
            if(p[i]!=0&&e>anchor)anchor=e;
        }
        double scale=std::ldexp(1.0,13-anchor),sum=std::trunc(double(local)*scale);
        for(double x:p)sum+=std::trunc(x*scale);
        if(sum==0)local=0;
        else{double val=std::ldexp(sum,anchor-13);int e=0;double f=std::frexp(std::fabs(val),&e);
            local=float(std::ldexp(std::floor(std::ldexp(f,14)),e-14)*(val<0?-1:1));}
        if((s&127)==96||s+32==k){total=float(double(total)+double(local));local=0;}
    }
    if(total==0)total=0;uint32_t u;std::memcpy(&u,&total,4);return u;
}
static void h1_benchmark(const uint8_t* a,const uint8_t* b,const std::vector<uint8_t>& ha,const std::vector<uint8_t>& hb,int m,int n,int k,int dev){
    constexpr int sm=128,sn=512;
    if(m<sm||n<sn||k!=4096||ha.size()<size_t(sm)*k||hb.size()<size_t(sn)*k)throw std::runtime_error("H1 fixture unavailable");
    Buffer<uint32_t> exact(size_t(sm)*sn),approx(size_t(sm)*sn);Timer timer;
    auto measure=[&](auto launch){
        launch();ck(cudaGetLastError());ck(cudaDeviceSynchronize());float ts[3];
        for(int j=0;j<3;++j){ck(cudaEventRecord(timer.a));launch();ck(cudaGetLastError());ck(cudaEventRecord(timer.b));ck(cudaEventSynchronize(timer.b));ck(cudaEventElapsedTime(ts+j,timer.a,timer.b));}
        std::sort(ts,ts+3);return ts[1];
    };
    float ex_ms=measure([&](){h1_exact<<<(sm*sn+7)/8,256>>>(a,b,exact.p,sm,sn,k);});
    float ap_ms=measure([&](){h1_native<<<((sm/16)*(sn/8)+7)/8,256>>>(a,b,approx.p,sm,sn,k);});
    std::vector<uint32_t> ex(size_t(sm)*sn),ap(ex.size());
    ck(cudaMemcpy(ex.data(),exact.p,ex.size()*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(ap.data(),approx.p,ap.size()*4,cudaMemcpyDeviceToHost));
    std::vector<uint8_t> fa(1024,0),fb(1024,0x38);std::fill(fa.begin(),fa.begin()+128,0x78);std::fill(fa.begin()+128,fa.begin()+256,0x38);
    float f=32896.0f;uint32_t fu;std::memcpy(&fu,&f,4);
    if(h1_host_dot(fa.data(),fb.data(),1024)!=fu)throw std::runtime_error("H1 reset fixture FAIL");
    unsigned bad=0,match=0;
    for(unsigned i=0;i<256;++i){size_t cell=(size_t(i)*40503u+17u)%ex.size();bad+=ex[cell]!=h1_host_dot(ha.data()+(cell/sn)*k,hb.data()+(cell%sn)*k,k);}
    double abs_sum=0,max_abs=0;
    for(size_t i=0;i<ex.size();++i){match+=ex[i]==ap[i];float x,y;std::memcpy(&x,&ex[i],4);std::memcpy(&y,&ap[i],4);double err=std::fabs(double(x)-double(y));abs_sum+=err;max_abs=std::max(max_abs,err);}
    std::printf("[H1_GATE] device=%d reference=H100_CPU_model reset_fixture=PASS cpu_cells=256 cpu_bad=%u %s\n",dev,bad,bad?"FAIL":"PASS");
    if(bad)throw std::runtime_error("H1 GPU reference mismatch");
    std::printf("[H1_BENCH] device=%d scope=offline_B200_quantized_input M=%d N=%d K=%d exact_ms=%.6f exact_TMAC_s=%.6f native_ms=%.6f native_TMAC_s=%.6f\n",dev,sm,sn,k,ex_ms,double(sm)*sn*k/(ex_ms*1e9),ap_ms,double(sm)*sn*k/(ap_ms*1e9));
    std::printf("[H1_NATIVE_COMPARE] cells=%zu match=%u mismatch=%zu match_pct=%.6f mean_abs_error=%.9g max_abs_error=%.9g mining_eligible=0\n",ex.size(),match,ex.size()-match,100.0*match/ex.size(),abs_sum/ex.size(),max_abs);
    Buffer<uint32_t> full(size_t(m)*n);
    float full_ms=measure([&](){h1_native<<<((m/16)*(n/8)+7)/8,256>>>(a,b,full.p,m,n,k);});
    std::printf("[H1_NATIVE_FULL] device=%d M=%d N=%d K=%d ms=%.6f TMAC_s=%.6f approximate=1 mining_eligible=0\n",dev,m,n,k,full_ms,double(m)*n*k/(full_ms*1e9));
}
