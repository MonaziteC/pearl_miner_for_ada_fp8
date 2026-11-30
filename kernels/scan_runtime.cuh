#pragma once
inline std::vector<uint8_t> read(const std::string& path,size_t expected){
    std::ifstream f(path,std::ios::binary);if(!f)throw std::runtime_error("cannot open "+path);
    std::vector<uint8_t> v(expected);f.read(reinterpret_cast<char*>(v.data()),expected);
    if(size_t(f.gcount())!=expected||f.peek()!=EOF)throw std::runtime_error("incorrect fixture length "+path+" expected="+std::to_string(expected)+" read="+std::to_string(f.gcount()));
    return v;
}
inline uint32_t le(const uint8_t* p){
    return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
inline void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buffer{
    T* p=nullptr;explicit Buffer(size_t n){ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Buffer(){if(p)cudaFree(p);} Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
struct Timer{
    cudaEvent_t a{},b{};Timer(){ck(cudaEventCreate(&a));ck(cudaEventCreate(&b));}
    ~Timer(){cudaEventDestroy(a);cudaEventDestroy(b);}
};
