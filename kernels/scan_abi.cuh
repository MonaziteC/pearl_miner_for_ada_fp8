#pragma once
struct Sparse29{ExpPlanes p;uint32_t miss,low;int shift,hi;};
struct Meta31 {
    ExpPlanes ep;
    ProductPlanes tz; // 5 bitplanes, ctz(abs(fixed_fp8)), zero excluded
    uint32_t range;   // [4:0] min exponent, [9:5] max exponent, [14:10] min ctz
};
struct Stats31{
    unsigned long long groups=0,empty=0,carry_anchor=0,no_residue=0,candidates=0,nonzero=0,narrow=0,bad=0;
};

struct WarpStats32 { unsigned long long calls=0,all_clear=0,mixed=0,all_residue=0,lanes_residue=0,loop_max_sum=0,carry_all=0,carry_lanes=0; };
bool digit_gate27();
bool sparse_all_gate29(const std::vector<uint8_t>&,const std::vector<uint8_t>&);
bool arithmetic30_cpu();
bool cpu_gate31(const std::vector<uint8_t>&,const std::vector<uint8_t>&,int,int,int);
const void* scan_lookup_base(const char*);
const void* scan_lookup_29(const char*);
const void* scan_lookup_30(const char*);
const void* scan_lookup_31(const char*);
const void* scan_lookup_32(const char*);
