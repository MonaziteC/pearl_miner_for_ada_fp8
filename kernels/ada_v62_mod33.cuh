// SPDX-License-Identifier: ISC
// V62: retain the Toom split through ordered Blackwell K32 carry.
// Requires the finite E4M3, K <= 4096, zero-initial-carry production domain.
// Proof and signed ranges are in docs/algorithm-proposals/V62-split-signed33.md.
#pragma once
static_assert((int32_t(-1)>>1)==-1,"V62 requires arithmetic signed right shifts");
HD inline uint32_t v62_qmod(uint32_t low,int32_t top,int sh){
    // The low word is already formed modulo 2^32.
    if(sh<0)return low<<(-sh);
    const uint32_t upper=uint32_t(top>>20);
#ifdef __CUDA_ARCH__
    return __funnelshift_r(low,upper,uint32_t(sh));
#else
    return sh==0?low:((low>>sh)|(upper<<(32-sh)));
#endif
}
HD inline uint32_t v62_finish_split33(int32_t low,int32_t high,int32_t residue,int anchor,
                                     uint32_t carry_mag,bool carry_negative){
    const int sh=anchor-7;
    const int32_t z=low-residue;
    const int32_t top=high+(z>>12);
    const uint32_t bottom=uint32_t(z)+(uint32_t(high)<<12);
    const uint32_t q=v62_qmod(bottom,top,sh);
    // A carry that truncated to zero is not a negative operand.
    const int32_t c=carry_negative?-int32_t(carry_mag):int32_t(carry_mag);
    const uint32_t qhi=uint32_t(top>>31);
    const uint32_t chi=uint32_t(c>>31);
    uint32_t sum,sign;
#ifdef __CUDA_ARCH__
    // Deliberately bind the two add words, not a general signed64 value.
    // Since the exact magnitude is below 2^32, its high word is 0 or -1.
    asm("{.reg .u32 tmp_lo,tmp_hi;\n\t"
        "add.cc.u32 tmp_lo,%2,%3;\n\t"
        "addc.u32 tmp_hi,%4,%5;\n\t"
        "mov.u32 %0,tmp_lo;\n\t"
        "mov.u32 %1,tmp_hi;\n\t"
        "}" : "=r"(sum),"=r"(sign) : "r"(q),"r"(uint32_t(c)),"r"(qhi),"r"(chi));
#else
    sum=q+uint32_t(c);
    sign=qhi+chi+uint32_t(sum<q);
#endif
    uint32_t mag=(sum^sign)-sign;
    if(!mag)return 0;
#ifdef __CUDA_ARCH__
    // Hardware u32 -> FP32 RTZ performs the exact same 24-bit mantissa cut.
    const uint32_t fbits=__float_as_uint(__uint2float_rz(mag));
#else
    const int width=bits(mag);
    mag=width>24?mag>>(width-24):mag<<(24-width);
    const uint32_t fbits=(uint32_t(width+126)<<23)|(mag&0x7fffffu);
#endif
    // Exact power-of-two scaling implemented as exponent translation. Finite
    // nonzero K32 outputs are normal; therefore it cannot touch sign/mantissa.
    const uint32_t adjusted=fbits+((uint32_t(anchor)-25u)<<23);
    return (sign&0x80000000u)|adjusted;
}
