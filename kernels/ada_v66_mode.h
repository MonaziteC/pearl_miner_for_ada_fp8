// SPDX-License-Identifier: ISC
#pragma once
#include <cstdlib>
#include <cstring>
#include <stdexcept>
static constexpr const char* ADA_V66_BACKEND="SCAN32_4x2_V66_K32_PREFETCH";
inline bool ada_v66_trial(){
    const char* mode=std::getenv("PEARL_ADA_V66_ARM");
    if(!mode||!std::strcmp(mode,"control"))return false;
    if(!std::strcmp(mode,"prefetch"))return true;
    throw std::runtime_error("PEARL_ADA_V66_ARM must be control or prefetch");
}
