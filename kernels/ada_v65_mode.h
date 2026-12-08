// SPDX-License-Identifier: ISC
#pragma once
#include <cstdlib>
#include <cstring>
#include <stdexcept>
inline bool ada_v65_overlap(){
    const char* mode=std::getenv("PEARL_ADA_V65_RECEIPT");
    if(!mode||!*mode||!std::strcmp(mode,"sync"))return false;
    if(!std::strcmp(mode,"overlap"))return true;
    throw std::runtime_error("PEARL_ADA_V65_RECEIPT must be sync or overlap");
}
