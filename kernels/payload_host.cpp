// SPDX-License-Identifier: ISC
// Stable host adapter. The CUDA engine and algorithm live in fp8-payload.dll.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <filesystem>

using version_fn = unsigned int (__cdecl *)(void);
using run_fn = int (__cdecl *)(int, char**);

int main(int argc, char** argv) {
    wchar_t module_path[32768]{};
    const DWORD n = GetModuleFileNameW(nullptr, module_path, DWORD(std::size(module_path)));
    if (!n || n >= DWORD(std::size(module_path))) {
        std::fprintf(stderr, "[PAYLOAD] ERROR GetModuleFileNameW failed: %lu\n", GetLastError());
        return 126;
    }

    const auto dll_path = std::filesystem::path(module_path).parent_path() / L"fp8-payload.dll";
    HMODULE module = LoadLibraryExW(dll_path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!module) {
        std::fprintf(stderr, "[PAYLOAD] ERROR cannot load fp8-payload.dll (Win32 error %lu). Extract the compatible online payload beside fp8-engine.exe.\n", GetLastError());
        return 126;
    }

    auto abi = reinterpret_cast<version_fn>(GetProcAddress(module, "pm_payload_abi_version"));
    auto version = reinterpret_cast<version_fn>(GetProcAddress(module, "pm_payload_algorithm_version"));
    auto run = reinterpret_cast<run_fn>(GetProcAddress(module, "pm_payload_run"));
    if (!abi || !version || !run) {
        std::fprintf(stderr, "[PAYLOAD] ERROR required ABI exports are missing\n");
        return 126;
    }

    const unsigned int abi_version = abi();
    const unsigned int algorithm_version = version();
    if (abi_version != 1u || algorithm_version == 0u) {
        std::fprintf(stderr, "[PAYLOAD] ERROR invalid payload version: required_abi=1 payload_abi=%u algorithm=%u\n", abi_version, algorithm_version);
        return 126;
    }

    if (argc == 2 && std::strcmp(argv[1], "--payload-info") == 0) {
        std::printf("PAYLOAD_INFO abi=%u algorithm=%u file=fp8-payload.dll\n", abi_version, algorithm_version);
        return 0;
    }

    // Do not write to stdout here: --gpu-loop26 uses stdout as a binary pipe.
    std::fprintf(stderr, "[PAYLOAD] HOST_LOAD PASS file=fp8-payload.dll abi=%u algorithm=v%u\n", abi_version, algorithm_version);
    return run(argc, argv);
}
