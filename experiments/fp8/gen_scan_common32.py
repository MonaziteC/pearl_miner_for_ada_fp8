# Generate canonical helper prelude; fail closed if markers move.
from pathlib import Path
import json
specs = json.loads("[[\"experiments/fp8/probe.cu\",\"#define HD __host__ __device__\",\"__global__ void exact_kernel\"],[\"experiments/fp8/probe.cu\",\"HD inline int fixed_fp8(\",\"// Raw exact integer dot\"],[\"experiments/fp8/probe.cu\",\"__device__ inline uint32_t half2bits(\",\"__device__ inline void mma_half(\"],[\"experiments/fp8/probe.cu\",\"HD inline uint32_t rotr(\",\"#include \\\"../../kernels/scan_runtime.cuh\\\"\"],[\"experiments/fp8/fast_exact.cuh\",\"__device__ __forceinline__ uint32_t finish_normal(\",\"static std::vector<uint16_t> make_prod_lut(\"],[\"experiments/fp8/plane_exact.cuh\",\"struct ExpPlanes {\",\"HD inline uint32_t plane_replay(\"],[\"experiments/fp8/plane_exact.cuh\",\"HD inline uint32_t plane_replay(\",\"static std::vector<ExpPlanes> host_planes(\"],[\"experiments/fp8/factor_exact.cuh\",\"HD inline uint16_t scaled_half_bits(\",\"HD inline void factor_limbs(\"],[\"experiments/fp8/factor_exact.cuh\",\"__device__ __forceinline__ uint32_t factor_load4(\",\"__device__ __forceinline__ void asym_mma(\"],[\"experiments/fp8/adjacent_exact.cuh\",\"struct AFrag {\",\"template<int WARPS,int R,int C,bool FACTOR\"],[\"experiments/fp8/toom_exact.cuh\",\"template<int B> HD inline int toom_weight14(\",\"template<int B> static bool toom_cpu_gate14(\"],[\"experiments/fp8/layout_exact.cuh\",\"struct Meta15 {\",\"static bool bound15_gate(\"],[\"experiments/fp8/pipeline_exact.cuh\",\"HD inline uint32_t replay13(\",\"static bool replay13_cpu_gate(\"],[\"experiments/fp8/sparse_high.cuh\",\"struct SparseMeta {\",\"static bool sparse_cpu_gate(\"],[\"experiments/fp8/sparse_high.cuh\",\"template<int WIDTH> __global__ void sparse_encode(\",\"template<int WARPS,int WIDTH> __global__ void sparse_high_kernel(\"],[\"experiments/v4bridge/gpu_replay.cuh\",\"static std::vector<uint64_t> v4_pack18(\",\"__device__ __forceinline__ ExpPlanes v4_planes18(\"]]")
root = Path(__file__).resolve().parents[2]
parts = ["#pragma once\n#include <cuda_runtime.h>\n#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <fstream>\n#include <vector>\n#include <string>\n#include <chrono>\n#include <stdexcept>\n#include <algorithm>\n#include <memory>\n#include <map>\n#include <cmath>\n#include <tuple>\n#include <cstddef>\n"]
for path, start, end in specs:
    s = (root/path).read_text(encoding="utf-8")
    a = s.index(start)
    b = s.index(end, a+len(start))
    part = s[a:b]
    if path.endswith("layout_exact.cuh"):
        part = part.replace("void encode15(", "void scan_encode15(")
    parts.append(part)
parts.append('#include "scan_shared_ops.cuh"\n')
out = root/"build/generated/scan_common.cuh"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(("\n".join(parts)).encode("utf-8"))
print("[BUILD32] canonical helper bytes", out.stat().st_size)
