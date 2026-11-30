Pearl V4 Test - One-click Windows package

1. Extract the ENTIRE archive into a writable directory.
2. Close mining software for an idle benchmark, then double-click Pearl-V4-Test.exe.
3. The console shows live CPU/GPU progress and official proof verification.
4. Explorer selects the automatically saved log on completion.
   Send logs/<timestamp>/pearl-v4-test.log for analysis.
5. Press Enter to close the console.

No PowerShell, Python, WSL, additional download, wallet, network or administrator privileges required for the test. The NVIDIA driver must support CUDA 12.8.1 compiled SM89/SM120 binaries. The launcher resolves its own directory; every run gets separate logs and GPU results. Failures are logged; old results are never reused. Only SM89 runs our simulated backend; SM120 runs native FP8 reference. GPU detection is automatic. CI exercises the exact packaged launcher with --self-test (CPU only), including launch from another working directory and log creation.

Official source pinned at https://github.com/pearl-research-labs/pearl/commit/78adf84e71ac24abc01f0174882a6efd329daf4c.
1024 independent dense 16x16x1024 candidates, each with its own proposed header. Official verifier rules unchanged. Tests compare cells, folded messages, digests, difficulty decisions and independently re-open GPU hits. Timed scope is preloaded encode/GEMM/Jackpot, not full pool mining or ZK proof generation. No network submission. Engine and verifier are included as helper executables; launch only Pearl-V4-Test.exe.

V4.17: 1024 fresh independent official candidates per bundle; 12 Ada modes (including original baseline), one native SM120 reference. Five-MMA exact computation with per-job A fragment reuse across two column tiles, slab/tile layouts, CTA tuning, optional exponent bounds, radix80, and parallel row fold with unchanged keyed BLAKE3. All modes validate full matrix, messages and hashes against official data; the best passing mode supplies the result file for the official verifier. A failing mode still fails the overall run. V4_STAGE17 reports separate encode/GEMM/Jackpot timings, not additive stages. Same preloaded replay scope, no pool or proof production. One-click workflow unchanged.

V4.18: fix the parallel fold diagnostic by saving the 64-byte original message before in-place BLAKE3 permutation. Separate message and digest error counters. 16 additional exact Ada variants: six packed-table encoders with output-ordered warp mapping, and ten CTA-local shared-memory fused encoding/GEMM variants with 1/2 jobs and 1/2/4 K32 slices per staging cycle. Fused timing includes encoding inside GEMM, no external five-plane write/read. All variants use identical 1024 official independent job geometry, no changed arithmetic or policy. 5060 native-only baseline unchanged. Every mode has full correctness gate; best result independently verified. No measured speed claim until hardware run.