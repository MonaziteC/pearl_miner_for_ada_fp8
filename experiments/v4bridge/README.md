Pearl V4 Test - One-click Windows package

1. Extract the ENTIRE archive into a writable directory.
2. Close mining software for an idle benchmark, then double-click Pearl-V4-Test.exe.
3. The console shows live CPU/GPU progress and official proof verification.
4. Explorer selects the automatically saved log on completion.
   Send logs/<timestamp>/pearl-v4-test.log for analysis.
5. Press Enter to close the console.

No PowerShell, Python, WSL, additional download, wallet, network or administrator privileges required for the test. The NVIDIA driver must support CUDA 12.8.1 compiled SM89/SM120 binaries. The launcher resolves its own directory; every run gets separate logs and GPU results. Failures are logged; old results are never reused. Only SM89 runs our simulated backend; SM120 runs native FP8 reference. GPU detection is automatic. CI exercises the exact packaged launcher with --self-test (CPU only), including launch from another working directory and log creation.

Official source pinned at https://github.com/pearl-research-labs/pearl/commit/78adf84e71ac24abc01f0174882a6efd329daf4c.
256 independent dense 16x16x1024 candidates, each with its own proposed header. Official verifier rules unchanged. Tests compare cells, folded messages, digests, difficulty decisions and independently re-open GPU hits. Timed scope is preloaded encode/GEMM/Jackpot, not full pool mining or ZK proof generation. No network submission. Engine and verifier are included as helper executables; launch only Pearl-V4-Test.exe.