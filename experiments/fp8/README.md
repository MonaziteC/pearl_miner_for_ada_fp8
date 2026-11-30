# Ada FP8 compatibility research — Alpha 0.1

Offline experiment only. This does not modify the upstream miner or claim mining compatibility. Source: Pearl's B200 windowed group replay in [utils.rs](https://github.com/pearl-research-labs/pearl/blob/fp8-scheme/zk-pow/src/v4/api/utils.rs); fixture from upstream BPM (Pearl 1dd75a52). Host BLAKE3 is adapted from kernels/f780.cu (ISC).

Build targets: SM89 and SM120; static CUDA runtime. GitHub Actions compiles without a GPU and checks CPU output against all 80 upstream jackpot tickets. Download artifact, extract, open PowerShell in its directory:

```powershell
.\fp8-probe.exe --cpu-only
.\fp8-probe.exe 2>&1 | Tee-Object fp8-alpha01.log
```

Both devices are enumerated automatically. Tests use the unmodified noised fixture, K prefixes 32, 128 and 1024. CPU reference and GPU exact backend share a specification-derived integer implementation; the independent fixture is the external oracle for K=1024. The native warp MMA is diagnostic on Ada and must match the oracle on Blackwell. Per-cell raw bits and first mismatch are logged. TMAC/s measures only these small offline GEMMs, not pool hashrate. No wallet, network, or mining execution. This does not yet check current jackpot policy or generate proofs; no Tensor Core acceleration of the emulation yet.

Next: add independent adversarial vectors and intermediate-prefix checks, then explore FP16 and integer Tensor Core alternatives without weakening the gates.

## Alpha 0.2

Adds two experimental FP16 Tensor Core probes: chained m16n8k16 and reset-per-32 with FP32 RTZ promotion. These are diagnostic candidates, not presumed exact. FP8-to-half conversion is lossless and outside kernel timing. Adds warp-parallel exact integer replay as a mandatory correctness backend. Reports three batches (median and range) after warmup, with adaptive repetitions. Existing fixture/ticket gates are unchanged.
