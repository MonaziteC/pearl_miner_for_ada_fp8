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

## Alpha 0.3

Adds INT8_SPLIT_CORRECTED: signed radix-128 decomposition of exact E4M3 fixed-point operands, nine INT8 MMA operations per rank-32 group, exact 64-bit reconstruction, signed per-product residue removal, then B200 carry alignment/normalization. This is an experimental correctness-first Tensor Core path; the nine MMA operations and scalar correction may be slower than the warp baseline. CPU gate checks independent algebraic reconstruction against original replay on all three fixture prefixes and a seeded full-range finite-code stress matrix. GPU gate requires bit-exact stress results as well as the original 80 fixture tickets. Conversion is outside timed kernels; no claim of mining performance or complete V4 verification.

## Alpha 0.4

Adds exact radix-64 six-MMA cross-term reconstruction (three diagonal and three pair-sum MMAs). The pair sums fit signed INT8, including all finite E4M3 magnitudes. CPU checks all 32768 rank-32 raw stress dots before GPU runs. Adds two subgroup exact kernels (4 and 8 lanes per output), retaining decoded products between anchor reduction and alignment. All three new paths must pass stress and original fixture/ticket gates. Keeps Alpha 0.3 backends for direct comparison. Six prepacked planes rather than three increase input bandwidth; correction is unchanged, so a speedup is not guaranteed. All timings remain small-matrix kernel-only measurements.
