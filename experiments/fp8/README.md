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

## Alpha 0.5

The Alpha 0.4 idle run confirmed that subgroup4 is the fastest exact backend even with mining stopped. Adds 2/4/8-lane variants using separate unsigned 32-bit positive/negative accumulators. Both channels are bounded by 32*(225<<19)+(0xffffff<<2) < 2^32 for one rank-32 group, avoiding signed overflow. Original fixture and seeded stress gates are mandatory. Adds M=640,N=1024,K=1024 repeated-row shape probe, with 655360 output cells checked against mapped original reference (not new independent vectors). Runs native FP8, subgroup4 and three U32 paths at that shape. Kernel-only timings; no pool/proof throughput claim. Test with mining off and unchanged clock/power settings.

## Alpha 0.6

Default suite now measures 14 paths, including 7 narrow signed reduction/vector load/shared-tile variants, original/U32 reference kernels, two optimized INT8 correction paths, a balanced radix-512 three-dot FP16 Tensor Core candidate, and a stronger 32x16 native FP8 comparator. --legacy additionally runs the previous Alpha 0.5 suite. Fast exact kernels exploit the bound on each 16-product half-group plus carry; only final merge needs int64. The raw correction replaces variable 64-bit division with exact power-of-two shifting. FP16 radix-512 candidate is diagnostic and never counted in the exact target gate; its integer-limb arithmetic is checked for all finite code pairs. GPU candidates must pass seeded stress, independent unique K4096 stress, original prefix fixtures and reference tickets, plus repeated-row 16x scale check. A failed mandatory gate fails the executable; [TARGET] reports 50% of the faster native same-shape probe, not mining hashrate, and is informational, not fabricated or used to weaken correctness. NVCC logs register/spill information. Run with mining stopped. The native Ada FP8 comparator remains numerically invalid by design. Full V4 policy, proof and real share rate remain unimplemented.

## Alpha 0.7

Alpha 0.6.1 measured FAST4_LUT 0.458264 TMAC/s on SM89 scale16x vs 5.825786 for NATIVE_TILED. The new suite adds eight packed-product LUT variants (signed/unsigned indexing, 16/32-bit entries, shared vs read-only cache, subgroup size and CTA size) and four predecoded packed-SIMD variants. Max reduction uses exponent-coded table entries; 16-product signed half sums are merged in uint32 with exact sign reconstruction. CPU validates packed dot on all fixture prefixes and unique K4096. GPU checks all existing stress, fixture tickets and scale outputs. SIMD4_E2E includes both GPU operand preprocessing kernels in timing; the kernel-only SIMD variants are excluded from the 50% target as are the unproven FP16 limb candidate and nonmatching outputs. Native comparator unchanged. No claim of 50% achievement before hardware test; full V4 mining remains unimplemented.

## Alpha 0.8: bit-plane exponent and sparse residue research

Sources: Pearl PIPs #14/#15, Augustas11/pearl-apple-miner, yuxuelei1998/tensor_sim, enp1s0/ozIMMU, Ozaki II (arXiv:2504.08009), RARE fp64-emu, NVIDIA CCCL reproducible reductions and PTX ISA, Open-Pearl-Miner. No external code copied. These are design references, not claims of equivalence to Pearl arithmetic.

Adds 12 paths (38 total). The core new identity: E4M3 exponent codes eA,eB in [1,15] add in five bitplanes over 32 products. Nonzero mask excludes zeros, max is exact, and only eA+eB < anchor-5 can have discarded low bits. Compute raw dot via exact integer limbs then subtract signed residuals only for set bits. CPU independently validates this on fixture and both stress datasets and logs candidate density. GPU adds 2/4/8-lane direct packed and anchor-indexed aligned tables, fused INT8 and FP16 sparse correction, staged FP16 raw dot + replay, and explicit GPU prep-inclusive E2E variants. Separate raw-limb gate independently checks raw groups (deterministic samples on large cases). Table allocation up to ~14 MiB, staged raw scratch ~160 MiB for scale16x; no async overlap claimed. Mandatory exact gate excludes unvalidated FP16 hardware candidates and prep-excluded new modes; separate candidate E2E reporting. No change to input distribution, verifier, or native comparator. Still offline arithmetic only.

## Alpha 0.9

0.8 fixture candidate density 0.234983%; 92.770386% groups have no candidates. SM89 scale16x: INT8 fused 0.886762, FP16 E2E candidate 0.865199, mandatory/prep-eligible 0.554705, native 5.483893 TMAC/s. Adds common power-of-two factoring per input row K32 group; exact signed radix64 with warp-uniform direct INT8 (1 MMA), two-limb cross-term (3 MMA), or full three-limb (6 MMA). All outputs restore both row factors before replay. Bounds-replay avoids computing exponent planes when carry dominates the safe upper bound and avoids residue-mask construction when safe lower bound proves no truncation. CPU validates adaptive reconstruction and bounds replay on fixture and stress and reports per-cell vs actual warp-tile class counts, skip rates. New GPU variants tested on all existing fixtures/stress/scale. ADAPT_AUTO_E2E includes GPU digit/metadata/plane encoding; BOUND_INT8_E2E includes metadata encoding only, not original radix128 input digit generation, and is deliberately excluded from the mandatory target. FP16 remains a candidate. No asynchronous overlap or full mining/proof claimed.

## Alpha 0.9.1 expanded

Adds 15 GPU variants (62 total) beyond 0.9: asymmetric 1/2/3/6 INT8 MMA with independent operand limb counts, vectorized fragment reads, precomputed warp-tile maxima or on-warp reductions, compact 32-bit row metadata; factored replay uses a shared power-of-two divisibility proof to skip residue evaluation and avoid reconstructing the unscaled 64-bit raw dot on that path. Adds adaptive FP16 2/4/6 MMA with separately accumulated K16 integer dots, conservative and relaxed bounds (hardware candidates only), and independent signed DP4A kernels. All three families have explicit GPU preprocessing-inclusive modes; those include factor/metadata/plane/half encoding and tile max generation. Candidate E2E and kernel-only performance remain separate from mandatory exact target. New independent K4096 matrix (128x256, bytes sampled independently from upstream fixture empirical input distribution) is not a protocol-generated job; checked before target eligibility and timed separately. CPU checks compact metadata/factored replay, integer limb reconstruction, factor proof and tile mode distributions on all four datasets. References: PTX ISA mma/dp4a, NVIDIA CUTLASS block-scaled GEMM (concept only, no lossy quantization), Numerical behavior of NVIDIA tensor cores, Ozaki integer matrix multiplication research (SIAM 2026 DOI 10.1137/25M1768539). No code copied. No async overlap, full protocol proof or real mining claimed. Prior 0.9 successfully compiled before this expansion, not GPU tested.
