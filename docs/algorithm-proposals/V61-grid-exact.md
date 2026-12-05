# V61 Grid-exact Ada FP8: protocol-constrained exact-dot architecture

Status: APPROVED FOR IMPLEMENTATION / NOT YET BUILT  
Base: `v60-uger-cost-audit` @ `aca60cbd2c5d76dba81b96b0f27677fcda50fe33`  
Branch: `v61-grid-exact`  
Target: RTX 4070 SUPER, SM89. Keep V60/MODE18 and V41/42 as immutable controls.

## 1. Upstream legality and pinned semantics

The Apple v4 B9 source-delta audit compares Pearl `25695462416f0eb069abe7a515d188882078bf70` with `f696760b259500ecb608469ea3953aeabbe78948`. It reports the arithmetic, quantization, noise, prequantization and JackpotPolicy files byte-identical; rank remains 32, B200 noise ratio 0.5, and JackpotPolicy adds no restriction against constant-magnitude operands. The v4 emulation report's family builder actually uses the miner path (int8 + BF16 scales -> exact_norms/open_prequant -> rank-32 noise -> `noisy_quantize`), with constant family values +/-64 and unit BF16 scales. This is evidence of a policy-passing construction, not a blanket guarantee that every allowed input is on-grid.

The implementation must pin and compile the exact FP8-scheme source used by the independent oracle. The repository's existing `third_party/pearl` submodule is the v3 Pearl tree; do not silently treat it as the v4 arithmetic oracle. Add a separately pinned FP8-scheme source snapshot/submodule or reproduce the Apple harness's verbatim source inclusion and record its commit. The proof verifier, certificate and ancestry path remain upstream-owned and unchanged.

## 2. Conditional identity proof

For finite E4M3 values produced by the verified constant-magnitude family, establish per operand that its exact real value is in 0.5 Z. Write a= x/2 and b=y/2 with integers x,y. Then every product ab=xy/4 is in 0.25 Z, and every exact partial sum remains on the 0.25 lattice.

For each B200 K32 group, let C be the incoming carry and let
`B_g = ||a_g||_2 ||b_g||_2`.
Cauchy-Schwarz gives `|dot(a_g,b_g)| <= B_g`. If C is on the 0.25 lattice and
`|C| + B_g < 2^22`,
then every exact partial sum within the group is also strictly below 2^22 in magnitude. At this magnitude, FP32 spacing is at most 0.25, so every lattice point is representable. Under the pinned B200 semantics (32 products, 26-bit internal window, per-term truncation toward zero, FP32 RZ at group boundary), no product/carry bit is discarded and RZ is identity. Thus the B200 group transition is exactly `C + sum(a_i*b_i)`.

Consequently, an Ada kernel may accumulate the exact dot product in a correctly implemented FP32 path, independent of reduction order, only while the per-group predicate holds. It must check the incoming carry's 0.25-grid membership and a conservative outward-rounded upper bound. A failed predicate must invoke the independent exact B200 group oracle for that cell/group and continue from the exact returned carry; later groups may re-enter the fast path only after rechecking both predicates. Never use an empirical error tolerance as a proof.

Important boundary: `< 2^22` is strict. The proof is conditional on the B200 source semantics at the pinned commit; it is not a statement about generic FP8 operands or every noisy-quantize output. K up to 65536 must be covered with per-group checks; do not extrapolate K=4096 fallback rates.

## 3. Four candidates and cost model

All candidates consume the same already-quantized E4M3 codes, share the same group guard and exact fallback, and are compared on identical production-shaped Pearl jobs.

### A — FP16 Tensor Core (primary)

Decode E4M3 exactly to FP16 (all finite E4M3 values are exactly representable in binary16). Use `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, two K16 MMA steps per protocol K32 group, keeping FP32 accumulators resident across groups. No output export between groups except a guard failure. Cost: 2 MMA instructions/K32 plus decode/layout. This is the closest analogue to Apple's M5 FP16 NA path, but Ada's SASS and actual accumulator behavior must be checked independently.

### B — native FP8 Tensor Core

Use Ada's native E4M3 MMA, one K32 instruction per group where the selected SM89 instruction shape permits. It is not presumed exact merely because the destination accumulator is FP32. Verify PTX/SASS opcode, accumulator dependency, group ordering and all-cell output bits. Reject if the exact fallback or guard dominates.

### C — three-way signed INT8 Tensor Core

For grid operands, encode x=2a and y=2b as signed integers. Split each into balanced radix-32 limbs:
`x=32H+L`, `L in [-16,15]`.
Compute `D0=L_a L_b`, `D1=H_a H_b`, `D2=(H_a+L_a)(H_b+L_b)`, then
`D = D0 + 32(D2-D0-D1) + 1024D1`.
The identity is exact in integer arithmetic; Pearl's product is D/4. The limb ranges fit signed INT8 for finite E4M3 grid operands. Use three S8S8S32 MMA operations per K32 group, keep all three INT32 accumulators resident, and reconstruct only when the guard requires a decision or final output. This is a VARIANT/COMBINATION of historical A08 (V16 Karatsuba three-MMA) plus the A11 grid invariant, not a claim that three-way Karatsuba is new. Test lower-cost alternatives before retaining it.

### D — CUDA Core exact integer dot

Decode grid operands to signed integer x=2a, y=2b; accumulate xy in exact integer arithmetic, with checked INT64 accumulation or bounded INT32 group chunks. Convert D/4 only after proving the result is representable. Compare scalar/warp-cooperative, vectorized packed INT16 and DP4A mappings. This is a guarded A01 exact-replay variant plus A11, not a new arithmetic family.

### Cost budget / predeclared expectations

The primary opportunity is removing the per-product Blackwell truncation/reconstruction, not reducing MMA count at any cost. A uses 2 half MMA per K32; B uses 1 native FP8 MMA; C uses 3 integer MMA plus decode and one reconstruction; D uses integer MAC plus decode. A/B are only viable if the bound check can be amortized over resident output fragments without spilling. C is only viable if all three INT32 accumulators remain registers and reconstruction does not force intermediate global stores. D is the lower-bound comparison and exact fallback baseline.

No absolute TH/s forecast is justified before a device run. The 40/80/128 TH/s targets remain acceptance milestones, not estimates. Report MAC/s, FLOP/s, TOPS-eq and pool TH/s separately.

## 4. Correctness and performance gates

- Independent oracle: compile the pinned Pearl FP8 source verbatim, including B200 `matmul_fp8`, `noisy_quantize`, JackpotPolicy, quantization, dtype, compute/layout, transcript/noise and proof/verifier modules as applicable. Do not use a reimplementation as the sole oracle.
- Inputs: every finite E4M3 encoding (both signs, zeros, subnormals, max finite), actual Pearl constant-family jobs, uniform/Gaussian policy-passing families, adversarial non-grid inputs, cancellation and boundary cases.
- Shapes: K=1024,4096,16384,65536; all K32 transitions; exact carry-in/out bits; fallback then re-entry.
- Validate full output digests and hit sets against the upstream oracle, not only synthetic grid matrices.
- SASS/PTX audit: required MMA opcodes, register count, local-memory spill, shared/global traffic, barriers and occupancy. Any vector spill in the hot path blocks release.
- Report isolated MMA, decode/pack, guard, fallback, reconstruction, end-to-end GPU and wall timings; fallback rate and reason; registers/shared memory; production full_TMAC/s; true pool TH/s only after a real pool run.
- Retain MODE18, MODE4 and V41/42 as controls. Compare same device, power limit, clock/thermal window and exact job shape.
- Stop: if A/B need per-group global export, if C spills or packing dominates, or if D is faster end-to-end, reject the slower accelerator path. Two consecutive no-gain versions trigger a fresh bottleneck analysis, not another schedule sweep.

## 5. Prior-work comparison

- A11 (new invariant): Pearl-policy-derived 0.5 operand lattice plus the strict B200 2^22 per-group representability predicate. The historical registry did not contain a protocol-constrained proof that removes Blackwell's nonlinear operation entirely.
- A: new use of the invariant with direct FP16 TC; related to historical A02 FP16 experiments, but those were approximate/high-bit assistance or chained FP16 paths, not this grid-exact no-correction invariant.
- B: variant of A10 native Ada FP8, replacing historical residual correction with a mathematically gated exact path. Prior A10 work was not policy-grid-exact and its correction overhead made it slow.
- C: variant/combination A08 + A11; not a new Karatsuba formula.
- D: variant A01 + A11.
- V50 MODE18 remains the best measured mining baseline (1.869899 full TMAC/s); V41/42 remain native FP8 controls. V51 CRT2 (0.214822 full TMAC/s, 45.15% fallback) and V53 candidates (user-reported below 1 TMAC/s) are not reused as production candidates.

Decision: APPROVE_FOR_IMPLEMENTATION of a single comparative test DLL, conditional on source pinning and independent oracle integration. No candidate is production-approved until all correctness gates pass.
