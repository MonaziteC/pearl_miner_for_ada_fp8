# V61 Grid-exact Ada FP8: protocol-constrained exact-dot architecture

Status: BLOCKED at protocol-legality gate / no implementation or build authorized until a policy-passing grid family is demonstrated  
Base: `v60-uger-cost-audit` @ `aca60cbd2c5d76dba81b96b0f27677fcda50fe33`  
Branch: `v61-grid-exact`  
Target: RTX 4070 SUPER, SM89. Keep V60/MODE18 and V41/42 as immutable controls.

## 1. Upstream legality: the original Apple grid family is no longer admissible on B200

The Apple B9 audit is historically correct for its October 2 pin `f696760b259500ecb608469ea3953aeabbe78948`, but it is not the current policy. Pearl PR #488 (`c7375fa92581c8b172befceb1eaffabb92672a16`, merged 2026-11-13) revised quantization and JackpotPolicy and added B200 downscaling noise-coverage check 4. PR #514 (`b7661d7412f3bbca51cef4d137a755882b45d12d`, merged 2026-11-17) extended downscaling/check 4 to H100. Current `master` `zk-pow/src/v4/api/jackpot_policy.rs` contains checks 1–4 and requires every row's computed mean Gaussian noise coverage to be at least 1/25.

This is decisive: Augustas11 reran the Apple constant-magnitude input (int8 +/-64 with random signs) against #488's policy harness. B200 rejected it at check 4 for both K=1024 and K=4096. The same report states H100 passes checks 1–3 for that input, but a subsequent test at `c7375fa` found H100 replay discards low bits in >99.99% of rank-32 groups at K=1024/4096. Therefore the original Apple constant-magnitude 0.5-grid fast path is NOT currently policy-legal for B200, and choosing H100 semantics does not restore a useful direct-grid path.

Do not implement the four fast paths against the obsolete f696 policy or count a synthetic +/-64 family as a valid workload. The only remaining hypothesis is a different, non-flat, policy-passing clean-row distribution whose *actual* post-`noisy_quantize` E4M3 outputs still all satisfy the 0.5-grid predicate. This is UNKNOWN, not established. It must first be generated through the current upstream miner path and accepted by current `JackpotPolicy::evaluate` on B200, across actual production K values and both operand sides. Then measure grid fraction, per-group bound fallback and jackpot acceptance. If no such family exists at useful coverage, terminate A11 and do not build a Grid-exact DLL.

The implementation must pin the current upstream source commit including #488 and #514 for the independent oracle. The repository's existing `third_party/pearl` submodule is the v3 Pearl tree; do not silently treat it as the v4 arithmetic oracle. The proof verifier, certificate and ancestry path remain upstream-owned and unchanged.

## 2. Conditional identity proof (valid arithmetic, but currently lacks a policy-legal input family)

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

Decision: BLOCK implementation/build at the first gate. The arithmetic identity is valid conditionally, but the original constant-magnitude family fails current B200 JackpotPolicy check 4. First deliver a current-upstream policy harness experiment for candidate non-flat 0.5-grid clean rows. Only if both sides pass the full current policy and post-quantization grid coverage is near-total should the four-route comparative DLL be authorized. No candidate is production-approved.
