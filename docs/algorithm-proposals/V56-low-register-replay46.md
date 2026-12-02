# V56 pre-build gate — low-register isolated Replay46 stages

Decision: APPROVE_FOR_MEASUREMENT only. V56 is a diagnostic payload, not a new arithmetic algorithm and must not be promoted as a faster production kernel.

- Target: RTX 4070 SUPER, Ada SM89.
- Production control: preserve V50 MODE18 `ada_scan32<4,2,18,false,6>` (4×2 CTA, CONFIG6), plus exact MODE4 and V42 2×2 controls.
- Parent families: A09 exponent-plane / Replay46; V55.1 sampled nested timing.
- Duplicate classification: CONTROL_ONLY instrumentation variant. No change to Toom-3, Split32, Replay46 arithmetic, data layout, CTA geometry, residue formula, or production dispatch.
- Prior evidence: V55.1 aligned nested timers to the same stride-16 K32 sample as the parent, but the five simultaneous nested counters raised diagnostic registers to 87 and reduced active CTAs from production 3 to diagnostic 2. Its stage shares are therefore directional only.
- Exact delta: retain the production MODE18 kernel unchanged. Add four compile-time diagnostic specializations, each measuring only one Replay46 segment plus the parent Replay46 duration: (0) plane/anchor/carry; (1) mask build; (2) candidate enumeration plus exact residue arithmetic as one combined segment; (3) final shift/carry alignment/FP32 normalization. Only sampled K32 iterations (one in 16) receive clock64 reads. The old V55.1 full-profile specialization remains available as a historical control but is not used by the V56 host diagnostic.
- Instrumentation cost: each sampled replay uses two parent clock reads and two reads for the selected stage; no per-candidate clock reads in V56. Candidate enumeration and residue arithmetic are combined deliberately because V55.1 showed both were small and separating them required extra per-candidate clocks.
- Resource target: diagnostic registers <=80 and active CTAs equal to the production kernel (expected 3 on the measured 4070S). Report rather than silently assume the target; a miss does not alter production dispatch.
- Correctness: each of the four isolated kernels must match every tile digest and the complete sorted hit set against the same-run exact reference. Preserve the existing CPU MODE4/MODE18 gates.
- Test: production-shaped Pearl M=1600,N=10240,K=4096, same device and comparable clocks. Report kernel time separately from stage cycles; expand sampled counters once by total_K32/sampled_K32. Do not interpret diagnostic kernel_ms as production mining throughput.
- Stop criterion: if isolated instrumentation still changes active CTA residency, stage percentages remain diagnostic-only and no arithmetic optimization is selected from them. If the gate fails, reject the diagnostic and retain V50 MODE18 untouched.
- Build: DLL-only, payload ABI 1, payload revision 56. Reuse existing object caches by source hash. Expected invalidations are fallback38 (Replay46 specialization/registration) and dispatch-side objects affected by the host diagnostic change; unchanged native38 and F780 remain cacheable.
- Excluded: all rejected V53 paths, CRT sweeps, repeated V44–V50 arithmetic variants, new arithmetic, and production promotion.
