# V55 pre-build gate — SCAN32 MODE18 Replay46 internal profiling

Decision: APPROVE_FOR_MEASUREMENT only. V55 is a diagnostic payload, not a new arithmetic algorithm and must never be promoted as a faster production kernel.

- Target: RTX 4070 SUPER, Ada SM89.
- Production control: preserve V50 MODE18 ada_scan32<4,2,18,false,6> (4×2 CTA, CONFIG6), with exact MODE4 and V42 2×2 retained as controls.
- Parent: V54 pipeline diagnostic and A09 exact exponent-plane / Replay46 family.
- Duplicate classification: instrumentation-only refinement of V54. No change to Toom-3, Split32, Replay46 arithmetic, data layout, CTA geometry, or production dispatch.
- Motivation: V54 observed Replay46 at 2,155,584 CTA-p50 cycles and 67.02% of the sampled median-stage sum. V54 diagnostic registers rose 70→81 and active CTAs fell 3→2, so that aggregate timing is directional, not production ground truth.
- Exact delta: compile-time DIAG specialization of Replay46 in the existing MODE18 diagnostic kernel. Sample the same one-in-16 K32 iterations. Add five per-thread counters: plane_anchor_carry (active mask, five-plane addition, max exponent, carry and anchor); mask_build (threshold and residue mask construction); candidate_enum_loop (first-set-bit enumeration, mask clearing and loop control, excluding measured residue arithmetic); residue46_arithmetic (exact residue46 calls); finalize_rounding (raw-minus-residue shift, carry alignment and final normalization).
- The diagnostic kernel reports p50/p90/p99/max per CTA for each substage, plus substage-sum / parent-Replay46 ratio. Existing eight top-level pipeline stages remain available.
- Correctness: compare all 32,000 tile digests and the complete hit set against the same-run exact MODE4/MODE18 result. Any mismatch rejects the diagnostic.
- Resource caveat: clock64 reads inside the candidate loop can further increase register pressure and instrumentation overhead. Record production/diagnostic registers, shared memory and active CTA. Stage percentages are indicative only; do not compare diagnostic wall time to production throughput.
- Build: DLL-only, ABI 1, algorithm version 55. Reuse existing object caches; changed kernel/driver include hashes should rebuild only fallback38, driver38 and dispatch38, while unchanged native38 and F780 objects remain cacheable.
- Excluded: all V53 failed paths, CRT sweeps, repeated V44–V50 arithmetic variants, and any production promotion.
- Stop criterion: this version only identifies the dominant Replay46 substage. No arithmetic optimization is attempted until V55 logs show the breakdown and resource impact.

After execution, record source commit, CI run/artifact, actual DLL version, full digest/hit gate, stage distributions and occupancy delta. CI compilation alone is not GPU validation.