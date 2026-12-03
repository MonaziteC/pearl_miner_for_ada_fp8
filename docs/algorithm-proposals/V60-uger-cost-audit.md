# V60 — UGER real-device cost audit

- Candidate ID/version/branch: V60 / v60-uger-cost-audit
- Parent family IDs and closest kernels: A09; V50 MODE18 (kernels/ada_v32_warp.cuh, MODE18); V59 MODE22 (replay59, grid_meta59_cpu); V56 isolated Replay46 stage profile.
- Classification: CONTROL_ONLY / diagnostic instrumentation; no new arithmetic mechanism.
- Duplicate classification: V60 does not duplicate or rename an arithmetic candidate. It adds two diagnostic specializations around the existing MODE18 Replay46 and MODE22 exact grid path.
- Existing evidence: V59 CPU/synthetic exactness passed, but synthetic fast-rate/issue-slot assumptions were explicitly not GPU timing. The 2026-12-03 SM89 same-run log measured V50 full=36.829346 ms and V59 full=43.948032 ms (V59 throughput -16.2%). Existing counters did not expose real MODE22 fast/fallback rates or cost decomposition.
- Exact delta: sample 1/16 K32 iterations; MODE18 records parent Replay46 and stage-2 candidate-enumeration/residue cycles; MODE22 records actual warp fast/fallback counts, lane acceptance, __all_sync cycles, path cycles, total replay cycles, and per-K32 packed-grid metadata cycles. Both diagnostic specializations retain exact arithmetic and must match all tile digests and the complete hit set.
- Quantified expected savings vs added cost: no positive saving is assumed. The new data measures guard/metadata/replay costs; cycle counters include diagnostic clock/ballot overhead. Uninstrumented CUDA-event full-kernel timing is authoritative.
- Correctness proof: existing MODE22 packed upper-grid invariant is unchanged. Diagnostic kernels are compared against the same-run best exact digest for all 32,000 tiles and the complete sorted hit set; official share verification remains unchanged.
- Test plan: production-shaped M=1600,N=10240,K=4096 on SM89; same resident input for CHUNK2, MODE18 and MODE22; three-sample uninstrumented median; diagnostic MODE18 and MODE22 kernels; record resources, SASS, full digest and hit equality. F780 remains a cross-architecture control only.
- Stop criterion: V59 must beat MODE18 by >=1.0% uninstrumented full throughput. Otherwise reject UGER and retain MODE18. A pass is only eligibility for three independent repeat runs and a 48-fresh-job wall-throughput test; it is not immediate promotion.
- Decision: APPROVE_FOR_MEASUREMENT; V59 is diagnostic-only and disabled for AUTO promotion.
- After execution: source commit, CI run/artifact, payload version, actual SM89 profile, and final RETAIN/PARK/REJECT result are appended after the V60 build and user run.