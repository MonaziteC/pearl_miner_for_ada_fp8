# 算法登记表与重复性门控

配套历史：[V1–V52 审计](ALGORITHM_HISTORY_V1_V52.md)。本表为后续研发的长期登记入口；旧条目不删除、不改写失败为成功。新增记录追加于末尾。

## 算术家族（非互斥）

| ID | 机制 | 历史版本 | 当前状态 |
|---|---|---|---|
| A01 | 标量/SIMT 精确模拟、U32/packed LUT | V1–8 | reference/fallback |
| A02 | FP16 辅助、独立 K16/链式、radix512 | V2/6/8–13/29/34–37 | parked |
| A03 | 多段 INT8、radix128/64、9/6 MMA | V3/4/9/13 | superseded |
| A04 | 公共二进制因子、格点整除、adaptive limbs | V9/9.1/12/27/31/51/52 | parked unless new evidence |
| A05 | CRT raw/aligned/coarse, 255/253/251/256/257、1–6 moduli | V10–12/35–43/51–52 | reference V41/42; other variants parked |
| A06 | 高位点积 + 低位精确补偿 | V11/12/16/29/34/38.2 | parked |
| A07 | Toom-3 五 INT8 MMA，radix64/80/128 | V14–50 | retained MODE4/18 |
| A08 | Karatsuba 三 MMA + 精确补偿 | V16 | parked |
| A09 | 指数位平面、LOP3、稀疏残差、one-hit/replay46 | V8–52 | retained |
| A10 | 原生 Ada FP8 MMA + 精确修正 | V10/34–43/51–52 | research objective; not yet fast |
| E01 | Split32、MAD.WIDE、dual MAD | V15/28/31/44/45/50 | retain MODE18; dual MAD parked |
| E02 | CTA geometry、A/B fragment reuse、CHUNK、single/paired | V14–50 | engineering, not new arithmetic |
| E03 | LUT、metadata、raw cache、padding/packing | V7/9.1/18/20/31/48/49 | parked unless bottleneck evidence |
| E04 | warp producer/consumer、ring、barrier、async | V13/19/30/38 | parked unless overlap evidence |
| E05 | GPU noise/quant、B cache、job queue、streams | V21–28/50 | preserve pipeline; multi-stream parked |

## Mandatory pre-proposal comparison / 新算法提出前的强制比对

Before proposing a new algorithm (including discussion-only proposals), read this registry, the historical audit, the current main version of both, and relevant actual kernel functions/commits. If a branch lacks these files, consult main first. Do not rely on chat recollection or version number. An alias, rename, new geometry, change in modulus count, new LUT or packing location is not a new mathematical family. Reuse family IDs for variants; create a new ID only for a genuinely different mechanism.

Required classification:
- EXACT_DUPLICATE: same formula, correction, and scheduling; no implementation/build; at most an explicit retained control.
- VARIANT: same mathematical mechanism, differing layout/moduli/guard/etc.; identify actual difference and why previous failure no longer applies.
- COMBINATION: known mechanisms joined; identify both parents, benefit and cost.
- NEW_MECHANISM: new invariant or computation method, with derivation.
- UNKNOWN: insufficient historical evidence; inspect source/logs first, do not assert novelty.

For a failed/parked direction, no new implementation merely because it has a new name. Require a measured bottleneck, proven new invariant, or a new controlled experiment that directly addresses the previous failure. If prior data are missing, label unverified rather than claiming a failed result or novelty.

### Copy this record for every candidate before coding/building

Create docs/algorithm-proposals/Vxxx-<slug>.md, and link it below. For analysis-only work, present the same comparison in the response; do not create commits unless the task authorizes changes.

- Candidate ID/version/branch:
- Parent family IDs and closest historical kernel(s), source paths, commit links:
- Duplicate classification and why (compare mathematical equations, actual producer/replay functions, not names):
- Existing results and known failure reasons, with log identifiers and scope:
- Exact delta: input encoding; MMA type/count; raw/aligned reconstruction; carry and rounding; residue mask and fallback; layout/packing/queue:
- Quantified expected savings vs added cost; measured bottleneck targeted:
- Correctness proof or conditional model with limitations; independent scalar oracle:
- Test plan: actual production-shaped Pearl input, same shape and comparable clocks; MODE4/MODE18 and V41/42 as appropriate; F780 native cross-check only; full digest/hit equality; fallback reason/count; pack/scan/full and wall separately:
- Stop criterion (predeclared); how failure is recorded:
- Decision: BLOCK / APPROVE_FOR_TEST / CONTROL_ONLY:
- After execution: source commit, actual DLL algorithm/version, CI run/artifact, measured GPU log/results, correctness outcome, decision RETAIN/PARK/REJECT/UNVERIFIED:

Do not count calibration or synthetic test as real mining performance. Do not claim a compiled DLL is tested or promote a candidate based on manifest alone. Verify the actual payload version, symbol registration, source commit and logs. Keep exact reference separate from the performance baseline. Historic records are immutable evidence; append corrections/results with provenance.

## Initial decisions / pending record

- V50 MODE18: 1.869899 full TMAC/s, +0.49% vs MODE4 in the same run; retained candidate, needs repeatability.
- V41/42: zero fallback and digest match in recorded production-shaped test, best listed 1.265565 full TMAC/s (V42 2×2); retained native control, conditional arithmetic model.
- V51 CRT2: 0.214822 full TMAC/s, 45.15% fallback; rejected for production; parked.
- V52 CRT3: combination/variant of A04+A05+A10, closest V41 and V51; source/build known, GPU result unverified. Do not initiate further CRT sweeps until actual evidence distinguishes mechanisms.
- V50 and V50 Lattice are different branches. V51/52 omit MODE18; restore the correct control when next changing benchmark code, not as part of this documentation commit.

## New candidate ledger

| Candidate | Classification | Parents | Decision | Evidence/proposal |
|---|---|---|---|---|
| V50 MODE18 | COMBINATION | A07,A09,E01,E02 | RETAIN | history V50 |
| V51 CRT2 | VARIANT/COMBINATION | A04,A05,A10 | PARK | history V51 |
| V52 CRT3 | VARIANT | A04,A05,A10 | UNVERIFIED | history V52 |

| V53 EBP | COMBINATION | A04,A09,A10 | PARK (user-reported performance below 1 TMAC/s) | [V53 novelty gate](algorithm-proposals/V53-fp8-bands.md) |
| V53 sparse complement | VARIANT | A10,E02 | PARK (user-reported performance below 1 TMAC/s) | [V53 novelty gate](algorithm-proposals/V53-fp8-bands.md) |
| V53 encoding search | COMBINATION | A03,A07,A10 | PARK (user-reported performance below 1 TMAC/s) | [V53 novelty gate](algorithm-proposals/V53-fp8-bands.md) |
| V54 SCAN32 pipeline diagnostic | CONTROL_ONLY / instrumentation; no new arithmetic | A07,A09,E01,E02 | APPROVE_FOR_MEASUREMENT | [V54 pipeline diagnostic](algorithm-proposals/V54-scan32-pipeline.md) |

| V55 Replay46 internal profile | CONTROL_ONLY / five-stage clock64 instrumentation; no arithmetic change | A09, V54 | APPROVE_FOR_MEASUREMENT | [V55 Replay46 profile](algorithm-proposals/V55-replay46-internal-profile.md) |

| V55.1 Replay46 sampled-timing correction | CONTROL_ONLY / diagnostic bug fix; no arithmetic change | V55 | APPROVE_FOR_MEASUREMENT | [V55.1 timing correction](../experiments/fp8/V55.1.md) |

| V56 Replay46 low-register isolated-stage profile | CONTROL_ONLY / four isolated diagnostic kernels; no arithmetic change | A09, V55.1 | APPROVE_FOR_MEASUREMENT | [V56 low-register Replay46 profile](algorithm-proposals/V56-low-register-replay46.md) |

| V57 One-hit Residue46 | VARIANT / controlled COMBINATION | A09, E01, V50 MODE18 | APPROVE_FOR_TEST | [V57 one-hit Residue46](algorithm-proposals/V57-onehit-residue46.md) |

| V59 packed K8 upper-grid replay | VARIANT with upper-grid exactness proof and packed borrow guard | A09, V50 MODE18, bounded15/replay31 | APPROVE_FOR_TEST; synthetic only; real same-run regression recorded | [V59 proof and model](../experiments/fp8/V59.md) |

| V60 UGER real-device cost audit | CONTROL_ONLY / instrumentation, no arithmetic change | A09, V50 MODE18, V56, V59 MODE22 | APPROVE_FOR_MEASUREMENT; V59 excluded from AUTO promotion | [V60 cost audit](algorithm-proposals/V60-uger-cost-audit.md) |

| V62 exact split-to-signed33 | VARIANT / keep signed33 sign through exact same K32 | E01, A09, V31/V50 | Candidate only; matched real admission/resource and time thresholds required | [V62 split signed33](algorithm-proposals/V62-split-signed33.md) |

| V64 XPlane exponent sidecar | A09/E01 VARIANT on V62 Split33; exact once-per-row/K32 exponent-mask generation with same-stream copying | V27/V30/V48/V59/V62/V63 | Candidate; subject to strict SM89 resource limits and original real-job ABBA | [V64 proof/budget](algorithm-proposals/V64-xplane-sidecar.md) |

| V65 overlapped exact B receipt | E05 variant of original queue28/V64; two exact tile slabs, pinned async receipt, direct resident Q | V30/V50/V64 | Private candidate, same authenticated job ABBA/live only | [V65 receipt proof](algorithm-proposals/V65-receipt-overlap.md) |
