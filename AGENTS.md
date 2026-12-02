# Repository research rules (mandatory)

## Algorithm novelty and anti-duplication
Before **proposing** a new algorithm, not just before coding, read [the algorithm registry](docs/ALGORITHM_REGISTRY.md) and [the V1–V52 audit](docs/ALGORITHM_HISTORY_V1_V52.md). Always check their latest versions on main, even when working on a historical branch. Compare the proposed arithmetic and actual relevant source functions against the ledger. Cite the closest previous attempts and their measured failures/limitations. Do not present renamed kernels, CRT modulus sweeps, CTA changes, resource ablations, or recombinations of old methods as new mathematical algorithms.

Follow the required pre-proposal comparison template in the registry. If EXACT_DUPLICATE, block development except an explicit control. If VARIANT or COMBINATION, explain the exact delta, why the historical bottleneck is addressed, and what evidence would falsify the improvement. UNKNOWN must not be called new. For any implementation/build authorized by the user, first register the comparison in docs/algorithm-proposals/ and append a ledger entry; after testing, append actual measurements including negative results. For discussion-only requests, report comparison without unauthorized code or build changes. Do not erase historical failures.

## Research goal and validation
- SM89 / RTX 4070 SUPER is the optimization target; leverage its native FP8 when researching residual recovery. SM120 / RTX 5060 is a native comparison only.
- Preserve independent exact MODE4, latest measured MODE18 performance baseline, best relevant V41/42 native control and F780 comparator. Avoid rebuilding/testing every archived variant; preserve source/history. Do not silently replace the best known baseline.
- Use real Pearl production-shaped data, independent reference, all-tile digest and hit-set gates; empirical floating hardware bounds and fixture checks are not universal proofs. Never weaken verifier arithmetic. Report fallbacks, preparation and full timing separately, compare like-for-like. No unsupported mainnet or mining-rate claims.
- Keep payload and host separate; incremental builds; confirm source commit, actual registered algorithm, exported version, artifact and GPU log before claiming delivery or performance.
- No new version solely to rename, alter CTA or repeat a known failed idea. No compilation for documentation-only work.

These instructions also apply to AI coding assistants and future branches. The registry is the persistent source of truth; keep it up to date.
