# Official Pearl V4 benchmark (Alpha 0.16 integration)

Official source pinned at https://github.com/pearl-research-labs/pearl/commit/78adf84e71ac24abc01f0174882a6efd329daf4c. Original consensus functions are unchanged. Local export clones the official CPU miner's one-candidate generator, without retry/filtering; independent proof openings, header, noise, prequant, jackpot policy and difficulty checked by official zk-pow. 256 dense 16x16x1024 candidates, each with its own proposed header. No real block submission, no pool, no ZK proof generation, no chain sync.

Windows: unpack official-v4-gpu-windows and official-v4-verifier-windows into the same directory, then:

    .\fp8-probe.exe --v4-jobs v4_jobs
    .\v4-official.exe verify v4_jobs v4_jobs/gpu-0.bin
    .\v4-official.exe verify v4_jobs v4_jobs/gpu-1.bin

GPU ordinals follow [V4_GPU_GATE]. SM89 uses exact Toom64 slab encoding, SM120 uses only native FP8. Both independently compare all cells, folded messages, digests and target decisions; GPU hits re-opened by official verifier CLI. Results include policy rejects, which are not valid shares. Linux verifier included as fallback (WSL, compatible Linux runtime). Benchmark reports candidate tiles/s and TMAC/s including GPU encoding, GEMM and jackpot on preloaded inputs. Repeated timing is a synthetic replay, not fresh job generation or pool hashrate; no performance claims about commitment creation, ZK proving or network. Small independent job geometry differs from production huge GEMM. Windows build CI has no GPU; GPU results must come from hardware.