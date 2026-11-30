Pearl V4 Miner Scan 0.21 — production-shaped offline miner integration

Extract the whole ZIP, double-click Pearl-V4-Test.exe. Logs saved automatically.
One common header and four official keyed Merkle trees, dense 1600x2560x4096,
16x32 lottery tiles, 8000 candidate tiles. Official prequant/noise/quantize
exports check shared row/column consistency; 16 official sampled digests
independently checked on CPU and every GPU backend. Exact Ada scanner traverses
160x256 macrotiles and folds the final 16x32 values inside a warp; no global
GEMM output. Seven SM89 variants, original repository f780 native kernel on
SM120 only. Full digest output used for validation and cross-device equality;
production timing disables digest output, returns compact hits, includes
separate encoding/packing, scan and combined timings. Official verifier builds
fresh Merkle openings from raw committed matrices for each hit. A policy reject
is not a valid share. Official source pinned unchanged except benchmark exports.
This is an offline miner core, not a connected miner: no RPC/Stratum, network,
fresh job loop, GPU noise generation, proof submission, ZK proof generation or
actual hash rate. Shape smaller in K and N than original f780 test default.
No absolute performance claim until GPU run.