# Ada FP8 算法历史审计（V1–V52）

审计基线：2026-12-03（用户本地日期）。目标：RTX 4070 SUPER (SM89) 使用原生 Ada FP8 计算并以低成本恢复 Pearl 所要求的 Blackwell FP8 算术；RTX 5060 (SM120) 仅作为原生对照。禁止将内核吞吐量直接等同于矿池算力。

## 范围与证据等级

本报告归纳现存研发文档、CUDA 源码和可检索的实测日志，不宣称逐一恢复全部早期 221 个候选路径的实测结果。221 是 Alpha 0.16 文档登记的候选路径数，而非独立数学算法数。历史版号 V1–V16 对应 Alpha 0.1–0.16；V50 有两个不同分支，不能混用。未核实的结果标为未知；通过有限测试不等于全输入位级正确性的证明。

固定源码参考：
- [Alpha 0.1–0.16](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/e504e3657d196f0e63833755a3753cdc7a80cf05/experiments/fp8/README.md)
- [V17–V20](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/e504e3657d196f0e63833755a3753cdc7a80cf05/experiments/v4bridge/README.md)
- [V21–V22](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/e504e3657d196f0e63833755a3753cdc7a80cf05/experiments/v4bridge/SCAN21.md)
- [V23–V41](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/e504e3657d196f0e63833755a3753cdc7a80cf05/experiments/v4bridge/LOCAL23.md)
- [V43](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/v43-adaptive-crt1/experiments/fp8/V43.md)
- [V44](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/v44-scan32/experiments/fp8/V44.md), [V45](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/v45-scan32/experiments/fp8/V45.md)
- [V50 SCAN32 implementation](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/b4e5387b8f0c57f559866993fbca4f5be5ec0000/kernels/ada_v32_warp.cuh), [V39/41 native](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/b4e5387b8f0c57f559866993fbca4f5be5ec0000/kernels/scan_native38.cu)
- [V51](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/tree/v51-lattice-crt), [V52](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/blob/e504e3657d196f0e63833755a3753cdc7a80cf05/kernels/scan_native38.cu), [V52 build](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/46933635501).
- 用户提供的 pearl-v4-test(9).log（V50 SCAN32）和 pearl-v4-test(20261202-171141).log（V51）；以下为审计摘录，原始日志未上传仓库。

## 逐版本索引

| 版本 | 核心计算或工程变化 | 关联家族 |
|---|---|---|
| 1 | 标量精确整数 replay；原生 Ada FP8 诊断 | A01,A10 |
| 2 | FP16 链式 K16、K32 重置；warp 精确 replay | A01,A02 |
| 3 | radix128 三段，9 INT8 MMA，64位重构 | A03 |
| 4 | radix64 六 MMA 交叉项；4/8 lane | A03 |
| 5 | U32 正负双累加；2/4/8 lane | A01 |
| 6 | 窄位归约、向量载入、共享 tile、radix512 FP16 | A01,A02 |
| 7 | 16/32位 LUT、shared/global、预解码 SIMD | A01,E03 |
| 8 | 指数位平面、稀疏对齐残差，INT8/FP16 | A02,A09 |
| 9 | 行公共二进制因子，自适应 1/3/6 MMA、指数界 | A04,A03 |
| 9.1 | 非对称 1/2/3/6 MMA、格点证明、DP4A、FP16 | A02,A04 |
| 10 | 六模数精确 CRT；FP16+CRT2/3、FP8+CRT4 | A05,A10 |
| 11 | MOD2 精简，高位点积、稀疏低位恢复 | A05,A06 |
| 12 | 255/256 相邻模数、单模数格点、对齐域恢复 | A04,A05,A06 |
| 13 | warp 专用 producer/consumer、ping-pong、barrier | E04 |
| 14 | Toom-3 五 MMA，radix64/80 | A07 |
| 15 | radix128 Toom、MAD.WIDE、group/tile 布局、指数界 | A07,E01,E02 |
| 16 | Karatsuba 三 MMA，radix1024/2048/4096，精确补偿 | A06,A08 |
| 17 | 五 MMA、A fragment 复用、parallel fold | A07,E02 |
| 18 | packed LUT、CTA 内编码/GEMM 融合 | E03 |
| 19 | 独立 warp、named barrier、向量化编码 | E02,E04 |
| 20 | shared padding、OR reduce、指数提取 | E03 |
| 21 | 生产形状、warp 内 GEMM 与 Jackpot 融合 | E02,E05 |
| 22 | 多 tile 共享、融合 staging、bounded replay | A09,E02 |
| 23 | 本地 regtest 独立任务、官方 PlainProof 验证 | E05 |
| 24 | 2/4 warp 分担 Jackpot、减少宽位临时量 | E02 |
| 25 | GPU noise、B cache、持久 worker | E05 |
| 26 | GPU 量化、单 context、异步验证 | E05 |
| 27 | 行因子自适应 radix128，3/5 MMA | A04,A07 |
| 28 | radix4096 Split32，8-job 单流队列 | E01,E05 |
| 29 | 1/2 INT8 MMA 高位恢复、FP16 高位 | A06,A02 |
| 30 | CTA owner ring、early release、prefetch、FP16 raw | E04,A02 |
| 31 | min-ctz、精确尾位平面、低位模、signed32、Split32 | A04,A09,E01 |
| 32 | LOP3、fragment-local replay、CHUNK | A07,A09,E02 |
| 33 | CHUNK2 双列、one-hit 残差 | A09,E02 |
| 34 | radix512 FP16、High8/9、ballot、原生误差诊断 | A02,A06,A10 |
| 35 | FP16+CRT0/1/2、FP8+CRT3、直接对齐域 | A02,A05,A10 |
| 36 | mod255 折叠、中心化修正、32位 CRT | A05 |
| 37 | 255×257 Mersenne CRT，bias10、DP4A | A05 |
| 38 | 直接原生 FP8、cp.async double buffer | A10,E04 |
| 38.1 | FP8+CRT3 raw dot，原误差界错误 | A05,A10 |
| 38.2 | 单 INT8 高位点积、稀疏低位补偿 | A06 |
| 39 | FP8+CRT1/2 粗格点、逐项残差 | A05,A09,A10 |
| 40 | V39 的 8×1 tile reuse | E02 |
| 41 | FP8+CRT3 直接 h 域，预打包 | A05,A09,A10 |
| 42 | V41 的 4×1/2×2/2×1 布局 | E02 |
| 43 | FP8+mod255，扩大粗格点 | A05,A10 |
| 44 | MODE8/9/10 one-hit / MAD / 组合 | A07,A09,E01 |
| 45 | MODE11/12 radix4096 Split32 | E01 |
| 46 | MODE13/14/15 residue / redux | A09 |
| 47 | MODE16/17 单列、4×2/2×2，降低资源 | E02 |
| 48 | paired output 下 metadata/raw/LUT 消融，serial 对照 | E03 |
| 49 | MODE16 单列资源消融 | E03 |
| 50 SCAN32 | MODE18 Split32+replay46；MODE19 dual MAD；stream sweep | A07,A09,E01,E05 |
| 50 Lattice | 独立分支 CRT2 格点判定，未进入原 V50 实测 | A04,A05,A10 |
| 51 | 原生 FP8+CRT2，整除失败回退，4×2/2×2 | A04,A05,A10 |
| 52 | V51 加第三模数251，放宽格点 | A04,A05,A10 |

## 已实测的关键结果

历史离线测试（不同于生产吞吐）：V7 文档回顾 FAST4_LUT 0.458264；V8 INT8 fused 0.886762；V10 CRT_FP16_MOD2 0.941021（不含 prep）；V12 adjacent E2E 0.972348；V13 radix64 E2E 1.205685；V14 Toom E2E 1.547761；V15 Toom E2E 1.700479 TMAC/s。V8 fixture 的残差候选密度 0.234983%，无候选组 92.770386%；不能外推到生产分布。

生产形状 M=1600,N=10240,K=4096，full_TMAC_s（含 pack+scan）：
| 候选 | TMAC/s | 来源 |
|---|---:|---|
| V33 CHUNK2 | 1.851515 | LOCAL23.md 历史记录 |
| V35 最佳新路径 | 0.694774 | 同上 |
| V36 DUAL_FAST | 1.064017 | 同上 |
| MODE4 SCAN32 | 1.860867 | V50 日志 L443 |
| MODE5 PRED | 1.737157 | L324 |
| MODE8 ONEHIT | 1.852974 | L584 |
| MODE9 MAD | 1.808694 | L614 |
| MODE10 ONEHIT_MAD | 1.831295 | L619 |
| MODE13 RESIDUE | 1.827552 | L624 |
| MODE14 RESIDUE_REDUX | 1.547083 | L629 |
| MODE15 REDUX | 1.558981 | L634 |
| MODE16/17 4×2 single | 1.736973 / 1.681372 | L639–644 |
| MODE16/17 2×2 single | 1.482547 / 1.495276 | L649–654 |
| V48 META_ONLY | 1.842766 | L659 |
| V48 RAW_BYPASS | 1.721008 | L664 |
| V48 LUT_GLOBAL | 1.798759 | L669 |
| V48 RAW_LUT_GLOBAL | 1.699100 | L674 |
| V48 META_RAW_BYPASS | 1.711078 | L679 |
| V48 META_LUT_GLOBAL | 1.798085 | L684 |
| V48 ALL_RESOURCE_PAIR | 1.699231 | L689 |
| V48 SERIAL_FULL | 1.817819 | L694 |
| V49 SERIAL_META_ONLY | 1.821172 | L699 |
| V49 SERIAL_META_RAW_CACHED_LUT_GLOBAL | 1.787914 | L704 |
| V49 SERIAL_META_RAW_BYPASS_SHARED_LUT | 1.700202 | L709 |
| V49 SERIAL_META_RAW_BYPASS_GLOBAL_LUT | 1.750156 | L714 |
| V50 MODE18 Split32 | 1.869899 | L719 |
| V50 MODE19 Dual MAD | 1.655246 | L724 |
| MODE11 Split32 | 1.716321 | L729 |
| MODE12 Split32 Onehit | 1.703251 | L734 |
| V39 GRID253 | 1.233384 | L739 |
| V40 GRID253 8×1 | 1.194177 | L744 |
| V41 H_CRT3_PREPACK | 1.233625 | L750 |
| V42 CRT3 4×1 / 2×2 / 2×1 | 1.256297 / 1.265565 / 1.166287 | L756–768 |
| V51 CRT2 4×2 / 2×2 | 0.214822 / 0.214565 | V51 日志 L597–603 |

V50 MODE18 仅比同轮 MODE4 快 0.49%，比 V33 历史值快约 0.99%，需多次重复确认。V50 serial/2/4/8 streams 分别 13.989/13.007/12.891/12.918 jobs/s（L1264–1267）；单流样本批次数较少，结论限该轮。
V51 两个布局均有 946923524 / 2097152000 组回退，即 45.152832%（L556、602 附近）；之前合成高斯 95–97% 快速路径的估计没有复现。V41 在同一生产形状的 V50 日志中 2097152000 组零回退、32000 tiles 无 digest 偏差（L747–750），但仍慢于 SCAN32。
V51 5060 F780 native full=35.656755、scan=43.901025 TMAC/s（L52）；其 48-job GPU=42.435021、wall=1.939293 TMAC/s（L595）。4070S ONEHIT_MAD 的 48-job GPU=0.876024、wall=0.627156（L1121）。这些统计范围不同，不能用作严格同口径比值，更非主网收益。

## 重复研发的证据与教训

1. V10–12 已研究多模数/单模数/相邻模数，V35–43 与 V51–52 再次使用；不能仅因模数个数或取值变化称为新机制。
2. V9/9.1 的公共二进制因子与格点整除判定在 V27 和 V51/52 重现。V51 具体的 FP8+CRT2 整除门控是组合变体，而非全新数学家族。
3. V11 的高位点积+精确低位恢复在 V16、V29、V34、V38.2 重现；低位补偿的密度及成本是必测项。
4. V28 已有 radix4096 Split32；V45 再实现；V50 MODE18 将其与双列复用、V46 replay 组合。MODE13/14/16/18/19 非 PROFILE 版本实际调用相同 replay46()，不是五种独立纠错算法。
5. V13 的 warp 生产/消费与 V30 owner ring 属同族，必须有新的重叠证据才重开。
6. V7/V9.1 的 LUT/metadata 与 V18/V20/V31/V48/V49 的消融属工程优化；V40/42 的 CTA 布局也不是数学创新。
7. V51/V52 分支漏掉 V50 MODE18 基线，只留 MODE4/10；以后不得因清理旧算法而丢失最新实测最佳基线。

## 当前保留与暂停决策

保留 MODE4 独立精确参考、MODE18 最新最佳精确候选（须确认可复现）、V41/42 最佳原生 FP8 对照、F780 SM120 原生对照。旧 MODE10 可作为历史辅助基线。暂停无新证据的常规 CRT 模数扫参、FP16 替代、六/九 MMA 分解、高位补偿、Dual MAD、LUT/raw/meta 消融、多 stream、warp ring。仅允许直接 Ada FP8 作不兼容诊断，不得生产使用。高回退格点不进入生产。保留源码和失败记录，不意味着每轮都要重新实例化、编译或测试。

V52 已有 CI 构建记录，但本次审计无 V52 GPU 日志；不能称其成功或失败，也不能把旧分支日志归给它。硬件经验误差界不是 PTX 保证；有限 digest gate 不能证明所有未来输入均准确。本审计不进行算法实现或构建。
