# R15A 冲刺：100× / Dice 0.80 性能线记录（2026-12-23）

> 公开样本实测记录，不是正式评测成绩。仅记录代码与指标；数据、权重、参赛 ZIP、平台日志与凭据均不入库。

## 当前公开成绩（同卡 BW，400 张 1200–1599，3 次独立进程均值）

| 版本 | 端到端均值 (s) | 相对 E00 均值 11.935051 s | Dice 后 320 | Dice 后 160 |
| --- | ---: | ---: | ---: | ---: |
| E00 | 11.935051 | 1.00× | 0.434674 | — |
| R15A（拟提交） | 0.276095 | 43.23× | 0.687932 | 0.695254 |
| R15A + HSA + c8（A/B 实测，待独立正式计时） | 0.192649 | 61.95× | 0.687932 | 0.695254 |
| R15A + HSA + c8 + host_trim（A/B 实测，待独立正式计时） | 0.180995 | **65.94×** | 0.687932 | 0.695254 |

目标：同卡端到端 ≤ 0.11935 s（100×）与 Dice 0.80；两者目前均未达到。

## 分阶段拆解（R15A，作业 1508063 探针，node a02r1n19）

一次典型 400 张运行（wall ≈ 289.2 ms，含探针自身开销）：

| 阶段 | ms |
| --- | ---: |
| import main | 17.7 |
| main 总计 | 221.3 |
| 其中 d2h（等 GPU 完成） | 92.0 |
| DirectAccelerator 初始化 | 84.3 |
| 其中 dlopen `libamdhip64.so` | 71.3 |
| malloc 432 MB slab | 15.1 |
| h2d（权重 + 输入） | 5.6 |
| write_nhw | 3.5 |
| 146 次 kernel launch（host 侧） | 1.4 |
| read_nhw | 0.7 |

- 固定开销 ≈ 113 ms：Python 启动 16 + import 18 + dlopen `libamdhip64` 64–71 + `libhsa-runtime64` 直连 dlopen 仅 14.8 ms + hipInit/module ~12。
- GPU 计算段约 92 ms（1507407 诊断）。

## 候选 A/B（同作业内 16 对 AB/BA 新进程交错，掩码逐像素核对）

脚本：`scripts/r15a_perf/compare_multi.py`（子进程入口与正式计时一致：独立新进程 `main(input, output, 'cuda:0')`，不 import torch），作业 1508250（ab3）：

| 候选 | 掩码差异（val320/speed400/399/401/unaligned17） | 原版均值 ms | 候选均值 ms | paired saved 中位数 ms | 更快的对数 |
| --- | --- | ---: | ---: | ---: | ---: |
| c8（8×8 空间专用卷积核，s1/dil2/s2） | 全 0 | 306.08 | 297.76 | **+17.48** | 14/16 |
| b32（BATCH_SIZE 80→32） | 全 0 | 296.77 | 322.06 | −20.96 | 3/16 |
| hsa（libhsa-runtime64 直连，调试中） | 运行报非有限值，未通过 | — | — | — | — |

- 早前作业 1508165（8 对）中 c8 只有 +1.43 ms（4/8），噪声大；ab3 的 16 对结果为正，保留继续复验。
- b32 变慢，不采用。
- OC4（卷积双缓冲，作业 1508021）：掩码一致但 paired saved 中位数 +1.74 ms（5/8），按标准拒绝。
- accuracy-run02（aux_distance 辅助头，本地短训）：baseline 0.679916 / control 0.679649 / aux_distance 0.679640，无提升。

## HSA 直连引擎（已通过 A/B，当前最好）

- `hsa_engine.cpp`：纯 C ABI 的 `libhsa-runtime64` 引擎（`hsa_init`/agent/queue/pool 枚举、`hsa_executable_load_agent_code_object`、symbol 遍历匹配 `.kd`、`hsa_amd_memory_pool_allocate`、AQL kernel dispatch packet 手写、doorbell 提交、completion signal、kernarg 环形槽）。
- 采用原因：`libamdhip64.so` dlopen ≈ 64–71 ms，`libhsa-runtime64.so` ≈ 14.8 ms，可望省 ~50 ms。
- 根因修复（作业 1508616）：AQL 的 `grid_size_x/y/z` 是总 work-item 数而非 HIP workgroup 数，且最初误用 `uint16_t` 截断大网格；改为 `uint32_t(gx * bx)` 并清零 kernarg 槽后，`hsa` 与 `hsa_c8` 在 5 个验证用例上 `validation_differing_pixels` 全部为 0：
  - `hsa`：16/16 对更快，paired saved 中位数 **56.70 ms**（original 258.21 ms → candidate 204.45 ms）。
  - `hsa_c8`：16/16 对更快，paired saved 中位数 **68.02 ms**（original 255.70 ms → candidate 192.76 ms）。
- `main.py` 侧 `FastHSA` 类 duck-type 替代 `DirectAccelerator`，打包 `libhsa_engine.so` 随包发布，失败可回退 HIP。
- 复验作业 1508640（同卡 16 对）：`hsa_c8` 仍 16/16 更快，median saved 61.56 ms（original 266.07 → candidate 208.42 ms，节点/时段波动）。
- 组合 A/B 作业 1508659（16 对 AB/BA，5 用例掩码差异全 0）：
  - `hsa_c8`：candidate 均值 193.42 ms，median saved 68.74 ms，16/16。
  - `hsa_c8_slim`：candidate 均值 193.77 ms，median saved 68.62 ms，16/16。
  - `hsa_c8_nofree`：candidate 均值 193.94 ms，median saved 66.75 ms，16/16。
  - `hsa_c8_slim_nofree`：candidate 均值 192.65 ms，median saved 68.98 ms，16/16。
  - 结论：Linux 上 slim（删 `Q11_KERNEL_SRC` 字面量）与 nofree 的增量都在 ±1 ms 噪声内；保留 `hsa_c8` 即可，`hsa_c8_slim_nofree` 作为候选备选。
- 阶段拆解（作业 1509118，`q17probe.py`，HSA+c8，中位数）：wall 199.66 ms = import 17.93 + main 141.77；main 内 **hsa_init 40.32**（ROCr 运行时初始化 + agent 枚举 + 建队列）、**d2h 79.69**（GPU 计算）、h2d 9.92、write_nhw 3.43、launch host 2.05、malloc 0.08。固定开销约 120 ms，GPU 约 80 ms——100× 的瓶颈在固定开销，不在 kernel。
- 初始化细分（作业 1509553，`q17probe.py` 加 CDLL 计时，节点 a02r1n19）：`ctypes.CDLL("libhsa_engine.so")` **19.30 ms**（dlopen `libhsa-runtime64.so` 及依赖）、`hs_init` **44.49 ms**（ROCr 初始化 + agent 枚举 + 内存池 + 建队列）、import 31.65（该节点偏慢，a02r1n07 上为 17.9）、h2d 10.09、d2h 79.56、write 3.46。**HSA 路径固定开销 ≈ CDLL 19 + hs_init 44 ≈ 64 ms，与 HIP 路径（dlopen 71 + hipInit 12 ≈ 83 ms）相比只省约 20 ms；其余收益来自 c8 和 trim。**
- `hs_init_timings()` C 接口已加入 `hsa_engine.cpp`（返回 hsa_init / iterate_agents / pools / kernarg alloc / queue_create 五段微秒），探针包装顺序有误（`_init` 被 `wrap(__init__)` 覆盖），内部拆分待下一轮修正后再测。
- hs_init 内部细分（作业 1509660 / 1509724，节点 a02r1n08）：`hs_init` 真实约 24 ms = `hsa_init()` 5.3 ms + **`hsa_queue_create` 18.7 ms**（KFD 建硬件队列）+ agent/pool/kernarg 合计 <0.3 ms；Python 侧 45 ms 的"hsa_init"含 CDLL 20 ms。环境变量 `HSA_ENABLE_SDMA=0` / `HSA_ENABLE_DMABUF=0` / `HSA_XNACK=0` / `ROCR_VISIBLE_DEVICES=0` 全部无效（25.2±0.1 ms）；队列长度 64（18.3 ms）与 kernarg 环改 malloc（18.3 ms）均无收益；CPU agent 软件队列返回 rc=16 不支持。**结论：建队列 19 ms 在当前 ROCr API 下是固定成本。**
- 逐 kernel 计时（作业 1509724，每次 launch 后 sync，`Q17_PERK=1`；整次运行 5 批×80 张）：`conv3x3_s1_relu_kernel` **53.6 ms（65 次）**、`conv3x3_s2_relu_kernel` 12.35 ms（15 次）、`mhsa_rel2d` 3.76、`ps_up_tiled` 3.0、`conv3x3_s1_8x8_relu`（c8）2.97、`conv3x3_dil2_8x8_relu` 2.85、`conv1x1_linear` 2.73、其余（attn/heads/prep/unpack/1×1_res）均 <1.2 ms。**GPU 侧 79 ms 的 2/3 在 13 个 s1 卷积层**，按各层 MAC 估算（dec2_0/dec3_0 各 ~0.4 G MAC/张，全网 ~1.9 G MAC/张）约 28 TFLOPS 量级，已接近 DCU FP32 峰值，继续调 block 的空间有限；s1 的核为 16×16 tile + LDS halo + 每输入通道 2 次 `__syncthreads` 的纯标量实现。
- 固定开销下限估算：Python 启动 ~10 + import 17–34 + CDLL 19 + hsa_init 5 + 建队列 19 + hs_load 1 + h2d 9 + 读写 5 + launch host 2 ≈ 87–100 ms；GPU 79 ms。到 119 ms 需 GPU 与固定开销各再砍约 30 ms，当前候选：h2d 改 `hsa_amd_memory_async_copy`（现 29 MB/9 ms ≈ 3.2 GB/s，SDMA 应可到 10 GB/s 以上，估省 5–6 ms）；import 侧精简 ctypes 之外的顶层；GPU 侧需重写 s1 的 tile/向量化，hperf 的 s1g/s2g 已证明微调无效。
- h2d 传输微基准（作业 1509976，`q17h2d3.py`，节点 a02r3n06，每个变体独立子进程）：29 MB `hsa_memory_copy` 可分页内存 **1.01 ms（30 GB/s）**，lock+copy+unlock 0.95 ms，锁定一次后重复拷贝 **0.69 ms（44 GB/s）**，mmap 文件页缓存 1.12 ms；64 MB 对应 2.06 / 1.95 / 1.47 ms；全部回读校验一致。`hsa_amd_memory_async_copy`（无论是否锁定）在 DTK 25.04.2 栈上段错误（Invalid address access），不可用。**结论：h2d 带宽不是瓶颈（29 MB ≤1 ms），探针里 9–10 ms 的 h2d 不是传输时间，锁定内存最多再省 0.3 ms；h2d 方向关闭。**
- host_trim（去 pathlib/ast，来自 hperf 会话 `perf/patches/host_trim.py`）合并 A/B，作业 1509494（16 对 AB/BA，5 用例掩码差异全 0，original 254.98–259.38 ms）：
  - `hsa_c8`：candidate 均值 198.02 ms，median saved 52.73 ms，16/16。
  - **`hsa_c8_trim`：candidate 均值 180.99 ms，median saved 84.33 ms，16/16**——trim 在 HSA 之上再省约 17 ms。
  - 同期 hperf 会话作业 1509443/1508439 的独立数据：`trim` +36.33 ms（15/16）有效；`slg`（单独 slim）−70.94（0/16）、`s2g` −35.69（2/16）、`mhsa40` −1.10、`lin8` −6.86 均无效；`trim_slim` +34.65（16/16）有效，`trim_slim_all4` −67.76（0/16）无效。结论：**host 侧 trim 保留，kernel 补丁 s1g/s2g/mhsa40/lin8/all4 在 DCU 上全部拒绝**。
  - 注意：`slim`（删 `Q11_KERNEL_SRC` 字面量）只在 trim 之后才稳定有效（`trim_slim` +34.65），单独使用为负；本会话 `hsa_c8_trim_slim` 在噪声作业 1509434 中 +102 ms 仅作方向参考。
- Dice 后处理扫描（作业 1510061，`q17dice4.py`，本地标签 1280–1600，hsa_c8 引擎重跑推理，不改权重与数值）：**本地评估完全复现官方分数**（CUTOFF −1.85：后 320 = 0.687932，后 160 = 0.695254，pooled Dice）。阈值扫描 −3.0…0.0 共 21 个点，曲线极平：后 320 最高在 −1.7（0.688020，+0.0001），后 160 最高在 −1.8（0.695381，+0.0001）；−2.2 到 −1.4 之间波动 <0.0003。形态学：去掉 <4 像素的 8 连通域 0.687832（−0.0001），1 像素膨胀 0.4607（大幅变差），先膨胀再去小块 0.4607。**结论：当前 CUTOFF 已近似最优，阈值与形态学后处理对 Dice 的收益 ≤0.0001，Dice 0.80 必须靠新模型/训练，后处理路线关闭。**
- 2026-12-24 作业 1510103（`q17ab_s1x2.py`，目录 `q17x-ab-s1x2b`，A/B 16 对）：队友 `perf/patches/perf3_kernels.py` 的 `s1x2`（两通道一组、同步次数减半，保留 LDS tiling）叠在 `hsa_c8_trim` 上，5 个验证用例 differing pixels 全 0。候选均值 211.77 ms vs 对照 212.70 ms（同节点原始基线 326 / 316 ms），均值只快约 0.9 ms，配对中位差 11.6 ms 与节点噪声同量级。**结论：s1x2 在 DCU 上收益 ≤1 ms，不计入成绩，内核侧最后一个不改掩码的候选关闭。**`dil2t` 与 c8 的 dil2 分发锚点冲突，不测。第一次提交 1510077 因 `-I` 隔离模式下脚本目录不在 `sys.path` 失败，已在 `q17ab_s1x2.py` 补 `sys.path.insert`。
## s1 卷积核寄存器分块重写：DCU 实测否决（2026-12-24 第 5 轮）

- 候选 `s1r`（`scripts/r15a_perf/perf6_kernels.py`，内核 `conv3x3_s1_relu_r4_kernel`）：每个线程从 2×2 像素改为 4×4 像素（仍 4 个输出通道），共享分块从 16×16 改为 32×32；输入与权重改为向量读取（每输入通道 LDS 读 52 次 → 24 次，乘加 144 → 576）。宽高 ≥32 的层用新核，其余层与 8×8 层保持原路径。每个输出的加法链未改动。
- 掩码一致：5 个验证用例（val320 / speed400 / tail399 / tail401 / unaligned17）differing pixels 全 0。
- **速度更慢**（作业 1510425，`~/q17x-ab-s1r/r15-ab4-1510425.json`，16 对独立新进程，叠在 `hsa_c8_trim` 上）：候选均值 178.6 ms，对照 `hsa_c8_trim` 176.9 ms，配对中位慢 1.7 ms。
- 结论：减少指令数 / LDS 读取次数在 DCU 上没有收益，与 `s1x2`（减少同步，收益约 0）合起来看，通用 s1 核的耗时不是同步或取数开销主导，**按原运算顺序重写 s1 核这条路线关闭**。不改掩码、不改运算顺序的前提下，`hsa_c8_trim` 已是已知最优。
- 同一作业的对照臂数据：`hsa_c8_trim` 176.9 ms ≈ 67.5×（节点较快的运行）；此前两次为 180.06 / 180.99 ms ≈ 66.3× / 65.9×。

## `hsa_c8_trim` 独立提交包：包级验证通过（2026-12-24 第 6 轮）

- 此前 `hsa_c8_trim` 只在 A/B 脚本里以「运行时打补丁」的方式存在。本轮把它做成独立包：`main.py` 与作业 1510425 实际运行的文件逐字节一致（sha256 `62a3d8ab…`，59527 字节，远端与本地分别用同一套补丁生成并比对）；包内新增 `hsa_engine.cpp` 与 `build_engine.py`，`BUILD.md` 的构建步骤变为 `python -I -B build_kernel.py hip` 加 `python -I -B build_engine.py`（后者用 g++ 编译 HSA 直连引擎，与 A/B 脚本在计时前执行的命令相同）。
- **第一版包失败（作业 1510617）**：只替换了 `main.py`，`build_kernel.py` 仍是原版，构建出的 `device.bin` 没有 8×8 核，运行时报 `hs_get_kernel failed 31 conv3x3_s1_8x8_relu_kernel`。8×8 核的源码在 `build_kernel.py` 的内核字面量里，必须一起替换。已修正。
- **第二版包通过（作业 1510626，节点 a02r1n08，`~/q17x-pkg2/r15-pkg2-1510626.json`）**：流程为解包 → `build_kernel.py hip`（1.2 s）→ `build_engine.py`（0.4 s）→ 每次运行都起独立新进程。5 个验证用例 differing pixels 全 0；原包均值 294.9 ms，候选 199.2 ms，配对中位节省 96.2 ms，16/16 快于原包。该节点偏慢（原包在较快节点为 250–258 ms），候选绝对值相应比 176.9–180.1 ms 高约 20 ms，**成绩仍以 176.9–180.1 ms ≈ 66–67.5× 为准**。
- 包本身未上传到公开仓库（含权重）。是否用它替换现行提交包、以及平台上是否允许额外的 g++ 构建步骤，需要队长 / 用户确认。

## 不改掩码路线的剩余空间与待拍板项（2026-12-24 第 4 轮）

- 正式口径复现（作业 1510210，`q17ab_repro.py`，目录 `q17x-repro1`，16 对独立新进程）：`hsa_c8_trim` 均值 **180.06 ms ≈ 66.3×**，16/16 对都快于原包，5 个验证用例 differing pixels 全 0；与作业 1509724 的 180.99 ms 一致。同节点原包 258 ms（节点 a02r1n08 上为 316 ms，节点间相差约 60 ms，候选绝对值相差约 32 ms）。
- 不改掩码的内核候选已全部在 DCU 上测完（c8 保留；s1x2 约 1 ms 噪声内；s1g/s2g/mhsa40/lin8/b32/OC4/s1x4/s2w 变慢或无效）。`c8` 的收益来自通用核在 8×8 层只有一个 16×16 tile、大半线程空转；128 / 64 / 32 各层每层算力相近（各约 37.7M 乘加/图，16×16 层约 21.2M），通用核在这些层已满载，把 `c8` 的做法推广到 16×16 不会复制同样的收益。
- 通用 s1 核的算术强度：每线程 2×2 像素 × 4 输出通道，每个输入通道 52 次 LDS 读对应 144 次乘加（约 2.8 乘加/读）。把像素块加到 4×4 并用 `threadIdx.z` 分组共享输入 tile，可到约 8 乘加/读，理论上限是把 s1 的 53.6 ms 压到一半（约 27 ms），对应约 155 ms ≈ 77×；仍到不了 100×（119 ms）。这是一次通用核重写，需要单独的 A/B 与 5 用例验证。
- 固定开销约 90 ms（python 启动 16 + import 18 + CDLL 19 + hsa_init 5 + 建队列 19 + 其它）里，建队列、CDLL、环境变量、队列变体都已试过无效。
- Dice：阈值与形态学后处理收益 ≤0.0001，0.80 需要新模型；`accuracy-next/README.md` 记录的选择集上限约 73%。
- **待用户 / 队里拍板**：① 接受当前 66×，把剩余时间用于正式口径复现与提交包；② 投入通用 s1 核重写（目标 75–80×，不改掩码）；③ 放开掩码约束（FP16/BF16、Winograd、剪枝）冲 100×，需重测 Dice；④ 训练新模型冲 Dice 0.80，需要训练时间与批准。

- 当前最好绝对均值 **180.99 ms**（`hsa_c8_trim`，完整独立进程，含解释器启动/import/推理/写盘），相对 E00 均值 11.935051 s = **65.94×**；较 R15A 公开 276.095 ms 节省约 95 ms。100×（≤119.35 ms）尚差 ~62 ms；Dice 0.80 仍无已验证路径（当前 0.687932 / 0.695254）。

## 文件

- `scripts/r15a_perf/compare_multi.py`：R15A 冻结包候选 A/B 运行器（含 c8 内核源码与 hsa/hsa_c8/hsa_c8_slim/hsa_c8_nofree/hsa_c8_slim_nofree 补丁）。
- `scripts/r15a_perf/hsa_engine.cpp` / `hsa_smoke.py` / `run_smoke.slurm`：HSA 直连引擎与最小自检。
- `scripts/r15a_perf/q17probe.py` / `run_probe.slurm`：`hsa_c8` 阶段耗时诊断（import / hsa_init / malloc / h2d / launch / d2h 等）。
- `scripts/r15a_perf/q17h2d.py` / `run_h2d.slurm`：h2d 传输微基准（分页 / 锁定 / mmap / async，每变体独立子进程）。
- `scripts/r15a_perf/q17dice.py` / `run_dice.slurm`：冻结模型的 CUTOFF 扫描与形态学后处理 Dice 评估（需本地标签文件，不入库）。
- `scripts/r15a_perf/run_bw.slurm`：单卡短测作业模板（`--gres=dcu:1 --cpus-per-task=4 --mem=14G --time=00:08:00`，partition `hx1hdnormal`）。
- 复现命令：`sbatch run_bw.slurm <R15A.zip> <data.npy>`，输出 `r15-ab2-<job>.json`。