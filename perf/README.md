# 高性能线：R15A 冲刺 100× 的 host / kernel 优化与本地验证工具

> 2026-12-23 晚 · 数据来自 BW 阶段探针与本机 RTX 4060 本地复现，**本地数字只用于相对比较，正式计时以 BW 作业为准**。
> 本目录只放代码与脱敏记录；权重包、device.bin、数据与原始日志不入库（见仓库 `.gitignore`）。

## 1. 现状（起点）

| 项 | 数值 |
| --- | --- |
| 基线 R15A（同卡端到端） | 0.276095 s = 43.23×（目标 100× ≈ 0.11935 s） |
| 精度 | Dice 0.687932（后 320），160 张 0.695254 |
| BW 阶段探针（作业 1508063，单次约 276 ms） | python 启动 ~16 ms；`import main` ~48–64 ms；`DirectAccelerator` 初始化 ~85 ms（其中 `find_lib_cdll` 加载 libamdhip64 ~70 ms）；`malloc` ~15 ms；`run_buffers` ~126 ms（其中 `d2h` 等待 GPU 完成 ~92 ms）；余下为退出/收尾 |

结论：要摸 100×，必须同时砍 **固定 host 开销**（import、库加载、分配、退出）和 **GPU 内核时间**（约 92–126 ms）。

## 2. 本轮候选补丁（`perf/patches/`）

所有补丁都是 `src -> src` 的纯文本替换，不改变任何数值路径；在本地 CUDA 上**逐像素校验 mask 完全一致（diff = 0）**后才值得占 BW 作业。

| 补丁 | 函数 | 内容 | 本地效果（RTX 4060 / Windows Py3.9） |
| --- | --- | --- | --- |
| `host_trim.py` | `patch_trim` | 去掉 `import main` 时的两个重 import：`pathlib`（连带 fnmatch/re/urllib/ipaddress）与 `ast`（换迷你 NPY header 解析 + `os.path`） | `import main` 79→48 ms（本机）；BW Linux 预估省 12–18 ms |
| `slim_entry.py` | `patch_drop_kernel_literal` | `main.py` 内嵌的 ~30 KB 内核源码字符串 `Q11_KERNEL_SRC` 在 AOT（有 device.bin）路径下**从不被读取**；删掉后模块 44.5→23.3 KB，解析/编译更快 | 叠加 trim 后再省 ~7 ms（本机 `import main` 48→41 ms） |
| `slim_entry.py` | `patch_nofree` | 去掉结尾 `acc.free(slab)`：411 MB 显存显式释放改由进程退出回收 | 本机 Windows（WDDM）`main()` 降 ~100 ms+；**Linux/HIP 上收益未知，需 BW A/B**；mask diff=0 |
| `hperf_patches.py` | `patch_s1g` / `patch_s2g` | 3×3 s1 / s2 ReLU：去 `__syncthreads()` 的共享内存 tiling，改 direct-load（线程映射、每输出累加顺序与原 kernel 一模一样） | 本机 4060 上略慢（direct-load 不吃香），BW 上是否更快以 A/B 为准 |
| `hperf_patches.py` | `patch_mhsa40` | 4 头 hd=40 特化：`q_vec/acc_v` 常驻 VGPR（去掉 528B scratch spill），K/V 驻 LDS | 本机 mask diff=0 |
| `hperf_patches.py` | `patch_lin8` | 1×1 qkv / res 变体：每线程 8 个输出通道（复用输入 8 次） | 本机 mask diff=0 |
| `perf2_kernels.py` | `patch_h8s1` | 8×8 层（br_post）专用 s1：原 kernel 16×16 tile 配 256 线程，8×8 时 3/4 线程闲置；新 kernel 一像素一线程（4 oc/线程），累加链与原来逐项一致 | 本机 mask diff=0；同钟对比 br_post 9.34→4.91 ms（×5） |
| `perf2_kernels.py` | `patch_dil2t` | 8×8 层（br_dil）dil2 从"1 输出/线程裸循环"改为 LDS tiled（8×8 输入块驻 LDS + 16 oc/block）；ic→ky→kx 累加顺序与"只加在界内的 tap"保持一致 | 本机 mask diff=0；同钟对比 br_dil 13.85→9.11 ms（×5） |
| `perf2_kernels.py` | `patch_perf2` | 上面两个 8×8 特化 | 本机 mask diff=0 |
| `perf3_kernels.py` | `patch_s1x2` | 所有 s1 层：每轮循环处理 2 个输入通道（halo tile 与权重一次装载两个通道），同步次数和 tile 重载次数减半；每个输出的加法序列不变 | 本机 mask diff=0；同钟对比 kernel 总时长约 157→142 ms，s1 层约 104→94 ms。**DCU 实测无效**（只快约 0.9 ms，在噪声内）。每轮 4 通道（`patch_s1x4`）反而更慢，未采用 |
| `perf4_kernels.py` | `patch_s1full` | 按输入通道数选每轮装载的通道数（ci=4/16/24 的层一次装完，循环内无同步）| 本机 mask diff=0，但**比 `s1x2` 慢**（kernel 总时长约 143 ms vs 139.6 ms），未采用，仅留档 |
| `perf5_kernels.py` | `patch_s2w` | s2 卷积输出分块从 16×16 加宽到 16×32（33×66 halo，512 线程），每输出装入的输入数据减半 | 本机 mask diff=0，但**慢一倍**（同钟对比 s2 层 18.7 → 约 39 ms，线程块数减半），**判死，不进上机包** |

组合顺序：`s1g/s2g/mhsa40/lin8` 先做（改动 `main.py` 内核文本与 `build_kernel.py`），再 `trim`，最后 `slim`。`validate_patches.py` 已按此顺序固化。
注意 `s1g` 与 `h8s1` 都改写同一个 `s1` 分发点，**二者互斥**（只能二选一）；`dil2t` 与其它任意组合兼容。
`dil2t` 依赖 8×8 输入块驻 LDS（`h == 8 and w == 8 and c5 % 16 == 0` 才走新 kernel，否则回落原 kernel），对其它形状自动退回。

### 明确没采用的

- `os._exit(0)` 直接跳 teardown：本机可省 ~50 ms，但不符合"`main` 正常返回、输出关闭、进程自行退出"的字面要求，未纳入任何候选。
- FP16/BF16 计算、改阈值：会改 mask（前期试过 FP16 有数百像素差异），属于改精度模型，不属于本轮"等价加速"。

## 3. 本地 CUDA 验证台（`perf/local_bench/`）

把 R15A 的 `device.bin` 用 NVRTC 在本地 NVIDIA 卡现编（torch 自带 nvrtc，跳过 `.alt` 变体 dll），就能在几百毫秒级地真跑完整模型，做 **逐像素 mask 比对 + 逐层 CUDA-event 计时**，不用占 BW 作业。

```powershell
# 0) 准备输入（官方 400 张顺序：seed 20261222 打乱 1200..1599）与标签
python perf/local_bench/bench.py make-input data.npy input400.npy
python perf/local_bench/bench.py slice-labels label.npy label400.npy

# 1) 给冻结 R15A 的 submission 副本编本地 CUDA device.bin
python perf/local_bench/build_cuda.py <orig_submission_dir>

# 2) 基准：跑 400 张、输出 mask、算 Dice
python perf/local_bench/bench.py time <orig_submission_dir> input400.npy out_orig400.npy --repeats 3
python perf/local_bench/bench.py dice out_orig400.npy label400.npy

# 3) 候选补丁端到端校验（自动编 device.bin、跑 3 次、逐像素比对）
python perf/local_bench/validate_patches.py <orig_submission_dir> input400.npy out_orig400.npy `
    --sets s1g s2g mhsa40 lin8 hperf_all4 trim slim trim+slim trim+slim+hperf_all4

# 4) 逐层内核计时
python perf/local_bench/profile_kernels.py <orig_submission_dir> input400.npy out_prof.npy

# 5) import 开销
python perf/local_bench/probe_import.py <patched_submission_dir>
```

### 本地验证结果（RTX 4060 Laptop，400 张，mask 比对基准 = 原版本地输出）

| 集合 | mask_diff | 说明 |
| --- | --- | --- |
| `s1g` / `s2g` / `mhsa40` / `lin8` | 0 | 各自单独真跑通过 |
| `hperf_all4` | 0 | 4 个内核补丁全叠 |
| `h8s1` / `dil2t` / `perf2` | 0 | 8×8 两层特化（单独 / 叠加） |
| `trim` / `slim` / `trim+slim` | 0 | host 侧补丁 |
| `trim+slim+hperf_all4` | 0 | 全叠（不含 perf2） |
| `trim+slim+perf2` | 0 | host 裁剪 + 8×8 特化 |
| `s1x2` / `s1x2+dil2t` / `trim+slim+s1x2+dil2t` | 0 | 两通道 s1（单独 / 叠加 tiled dil2 / 再叠加 host 裁剪）；`s1x4` 同样为 0 但更慢 |
| `s2w` / `s2w+s1x2` | 0 | 加宽的 s2（更慢，未采用） |

（本地 Dice（1200–1599, seed 20261222）原版 0.699589；与 BW 的 0.687932 的差别来自 CUDA/HIP 浮点舍入，仅作本地参考。）

### 本地逐层内核时间（原版 R15A，400 张，合计 203.7 ms）

| 层 / kernel | ms | 占比 |
| --- | ---: | ---: |
| s1 conv 全部 14 层（`conv3x3_s1_relu_kernel` ×70 次调用） | 132.4 | 65% |
| ├ ci=16 h=128 co=16（enc1_1+dec1_1） | 23.5 | |
| ├ ci=32 h=64 co=32（enc2_1+dec2_1） | 18.7 | |
| ├ ci=64 h=32 co=64（enc3_1+dec3_1） | 18.0 | |
| ├ ci=24 h=128 co=16（dec1_0） | 15.2 | |
| ├ ci=48 h=64 co=32（dec2_0） | 12.5 | |
| ├ ci=96 h=16 co=96 / ci=96 h=32 co=64 / ci=160 h=8 / ci=144 h=16 / ci=4 h=128 | 4.3–12.3 | |
| s2 conv（4 层 ×5 batch） | 26.9 | 13% |
| dil2（8×8 扩张卷积） | 19.1 | 9% |
| upsample（`ps_up_tiled` ×20） | 6.9 | 3% |
| qkv（1×1 linear） | 5.5 | 3% |
| mhsa / head / res / attr / prep / unpack | 11.5 | 6% |

模型总计算量约 231 GMAC（0.46 TFLOP / 400 张）。按 DCU 实测，s1 卷积 396 GFLOP 用了 53.6 ms，即 **7.4 TFLOPS**；就算这 396 GFLOP 全部跑在 20 TFLOPS 上也要 19.8 ms，GPU 侧剩余空间有限。s2 卷积只有 3.9 TFLOPS，但加宽分块（`s2w`）在本机更慢。详见 [`budget.md`](budget.md) 与 `local_bench/roofline.py`。

## 4. 建议的 BW A/B 顺序

1. `trim`（风险最低，纯 import 裁剪）
2. `trim+slim`（再叠 30KB 字面量裁剪 + 去 free；`nofree` 收益为 Linux 未知量，值得单独看）
3. `hperf_all4` / `trim+slim+hperf_all4`（内核 direct-load 与特化）
4. `perf2` / `trim+slim+perf2`（8×8 两层：br_post 线程利用率 + br_dil tiled；与 s1g 互斥）
5. `s1x2+dil2t` / `trim+slim+s1x2+dil2t`（本机同钟对比里最好的 kernel 组合；与 `s1g`、`h8s1` 互斥，可与 `dil2t` 叠加）

## BW 实测后的变化（2026-12-24）

- DCU 同卡 A/B：`trim` 有效（中位 +36 ms），`slim` 在 `trim` 之上没有叠加收益，`s1g` / `s2g` / `mhsa40` / `lin8` 全部变慢或持平，以上候选不再进组合。完整数据与预算见 [`budget.md`](budget.md)。
- `s1x2`（作业 1510103，叠在 `hsa_c8_trim` 上）：5 组掩码差异全 0，但只快约 0.9 ms（211.77 对 212.70 ms），在节点噪声内，**无效**。
- `s1r`（BW 会话自测，作业 1510425：s1 核每线程 4×4 像素 + 向量读共享内存）：5 组掩码差异全 0，但 DCU 上**更慢**（178.6 对 176.9 ms，配对中位慢 1.7 ms），**无效**。
- 按「保留原加法顺序」重写 s1 核的几条相反写法（减同步的 `s1x2`、去 LDS 的 `s1g`、寄存器分块的 `s1r`）在 DCU 上都没用，**这条路线关闭**；不改掩码的前提下 `hsa_c8_trim` 已是已知最优。
- `dil2t` 是唯一还没在 DCU 上测的内核候选（本机约省 3.7 ms，折算 DCU 约 2 ms），它与 `hsa_c8` 改同一个 dil2 分发点，暂未提交。
- 当前 BW 最好是 BW 会话的 `hsa_c8_trim`：180.06 ms ≈ 66.3×（正式口径复现作业 1510210），Dice 0.687932。
- **本机 RTX 4060 的内核计时不能用来预测 DCU 的内核收益**：`s1x2` 在本机快约 9%，在 DCU 上只有约 0.9 ms；DCU 上慢 71 ms 的 `s1g` 在本机只是略快。`local-bench` 只用于验证掩码是否逐像素一致。
- 内核候选已无可用项（只剩 `dil2t` 没上 DCU，预期收益约 2 ms，不再提交）；剩余空间都在固定开销（约 90 ms）。队内交接文档已写明不引入局部启动器，所以这部分只能靠 HSA 直连继续压缩。

## 5. 待办

- [x] `trim` / `slim` / `hperf_all4` 的 BW 8 对 AB/BA 实测：`trim` 有效，其余无效或变慢。
- [x] `s1x2` 的 BW 实测：无效（约 0.9 ms，在噪声内）。
- [x] `dil2t` 的 BW 实测：未提交，不再提交。预期收益约 2 ms，与 `hsa_c8` 的分发点重叠，且同类候选 `s1x2`、`s1r` 在 DCU 上都无收益。
- [x] `s1r` 的 DCU 实测（BW 会话作业 1510425）：更慢 1.7 ms，无效。
- [x] HSA 直连已由 BW 会话做完：约省 20 ms，远小于探针估的 70 ms。