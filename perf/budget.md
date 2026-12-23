# R15A 100× 预算表（12-24 01:5x 本会话核算）

目标：同卡端到端 ≤ 0.11935 s（100×）。现状 R15A = 0.276095 s（43.23×），基准 ≈ 11.935 s。
**本机 RTX 4060 的绝对时间不作正式加速比，本表只用相对比例与相位分解。**

## 相位预算

数据来源：phase probe 作业 1508063（python 启动 / import / DirectAccelerator 初始化 / malloc / run_buffers 各相），
以及本会话本地逐层 profile（`out_prof_*.json`，400 张，RTX 4060）。

| 阶段 | 现状 ms | 可削减 | 削减后 ms | 手段 | 谁在做 / 状态 |
|---|---|---|---|---|---|
| python 启动 | ~16 | — | 16 | 无（解释器固有） | — |
| import main | 32–48 | ~15 | ~20 | `slim`：删 30KB `Q11_KERNEL_SRC` 字面量、去模块级 `pathlib` / `ast` | hperf（`slim_entry.py` / `hperf_slim.py`），**BW 未测** |
| DirectAccelerator init | ~85（其中 libamdhip64 加载 ~70） | ~70 | ~15 | HSA 直连（绕过 libamdhip64，只要 libhsa-runtime64 14.8ms） | 原会话 `hsa_engine.cpp`，**ab-1509382 全 FAILED_RUN（str/Path bug，修中）** |
| malloc | ~15 | 0–10 | 5–15 | 复用/一次性 slab 已做；`nofree` 只省退出 | hperf `nofree`，**BW 未测** |
| run_buffers（GPU 计算） | ~92 | ~6 | ~86 | kernel：`s1x2`+`dil2t`（本机 148–171 → 139 ms，约 -9%） | 本会话，**本地 mask_diff=0，BW 未测** |
| run_buffers（host launch） | ~34 | ~29 | ~5 | 批提交 / HIP Graph / 引擎内部化 | 原会话 HSA 引擎（同上，修 bug 中） |
| d2h + 写盘 + 退出 | ~10 | ~5 | ~5 | `nofree`、精简 teardown | hperf |

## 结论

1. **把 host 侧全部兑现**（HSA 直连 -70、launch -29、slim -15、nofree -10）→ 约 **152 ms ≈ 78×**。
2. **再叠 kernel 最好情况**（-6）→ 约 **146 ms ≈ 82×**。
3. 要到 **119.35 ms**，GPU 计算必须从 ~92 ms 降到 **≤ 59 ms（-35%）**。本机逐层 profile 显示 s1 卷积已接近该写法的上限：
   `s1x2`（两通道分组）只给 -9%，`s1full`（全通道驻 LDS）反而更慢；s2 / ps_up / mhsa / head 合计仅 ~17 ms。
   **在「不改输出阈值、不用 FP16/BF16、不改每输出加法顺序」这三条约束下，-35% 做不到。**

→ **现实目标：75–85×（约 140–155 ms）。100× 在当前约束内不可达。**

## 若要继续冲 100×，只有三条路（都需要队里/用户拍板，都会动 Dice 复测）

- 放松精度约束（FP16/BF16）：此前实验证实会改 mask，Dice 必须重测，且有跌破 0.687932 的风险。
- 换卷积算法（Winograd / implicit GEMM）：改变累加顺序，mask 必变，同样要重测 Dice。
- 减计算量（剪枝 / 早退）：直接改模型，Dice 必变。

三条都不是「合规 + 不改 Dice」能做到的。所以**建议把队内目标定在 80× 档，把剩余时间全部投到 host 侧的兑现上机**。
