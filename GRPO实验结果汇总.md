# GRPO 实验结果汇总（GSM8K · Qwen3.5-4B · LoRA）

> 汇总自两次本地实验报告：`GRPO实验报告.md`、`GRPO三Loss对比实验报告.md`
> 对应教程：[agentic-rl-lab · GRPO](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/)
> 实验日期：2026-12-21 | 脚本：`experiments/grpo/01-demo-sync.py`

---

## 1. 实验总览

| 实验 | 配置 | 结果 |
| --- | --- | --- |
| 实验 A：3 步 IS（15 题） | steps=3, batch=5, group=4, max_tokens=512, IS | 3 步仅 2 步有训练信号，reward 0.90~1.00，耗时 216.47s |
| 实验 B：三 loss 对比（各 3 步，三个独立 run） | 同上，loss = IS / PPO / CISPO | 三种 loss 全部跑通，但 3 步内表现无显著差异 |

**共同配置**：

| 项 | 值 |
| --- | --- |
| 底座模型 | Qwen/Qwen3.5-4B（PyTRIO 托管） |
| 微调方式 | LoRA rank 32 |
| 数据集 | GSM8K train（7473 条）前 5~15 条 |
| `max_tokens` | 512 |
| `temperature` / `top_p` | 1.0 / 1.0 |
| `learning_rate` | 4e-5 |
| SwanLab | disabled |
| 结果 | 三份 LoRA 权重已保存，无报错/NaN/发散 |

---

## 2. 实验 A：基础 3 步 IS（原始数据）

| Step | reward | degenerate | datums | train_tokens | avg_gen_len | loss_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.000 | 100% | 0 | 0 | 193.2 | n/a |
| 1 | 0.900 | 60% | 8 | 3104 | 285.4 | 0.0125 |
| 2 | 0.950 | 80% | 4 | 1585 | 265.1 | 0.0463 |

- 权重：`trio://run_hpybg8jge92n/sampler_weights/grpo-sync-qwen35-4b-gsm8k-importance-sampling-steps3`，耗时 216.47s。
- **Step 0 退化 100%**：5 道题全部答对（reward=1.000）→ 组内 advantage 全 0 → `datums=0`，没有做训练；
- **Step 1/2 出现信号**：非退化组（60%/80%）→ `datums > 0`、`train_tokens > 0`、`loss_mean` 有值，首次完成真实梯度更新；
- 成本：约 **0.23 元**（PyTRIO 控制台实测）。

---

## 3. 实验 B：三 Loss 对比（原始数据）

以下三组配置完全相同，仅 `--loss-fn` 不同。

### 3.1 importance_sampling

| Step | reward | degenerate | datums | train_tokens | avg_gen_len | loss_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.900 | 80% | 4 | 1534 | 226.8 | 0.1186 |
| 1 | 0.950 | 80% | 4 | 1426 | 280.2 | 0.0649 |
| 2 | 0.900 | 80% | 4 | 1815 | 260.6 | 0.0425 |

权重 `trio://run_9nxlgtgu2zp6/sampler_weights/grpo-sync-qwen35-4b-gsm8k-importance-sampling-steps3`，耗时 184.25s

### 3.2 ppo

| Step | reward | degenerate | datums | train_tokens | avg_gen_len | loss_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.950 | 80% | 4 | 1494 | 225.8 | 0.0645 |
| 1 | 0.950 | 80% | 4 | 1607 | 283.4 | 0.0458 |
| 2 | 0.850 | 60% | 8 | 2986 | 315.9 | 0.0816 |

权重 `trio://run_13jzyqej0wz0/sampler_weights/grpo-sync-qwen35-4b-gsm8k-ppo-steps3`，耗时 206.60s

### 3.3 cispo（自定义 `forward_backward_custom`）

| Step | reward | degenerate | datums | train_tokens | avg_gen_len | loss_mean |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.900 | 80% | 4 | 1375 | 219.8 | **-0.0508** |
| 1 | 0.800 | 60% | 8 | 3641 | 311.2 | **-0.0158** |
| 2 | 0.950 | 80% | 4 | 767 | 276.1 | **-0.0153** |

权重 `trio://run_ng2czmpn2f2p/sampler_weights/grpo-sync-qwen35-4b-gsm8k-cispo-steps3`，耗时 232.64s

---

## 4. 数据驱动的观察

### 4.1 退化是主要瓶颈（60% ~ 100%）

| Run | Step 0 | Step 1 | Step 2 | 平均退化率 |
| --- | --- | --- | --- | --- |
| 实验 A · IS | 100% | 60% | 80% | **80%** |
| 实验 B · IS | 80% | 80% | 80% | 80% |
| 实验 B · PPO | 80% | 80% | 60% | **73%** |
| 实验 B · CISPO | 80% | 60% | 80% | 73% |

- 4 个 run 共 12 个 step，其中 **10 个 step 退化率 ≥ 60%**；
- 只有实验 A 的 Step 0 出现 100% 退化（全对），其余 run 的 Step 0 退化率均为 80%；
- 结论：GSM8K 前 15 题对 Qwen3.5-4B **太简单**，大多数组是“全对”，没有组内差异 → 没有训练信号。这与教程“模型太强或太弱都会退化”的理论一致。

### 4.2 reward 的分布

| Run | Step 0 | Step 1 | Step 2 | 平均 |
| --- | --- | --- | --- | --- |
| 实验 A · IS | 1.000 | 0.900 | 0.950 | 0.950 |
| 实验 B · IS | 0.900 | 0.950 | 0.900 | 0.917 |
| 实验 B · PPO | 0.950 | 0.950 | 0.850 | 0.917 |
| 实验 B · CISPO | 0.900 | 0.800 | 0.950 | 0.883 |

- 全部在 0.80~1.00 区间，整体平均约 0.92；
- 3 步之内看不出随训练上升的趋势（步数太少 + 数据太简单）；
- 不同 loss 之间差异（0.883 vs 0.917）在随机波动范围内，**不能得出“哪种 loss 更好”的结论**。

### 4.3 有效训练量

| Run | datums 合计 | train_tokens 合计 | loss_mean 首次出现 |
| --- | --- | --- | --- |
| 实验 A · IS | 12 | 4689 | Step 1（0.0125） |
| 实验 B · IS | 12 | 4775 | Step 0（0.1186） |
| 实验 B · PPO | 16 | 6087 | Step 0（0.0645） |
| 实验 B · CISPO | 16 | 5783 | Step 0（-0.0508） |

- 四个 run 都有 `datums > 0` 和 `train_tokens > 0`，说明训练步真实执行；
- PPO 和 CISPO 在实验 B 中各有一行 `datums=8`（60% 退化时有 2 个非退化组），IS 三行都是 `datums=4`。
- `loss_mean` 的绝对值/符号不能直接比较好坏（结构不同，见 5）。

### 4.4 代码路径验证

| 路径 | 证据 | 结果 |
| --- | --- | --- |
| 内置 `importance_sampling` | `loss_fn: importance_sampling`，loss 正常产出 | ✅ |
| 内置 `ppo` | `loss_fn: ppo`，loss 正常产出 | ✅ |
| 自定义 `cispo`（`forward_backward_custom`） | `loss_fn: cispo`，`cispo/train_tokens` 等指标产出 | ✅ |
| 退化组跳过逻辑 | Step 0（100%）datums=0、`loss_mean: n/a` | ✅ |
| 权重保存 | 每次 run 结束保存 `sampler_weights/...` | ✅ |

---

## 5. CISPO 的 loss 为负（解释）

CISPO 公式：

$$
\mathcal{L}=-\mathbb{E}\big[\mathrm{sg}(\mathrm{clip}(\mathrm{ratio}))\cdot \log p_\theta(x)\cdot A\big]
$$

- `target_logprob` $\le 0$（log 概率为负）；
- 当 advantage 为正（好的 token）时，`target_logprob * advantage ≤ 0`，取负后该项贡献 $\ge 0$；
- 当 advantage 为负时贡献 $\le 0$；
- 最终 loss 的符号取决于正负 advantage token 的混合比例。本次负 advantage token 的加权和更大 → loss 为负。

**IS / PPO 的 loss 符号同理**（`loss = -weighted(advantage)`），正负都可能出现。**loss 的符号/绝对值不代表好坏**，真正要看 reward、退化率、以及是否发散。

---

## 6. 结论

1. **GRPO 全链路跑通**：数据加载 → rollout 采样 → boxed-answer reward → 组内 advantage → Datum（右移对齐 + prompt mask）→ 三种 loss 的 forward/backward → optim_step → LoRA 权重保存，全部正常。
2. **退化率是当前最大问题**：12 个 step 中平均退化率 73%~80%，GSM8K 前 15 题对 4B 模型太简单，组内缺乏差异。
3. **3 步规模下三种 loss 无法区分**：reward 0.80~1.00、平均约 0.9；差异落在随机波动内，**不能得出哪种更强的结论**（教程也强调 GRPO 很吃 reward、数据难度、group size、温度、学习率、步数）。
4. **成本极低**：实验 A 实测 0.23 元；三组对比共约 0.7 元。

## 7. 下一步建议（想真正比较三种 loss）

| 措施 | 目的 |
| --- | --- |
| `--temperature 1.2` | 采样更发散，增加组内“有对有错”的比例 |
| 跳过简单的题 / 换更难的数据 | 降低退化率到 20%~50% 的“有信号区间” |
| 增加步数到 30~100 | 才能看出 reward 是否随训练上升 |
| 打开 `--swanlab-mode online` | 用曲线对比三种 loss 的训练动态 |
| 固定随机种子 + 多种子 | 减少单次运行的噪声，才能比较 loss 差异 |

---

## 8. 原始输出归档

- 实验 A 日志：`GRPO实验报告.md`（首次 3 步 IS）
- 实验 B 日志：`GRPO三Loss对比实验报告.md`（IS / PPO / CISPO 对比）
- 本地副本：`C:\Users\27943\Desktop\RL\agentic-rl-lab\`

## 9. 相关笔记

- [[GRPO原理与代码解读]]
- [[RL-Loss函数知识总结]]
