# General OPD 小实验结果报告

> 对应教程：[[General OPD原理与代码解读]] · [agentic-rl-lab · General OPD](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)
> 脚本：`experiments/general-opd/01-demo-sync.py`
> 实验日期：2026-12-25

---

## 1. 实验目的

按教程跑通 OPD 完整链路：student 采样 → teacher 对同一轨迹算 logprob → reverse KL advantage → importance_sampling 更新 → 保存权重。

## 2. 实验配置

| 项 | 值 |
| --- | --- |
| student | `Qwen/Qwen3.5-4B`（LoRA rank 32） |
| teacher | `Qwen/Qwen3.8-27B`（冻结，只算 logprob） |
| 数据集 | `AI-ModelScope/DeepMath-103K`（ModelScope 分片 1 个，216MB） |
| `--sample-size` | 20（随机抽 20 条 prompt） |
| `--steps` / `--batch-size` / `--group-size` | 5 / 1 / 2 |
| `--max-tokens` | 256 |
| 采样 | temperature 1.0 / top-p 1.0 |
| `--kl-penalty-coef` | 1.0（β） |
| `--sampler-refresh-steps` | 1（严格 on-policy） |
| learning-rate | 4e-5 |
| SwanLab | disabled |
| 运行方式 | 首次下载数据后复用本地分片 |

**运行命令：**

```bash
uv run python experiments/general-opd/01-demo-sync.py \
  --steps 5 --batch-size 1 --group-size 2 --max-tokens 256 \
  --sample-size 20 --swanlab-mode disabled \
  --dataset-dir <local_dataset_dir> \
  --save-weights-name opd-deepmath-qwen35-4b-sync-small
```

---

## 3. 运行结果

| Step | datums | completion tokens mean | tokens/s | reverse_kl | time |
| --- | --- | --- | --- | --- | --- |
| 0 | 2 | 256.0 | 31.9 | 0.1896 | 16.04s |
| 1 | 2 | 256.0 | 34.0 | 0.2679 | 15.08s |
| 2 | 2 | 256.0 | 40.3 | 0.1054 | 12.70s |
| 3 | 2 | 256.0 | 35.5 | 0.1900 | 14.44s |
| 4 | 2 | 256.0 | 28.3 | 0.1707 | 18.12s |

- 保存权重：`trio://run_09u2iguoyl7j/sampler_weights/opd-deepmath-qwen35-4b-sync-small`
- 总耗时 90.00s（含数据加载与客户端初始化）

**冒烟测试（额外执行，1 步、1 题、1 样本、max-tokens 128）：**

| Step | datums | completion tokens mean | tokens/s | reverse_kl | time |
| --- | --- | --- | --- | --- | --- |
| 0 | 1 | 128.0 | 9.9 | 0.1956 | 12.95s |

- 权重：`trio://run_27fx3ipbmev7/sampler_weights/opd-deepmath-qwen35-4b-sync`

---

## 4. 数据驱动的观察

### 4.1 全链路跑通
- 5 个 step 都产出了 `datums=2`（batch 1 × group 2），没有空 datum、没有报错、没有 NaN；
- 每步都执行了 student 采样 + teacher logprob + forward_backward + optim_step；
- 最终 LoRA 权重保存成功（`trio://run_09u2iguoyl7j/...`）。

### 4.2 reverse KL 的波动
- 数值在 **0.105 ~ 0.268** 之间，均值约 **0.185**；
- 没有单调下降（step 1 反而升到 0.2679），说明 5 步太少、每步只有 2 条轨迹（每组 1 题 × 2 样本、每条 256 token），统计噪声大；
- 教程也说“不要只看一个 step 的 reverse_kl_mean，要看多步趋势”；本实验只能说明信号是正的、量级合理（teacher 与 student 对同一 token 的 logprob 差平均约 0.18 nats），不能说明“是否在收敛”。

### 4.3 生成长度固定 256
- 所有 completion 都是 **256.0 token** = `--max-tokens 256` 上限，说明 20 条 DeepMath prompt 较难，模型推理都写满了上限被截断；
- 因此这次实验的 supervision 覆盖的是“推理中途被截断的 token”，不是完整答案；
- 若要看到完整推理和 `\boxed{}`，需要加大 `--max-tokens`（如 512/1024）。

### 4.4 吞吐
- tokens/s 在 28~40 之间，step 耗时 12~18s；
- 这是整步训练吞吐（含 sampler 刷新、采样、teacher 打分、前向反向、optimizer），不是纯生成速度。

### 4.5 与 GRPO 的对比
- **无退化概念**：OPD 不比较组内 reward，没有 `degenerate` / `datums=0` 的问题，每步都有有效信号；
- **没有 reward / 正确率指标**：DeepMath 是 prompt-only，本 experiment 不知道答案对错（教程也强调：KL 下降 ≠ 正确率提升）；
- **teacher 打分成本**：每步多了 27B teacher 的 `compute_logprobs`（不重新生成，只对已有 token 算 logprob），这是 OPD 相对 GRPO 的额外开销。

---

## 5. 实验中遇到的问题（环境相关，非算法）

1. **数据集缓存目录报错**：首次使用默认 `--dataset-dir`（`experiments/general-opd/datasets/DeepMath-103K`）时，`datasets` 写 `.datasets_cache` 的 lock 文件失败：
   `FileNotFoundError: ...\.datasets_cache\...parquet_default-...lock`
   —— 是 Windows 下 `datasets` 的 filelock 与本地路径/缓存目录问题（同一目录上一级刚创建 `.datasets_cache` 是空的）。
   **解决**：改用新的 `--dataset-dir`（如 `.../gramon/deepmath_test`），脚本会自动重新下载并正常加载（已验证成功）。没有改任何代码。
2. **两次 modelscope 警告**：`Cannot confirm the cached file is for revision: master`，属正常提示，不影响功能。

---

## 6. 结论

1. **OPD 全链路验证成功**：student 采样 → teacher 对同一轨迹打 logprob → reverse KL advantage → importance_sampling 更新 → 保存权重，5 步全部正常执行。
2. **reverse KL 均值 ≈ 0.185（范围 0.105~0.268）**：量级合理，波动大（样本太少），5 步无法判断收敛趋势。
3. **生成长度全部撞上限 256**：DeepMath 题偏难，需要更大的 `--max-tokens` 才能看到完整回答。
4. **OPD 与 GRPO 的最大区别在本次实验中得到印证**：没有退化、没有 reward 指标，监督完全来自 teacher 的 token 级 logprob。

## 7. 下一步建议
- 加大 `--max-tokens`（512）让回答完整；
- 加大 `--steps`（10~20）、`--batch-size`（2~4）、`--sample-size`（100）看 reverse KL 趋势；
- 若要评估“是否变好”，需要额外的任务评测（DeepMath 有标准答案字段可做正确率评测，但本教程脚本不读）；
- 可以再对照异步版 `02-demo-async.py` 跑同样配置对比速度。

## 8. 原始输出摘要

```
Loaded 20 DeepMath prompts
step 000/5 | datums 2 | completion tokens mean 256.0 | tokens/s 31.9 | reverse_kl 0.1896 | time 16.04s
step 001/5 | datums 2 | completion tokens mean 256.0 | tokens/s 34.0 | reverse_kl 0.2679 | time 15.08s
step 002/5 | datums 2 | completion tokens mean 256.0 | tokens/s 40.3 | reverse_kl 0.1054 | time 12.70s
step 003/5 | datums 2 | completion tokens mean 256.0 | tokens/s 35.5 | reverse_kl 0.1900 | time 14.44s
step 004/5 | datums 2 | completion tokens mean 256.0 | tokens/s 28.3 | reverse_kl 0.1707 | time 18.12s
Saved weights: trio://run_09u2iguoyl7j/sampler_weights/opd-deepmath-qwen35-4b-sync-small
# train cost 90.00s
```

## 9. 相关笔记
- [[General OPD原理与代码解读]]
- [[GRPO原理与代码解读]]
- [[GRPO实验结果汇总]]
