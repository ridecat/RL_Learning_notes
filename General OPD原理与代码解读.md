# General OPD 原理与代码解读

> 对应教程：[agentic-rl-lab · General OPD](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)
> 源码：`experiments/general-opd/01-demo-sync.py`（同步版，403 行）、`02-demo-async.py`（异步版，489 行）
> 上游：[[GRPO原理与代码解读]]、[[RL-Loss函数知识总结]]

---

## 一、OPD 是什么：和 GRPO 的根本区别

| | GRPO | OPD（On-policy Distillation） |
| --- | --- | --- |
| 监督信号来源 | **reward**（0/1 规则打分） | **teacher 的 token 级 logprob** |
| 需要参考答案吗 | 需要（GSM8K 标准答案） | **不需要**，数据只要 prompt |
| 老师是什么 | 无 | 一个冻结的更强模型（如 Qwen3.8-27B） |
| 损失目标 | 提高高 reward token 概率 | **最小化 student 到 teacher 的 reverse KL** |
| 每条 completion 如何学 | 组内相对 advantage（组内比较） | **每条 completion 独立**按 teacher 逐 token 纠偏 |
| group_size 作用 | 算组内均值和 advantage | 只是多采样几条 on-policy 轨迹，**不算组内 relative** |

**一句话**：OPD = 学生先自己走一遍，老师沿着学生**实际走出的每一步**逐 token 告诉它“这一步该往哪偏”。本质是把“模仿老师答案”变成“在我自己会走到的状态上听老师纠正”。

**为什么叫 on-policy**：轨迹来自**当前 student**（每个 step 用当前 LoRA 权重采样），而不是固定数据集或 teacher 预生成的答案。GKD（Generalized Knowledge Distillation）提出让学生在自己生成的序列上接受老师反馈，MiniLLM 系统研究了 reverse KL，OPD 就是两者结合。

---

## 二、核心公式

给定 prompt $x$，student 采样 $y \sim \pi_\theta(\cdot|x)$，teacher 是冻结的 $\pi_T$。

**目标：最小化 reverse KL**

$$
D_{\mathrm{KL}}(\pi_\theta \parallel \pi_T) = \mathbb{E}_{y\sim\pi_\theta(\cdot|x)}\big[\log \pi_\theta(y|x) - \log \pi_T(y|x)\big]
$$

**逐 token 形式**（第 t 个 token）：

$$
r_t^{\mathrm{KL}} = \log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_T(y_t \mid x, y_{<t})
$$

**转成 advantage**：

$$
A_t = -\beta \cdot r_t^{\mathrm{KL}}
$$

对应代码只有两行：

```python
reverse_kl = np.asarray(student_lps) - np.asarray(teacher_lps)
advantages = -args.kl_penalty_coef * reverse_kl
```

**直觉**：

- `student_logprob > teacher_logprob`：student 比 teacher 更偏爱这个 token → `advantage < 0` → 训练**压低**它；
- `student_logprob < teacher_logprob`：teacher 更偏爱这个 token → `advantage > 0` → 训练**提高**它；
- `β`（`kl_penalty_coef`）控制向 teacher 靠拢的力度，默认 `1.0`。

**注意**：单个 token 的 `reverse_kl` 可以为负；只有对完整分布取期望后才保证非负。日志里偶尔看到负的 token 级均值不等于公式失效。

---

## 三、和 SFT 的区别（教程表格）

| 对比项 | 传统离线蒸馏（SFT 式） | On-policy Distillation |
| --- | --- | --- |
| 训练 completion 来源 | 固定数据或 teacher 预生成 | 当前 student 实时采样 |
| teacher 做什么 | 生成目标答案或提供固定 soft target | 给学生实际轨迹计算 logprob |
| student 学到什么 | 数据分布中的 teacher 行为 | 自己会访问到的状态中的 teacher 偏好 |
| 主要优点 | 简单、稳定、可提前准备数据 | 缓解训练与推理的分布偏移 |
| 主要成本 | 需要准备蒸馏数据 | 每轮都要 student 采样 + teacher 打分 |

> **硬约束**：student 和 teacher 必须共享兼容的 tokenizer。OPD 的训练信号是 token 级 logprob 差值，tokenizer 不兼容就无法比较相同 token ID 的 logprob。

---

## 四、一次 OPD step 的完整闭环

```
① 刷新当前 student sampler（= 当前策略，严格 on-policy）
② student 对每个 prompt 采样 group_size 条 completion，保存 old logprobs
③ teacher 对【同一条 prompt + completion】计算 logprobs（不重新生成）
④ reverse_kl = student_lp - teacher_lp → advantage = -β · reverse_kl
⑤ 构造右移对齐的 Datum（prompt 区间 mask 掉）
⑥ forward_backward(importance_sampling) + optim_step
⑦ 记录 reverse_kl / 长度 / trainer loss → 回到 ①
```

**四个关键点：**

1. **teacher 不重新生成** —— `compute_logprobs` 直接接收 `prompt + student completion`，返回一一对应的 logprob。如果 teacher 自己重新生成答案，token 和状态无法对齐，就不是 OPD 了。
2. **切片从 `len(prompt_ids)` 开始** —— 只需要 completion 区间的 teacher logprob；第一个 token 的 logprob 可能是 `None`，代码会校验。
3. **右移对齐 + prompt mask** —— 和 GRPO 完全一样：`input = prompt + completion[:-1]`，`target = [0]*(len(prompt)-1) + completion`，prompt 区间 logprobs/advantages 填 0。
4. **复用 importance_sampling loss** —— OPD 没有新 loss，advantage 只是换成了 `-β·reverse_kl`，其余复用 GRPO 的 IS 更新。

---

## 五、代码解读：`01-demo-sync.py`（403 行）

### 1. 文件结构总览

| 区块 | 行号 | 内容 |
| --- | --- | --- |
| 常量 | 34–36 | `DEFAULT_DATA_DIR`、`DEEPMATH_SHARDS = 10` |
| `parse_args()` | 39–92 | 命令行参数 |
| 分片 / 下载 | 95–130 | `shard_name`、`modelscope_file_url`、`download_if_needed` |
| 数据加载 | 133–166 | `load_deepmath` |
| prompt 构造 | 169–179 | `build_prompt` |
| teacher 打分 | 182–200 | `completion_teacher_logprobs` |
| Datum 构造 | 203–236 | `build_opd_datum` |
| SwanLab | 239–253 | `start_swanlab` |
| 主循环 `main()` | 256–394 | 训练流程 |
| 入口 | 397–403 | 计时、`# all done` |

### 2. 默认配置（`parse_args`）

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--dataset-repo` | `AI-ModelScope/DeepMath-103K` | ModelScope 上的数学数据集 |
| `--num-shards` | `1` | 只下载前 N 个分片（完整 10 个） |
| `--sample-size` | `1000` | 随机抽样数量 |
| `--seed` | `42` | 数据 shuffle 和采样种子 |
| `--base-model` | `Qwen/Qwen3.5-4B` | **student** 底座模型 |
| `--lora-rank` | `32` | student 的 LoRA rank |
| `--teacher-base-model` | `Qwen/Qwen3.8-27B` | **teacher**（冻结，只算 logprob） |
| `--teacher-model-path` | `None` | 可选：教师 LoRA sampler 权重路径 |
| `--steps` / `--batch-size` / `--group-size` | `10` / `2` / `2` | 训练规模 |
| `--max-tokens` | `512` | 每条 completion 上限 |
| `--temperature` / `--top-p` / `--top-k` | `1.0` / `1.0` / `-1` | 采样参数 |
| `--question-suffix` | 要求逐步推理、`\boxed{}` | 追加在题目后 |
| `--enable-thinking` | `False` | 是否启用思考模式 |
| `--kl-penalty-coef` | `1.0` | 公式里的 β |
| `--learning-rate` | `4e-5` | Adam |
| `--sampler-refresh-steps` | `1` | 每步刷新 sampler（严格 on-policy） |
| `--save-weights-name` | `opd-deepmath-qwen35-4b-sync` | 保存权重名 |
| `--swanlab` / `--swanlab-mode` | `True` / `None` | 日志开关 |
| `--swanlab-project` / `--swanlab-name` | `agentic-rl-lab-opd` / `opd-deepmath-qwen35-4b-sync` | SwanLab 配置 |

**校验**：`--num-shards` 必须在 1~10；`steps / batch_size / group_size / sampler_refresh_steps` 必须 ≥ 1。

### 3. 数据加载 `load_deepmath`（133–166）

- 从 **ModelScope** 下载 DeepMath parquet 分片（`https://www.modelscope.cn/api/v1/datasets/.../repo?FilePath=...`），**不经过 HuggingFace Hub**；
- `download_if_needed`：本地已有就复用；先写 `.tmp` 再 rename，避免半截文件；
- 用 `datasets.load_dataset("parquet", data_files=...)` 读本地文件（带本地 `cache_dir`）；
- **只取 `question` 字段**——OPD 是 prompt-only，**不需要标准答案**；
- `dataset.shuffle(seed=args.seed)` 后按 `sample_size` 截断，保证可复现。

### 4. prompt 构造 `build_prompt`（169–179）

```python
content = question.strip() + "\n\n" + suffix   # suffix 要求逐步推理并 \boxed{}
messages = [{"role": "user", "content": content}]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True,
    enable_thinking=enable_thinking)
prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
```

**没有 few-shot**（不像 GRPO demo 加了 strawberry 示例）。

### 5. teacher 打分 `completion_teacher_logprobs`（182–200）

```python
all_ids = prompt_ids + completion_ids
all_logprobs = teacher_client.compute_logprobs(trio.ModelInput.from_ints(all_ids)).result()
completion_logprobs = all_logprobs[len(prompt_ids):]
if len(completion_logprobs) != len(completion_ids) or any(v is None for v in completion_logprobs):
    raise ValueError("Invalid teacher logprobs for completion tokens")
return [float(v) for v in completion_logprobs]
```

- teacher 看到的是**和 student 完全一致的上下文**（同一 prompt + 同一 completion）；
- 从 `len(prompt_ids)` 切片，只取 completion 区间；
- `None`（通常是序列第一个 token）直接报错，保证对齐。

### 6. Datum 构造 `build_opd_datum`（203–236）

```python
prompt_loss_len = len(prompt_ids) - 1
input_ids = prompt_ids + completion_ids[:-1]
target_ids = [0] * prompt_loss_len + completion_ids
padded_logprobs = [0.0] * prompt_loss_len + list(old_logprobs)
padded_advantages = [0.0] * prompt_loss_len + list(advantages)
```

- 与 GRPO `build_grpo_datum` 一样的右移对齐和 prompt mask；
- 区别：advantages 是**每条 completion 独立的逐 token 值**（不是 GRPO 的整条标量）。
- 校验四个序列长度严格一致，然后返回 `trio.Datum`。

### 7. 创建 client（`main`, 256–297）

```python
service_client = trio.ServiceClient()
training_client = service_client.create_lora_training_client(
    base_model=args.base_model, rank=args.lora_rank, seed=args.seed)
tokenizer = training_client.get_tokenizer()
teacher_client = service_client.create_sampling_client(
    base_model=args.teacher_base_model or args.base_model,
    model_path=args.teacher_model_path)
```

- `training_client`：**student**，持有可训练 LoRA，执行 forward/backward/optim/保存；
- `teacher_client`：**teacher**，冻结，只调 `compute_logprobs`；
- `teacher_model_path` 指向已训练好的 LoRA sampler 时，可以蒸馏领域专家 teacher；不传则直接用 `teacher_base_model`。

### 8. 主循环（`main`, 304–390）

```python
for step in range(args.steps):
    step_start = time.time()
    if student_sampler is None or step % args.sampler_refresh_steps == 0:
        student_sampler = training_client.save_weights_and_get_sampling_client()

    datums = []; reverse_kls = []; completion_token_counts = []
    indices = [(step * args.batch_size + i) % len(dataset) for i in range(args.batch_size)]
    for row in tqdm(dataset.select(indices), ...):
        prompt_ids = build_prompt(tokenizer, row["question"], args.question_suffix, args.enable_thinking)
        result = student_sampler.sample(
            prompt=trio.ModelInput.from_ints(prompt_ids),
            num_samples=args.group_size, sampling_params=sampling_params,
            return_text=False).result()
        for seq in result.sequences:
            ids = seq.tokens
            if not ids: continue
            student_lps = [float(x) for x in seq.logprobs]
            teacher_lps = completion_teacher_logprobs(teacher_client, prompt_ids, ids)
            reverse_kl = np.asarray(student_lps) - np.asarray(teacher_lps)
            advantages = -args.kl_penalty_coef * reverse_kl
            datums.append(build_opd_datum(prompt_ids, ids, student_lps, advantages))
            reverse_kls.extend(reverse_kl.tolist())
            completion_token_counts.append(len(ids))

    if not datums:
        raise RuntimeError("No OPD datums were built")

    fwd_bwd = training_client.forward_backward(datums, loss_fn="importance_sampling")
    optim = training_client.optim_step(adam)
    fwd_bwd_result = fwd_bwd.result()
    optim.result()
    ...
```

**注意几个点：**

- **每步刷新 sampler**：`sampler_refresh_steps=1` 保证轨迹严格来自当前 student；调大可以省权重同步，但轨迹会变 stale。
- **`group_size` 的含义与 GRPO 不同**：同一 prompt 采 G 条只是获得更多 on-policy 轨迹，每条 completion 独立接受 teacher 逐 token 监督，**不算组内 relative advantage**。
- **空 completion 跳过**（`if not ids: continue`）。
- **无 datums 直接报错**（不像 GRPO 那样静默跳过）。

### 9. 指标与保存（361–390）

```python
metrics = {
    "data/datums": len(datums),
    "data/completion_tokens_mean": ...,
    "data/completion_tokens_total": ...,
    "data/completion_tokens_per_second": completion_tokens_total / step_elapsed_time,
    "opd/reverse_kl_mean": float(np.mean(reverse_kls)),
    "opd/reverse_kl_std": float(np.std(reverse_kls)),
    "train/learning_rate": args.learning_rate,
    "time/step_elapsed_time": step_elapsed_time,
}
metrics.update({f"trainer/{k}": float(v) for k, v in dict(fwd_bwd_result.metrics).items()})
print(f"step {step:03d}/{args.steps} | datums {len(datums)} | completion tokens mean {...} | "
      f"tokens/s {...} | reverse_kl {...} | time {...}s")
```

结束后：

```python
save_result = training_client.save_weights_for_sampler(args.save_weights_name).result()
```

### 10. 异步版 `02-demo-async.py` 的差异

算法完全一样，只是并发方式不同：

| 同步版 | 异步版 |
| --- | --- |
| `create_lora_training_client` / `create_sampling_client` | `..._async` |
| `student_sampler.sample(...).result()` | `await student_sampler.sample_async(...)` |
| `teacher_client.compute_logprobs(...).result()` | `await teacher_client.compute_logprobs_async(...)` |
| 逐条顺序调用 | `asyncio.gather` 并发：同一 prompt 的多条 completion 的 teacher 打分并发；batch 内多个 prompt 的 rollout 并发（`run_prompt_rollout` + `asyncio.gather`） |
| `forward_backward` / `optim_step` | `forward_backward_async` / `optim_step_async` |
| `save_weights_for_sampler` | `save_weights_for_sampler_async` |

异步版**没有改变 OPD 算法**，只是提高远程采样和打分阶段的并发利用率。

---

## 六、代码里的简化与注意点

1. **只用 prompt**：DeepMath 只读 `question`，不读答案、不算数学正确率。监督完全来自 teacher 对 student completion 的 token 级偏好。
2. **teacher 不发梯度**：`teacher_client` 是 sampling client，只负责 `compute_logprobs`。
3. **loss 复用 `importance_sampling`**：OPD 没有引入新 loss——用 `-β·reverse_kl` 当 advantage，交给 IS loss 更新。
4. **没有 reference KL 之外的约束**：K 约束来自 teacher 本身的 logprob 信号。
5. **strict on-policy 靠 `sampler_refresh_steps=1`**：如果调大，就成了“半 on-policy/stale”。
6. **teacher 必须和 student tokenizer 兼容**：student 的 token ID 直接送给 teacher 算 logprob。

---

## 七、指标怎么读

| 指标 | 含义 |
| --- | --- |
| `data/datums` | 本 step 实际参与训练的 completion 数 |
| `data/completion_tokens_mean` | 每条 completion 的平均 token 数 |
| `data/completion_tokens_total` | 本 step completion token 总数 |
| `data/completion_tokens_per_second` | 整步吞吐（含 sampler 刷新、采样、teacher 打分、forward/backward、optim） |
| `opd/reverse_kl_mean` | student 与 teacher 在采样 token 上的平均 logprob 差 |
| `opd/reverse_kl_std` | token 级 reverse KL 离散程度 |
| `trainer/*` | PyTRIO 返回的 loss 等训练指标 |

**观察建议**（教程）：

1. reverse KL 是否在多个 step 上整体趋稳；
2. completion 长度是否突然坍缩；
3. trainer loss 是否出现 NaN 或异常尖峰；
4. **训练前后独立任务评测是否真的改善**——KL 下降只说明 student 更接近 teacher，不自动等于任务正确率提高。

---

## 八、运行命令（教程）

**冒烟测试：**

```bash
uv run python experiments/general-opd/01-demo-sync.py \
  --steps 1 --batch-size 1 --group-size 1 --max-tokens 128 \
  --sample-size 20 --swanlab-mode disabled
```

**正式训练：**

```bash
uv run python experiments/general-opd/01-demo-sync.py \
  --steps 10 --batch-size 4 --group-size 4 --max-tokens 512 \
  --sample-size 100 --swanlab-mode online
```

**异步版：**

```bash
uv run python experiments/general-opd/02-demo-async.py \
  --steps 10 --batch-size 4 --group-size 4 --max-tokens 512 \
  --sample-size 100 --swanlab-mode online
```

数据首次运行会下载 DeepMath parquet 分片到 `experiments/general-opd/datasets/DeepMath-103K/`，完整 10 个分片，`--num-shards` 控制数量，建议先默认 1 个分片跑通链路。

---

## 九、如何改成自己的通用 OPD 任务

1. **替换数据集**：只要返回 prompt 即可（数学题 `question`、代码 `problem`、对话 `messages`、Agent 的 observation/历史轨迹）；多轮消息就直接让 `build_prompt` 接完整 `messages`，别把角色压成一段文本。
2. **替换 teacher**：不一定要更大，但要在目标能力上优于 student（更大模型 / 领域 SFT 或 RL 模型 / 同 base 的专家 LoRA / 更强 system prompt）。
3. **保证 tokenizer 兼容**：同一组 token ID 直接给 teacher 算 logprob。
4. **调整采样分布**：`temperature` / `top_p` / `top_k` 决定 student 访问哪些轨迹——太保守多样性不足，太随机方差和 teacher 成本都高；`max_tokens` 直接影响成本。
5. **调整 KL 强度**：`kl_penalty_coef` 太小靠拢慢、太大 advantage 过强不稳定；建议先保持 `1.0` 观察 reverse KL / loss / 长度 / 评测再调。
6. **同步 → 异步**：先把同步版数据流确认无误，再切异步提高并发。

---

## 十、总结

**通用 OPD 最小流程只有五步：**

1. 当前 student 采样 completion；
2. 保存 student 采样时的 token logprob；
3. teacher 对同一条 completion 计算 token logprob；
4. 用两者之差构造 reverse-KL advantage（`-β(r_student - r_teacher)`）；
5. 通过 importance sampling 更新 student，并刷新 sampler。

**和 GRPO 的对照记忆：**

```
GRPO:  reward 打分 → 组内均值当 baseline → advantage = r - mean → IS/PPO/CISPO loss
OPD:   teacher logprob → 逐 token 差 → advantage = -β·reverse_kl → importance_sampling loss
```

**前提就两个**：数据能构造成 prompt；student 和 teacher 的 tokenizer 兼容。

---

## 十一、参考

- 教程：`experiments/general-opd/readme.md`
- 源码：`experiments/general-opd/01-demo-sync.py`、`02-demo-async.py`
- [GKD: On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)
- 相关笔记：[[GRPO原理与代码解读]]、[[RL-Loss函数知识总结]]、[[GRPO实验结果汇总]]
