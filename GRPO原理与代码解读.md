# GRPO 原理与代码解读

> 对应教程：[agentic-rl-lab · GRPO](https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/)
> 源码：`experiments/grpo/01-demo-sync.py`（同步版主脚本，722 行）
> 上游：[[RL-Loss函数知识总结]]（Loss 直觉篇）

---

## 一、GRPO 要解决什么问题

**起点是 PPO 太重。**

PPO 是 actor-critic 方法：除了策略模型（actor），还要训练一个 value model（critic）来估计 baseline，用 `advantage = 实际回报 - 基线` 降低梯度方差。

对 LLM 来说两个麻烦：

- value model 通常也是大模型，显存和计算翻倍；
- 数学题这类任务只有最后答案的 0/1 reward，让 value model 给每个 token 估准确的“未来期望回报”很不自然（稀疏 reward + 长序列）。

**GRPO 的替换思路（一句话）：**

> 不再训练 value model，而是对**同一个 prompt 采样一组 G 个回答**，用这一组的**平均 reward 当作 baseline**。

advantage 从“我做得好不好”变成“我在这一组里相对好不好”。省掉 critic 模型，这就是 **Group Relative**。

---

## 二、核心公式

对一道题 x，采样 G 个回答 $o_1,\dots,o_G$，各自拿 reward $r_i$：

$$
A_i = r_i - \mathrm{mean}(r_1,\dots,r_G)
$$

论文里一般再除以组内标准差做标准化：

$$
A_i = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r)}
$$

（本仓库 demo 为了简单只用了 `r - mean`。）

**advantage 的两个性质：**

1. **组内平均为 0**（减了均值）→ GRPO 永远在“奖励相对好的、惩罚相对差的”，不是“答对就加分”；
2. **全对或全错组退化为 0** → `[1,1,1,1]` 或 `[0,0,0,0]` 均值等于各自值，advantage 全 0，这一组**没有训练信号**，被跳过（指标 `frac_degenerate`）。

> 例子：4 个回答 reward `[1, 0, 1, 0]` → 均值 0.5 → advantage `[+0.5, -0.5, +0.5, -0.5]`。

---

## 三、一个 GRPO step 的完整流程

```
① 当前策略生成 sampler（= old policy）
② 每道题采样 G 个回答，记录 tokens / 采样时 logprobs / reward
③ 组内算 advantage
④ 把 rollout 对齐成训练 datum（右移 + prompt mask）
⑤ 选一个 loss（IS / PPO / CISPO）做前向反向 + 优化器更新
⑥ 记录指标，回到 ①
```

**三个关键点：**

### (a) 采样用的是 old policy 的快照

每个 step 开头会把当前权重新存出一份 sampler（`save_weights_and_get_sampling_client`），**这一批数据全部由它采样**，`logprobs` 记录的是采样当时的 logprob。训练时用的是新参数（current policy），二者之间就有“旧 → 新”的差异。

这就是 importance ratio 存在的原因：数据是旧策略采出来的，但我们要更新的是新策略，必须用概率比修正。**不能用更新后的模型重算 logprobs**——那样比率恒等于 1，修正就消失了。

### (b) reward 只在序列末尾给一次（RLVR）

确定性 reward 的流程：

1. 从回答文本里抽最后一个 `\boxed{...}`；
2. 与标准答案比对：一致 1，不一致 0。

这是 **RLVR**（Reinforcement Learning with Verifiable Rewards）：不需要训练 reward model，只要能写可验证的打分函数（数学答案、代码测试、格式检查、工具调用成功与否），就能跑 RL。

### (c) 右移对齐与 prompt mask

语言模型永远是“用前面 token 预测下一个 token”：

```
model_input = prompt + completion[:-1]
target      =          completion
```

prompt 只是上下文、不是被强化的对象，所以：

- prompt 部分的 `advantages` 填 0（不参与梯度）；
- prompt 部分的 `logprobs` 也填 0。

只有模型自己生成的 completion token 带 advantage，梯度才作用在它们身上。

---

## 四、三个 loss 在优化什么

它们吃同一批数据：`target_tokens`（生成 token）、`logprobs`（old policy 下的 logprob）、`advantages`（组内相对好坏）。区别只在**怎么把 advantage 变成梯度**。

### ① Importance Sampling（无限速）

$$
\text{ratio}=\exp(\log p_\theta - \log p_{\text{old}}),\qquad
\mathcal{L}=-\mathbb{E}[\text{ratio}\cdot A]
$$

- $A>0$：推高该 token 的当前概率；$A<0$：压低；
- ratio 修正“旧数据训练新策略”的偏差；
- 好处是直接，坏处是**没有限速**，策略可能一次更新过猛。

### ② PPO（clip objective，保守更新）

$$
\mathcal{L}=-\mathbb{E}\Big[\min\big(rA,\ \mathrm{clip}(r,1-\epsilon_{\text{low}},1+\epsilon_{\text{high}})\,A\big)\Big]
$$

- 当前策略已经比采样时更喜欢某个 token 很多（如 ratio=1.8）时，不再按 1.8 的力度推，而是限到 1.2；
- `min` 的作用是做**保守更新**：可以学，但别冲太远；
- 这是多数 RLHF/RLVR 系统稳定性更好的原因。

### ③ CISPO（clip ratio，但只当固定权重）

$$
\mathcal{L}=-\mathbb{E}\Big[\mathbf{sg}\big(\mathrm{clip}(r,\cdot)\big)\cdot\log p_\theta(x)\cdot A\Big]
$$

- 关键在 `detach()`：clipped ratio **不参与梯度回传**，只作为调节每个 token 学习力度的固定系数；真正被优化的是 **`logprob`**；
- 不会像 PPO 那样把某些 token 的梯度直接“剪没”；
- 直觉：PPO 是 clip objective（让目标本身保守），CISPO 是 clip ratio（控制梯度形态）。

### 对比表

| loss | 优化目标 | 稳定性手段 | 适合观察什么 |
| --- | --- | --- | --- |
| `importance_sampling` | 直接最大化 `ratio * advantage` | 无明显限速 | reward 信号如何直接推动 token 概率 |
| `ppo` | clipped surrogate objective | clip ratio 限速 | 同样 reward 下保守更新是否更稳 |
| `cispo` | `detach(clipped_ratio) * logprob * advantage` | clip 后只当固定权重 | custom loss 如何控制梯度形态 |

> 教程提醒：**比较的只是 loss 目标，不保证某个一定更强**。GRPO 很吃 reward、数据难度、group size、温度、学习率、步数这些变量。

---

## 五、代码解读：`01-demo-sync.py`

### 1. 文件结构总览

| 区块 | 行号 | 内容 |
| --- | --- | --- |
| 常量 & 配置 dataclass | 36–86 | prompt 后缀、few-shot、`GRPOConfig`、`RolloutSample` |
| `parse_args()` | 89–169 | 命令行参数解析 |
| CISPO 自定义 loss | 172–296 | `build_custom_forward_datum`、`get_float_tensor_values`、`make_cispo_loss_fn` |
| reward 相关 | 299–325 | `extract_boxed`、`normalize_answer`、`grade_answer`、`extract_gsm8k_answer` |
| prompt 构造 | 328–343 | `build_prompt` |
| 数据加载 / 批次 | 346–352, 449–481 | `load_gsm8k_train`、`pick_batch`、`get_num_steps` |
| rollout | 354–413 | `run_rollout_group` |
| Datum 构造 | 416–446 | `build_grpo_datum` |
| 命名 / 日志 | 456–541 | `build_run_name`、`init_swanlab_run`、`count_train_tokens` |
| 主循环 `main()` | 544–711 | 整个训练流程 |
| 入口 | 714–722 | 计时、打印 `# all done` |

### 2. 命令行参数与配置

`parse_args()` 关键默认值：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--base-model` | `Qwen/Qwen3.5-4B` | PyTRIO 上的底座模型 |
| `--lora-rank` | `32` | LoRA 秩（只训小适配器） |
| `--steps` | `10` | 优化步数 |
| `--batch-size` | `4` | 每步取几道 GSM8K 题 |
| `--group-size` | `4` | 每题采样几个回答（GRPO 的 G） |
| `--max-tokens` | `1024` | 每次采样最多生成多少 token |
| `--temperature` / `--top-p` | `1.0` / `1.0` | 采样参数 |
| `--learning-rate` | `4e-5` | Adam |
| `--loss-fn` | `importance_sampling` | 可选 `importance_sampling` / `ppo` / `cispo` |
| `--cispo-clip-high-threshold` | `4.0` | CISPO ratio 上界（`low` 默认 0.0） |
| `--swanlab-mode` | `online` | `online` / `disabled` |
| `--all-data` | 关 | 全量数据跑一遍，覆盖 `--steps` |

`GRPOConfig` 打包所有参数；`RolloutSample` 表示一条采样结果：`tokens` / `logprobs` / `text` / `reward` / `advantage`。

### 3. reward：RLVR 打分

```python
extract_boxed(text)        # 正则取最后一个 \boxed{...}，没有则 None
normalize_answer(text)     # 去掉逗号、首尾空白、末尾句点
grade_answer(response, gt) # 抽不到 boxed → 0；归一化后相等 → 1；否则 0
extract_gsm8k_answer(ans)  # GSM8K 标准答案在 "#### 72" 里，取 #### 后面那段
```

- 规则 0/1 reward，不训 reward model；只看最终答案是否一致，过程不评分。

### 4. prompt 构造 `build_prompt`

```python
QUESTION_SUFFIX = " Provide a numerical answer without units, written inside \\boxed{}."
FEWSHOT_PREFIX = [一个 “strawberry 里有几个 r” 的问答示例]
```

1. 拼消息：`FEWSHOT_PREFIX` + 当前题目（题目后加 `QUESTION_SUFFIX`）；
2. `tokenizer.apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` 渲染文本；
3. `tokenizer.encode(..., add_special_tokens=False)` 转 token id。

目的：用小 few-shot 教模型按 `\boxed{}` 格式输出。

### 5. rollout：采样并算 advantage（`run_rollout_group`, 360–413）

```python
result = sampling_client.sample(
    prompt=trio.ModelInput.from_ints(prompt_tokens),
    num_samples=group_size,                         # 同一题一次采 G 个
    sampling_params=sampling_params,
    return_text=True,
).result()                                          # 同步等待
```

对每条序列：

```python
text = sequence.text 或 tokenizer.decode(sequence.tokens)
tokens = list(sequence.tokens)                      # 回答 token
logprobs = [float(v) for v in sequence.logprobs]    # 采样时 old policy 的 logprob
reward = grade_answer(text, ground_truth)           # 0/1
```

**注意**：`logprobs` 是采样时返回的，就是 old policy 的 logprob——importance ratio 的分母来源，必须当场记下来。

组内 advantage：

```python
mean_reward = sum(rewards) / len(rewards)
advantage = reward - mean_reward
```

- 简化版 GRPO（没除标准差）；一组全对/全错 → 全 advantage 为 0 → 退化组。

### 6. `build_grpo_datum`：右移对齐 + prompt mask（416–446）

```python
observation_len = len(prompt_tokens) - 1
input_tokens = prompt_tokens + sample.tokens[:-1]     # model_input 长度 = L + T - 1
target_tokens = [0] * observation_len + sample.tokens
padded_logprobs = [0.0] * observation_len + sample.logprobs
padded_advantages = [0.0] * observation_len + [sample.advantage] * len(sample.tokens)
```

- `model_input` 是 prompt + completion[:-1]；
- `target_tokens` 前面 `observation_len` 个是 prompt 内部位置，用 0 占位、`logprobs`/`advantages` 填 0 → **prompt 不参与训练**；
- 后面 `sample.tokens` 位置的 advantage 都等于这条回答的 `sample.advantage`（一个标量广播到每个 token）；
- 校验四者长度一致后构造 `trio.Datum(model_input=..., loss_fn_inputs={...})`。

**这一块最容易写错**：语言模型永远是“用前一个 token 预测下一个”，对齐差一位就全错。

### 7. 三种 loss 的代码分支

#### 内置 loss（`importance_sampling`、`ppo`）

```python
if config.loss_fn in {"importance_sampling", "ppo"}:
    fwd_bwd_future = training_client.forward_backward(datums, loss_fn=config.loss_fn)
```

把 datum 丢给 PyTRIO 云端，`loss_fn` 是字符串名，内部算好梯度。

#### 自定义 loss（`cispo`，172–296）

走 `forward_backward_custom`：

- `build_custom_forward_datum(datum)`：把 datum 精简成只剩 `model_input` + `target_tokens`（forward 只需要模型算出当前策略 logprob）；
- `get_float_tensor_values(datum, "logprobs"/"advantages")`：取出旧 logprobs 和 advantages，通过闭包传给 loss；
- `make_cispo_loss_fn(...)` 返回 `cispo_loss_fn(data, logprobs_list)`。

核心计算：

```python
prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
clipped_ratio = torch.clamp(prob_ratio, min=clip_low_threshold, max=clip_high_threshold)
cispo_objective = clipped_ratio.detach() * target_logprobs * advantages
loss = -sum(over datums).sum()
```

- `target_logprobs` 是 `forward_backward_custom` 重新 forward 当前模型得到的**可求导** logprob；
- `clipped_ratio.detach()`：ratio 不传梯度，只当固定权重；
- 梯度只从 `target_logprobs` 走；
- 记录 `cispo/train_tokens`、`cispo/ratio_mean`、`cispo/clipped_ratio_mean`、`cispo/clip_fraction`（表示很多 token 的 ratio 被夹住）。

### 8. 提交更新

```python
optim_future = training_client.optim_step(adam_params)
fwd_bwd_result = fwd_bwd_future.result()
optim_future.result()
loss_metrics = dict(fwd_bwd_result.metrics)
```

同步版：`optim_step` 是异步 future，`.result()` 等待完成。

### 9. 主循环 `main()`（586–702）

```
for step in range(effective_steps):
    ① batch_rows = pick_batch(train_data, step, batch_size, all_data)
    ② sampling_client = training_client.save_weights_and_get_sampling_client()
        # 每步用当前 LoRA 权重新建 sampler = old policy
    ③ for row in batch_rows:  # 每道题
         prompt_tokens = build_prompt(tokenizer, row["question"])
         ground_truth = extract_gsm8k_answer(row["answer"])
         rollout_samples = run_rollout_group(...)   # 采样 G 条 + reward + advantage
         记录 reward / 长度
         if all advantage == 0: n_degenerate += 1; continue   # 退化组跳过
         for sample: datums.append(build_grpo_datum(prompt_tokens, sample))
    ④ if datums: 按 loss_fn 调 forward_backward 或 forward_backward_custom
                + optim_step + 等结果
    ⑤ 统计 reward、frac_degenerate、avg_gen_len、train_tokens、loss_mean
        打印一行 & 上传 SwanLab
```

关键点：

- **② 每步开头新建 sampler**：这批数据必须由“当前策略”采样（old policy），不能在更新后重算 logprob；
- **退化组跳过（620–622）**：`all(advantage == 0)` → 不生成 datum，计入 `n_degenerate`；
- **④ 没有 datum 就不提交训练**：`datums` 为空时跳过 forward/backward，`loss_metrics={}` → `loss_mean: n/a`、`datums: 0`、`train_tokens: 0`；
- `count_train_tokens`（532–541）：统计 advantages 非 0 的 token 数（= 真正的 completion token 量）；
- `frac_degenerate = n_degenerate / len(prompt_mean_rewards)`。

### 10. 其余小函数

| 函数 | 作用 |
| --- | --- |
| `get_num_steps` | `--all-data` 时按全量数据算步数 `ceil(len/batch)`，否则用 `--steps` |
| `pick_batch` | 非 all-data 时按 `(start+offset) % len` 回绕取批；all-data 时不重复 |
| `build_run_name` | 生成 `grpo-sync-qwen35-4b-gsm8k-importance-sampling-steps1` 这类名字，同时用于 SwanLab 实验名和权重名 |
| `init_swanlab_run` | `disabled` 返回 `None`；否则 `swanlab.init` 并上传配置 |
| `count_train_tokens` | 统计非零 advantage 的 token 数 |
| `get_stop_sequences` | 停止符 `[eos_token, "<|im_end|>"]` 去重 |
| `model_slug` | 把模型名压成短名字 |

### 11. 结尾（704–708）

```python
final_weights = training_client.save_weights_for_sampler(name=run_name).result()
print(f"Saved weights name: {run_name}, path: {final_weights.path}")
```

- 训练结束后把最终 **LoRA 权重** 保存成 sampler 权重；
- 可用于后续评测/推理/续训。

---

## 六、教程 demo 和论文版 GRPO 的差异

1. **reward**：只用了 rule-based 0/1 reward；论文还讨论 reward model、过程监督等；
2. **advantage 没除标准差**：`advantage=reward - mean_reward`，不是 `(r-mean)/std`；
3. **没有 reference KL**：全脚本没有 KL penalty（防跑偏）；
4. **reward 是 0/1 规则奖励**（`grade_answer`），没用 reward model；
5. **LoRA rank 32**，远端 PyTRIO 上算，本地只做数据/组装/loss。

---

## 七、该盯哪些指标（理论意义）

| 指标 | 含义 | 为什么看它 |
| --- | --- | --- |
| `reward` | 每个 group 平均 reward 的均值 | 主指标，但单一指标会骗人 |
| `frac_degenerate` | reward 全相同、无训练信号的 group 比例 | 高说明有效样本少（模型太弱全错 / 太强全对） |
| `rollout/avg_gen_len` | 平均生成长度 | 反映模型是否在变长推理 |
| `train_tokens` | 非零 advantage 的 token 数 | 真正参与训练的 token 量 |
| `loss_mean` | trainer 返回的平均 loss | 出现 NaN/发散要警惕 |
| `cispo/clip_fraction` | ratio 被 clip 的比例 | 高说明更新步子太大 / 采样策略与当前偏离太远 |

> reward 没变不一定是没学到：也可能是 degenerate 太多没样本、或者模型在学更长的推理链而 reward 短期没体现。

---

## 八、跑通时的实测现象（冒烟测试）

**配置：`--steps 1 --batch-size 2 --group-size 2 --max-tokens 64`**

```
Step 0 | reward: 0.000 | degenerate: 100% | datums: 0 | train_tokens: 0 | avg_gen_len: 64.0 | loss_mean: n/a
```

- 64 token 太短，模型写不出 `\boxed{}` → 全错 → 退化 100% → 没有 datum → 没做训练步。

**配置：`--steps 1 --batch-size 2 --group-size 4 --max-tokens 512`**

```
Step 0 | reward: 1.000 | degenerate: 100% | datums: 0 | train_tokens: 0 | avg_gen_len: 154.4 | loss_mean: n/a
```

- 512 token 够用了，模型全答对 → 组内 reward 全为 1 → advantage 全 0 → 依然退化。

**结论**：`avg_gen_len` 从 64.0（撞上限）变成 154.4（正常结束），说明 `--max-tokens 512` 有效；要让 `datums > 0`，需要组内**有对有错**（有区分度）。办法：多跑几步走到更难的数据、调高 `--temperature` 让采样发散、或调整数据难度。

---

## 九、三个检验理解的思考题

1. 为什么 GRPO 可以没有 value model？组内均值作为 baseline 在数学上起了什么作用？
2. 为什么一组全对/全错的样本会“没有训练信号”？如果 batch 里大量是这种组，会怎样？
3. 为什么 `logprobs` 必须是 old policy 采样时记录的，而不能训练时重算？

**参考答案要点：**

1. baseline 不改变梯度期望方向，只降低方差；value model 和组内均值都在估计“这道题的平均回报”，GRPO 用后者省掉 critic。
2. $A_i = r_i - \mathrm{mean}(r)$，全对/全错时 $A_i$ 全为 0，梯度为零；batch 里退化组多 → 有效样本少 → 训练停滞/效率低（`frac_degenerate` 诊断）。
3. 数据由 old policy 采样，梯度要估计新策略下的期望，必须用 $p_\theta / p_{\text{old}}$ 修正；若训练时重算分母则 ratio=1，修正和 clip 都失效。

---

## 十、参考

- 教程：`experiments/grpo/readme.md`
- 源码：`experiments/grpo/01-demo-sync.py`
- 论文：DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models — https://arxiv.org/abs/2402.03300
- 相关章节：`experiments/loss-functions/readme.md`（Loss 直觉篇）、`experiments/dapo/`、`experiments/gspo/`、`experiments/search-r1/`
