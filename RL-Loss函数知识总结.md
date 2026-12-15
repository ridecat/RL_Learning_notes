# RL Loss 函数知识总结

> 来源：[agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab) 仓库文档
> - 第 0 篇：`experiments/loss-functions/readme.md`（强化学习基础-损失函数篇）
> - 补充：`experiments/grpo/readme.md`、`dapo/readme.md`、`gspo/readme.md`、`general-opd/readme.md`、`getting-started/readme.md`

## 一、核心直觉

RL loss 本质只做一件事：**如果某些 token 后来被证明对结果有帮助，就让模型下次更容易生成它们；如果拖了后腿，就让模型下次少生成它们。**

拆开只需要三个变量：

| 变量 | 含义 |
| --- | --- |
| `advantage` | 这一步/这条回答是好是坏（组内相对好坏） |
| `sampling_logprobs` | 采样时 old policy 对该 token 的 logprob |
| `target_logprobs` | 训练时当前 policy 对该 token 的 logprob |

概率比 `ratio = exp(target_logprobs - sampling_logprobs)` 用来修正「数据来自 old policy，但训练的是 current policy」的采样偏差。loss 里的负号只是因为优化器默认最小化，我们真正想最大化的是 `objective`。

## 二、三种基础 Loss

### 1. Importance Sampling（最直接，无限速）

$$
\mathcal{L}_{\text{IS}}(\theta) = -\mathbb{E}_{x\sim q}\Bigl[\frac{p_\theta(x)}{q(x)}A(x)\Bigr]
$$

```python
prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
loss = -(prob_ratio * advantages).sum()
```

- `advantage > 0`：这个 token 有用，训练推高它的概率。
- `advantage < 0`：这个 token 没用，训练压低它的概率。
- 没有 clip，更新可能比较猛；适合观察 reward 信号如何直接推动 token 概率。

### 2. PPO（clip objective，保守更新）

$$
\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}_{x \sim q}\left[\min\left(\frac{p_\theta(x)}{q(x)} \cdot A(x),\ \text{clip}\left(\frac{p_\theta(x)}{q(x)}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\right) \cdot A(x)\right)\right]
$$

```text
unclipped = ratio * advantage
clipped   = clip(ratio, 1 - eps, 1 + eps) * advantage
objective = min(unclipped, clipped)
```

- 对 ratio 做 clip：当前模型已经比采样时更喜欢某个 token 很多时，不再按原力度猛推（例如 ratio=1.8 被限到 1.2）。
- `min` 不是随便取小，而是在做保守更新：可以学习，但别一步冲太远。

### 3. CISPO（clip ratio，但只当固定权重）

$$
\mathcal{L}_{\text{CISPO}}(\theta) = -\mathbb{E}_{x \sim q}\left[\textbf{sg}\left(\text{clip}\left(\frac{p_\theta(x)}{q(x)}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\right)\right) \cdot \log p_\theta(x) \cdot A(x)\right]
$$

```python
prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
clipped_ratio = torch.clamp(
    prob_ratio,
    min=clip_low_threshold,
    max=clip_high_threshold,
)
cispo_objective = clipped_ratio.detach() * target_logprobs * advantages
loss = -cispo_objective.sum()
```

- 关键在 `.detach()`：clipped ratio 不参与梯度回传，只作为固定权重调节每个 token 的学习力度；**真正被优化的是 `target_logprob`**。
- 不会把某些 token 的梯度直接剪没。

### 一句话比较

| Loss | 人话比喻 | 核心动作 | 最容易误解的点 |
| --- | --- | --- | --- |
| Importance Sampling | 按功劳发奖金 | `ratio * advantage` | loss 可能为负，这是因为代码在最小化负目标 |
| PPO | 奖金有预算上限 | `min(unclipped, clipped)` | `min` 不是随便取小，而是在做保守更新 |
| CISPO | 给学习力度挂固定砝码 | `detach(clipped_ratio) * logprob * advantage` | `.detach()` 后 ratio 不走梯度，主要是 `logprob` 在被优化 |

更短的总结：

```text
IS:    有用就提高概率，没用就降低概率；ratio 负责修正采样偏差。
PPO:   还是这么做，但 ratio 不能太离谱，防止策略更新过猛。
CISPO: ratio 也会被 clip，但 clip 后只当固定权重，真正优化 logprob。
```

## 三、后续章节的 Loss 演进

### GRPO

来源：`experiments/grpo/readme.md`

- 三种 loss 吃同一批数据：`target_tokens`（模型实际生成的 token）、`logprobs`（old policy 采样的 logprob）、`advantages`（这条 completion 的组内相对好坏）。
- 区别只在怎么把这些东西变成梯度。
- `importance_sampling`、`ppo` 是 PyTRIO 内置 loss；`cispo` 是自定义 loss，通过 `forward_backward_custom` 在本地跑 autograd 实现。

| loss | 优化目标 | 稳定性手段 | 适合用来观察什么 |
| --- | --- | --- | --- |
| `importance_sampling` | 直接最大化 `ratio * advantage` | 没有明显限速 | reward 信号最直接怎么推动 token 概率 |
| `ppo` | 最大化 clipped surrogate objective | clip ratio 对策略更新限速 | 同样 reward 下，保守更新是否更稳 |
| `cispo` | 最大化 `detach(clipped_ratio) * logprob * advantage` | ratio clip 后只当固定权重 | custom loss 如何控制梯度形态 |

### DAPO

来源：`experiments/dapo/readme.md`

DAPO = Decoupled Clip and Dynamic sAmpling Policy Optimization，是 GRPO 面向 long CoT 的改进 recipe：

- **Clip-Higher**：PPO clip 上界从 `1.2` 放宽到 `1.28`，下界保持 `0.8`。错误 token 仍谨慎下调，但正 advantage、原本概率低的 token 有更大提升空间，缓解 entropy collapse。
- **Token-level Policy Gradient Loss**：所有 completion token 等权（sample mean → token mean），而不是先对每条回答求均值再对回答求均值。
- prompt token 全部 mask 掉，只有模型自己生成的 completion token 进入 PPO loss。

### GSPO

来源：`experiments/gspo/readme.md`

GSPO = Group Sequence Policy Optimization：

- 保留 GRPO 的 group rollout、reward 和 group-relative advantage，**只把重要性比率与裁剪从 token 级提升到 sequence 级**。
- 对整条回答的 token log-ratio 求均值，再取指数：整条回答共享同一个 ratio 和一次 clipping 判断。
- GRPO：一条回答有 T 个 ratio、T 次 clipping；GSPO：一条回答只有 1 个 ratio、1 次 clipping。
- 论文认为 reward 是按完整回答给出的，sequence-level ratio 让 reward、重要性采样和优化目标处于同一粒度，并减少长序列里逐 token ratio 的高方差噪声。

### OPD（On-policy Distillation）

来源：`experiments/general-opd/readme.md`

- 学生先采样 completion，保存采样时的 logprob；老师不重新生成，而是对同一 `prompt + completion` 轨迹计算逐 token logprob。
- `reverse_kl = student_logprob - teacher_logprob`，取 `advantage = -β * reverse_kl`，再通过 `importance_sampling` loss 更新 student。
- `β`（代码里 `kl_penalty_coef`）控制向老师靠拢的力度：太小靠拢慢，太大可能更新不稳定。
- 单个 token 的 reverse KL 可以为负；只有对完整分布取期望后才保证非负，偶尔看到负的 token 级均值不等于公式失效。

## 四、本地 torch 与 Loss 的关系

来源：`experiments/getting-started/readme.md`

- 内置 loss（`cross_entropy`、`importance_sampling`、`ppo`）在云端计算，不碰本地 torch。
- 自定义 loss（走 `forward_backward_custom`，如 grpo 里的 cispo、DAPO、GSPO 等）在本地跑 autograd，才需要 CPU 版 torch。
- `pyproject.toml` 指定 `pytorch-cpu` 源，不要装 CUDA 版。
