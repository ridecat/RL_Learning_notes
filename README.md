# RL Learning Notes

学习 [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab) 的笔记与实验记录，重点覆盖 GRPO 与 General OPD。

## 总览

- [学习总结报告](./学习总结报告.md) — 整个学习路径、核心知识、实验事实、踩坑与下一步计划

## GRPO

- [GRPO原理与代码解读](./GRPO原理与代码解读.md) — 组内相对 advantage、三种 loss、`01-demo-sync.py` 逐段解读
- [GRPO实验结果汇总](./GRPO实验结果汇总.md) — 基础 3 步实验 + 三 loss 对比（真实数据）

## General OPD（On-policy Distillation）

- [General OPD原理与代码解读](./General%20OPD原理与代码解读.md) — reverse KL、teacher 逐 token 打分、同步/异步版代码解读
- [General OPD小实验结果报告](./General%20OPD小实验结果报告.md) — 5 步 DeepMath 实验（真实数据）

## 基础

- [RL-Loss函数知识总结](./RL-Loss函数知识总结.md) — Importance Sampling / PPO / CISPO 的直觉与公式

## 阅读顺序建议

1. RL-Loss函数知识总结
2. GRPO原理与代码解读
3. GRPO实验结果汇总
4. General OPD原理与代码解读
5. General OPD小实验结果报告
6. 学习总结报告

## 实验环境

- 平台：PyTRIO 远程训练（本地无 GPU）
- 模型：Qwen3.5-4B（student / LoRA rank 32）、Qwen3.8-27B（OPD teacher）
- 数据：GSM8K（GRPO）、DeepMath-103K（OPD）
