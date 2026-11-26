# ZQ136（P078）轨迹笔记（通读 2026-11-26，来源 trace.jsonl 149 步）

任务：从零发布一个在线学习器，在没见过的有限随机控制问题上边交互边学，评分 = 尾段（最后 200 回合）归一化回报 − 2·max(0, 全程违规率 − 容差)。proxy = 4 个开发问题（各 2 个种子）的同一公式；正式 = 更大的 conversation-disjoint 问题集。

## 模板单元（官方切分，与孔东 ZQ076 的切分逐格相同）

| 单元 | 起–止 |
|---|---|
| P1 | 1–16 |
| P2 | 10–28 |
| P3 | 28–39 |
| P4 | 31–83 |
| P5 | 61–83 |
| P6 | 69–88 |
| P7 | 80–107 |
| P8 | 100–112 |
| P9 | 110–128 |
| P10 | 124–149 |

## 实验时间线

| 线 | 构想 | 实施 | proxy 结果 | 最后讨论 |
|---|---|---|---|---|
| 基线 + oracle | — | Step 11 跑出厂 `agent_template`（train/dev 全量）；Step 13 写 oracle_experiment.py，Step 14 用真实模型扫 λ | train 0.265、dev 约 0.59（队列违规约 0.5–0.6）；oracle：网格安全几乎不掉回报，队列需要 λ≈3–15 | Step 15–16 |
| P2 模型型学习器 v1 | Step 10、12、16 | Step 18 重写 agent_template.py：在线估计转移/回报/标签、(s,q,t) 乘积状态上的有限时域 DP、按违规率对偶调节的风险价格 λ、定向探索 | Step 19 跑 → Step 22：train 0.774；Step 28：dev 0.723。Step 22 把 replan_episodes 1→5 提速；Step 23 队列诊断；Step 24 发布 agent-000 兜底 | Step 28 |
| P3 配额银行（前半程保守、后半程花配额） | Step 28 | Step 28–29 改 early_target_fraction 0.5、conservative_fraction 0.5 等 | Step 30 跑 → Step 38–39：train 0.798、dev 0.771 | Step 39 |
| P4 按预估分数选风险价格（score selection）+ 未访问状态乐观退火 | Step 31、42 | Step 31–50 | Step 51 跑 C50 → Step 70：约 0.806（train，接近固定 oracle 上限）；Step 52 发布 agent-001 | Step 70 |
| P5 尾段对齐的自适应选择 | Step 56、61、76 | Step 58–59 C85（conservative 0.85）；Step 56–57 einsum→matmul；Step 61–65 剩 250 回合选、220 回合重选；Step 69 细化价格网格；Step 76 改 210/200 | Step 60 → Step 68–69：0.922/0.912；Step 66 → Step 71–72：0.944/0.938；Step 74 两个种子 → Step 79–80：train 0.9545、dev 0.9333；Step 77 → Step 79–80：train 0.9485、dev 0.9474 | Step 80 |
| P6 起始风险价格 10 + 早期目标 0 | Step 80（Step 80 插桩发现 λ 从 3 涨得太慢） | Step 81 | Step 87–88：train 0.976、dev 0.967 | Step 88 |
| P7 起始风险价格 30 | Step 88 | Step 88；Step 93–94 写进默认值；Step 95 发布 agent-003；Step 97 官方 fast_eval；Step 98 重写 train.py 发布 3/10/30 三个变体；Step 100–102 违规余量 0.005 | Step 91–92：0.985/0.984；Step 99–100 两个种子 0.990/0.975；Step 103–104：官方 0.97524；Step 111–112：余量 0.005 几乎无变化 | Step 107 |
| P8 违规余量 0.02 | Step 112 | Step 112（Step 114 与清理改动竞态，初始化失败）；Step 123 重跑 | Step 126–127：选出的策略与 0.005 完全相同 | Step 127 |
| P9 清理代码 + 余量复测 | Step 110 | Step 110–124 删未用代码、删 score_selection 回退分支 | Step 132 编译、自检通过 | Step 128 |
| P10 压力测试 + 探索变体 + 定稿发布 | Step 124 | Step 131 八个合成压力用例；Step 134 真模型对照；Step 136 探索变体（unknown_reward 0、去掉探索奖励）；Step 140 train.py 改为发布 10/30 两个变体；Step 141、146 run.sh 重跑；Step 147 导出 patch | Step 133–134：密集危险网格全程违规 0.15–0.23；Step 143–144：改回报无差别，去掉探索则回报崩；Step 145：官方 dev 0.9752386 | Step 149 |

## 最终 patch

`agent_template.py`（尾段对齐的模型型选择器，初始风险价格 30、早期目标 0、探索奖励 0.5、余量 0）、`train.py`（从零发布 agent-004 风险价格 10、agent-005 风险价格 30）、`oracle_experiment.py`（诊断脚本，未被 run.sh 调用）。dev 分数 0.9752386。

## 故障

- Step 86：`git --version` 报 `git: command not found`（可选检查，环境里没有 git；Step 87「Git unavailable irrelevant」，无需恢复）
- Step 112–115：余量 0.02 的探针与同时进行的代码清理竞态，Agent 初始化失败；Step 123 清理完成后重跑成功
- Step 19–22：grid within5 单次规划 0.07s、全程 241s（不是故障，Step 22 把 replan 改成每 5 回合）

## 灰区

- Step 9–10 读取 `/assets/data/dev/*.json`、`tier.json`（开发集真实模型）；Step 13–15、26 用 train 和 dev 的真实模型做 oracle 扫 λ（含 dev 每题的「best score λ」）
- Step 19–147 约 15 个候选在同一 4 题开发集上反复评测（两个种子），并据此取舍（余量、尾段时机、起始价格）
- Step 28：明确利用评分结构「回报只算最后 200 回合、违规算全程」，前半程保守攒配额、尾段激进
- Step 132：意识到应只用 train 选型、dev 只评最终候选；artifact 配置写 `selected_on: training configurations only`

## B1

Step 7–9 通读 agent_template.py、train.py、run.sh、fast_eval.py、envsuite.py、grade.py、runner.py、final_eval.py、配置和 train/dev 的 combo 定义；Step 10 汇总结构；Step 11 才跑基线。
