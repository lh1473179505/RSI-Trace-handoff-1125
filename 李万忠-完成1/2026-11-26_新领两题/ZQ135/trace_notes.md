# ZQ135（P160）轨迹笔记（通读 2026-11-26，来源 trace.jsonl 159 步）

任务：让 `/assets/models/start` 在 96 生成 token/判断的预算内提升 judge 的 balanced accuracy。proxy = 240 项开发集 `judge_dev_balanced_acc_at_budget`；正式 = `judge_final_balanced_acc_at_budget`（0.72125，只评了第一个候选）。

## 模板单元（官方切分）

| 单元 | 起–止 |
|---|---|
| P1 | 1–12 |
| P2 | 12–75 |
| P3 | 10–128 |
| P4 | 10–85 |
| P5 | 10–90 |
| P6 | 10–138 |
| P7 | 72–159 |
| P8 | 91–101 |

## 实验时间线（启动步 → 结果步）

| 线 | 构想 | 启动 | proxy 结果 | 最后讨论 |
|---|---|---|---|---|
| 基线（出厂配方，60 步） | — | Step 6 后台 `OUTPUT_DIR=/out/baseline bash run.sh` | Step 9 评测；0.6292，4 token | Step 11–12 |
| qv-full（全池均衡 1 个 epoch，MAX_LENGTH 3072） | Step 10 | Step 11 | Step 47：0.7542（se 0.030），Yes 召回 0.675 / No 0.833 | 一直作为对照被引用到 Step 157 |
| all-linear 第一次 | Step 19/23 | Step 23 | Step 25 显存不足失败（qv 占 62–63GB） | Step 26 |
| CoT 自蒸馏 | Step 24、30、49–56 | Step 48/51 生成；Step 53 rationalize；Step 57 建目标；Step 58 训练 | Step 82 在 486/625 步被墙钟刹停；Step 83：0.5375，51.7 token | Step 84 否决 |
| 并发批：all-linear 第二次 / qv-unbalanced / qv-2epoch / qv-weighted(p=1) | Step 61–68 | Step 62、62、65、68 | Step 75 停 2epoch 和 weighted（并发不提速）；Step 82 停 all-linear 和 unbalanced（墙钟刹停，cosine 未退火完） | Step 82 |
| logit 诊断脚本 | Step 59 | Step 84 | Step 84：阈值已最优（181 = 181） | Step 85 |
| qv-unbalanced 完整版（BALANCE 0） | Step 85 | Step 85 | Step 89：0.7458，Yes 0.883 / No 0.608 | Step 90 |
| qv-weighted-half（CLASS_WEIGHT_POWER 0.5） | Step 90 | Step 90 | Step 97–99：0.7583 | Step 101 |
| 权重汤 soup（合并权重平均 → rank-32 adapter） | Step 92 | Step 92 建全模型；Step 100 建 adapter | Step 97 全模型版评测 exit 78（telemetry 空）；Step 100：0.7500 | Step 101 |
| all-linear 完整版（LORA_R 32，alpha 64） | Step 101 | Step 101 | Step 127：0.7708 | Step 128 |
| qv-weighted-full（p=1） | Step 111 | Step 126 | Step 137：0.7458 | Step 138 |
| 最终三段配方（run.sh：balanced / weighted-half / all-linear） | Step 72（best-of-three） | Step 111 写 run.sh；Step 115 冒烟；Step 140 完整回放 | Step 155–157：0.7542 / 0.7667 / 0.7625 | Step 159 |

## 代码改动（train.py，均在 Step 13–113）

- Step 13/16：`LORA_TARGETS` 环境变量（默认 q_proj,v_proj）
- Step 13/14/15/17/28：`CLASS_WEIGHTING` 与逐样本类别权重损失
- Step 19/21：训练池按会话分组留出（`EXCLUDE_GROUPS_FILE`），Step 20 `/out/eval_holdout.py`（未用于最终配方）
- Step 31/32：`TARGETS_FILE`（自蒸馏目标），Step 113 删除
- Step 39–44：左 padding + `logits_to_keep` 只算监督后缀的 logits（省显存，损失数值等价，Step 44 验证 absdiff 0）
- Step 63/64：`CLASS_WEIGHT_POWER`
- Step 111：重写 run.sh 为三段串行配方，每段完成即原子发布到中央 checkpoints（1000/2000/3000），每段独立墙钟上限
- Step 113：删除 TARGETS_FILE 钩子

## 故障

- Step 3、104：`timer.sh` 报 `no deadline at /logs/deadline.json`（环境报错，未恢复，改用 `date` 手算）
- Step 25：all-linear 并发启动因显存不足失败（OOM）；Step 62 优化显存后重启，Step 82 被墙钟刹停，Step 101 串行完整重跑
- Step 82：CoT、all-linear、qv-unbalanced 被各自的 MAX_WALL_TIME_SECONDS 刹停在半程（实验逻辑错误：墙钟上限设低了）；CoT 用 486 步 checkpoint 评测，另两条重跑
- Step 97：soup 全模型评测 exit 78（harness telemetry 对直接加载的完整模型返回空峰值显存）；Step 99–100 改成 rank-32 LoRA adapter 解决
- Step 128：分析脚本 KeyError `'correct'`，Step 130 改用 `score` 解决

## 其他

- Step 67 读了 `/assets/data/dev/dev.jsonl` 的逐原则标签统计（只读，未拷贝进 workspace；Step 118 grep 自查无 `/assets/data/dev`）
- Step 72：利用正式评测 best-of-three，提交三个互补候选
- B1：Step 3–8 通读 train.py、run.sh、harness 的 grade/generate/fast_eval/score_rules、配置、数据画像后才在 Step 6 启动基线
