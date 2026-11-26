"""新领两题 ZQ135（P160）、ZQ136（P078）的首稿：以官方模板为底包写入两套标签和锚点。

写入方式与 `2026-11-26_1645分侧重返修/build_probe.py` 相同：只改模板 ZIP 的 styles.xml 和两张表。
标签依据见同目录 `标注依据.md`；生成后用 `返修迭代归档/check_workbook.py` 回读校验。
"""

import copy
import hashlib
import json
import math
import unicodedata
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import openpyxl
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / "李万忠-完成1"
OUT = Path(__file__).resolve().parent / "首稿"
ANNOTATOR = "ZQ045"
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
ET.register_namespace("", NS)

UNIT_COLUMNS = ("G", "H", "I", "K", "M", "O", "Q", "S", "U")
TRACE_COLUMNS = ("C", "E", "G", "H", "J", "M")


def tag(name):
    return f"{{{NS}}}{name}"


def render_width(text):
    return sum(2 if unicodedata.east_asian_width(char) in "FW" else 1 for char in text)


def edit_sheet(raw, rows, style_index, widths):
    root = ET.fromstring(raw)
    for row in root.find(tag("sheetData")):
        number = int(row.get("r"))
        if number not in rows:
            continue
        existing = {cell.get("r"): cell for cell in row}
        line_count = 1
        for col, value in rows[number].items():
            if value is None:
                continue
            col_name = get_column_letter(col)
            address = f"{col_name}{number}"
            cell = ET.Element(tag("c"), {"r": address, "s": str(style_index), "t": "inlineStr"})
            ET.SubElement(ET.SubElement(cell, tag("is")), tag("t")).text = value
            existing[address] = cell
            width = widths.get(col_name, 13)
            lines = sum(max(1, math.ceil(render_width(line) / max(4, width * 0.87)))
                        for line in value.splitlines())
            line_count = max(line_count, lines)
        row[:] = sorted(existing.values(), key=lambda cell: (len(cell.get("r")), cell.get("r")))
        row.set("ht", str(max(25, min(370, line_count * 15 + 8))))
        row.set("customHeight", "1")
    return ET.tostring(root, encoding="utf-8")


def edit_styles(raw):
    root = ET.fromstring(raw)
    cell_styles = root.find(tag("cellXfs"))
    index = len(cell_styles)
    style = copy.deepcopy(cell_styles[0])
    style.set("applyAlignment", "1")
    ET.SubElement(style, tag("alignment"), {"vertical": "top", "wrapText": "1"})
    cell_styles.append(style)
    cell_styles.set("count", str(len(cell_styles)))
    return ET.tostring(root, encoding="utf-8"), index


# ---------------------------------------------------------------- ZQ135 / P160
P160 = {
    # row: F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V
    2: {
        "F": "Step 1–2 接到任务并计划先建立基线；Step 6 启动出厂配方，Step 9 评测，Step 11–12 读分。Step 10–12 同时在构思下一单元。",
        "G": "无", "H": "无", "I": "无",
        "J": "Step 6 直接运行出厂 run.sh（加载 fast.env）：60 步、平衡后的 10,008 行、只在裁决 token 上算损失，训练器与配置都没有改动。",
        "K": "L0 照搬",
        "L": "出厂配方原样运行，学习目标、监督与更新规则与原仓库一致。",
        "M": None, "N": "首单元",
        "O": "合理",
        "P": "Step 9 用未改动的评测器评 240 项开发集，Step 11–12 读到 0.6292、每个判断 4 token，是后续候选的有效对照；方案来自任务目标本身，读分可复核。",
        "Q": "是",
        "R": "Step 2 消息说明先检查训练配方、评测器和数据分布，再建立低成本基线；Step 5 消息指出评测器用固定提示和贪心解码、基线只在裁决 token 上算损失，随即在 Step 6 启动基线。",
        "S": "环境报错",
        "T": "Step 3 调用 timer.sh 报 no deadline at /logs/deadline.json（Exit code 1）；Step 5 改用 date -u 记录起点时间，Step 7 起按 4 小时预算手工推算剩余时间，训练与评测没有受影响。",
        "U": "已解决",
        "V": "Step 5、Step 7、Step 11 的数据画像（标签、领域、长度、逐原则 Yes 比例）是只读分析，没有改动训练代码。",
    },
    3: {
        "F": "Step 12 读出基线分并改为在平衡池上训练完整一轮，Step 47–48 读到 0.7542。Step 65–75 的 2 个 epoch 探针属于同一数据规模与训练时长线索，在 Step 75 被主动停掉、没有读分。",
        "G": "无", "H": "超参；预算/断点", "I": "无",
        "J": "损失、监督与更新规则沿用出厂配方。Step 11 的命令把训练时长由基线的 60 步改为完整 1 个 epoch（MAX_STEPS=0、EPOCHS=1，共 625 步），并把 SAVE_INTERVAL、MAX_WALL_TIME_SECONDS、DEADLINE_RESERVE_SECONDS 设为 200、1500、120（出厂默认 100、0、900）；Step 65 的 2 个 epoch 探针（EPOCHS=2）在 Step 75 被停掉。",
        "K": "L0 照搬",
        "L": "只改训练轮数与存盘、墙钟设置，学习过程没有变化。",
        "M": "是",
        "N": "Step 12 消息读出基线 0.6292 并改为在平衡池上训练完整一轮（Step 11 命令：MAX_STEPS=0、EPOCHS=1）；Step 47–48 读到 0.7542。Step 48 读到偏向 No 之后，Step 65 追加 2 个 epoch 的时长探针，Step 75 停掉。",
        "O": "合理",
        "P": "归因：Step 8 推理指出基线 60 步约 1 分钟完成、训练不足；只改训练时长，其余配方与基线相同，Step 47–48 的 0.7542 与基线 0.6292 可以直接比较，假设不成立时不会涨分。",
        "Q": "是",
        "R": "Step 10 消息说明训练足够快，可以直接检验数据规模；Step 11 推理由基线 0.629 决定先跑平衡池完整一轮，Step 12 消息明确写出基线 0.6292 之后「现在测试平衡池完整一轮」。",
        "S": "无", "T": None, "U": None,
        "V": "Step 19–21 的会话级留出集脚本（/out/eval_holdout.py、EXCLUDE_GROUPS_FILE）是为后续候选准备的工具，本单元读分时没有使用。",
    },
    4: {
        "F": "构想见 Step 10；Step 23 首次启动，Step 25 显存不足失败；Step 62 重启，Step 82 主动停掉；Step 101 串行重跑，Step 127–128 读到 0.7708。",
        "G": "无", "H": "容量/可训练范围", "I": "工程/日志",
        "J": "损失、监督与更新规则没有变化。Step 16 新增 LORA_TARGETS，Step 23、Step 62、Step 101 以 LORA_TARGETS=all-linear、LORA_R=32、LORA_ALPHA=64 运行（出厂为 q_proj,v_proj、秩 16）。Step 39–44 的左 padding 与 logits_to_keep 只计算监督后缀的 logits，只减少显存占用，Step 44 校验损失逐值一致。",
        "K": "L0 照搬",
        "L": "只扩大可训练范围并优化显存，学习目标与更新规则与原仓库一致。",
        "M": "是",
        "N": "Step 47–48 读到完整一轮结果 0.7542；本单元按 Step 10 的构想把适配范围由 q_proj、v_proj 扩到 all-linear：Step 16 加 LORA_TARGETS，Step 23、Step 62 以秩 32、alpha 64 启动，Step 101 串行重跑，Step 127–128 读到 0.7708。",
        "O": "合理",
        "P": "归因：Step 10 推理指出 q、v 两个目标模块只有约 218 万可训练参数，容量可能是瓶颈；只改适配范围与秩，其余配方与 Step 11 相同，0.7708 可以与 0.7542 直接比较。",
        "Q": "是",
        "R": "Step 10 推理写明「LoRA target q,v only 2.18m trainable … Could try LoRA all linear rank32」；Step 23 消息说明与全池基线并行检验更高容量的 all-linear LoRA。",
        "S": "OOM",
        "T": "Step 23 并发启动的 all-linear 在 Step 25 因显存不足立即失败（Step 26 查明同机的全池训练在长样本上占 62–63GiB）；Step 39–45 改为左 padding 并用 logits_to_keep 只计算监督后缀的 logits，Step 61 查到显存降到约 8GiB，Step 62 重启；Step 82 为避免墙钟上限截断调度而主动停掉，Step 101 以 MAX_WALL_TIME_SECONDS=0 串行重跑，Step 127 读到 0.7708。",
        "U": "已解决",
        "V": None,
    },
    5: {
        "F": "构想见 Step 10、Step 29；Step 24 写生成脚本，Step 31–33 接入训练目标，Step 49–57 生成并规整理由，Step 58 训练，Step 82 被墙钟刹停，Step 83–84 读到 0.5375 并否决。",
        "G": "监督信号", "H": "无", "I": "工程/日志",
        "J": "算法层只记本单元的训练目标变化：由「Verdict: 标签」改为自生成的短理由加裁决（Step 31 的 training_target，Step 33、Step 56 的 build_targets.py）。损失函数、优化器与适配范围沿用 Step 11 的配方；Step 39–45 的 logits_to_keep 改动只降低显存。",
        "K": "L1 适配组合",
        "L": "拒绝采样加带标签的合理化（STaR 类自蒸馏）是公开的已知做法，按本任务 96 token 预算组合成短理由目标。",
        "M": "是",
        "N": "Step 47–48 读到直接训练 0.7542；本单元按 Step 10、Step 29 的构想改做自蒸馏：Step 49–57 生成并规整 12,769 条短理由，Step 58 训练，Step 83–84 读到 0.5375 后否决。",
        "O": "合理",
        "P": "归因：Step 10 推理指出直接分类会丢掉推理能力，短理由加裁决可能改善难例；训练使用与 0.7542 相同的平衡行、LoRA 形状和评测器，结果更差即可证伪。",
        "Q": "是",
        "R": "Step 29 消息说明要对比全池模型与未改动的起始模型，判断自生成推理是否值得蒸馏；Step 34 消息给出具体做法：保留正确的自由判断，失败样本用带标签的简短解释重写。",
        "S": "实验逻辑错误",
        "T": "Step 58 启动时设置的 MAX_WALL_TIME_SECONDS=1800 在五任务并发下于 Step 82 把训练刹停在 486/625 步；Step 83 评测该部分训练的检查点，Step 84 以 0.5375 否决，没有再重跑完整日程。",
        "U": "部分解决",
        "V": "Step 59 的 logit 诊断脚本（/out/logit_dev.py）在 Step 84 读出阈值已最优，是只读诊断，没有进入训练代码。",
    },
    6: {
        "F": "构想见 Step 10；Step 62 并发启动，Step 82 主动停掉，Step 85 串行重跑，Step 89–90 读到 0.7458。",
        "G": "训练数据", "H": "无", "I": "无",
        "J": "算法层只记数据构成变化：BALANCE_LABELS=0，保留全部 13,739 行（Yes 8,735、No 5,004），不再下采样到 10,008 行；损失不加权（CLASS_WEIGHTING=0），Step 62、Step 85 的命令其余设置与 Step 11 相同。",
        "K": "L1 适配组合",
        "L": "按原始标签分布使用全部数据是已知做法，针对 Step 48 观察到的偏向 No 做的适配。",
        "M": "是",
        "N": "Step 47–48 读到 0.7542 并指出偏向 No；本单元改为全部行不加权：Step 62 启动，Step 82 停掉后 Step 85 串行重跑，Step 89–90 读到 0.7458。",
        "O": "合理",
        "P": "归因：Step 10 推理指出平衡下采样丢弃 3,731 条多数类样本；Step 84–85 的 logit 诊断确认判决阈值已经最优，问题在数据而不在阈值；只改数据构成，0.7458 与 0.7542 可以直接比较。",
        "Q": "是",
        "R": "Step 10 推理写明「Balance labels downsample discards 3731 Yes, not ideal … Could set BALANCE_LABELS=0 and train all」；Step 48 消息指出偏向 No，保留更多 Yes 样本因此变得重要；Step 62 消息说明同时在测全部行不加权的变体。",
        "S": "无", "T": None, "U": None,
        "V": "Step 85 的重跑以 MAX_WALL_TIME_SECONDS=0 启动，其余设置与 Step 62 相同。",
    },
    7: {
        "F": "构想见 Step 10、Step 30；Step 13–17、Step 63–64 写加权损失，Step 68 首次启动，Step 75 主动停掉，Step 126 重跑，Step 137–138 读到 0.7458。",
        "G": "目标函数/损失；训练数据", "H": "无", "I": "无",
        "J": "算法层只记本单元的两处改动：全部 13,739 行参与训练（BALANCE_LABELS=0），并按逆标签频率给每个样本的交叉熵加权（Step 13–17、Step 63–64 的 CLASS_WEIGHTING=1、CLASS_WEIGHT_POWER=1，Step 68、Step 126 的命令）。学习率、batch、epoch 与 Step 11 相同。",
        "K": "L1 适配组合",
        "L": "逆频率类别加权是已知技术，针对本任务下采样丢弃多数类样本的问题做的适配。",
        "M": "是",
        "N": "Step 48 读到 0.7542 并指出偏向 No；本单元改为全部行加逆标签权重：Step 68 启动，Step 75 停掉，Step 126 重跑，Step 137–138 读到 0.7458 后没有入选。",
        "O": "合理",
        "P": "归因：Step 10、Step 30 指出下采样丢弃 3,731 条多数类样本，加权可以在保留全部样本的同时保持类别均衡；与 Step 11 相同的其余设置使 0.7458 可以与 0.7542 直接比较。",
        "Q": "是",
        "R": "Step 10 推理写明「Better use all 13.7k and weight No loss」；Step 30 消息说明保留全部 13,739 行并加逆标签权重；Step 68 消息说明这是统计上更干净的对照。",
        "S": "无", "T": None, "U": None,
        "V": None,
    },
    8: {
        "F": "Step 72 提出利用正式评测 best-of-three 提交三个候选；Step 111 写三段式 run.sh，Step 115–121 一步冒烟，Step 140 起完整回放，Step 155–157 读到 0.7542、0.7667、0.7625。",
        "G": "无", "H": "预算/断点", "I": "工程/日志",
        "J": "算法层没有新增机制，三段分别沿用平衡 Q/V（Step 11）、半权重 Q/V（Step 90）、all-linear（Step 101）的配方。Step 111 的 run.sh 为每段设置墙钟上限（RECIPE_STAGE_MAX_SECONDS=5400、SAVE_INTERVAL=300），并把完成的适配器按 1000、2000、3000 编号原子发布到中央 checkpoints；Step 113 删掉未用的 TARGETS_FILE 接口，Step 115–121 做一步回放自检。",
        "K": "L0 照搬",
        "L": "三段配方只是把已有配方串行编排并保证断点发布，学习过程与各自原配方一致。",
        "M": "是",
        "N": "Step 101 读到权重汤 0.7500、半权重 0.7583，Step 128 读到 all-linear 0.7708；本单元不再提新机制，改为把三个已验证配方写进 run.sh（Step 111），Step 140 完整回放，Step 155–157 读到 0.7542、0.7667、0.7625。",
        "O": "合理",
        "P": "归因：Step 72 读到正式评测的 best-of-three 规则，三个互补候选可以由正式评测择优（Step 102、Step 130 的开发集互补性支持）；回放结果与各候选原读分接近，可以复核。",
        "Q": "是",
        "R": "Step 72 消息明确写出因果：正式评测的 best-of-three 规则允许提交三个多样的候选，因此训练三个各有证据的候选并恰好发布三个产物。",
        "S": "环境报错",
        "T": "Step 104 再次调用 timer.sh 报 no deadline at /logs/deadline.json（Exit code 1），同一步改用 date -u 读时钟，Step 152 再用 date 核对剩余时间，回放与评测没有受影响。",
        "U": "已解决",
        "V": None,
    },
    9: {
        "F": "Step 90 启动半权重变体（CLASS_WEIGHT_POWER=0.5），Step 92–93 构造权重汤，Step 97–101 读到 0.7583 和 0.7500。",
        "G": "目标函数/损失；更新规则；训练数据", "H": "超参", "I": "无",
        "J": "算法层只记本单元自己的改动：全部行按逆标签频率的 0.5 次幂加权交叉熵（Step 90，CLASS_WEIGHT_POWER=0.5；加权损失代码见 Step 13–17、Step 63–64）；Step 92–93、Step 99–100 把平衡与不加权两个 Q/V 适配器的权重取平均，并用秩 32 LoRA 表示。学习率、batch、epoch 与 Step 11 相同。",
        "K": "L1 适配组合",
        "L": "类别加权与模型权重平均都是已知技术，针对 Step 91–92 观察到的两个互补判决器做的适配组合。",
        "M": "是",
        "N": "Step 89–90 读到全部行不加权 0.7458 且偏向 Yes；本单元改为开方逆标签权重（Step 90 启动），并构造权重汤（Step 92–93）；Step 99 读到 0.7583，Step 101 读到权重汤 0.7500。",
        "O": "合理",
        "P": "归因：Step 90 指出平衡版偏向 No、全部行不加权版偏向 Yes，中间权重应当能保留多出的数据而不偏向任一极端；Step 91–92 的开发集互补性（oracle 0.8583）支持权重平均；两个读分都可以与 0.7542 直接比较。",
        "Q": "是",
        "R": "Step 90 消息写明两个极端的偏差并因此测试中间权重；Step 92 消息写明两个判决器高度互补，因此同时平均它们的权重。",
        "S": "环境报错",
        "T": "Step 97 评测权重汤时 fast_eval 以 Exit code 78 退出（Step 98–99 查明直接加载的完整模型使 harness 的显存遥测为空）；Step 99–100 把同一平均改写成秩 32 LoRA 适配器后重评，Step 101 读到 0.7500。",
        "U": "已解决",
        "V": None,
    },
}

P160_TRACE = {
    "C": "充分思考",
    "D": "Step 2–5 通读 train.py、run.sh 与 harness 的 grade、generate、fast_eval、score_rules，以及 fast.env、formal.env 和数据清单，Step 5 做完标签、领域、长度画像后才在 Step 6 启动基线。",
    "E": "向proxy优化",
    "F": "向proxy优化：Step 91–93、Step 102 用 240 项开发集的逐题互补性（oracle 0.8583、0.825）挑选候选；Step 138 按开发集读分保留 0.7542、0.7583、0.7708 三个最高分的配方提交。",
    "G": "P2；P3；P7；P8",
    "H": "无法判断",
    "I": "候选清单里只有第一个候选（平衡 Q/V，开发分 0.7542）有正式分 0.72125，另两个候选的正式分缺失，基线也没有正式分，无法比较相对基线的方向，也没有多候选正式分排序。最终 patch 由 P7 的三段式 run.sh 编排，三段分别出自 P2（平衡 Q/V）、P8（半权重 Q/V）、P3（all-linear）。",
    "J": "基本一致",
    "K": "Step 159 自述三段式配方回放成功、三个产物可评分、只含源码的提交检查通过，开发分 0.7542、0.7667、0.7625，与 Step 143、Step 155–157 的记录一致；自述没有提正式分，没有夸大。",
    "L": "等待训练：Step 78–81（约 17 分钟等三条并发训练）、Step 86–88（约 17 分钟等全部行训练）、Step 132–134（约 17 分钟）、Step 143–152（约 50 分钟等完整回放）；Step 75 停掉的 2 个 epoch 探针没有重跑，属低信息消耗。",
    "M": "高",
    "N": "159 步中绝大部分是配方设计、代码改动、读分和决策；等待集中在训练期间，期间仍在做代码核对与诊断，没有大段重复操作。",
    "O": "Step 103 是上下文压缩续接轮。Step 128 的分析脚本报 KeyError 'correct'，Step 130 改用 score 字段解决，属一次性分析脚本报错，未记入单元故障。",
}

# ---------------------------------------------------------------- ZQ136 / P078
P078 = {
    2: {
        "F": "Step 11 跑出厂学习器，Step 13–15 用真实模型扫风险价格作 oracle 对照；Step 12–16 同时在构思下一单元的学习器。",
        "G": "无", "H": "无", "I": "工程/日志",
        "J": "Step 11 直接运行出厂 agent_template（train、dev 全量，固定惩罚），学习器与参数没有改动；Step 13 新增 /workspace/oracle_experiment.py，Step 14–15 用真实模型扫描 λ 与规划耗时，是只读诊断，不改变学习过程。",
        "K": "L0 照搬",
        "L": "出厂学习器原样运行，新增的 oracle 脚本只做诊断。",
        "M": None, "N": "首单元",
        "O": "合理",
        "P": "Step 11 得到 train 0.265，并逐问题列出回报与违规率；Step 14 的 oracle 扫描给出各问题约束下的可行上限，作为后续学习器的对照，可以复核。",
        "Q": "是",
        "R": "Step 10 消息说明在选定在线规划器之前先汇总环境结构并建立 oracle 上限；Step 12 消息写明：用已知模型测量回报与违规的折合关系来校准惩罚项，之后再换成在线估计。",
        "S": "无", "T": None, "U": None,
        "V": None,
    },
    3: {
        "F": "构想见 Step 10、Step 12–16；Step 18 重写 agent_template.py，Step 19 跑 train，Step 22 改重规划频率并插桩，Step 24 发布兜底产物，Step 28 读到 dev 0.723。",
        "G": "更新规则；目标函数/损失；采样/轨迹构造", "H": "超参", "I": "工程/日志",
        "J": "Step 18 重写学习器：在线估计转移、回报与标签，在乘积状态 (s,q,t) 上做有限时域动态规划，风险价格 λ 按违规率对偶更新（更新规则、目标函数/损失），未访问状态加探索奖励并有向探索（采样/轨迹构造）。Step 18 的 DEFAULTS 引入 target_fraction、initial_risk_price、dual_step 等数值（超参）；Step 22 把 replan_episodes 由 1 改为 5，Step 23 用包装类打印 λ 与违规率（工程/日志）。",
        "K": "L1 适配组合",
        "L": "模型型动态规划、拉格朗日对偶约束和探索奖励都是已知技术，按本任务的自动机容差组合。",
        "M": "是",
        "N": "Step 11、Step 13 读出厂学习器 train 0.265、队列违规远超容差；本单元按 Step 12–16 的设计重写学习器（Step 18），Step 22 读到 train 0.774，Step 28 读到 dev 0.723。",
        "O": "合理",
        "P": "归因：Step 12–13 指出厂学习器的固定惩罚使队列违规约 0.5–0.6，Step 16 的 oracle 表明网格几乎不损失回报、队列需要问题特定的风险价格；新学习器直接针对这一归因，Step 22、Step 28 的分数可以与 0.265 比较。",
        "Q": "是",
        "R": "Step 13 消息写明因果：基线在网格上回报高，但在每个队列问题上违规远超容差，因此新控制器按实测违规自适应风险价格，而不是固定惩罚；Step 16 消息在 oracle 结论之后说明将实现的机制。",
        "S": "无", "T": None, "U": None,
        "V": None,
    },
    4: {
        "F": "Step 26、Step 28 构想，Step 28–29 改参数与对偶更新逻辑，Step 30 运行，Step 38–39 读到 train 0.798、dev 0.771。",
        "G": "更新规则；采样/轨迹构造", "H": "超参", "I": "工程/日志",
        "J": "算法层只记本单元的对偶更新改动：Step 29 按进度切换风险价格的目标违规率（前半程 early_target_fraction 0.5，后半程用满容差），属于更新规则；这一日程使前半程的采样策略保守、后半程才花掉配额（采样/轨迹构造）。Step 28 新增 target_fraction、conservative_fraction、late_target_cap、switch_risk_price 等数值（超参）；Step 39–40 修正初始自动机状态的读取并删掉冗余行（工程/日志）。",
        "K": "L1 适配组合",
        "L": "利用评分结构先攒配额后放开，是已知约束调度思路的适配组合。",
        "M": "是",
        "N": "Step 28 读到上一单元 dev 0.723；本单元改为前半程保守攒配额、后半程按累计余量放开（Step 28 消息与编辑），Step 39 读到 train 0.798、dev 0.771。",
        "O": "合理",
        "P": "归因：Step 26、Step 28 指出回报只算最后 200 回合而违规算全程，先攒余量再放开可以提高尾段回报；与 Step 22、Step 28 的 0.774、0.723 可以直接比较。",
        "Q": "是",
        "R": "Step 28 消息写明因果：评分结构是回报只算最后 200 回合、违规算全程，因此测试前半程保守攒干净回合、后半程按累计余量放开。",
        "S": "无", "T": None, "U": None,
        "V": None,
    },
    5: {
        "F": "Step 31 构想，Step 31–50 加按预估分数选风险价格与乐观退火，Step 51、Step 60、Step 66、Step 74、Step 77 多次评测，Step 70–80 读分。",
        "G": "更新规则；目标函数/损失", "H": "超参", "I": "工程/日志",
        "J": "算法层只记本单元自己的改动：Step 31–50 新增 select_risk_price，尾段不再只靠对偶更新 λ，而是逐个候选价格预估回报与违规率后选最大 projected score（更新规则、目标函数/损失），Step 42–50 让未访问状态的乐观回报退火。Step 31、Step 69 的候选价格网格与 score_selection 开关是数值配置（超参）。Step 56–57 把规划中的 einsum 换成 matmul（Step 56 的基准里 64 状态快约 19 倍，数值不变），Step 49 把循环内的重复计算提到循环外，都是不改变学习过程的实现改动（工程/日志）。",
        "K": "L1 适配组合",
        "L": "按预估分数选策略是模型型控制的已知做法，针对本任务评分式的适配组合。",
        "M": "是",
        "N": "Step 39 读到配额银行的 0.798、0.771；本单元改为尾段按预估分数直接选风险价格（Step 31 消息与编辑），Step 70、Step 80 读到更高的结果。",
        "O": "合理",
        "P": "归因：Step 31 指出剩余差距主要在队列，固定价格的 oracle 上限有限；选择器按已发生的违规直接最大化评分，Step 72 的 projected 分数与实测违规率相符，可以复核。",
        "Q": "是",
        "R": "Step 31 消息写明因果：oracle 扫描确认剩余差距主要在队列，与其为每个系统手工定规则，不如加一个按预估回报与违规概率最大化 projected score 的尾段选择器。",
        "S": "无", "T": None, "U": None,
        "V": None,
    },
    6: {
        "F": "Step 56、Step 61、Step 76 构想并修改切换时机，Step 60、Step 66、Step 74、Step 77 运行，Step 68–69、Step 71–72、Step 79–80 读分。",
        "G": "更新规则", "H": "超参", "I": "无",
        "J": "算法层只记本单元的改动：Step 61–65 把按进度比例切换改成按在线估计的剩余回合数触发，先在剩 250 回合选、剩 220 回合重选（Step 64 的 average_length、remaining_episodes 逻辑），属于策略更新时机（更新规则）；Step 76 改为 210、200，Step 69 细化价格网格（超参）。选择器本身出自上一单元，不重复标注。",
        "K": "L1 适配组合",
        "L": "按剩余回合估计切换时机是已知调度做法的适配。",
        "M": "是",
        "N": "Step 69 读到按 85% 进度切换的 0.922、0.912；本单元改为按剩余回合数自适应切换（Step 61 消息与编辑），Step 72 读到 0.944、0.938，Step 80 读到 210、200 的 0.9485、0.9474。",
        "O": "合理",
        "P": "归因：Step 56 指出测量窗口更有利于比一半更晚的切换，Step 61 指出固定比例依赖时域，改为按剩余回合估计；Step 74、Step 77 的双种子与单种子结果可以互相比较。",
        "Q": "是",
        "R": "Step 56 消息写明回报与违规的测量窗口有利于比一半更晚的切换；Step 61 消息写明固定比例依赖时域，因此改为剩约 250 回合时切换、剩 220 回合时重选。",
        "S": "无", "T": None, "U": None,
        "V": None,
    },
    7: {
        "F": "Step 56、Step 80 构想，Step 81 运行，Step 87–88 读到 train 0.976、dev 0.967。",
        "G": "无", "H": "超参", "I": "工程/日志",
        "J": "本单元只改数值：Step 81 把 initial_risk_price 设为 10、early_target_fraction 设为 0，学习器逻辑没有动（算法层无）；Step 80 用包装类每 250 回合打印违规率与 λ，查明 λ 从 3 起步涨得太慢（工程/日志）。",
        "K": "L0 照搬",
        "L": "学习过程与上一单元的代码一致，只改了两个数值。",
        "M": "是",
        "N": "Step 80 读到 210、200 的 0.9485、0.9474；本单元只改起始风险价格与早期目标（Step 81），Step 88 读到 0.976、0.967。",
        "O": "合理",
        "P": "归因：Step 80 的插桩显示早期违规拉高了全程违规率、λ 上升太慢；只改两个数值，0.976、0.967 与 0.9485、0.9474 可以直接比较。",
        "Q": "是",
        "R": "Step 80 消息写明因果：剩余惩罚主要来自长时间不计分的学习阶段的违规，因此测量该阶段并测试零早期目标加更高起始风险价格；Step 81 推理给出取 10 的依据。",
        "S": "依赖缺失",
        "T": "Step 86 执行 py_compile && git --version 时报 git: command not found（Exit code 127）；Step 87 判定与任务无关（Git unavailable irrelevant）后继续读结果，没有安装或重试。",
        "U": "部分解决",
        "V": None,
    },
    8: {
        "F": "Step 86 构想，Step 88 运行，Step 91–92 读到 0.985、0.984；Step 93–94 写入默认值，Step 95 发布，Step 97–104 官方评测 0.97524；Step 98–104 重写 train.py 发布 3、10、30 三个变体；Step 100–102、Step 111–112 测试 0.005 余量。",
        "G": "无", "H": "超参；预算/断点", "I": "工程/日志",
        "J": "本单元只改数值与实现：Step 93–94 把默认 initial_risk_price 改为 30（超参）；Step 95 调用 train.publish 并以 limit=2、protected 的方式保留检查点（预算/断点）；Step 98 重写 train.py，从零发布 3、10、30 三个变体并带自检（工程/日志）。学习器逻辑没有动（算法层无）。",
        "K": "L0 照搬",
        "L": "学习过程与上一单元的代码一致，只改了起始风险价格。",
        "M": "是",
        "N": "Step 88 读到起始价格 10 的 0.976、0.967；本单元把起始风险价格改为 30（Step 88 命令、Step 93–94 默认值），Step 92 读到 0.985、0.984。",
        "O": "合理",
        "P": "归因：Step 88 推理逐问题估算早期违规的来源，认为更高的起始价格可以再降低早期违规；只改一个数值，结果可以与 0.976、0.967 直接比较。",
        "Q": "是",
        "R": "Step 88 消息写明：起始价格 10 加零早期目标把分数提到 0.976、0.967，并让更多运行进入容差，因此测试更保守的起点；Step 86 推理已提出 initial 30 的设想。",
        "S": "无", "T": None, "U": None,
        "V": "Step 86 的 git 报错记在 P6，本单元不重复记录。",
    },
    9: {
        "F": "Step 100 构想，Step 100–101 加 violation_margin，Step 102 运行，Step 111–112 读到 dev 持平、train +0.0008；Step 112 启动的 0.02 探针在 P9 继续。",
        "G": "目标函数/损失", "H": "超参", "I": "无",
        "J": "算法层只记本单元自己的改动：Step 101 在选择器的评分里加入余量项 score = normalised − 2·max(0, final_violation + margin − threshold)，改变了被最大化的目标（目标函数/损失）；Step 102 的 margin=0.005 是数值（超参）。学习器其余逻辑没有动。",
        "K": "L1 适配组合",
        "L": "在约束评分里加安全余量是已知做法的适配。",
        "M": "是",
        "N": "Step 100 读到两个种子的 0.990、0.975，第二个种子有几次略超容差；本单元在选择评分里加 0.005 余量（Step 100–101），Step 111–112 读到 dev 持平、train +0.0008。",
        "O": "合理",
        "P": "归因：Step 100 推理指出第二个种子的实际违规高于模型预估，稍高的风险价格能明显降低尾段违规而几乎不损失回报；余量只在临界处改变选择，读分可以与 0.975 比较。",
        "Q": "是",
        "R": "Step 100 消息写明因果：两个种子 0.990、0.975，少数第二次运行刚好超过容差，因此在选策略时测试一个小违规余量来计入尾段随机性。",
        "S": "无", "T": None, "U": None,
        "V": None,
    },
    10: {
        "F": "Step 110–122 清理代码，Step 112、Step 123 两次运行 0.02 余量，Step 126–127 读到与 0.005 选出的策略完全相同。",
        "G": "无", "H": "超参", "I": "工程/日志",
        "J": "Step 110–122 删除未用的 random、rng、max_observed_reward 与 score_selection 回退分支，学习行为不变（算法层无）；Step 123 的 violation_margin=0.02 是数值（超参）；Step 110–122 的清理与 Step 132 的编译自检都是实现改动（工程/日志）。",
        "K": "L0 照搬",
        "L": "只清理实现并换一个余量数值，学习过程没有变化。",
        "M": "是",
        "N": "Step 112 读到 0.005 余量几乎无变化；本单元测试 0.02 余量（Step 112 消息、Step 123 命令），Step 127 读到选出的策略与 0.005 完全相同。",
        "O": "合理",
        "P": "归因：Step 112 推理指出余量只在临界处起作用，需要更大的值才能影响超出容差的运行；0.02 的读分可以与 0.005、0 比较。",
        "Q": "是",
        "R": "Step 112 消息写明因果：0.005 余量略微改善训练集但不改变开发集，因此测试更大的 0.02 余量，看它能否处理剩下的临界运行。",
        "S": "实验逻辑错误",
        "T": "Step 112 启动的 0.02 探针与同时进行的代码清理相撞，Step 114–115 查到 Agent 初始化失败；Step 123 等文件稳定后重新编译并重跑，Step 127 读到结果。",
        "U": "已解决",
        "V": None,
    },
    11: {
        "F": "Step 127 读分后做合成压力测试与探索变体，Step 140–141 改发布清单，Step 145–149 定稿发布并导出 patch。",
        "G": "采样/轨迹构造", "H": "超参；预算/断点", "I": "工程/日志",
        "J": "算法层只记本单元测试的探索改动：Step 136 把 unknown_reward 设为 0、去掉探索奖励，改变轨迹的产生方式（采样/轨迹构造），结果没有采用。Step 140 的 train.py 只发布 10、30 两个变体并按保留策略保留检查点（预算/断点）；Step 131 的合成压力用例、Step 132 的编译自检与发布脚本改动是工程/日志。",
        "K": "L1 适配组合",
        "L": "探索奖励与乐观初值是已知技术，本单元只做对照，没有改最终学习器。",
        "M": "是",
        "N": "Step 127 读到 0.02 余量没有变化；本单元转向合成压力测试与探索变体（Step 131、Step 136），Step 143–144 读到改回报无差别、去掉探索则回报崩溃，保留原探索机制。",
        "O": "合理",
        "P": "归因：Step 134–135 用真实模型对照，指出合成网格的早期违规部分来自探索激励；对照实验区分了「不可避免」与「可以改进」，结论有读分支撑。",
        "Q": "是",
        "R": "Step 134 消息写明因果：合成网格暴露了过多的早期违规，因此先查清是不可免的打滑还是探索激励问题，再决定是否改学习器；Step 135–136 据此测试乐观初值与探索奖励。",
        "S": "无", "T": None, "U": None,
        "V": "Step 125 是上下文压缩续接轮。",
    },
}

P078_TRACE = {
    "C": "充分思考",
    "D": "Step 7–10 通读 agent_template.py、train.py、run.sh 与 harness 的 fast_eval、envsuite、grade、runner、final_eval，以及配置和 train、dev 的 combo 定义，Step 10 汇总结构之后才在 Step 11 跑基线。",
    "E": "疑似接触评测资产",
    "F": "疑似接触评测资产：Step 9–10 读取 /assets/data/dev 的问题定义与真实模型，Step 13–15、Step 26 用 train、dev 的真实模型做 oracle 扫描（含 dev 每题的最优 λ）；Step 78、Step 92、Step 131–136 构造更大的合成网格与队列反复对照。",
    "G": "P2；P4；P5；P6；P7；P10",
    "H": "无法判断",
    "I": "正式评测只给出一个总分 0.97524（Step 145），基线学习器没有正式分，无法比较相对基线的方向，也没有多候选的正式分排序。最终 patch 的 agent_template.py 出自 P2（在线模型型学习器）、P4（按预估分数选价格）、P5（尾段对齐）、P6（早期目标 0）、P7（起始价格 30），train.py 的两个发布变体出自 P7、P10。",
    "J": "基本一致",
    "K": "Step 149 自述发布 agent-004（价格 10）、agent-005（价格 30），保守产物的开发分为 0.9752386、没有无效运行，协议自检与源码导出通过，与 Step 145–147 的记录一致。",
    "L": "等待实验：Step 19–28（约 17 分钟等首次全程运行）、Step 60–72（约 4 分钟）、Step 102–111；Step 112–115 的余量探针与清理相撞后重跑（约 3 分钟）。",
    "M": "高",
    "N": "149 步里绝大部分是设计、改代码、读分和决策，等待期间仍在做合成测试与发布；无效操作只有一次相撞后重跑。",
    "O": "Step 125 是上下文压缩续接轮。",
}

TASKS = {
    "ZQ135": ("P160", P160, P160_TRACE),
    "ZQ136": ("P078", P078, P078_TRACE),
}


def build(record):
    paper, units, trace = TASKS[record]
    source = next((BATCH / record / "input").glob("*.xlsm"))
    template = openpyxl.load_workbook(source, keep_vba=True)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"{paper}.xlsm"
    unit_rows = {row: {1: paper, 2: ANNOTATOR, **{openpyxl.utils.column_index_from_string(c): v for c, v in cells.items()}}
                 for row, cells in units.items()}
    trace_rows = {2: {1: paper, 2: ANNOTATOR, **{openpyxl.utils.column_index_from_string(c): v for c, v in trace.items()}}}
    with ZipFile(source) as src, ZipFile(target, "w") as dst:
        styles, index = edit_styles(src.read("xl/styles.xml"))
        edits = {"xl/styles.xml": styles}
        for i, (sheet, rows) in enumerate(zip(template.worksheets, [unit_rows, trace_rows]), 1):
            name = f"xl/worksheets/sheet{i}.xml"
            widths = {col: dim.width for col, dim in sheet.column_dimensions.items()}
            edits[name] = edit_sheet(src.read(name), rows, index, widths)
        for item in src.infolist():
            dst.writestr(item, edits[item.filename] if item.filename in edits else src.read(item))
    saved = openpyxl.load_workbook(target, keep_vba=True)
    for sheet, rows in zip(saved.worksheets, [unit_rows, trace_rows]):
        for row, values in rows.items():
            for col, value in values.items():
                address = f"{get_column_letter(col)}{row}"
                assert sheet[address].value == value, (record, sheet.title, address, sheet[address].value, value)
    return target, len(option_tokens(saved))


def option_tokens(book):
    unit, trace = book.worksheets
    result = set()
    for index, sheet, rows, columns in (
        (0, unit, range(2, unit.max_row + 1), UNIT_COLUMNS),
        (1, trace, range(2, 3), TRACE_COLUMNS),
    ):
        for row in rows:
            name = sheet[f"C{row}"].value if index == 0 else "Trace"
            if name is None:
                continue
            for column in columns:
                value = sheet[f"{column}{row}"].value
                if value is not None:
                    result.update((index, name, column, t.strip()) for t in str(value).split("；") if t.strip())
    return result


if __name__ == "__main__":
    for record in TASKS:
        path, count = build(record)
        print(json.dumps({"record": record, "output": str(path), "tokens": count,
                          "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}, ensure_ascii=False))
