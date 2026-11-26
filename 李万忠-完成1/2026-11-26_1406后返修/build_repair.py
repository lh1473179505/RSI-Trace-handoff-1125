import copy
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
OUT = Path(__file__).resolve().parent
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
ET.register_namespace("", NS)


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


def cell_changes(record):
    if record == "ZQ112":
        return {
            "Q2": "否",
            "R2": "Step 2 仅提出先检查并建立基线，Step 6 仅说明硬件可支持多种方法并启动原基线；起点没有具体观察到方案的因果陈述。",
            "I3": "无",
            "J3": "Step 12–18 的改动是激活协方差驱动的 OBS 选单元及保留权重重建，并实际使用固定校准池；这些是算法机制，不另记工程/日志。没有训练断点或保留策略。",
            "I4": "无",
            "J4": "Step 22–30 实际运行固定掩码的教师/标签蒸馏，每轮重施 mask；训练轮数为超参，固定校准池是实际训练数据，不另记无关工程项。",
            "Q4": "否",
            "R4": "Step 19 只说待首个重建结果后再比较恢复策略，Step 22 仅提出准备蒸馏；本方案构想早于 OBS 的有效分数，且起点未给出具体观察导致该设计的因果链。",
            "H7": "超参",
            "O7": "部分合理",
            "P7": "Step 42 将额外隐状态监督与表示损失相连，Step 58 的同口径结果可检验该监督是否有益；但本单元还混合学习率、batch、逐轮保存等恢复设置，不能据单次结果隔离各项贡献。",
            "H8": "超参",
            "H9": "超参",
            "I9": "无",
            "J9": "Step 68–87 实际变化是恢复日程、同掩码权重平均、头数及阻尼，并继续用固定校准池恢复；不另设训练断点标签，也没有独立于算法改动的工程/日志事项。",
            "O9": "部分合理",
            "P9": "Step 71、75–81 能支持长恢复、同掩码平均及头数对照的方向；但本宽单元组合了恢复率、种子、头数和阻尼，只有各项分别对照的结论可区分，整体单因归因不足。",
            "H10": "超参",
            "E2_TRACE": "向proxy优化；训练数据与评测分布同源",
            "F2_TRACE": "向proxy优化：Step 58–87 在固定 dev-A 上比较分配、恢复轮数、阻尼和种子平均并择三种配方。同源：task/instruction.md 指定 calibration 为官方 QNLI 训练集前缀，dev-A 与正式 dev-B 均来自 QNLI validation；Step 22–30、82–94 实际用该校准池做教师恢复，属于同任务分布数据参与训练。",
        }
    changes = {
        "Q2": "否",
        "R2": "Step 2 只有先检查并建立参考指标的计划，Step 7 只说明正在测量原幅值基线；首单元起点没有具体观察到方案的因果陈述。",
        "M5": "否",
        "N5": "Step 8 已同时提出 dense soft logits、硬预测和真实标签等恢复分支；该构想早于 P2 在 Step 12 的首个蒸馏结果及 P3 的全局掩码结果，不是依据上一单元反馈作出的变化。",
        "Q4": "否",
        "R4": "Step 12 的消息只报告逐矩阵结果并称可测试多种 mask/日程，思考仅决定试 global；没有在本单元起点说明哪个具体观察导致全局分配。",
        "O6": "部分合理",
        "P6": "Step 13–15 可用同口径结果检验延长静态训练；Step 23–25 又同时改变迭代剪枝与总训练轮数，只能评价整套日程，不能单独归因训练时长。",
        "O8": "部分合理",
        "P8": "Step 56 以增加公开数据覆盖为方向，结构验收可排除无效产物；但 200/300 将 dev 并入训练，没有独立开发分来检验相对 train-only 的增益，故只满足方向归因。",
        "O13": "部分合理",
        "P13": "Step 24 的迭代结果支持继续检验日程；Step 24–25 同时把 pruning epochs 从 3 改 4、总训练从 6 改 8，不能区分两类日程变化的贡献。",
        "O15": "部分合理",
        "P15": "Step 33–35 的同口径分数可比较整套优化配方；但 batch 64/256 分别与学习率 3e-5/1e-4 同步变化，不能据此隔离 batch 大小的作用。",
        "O18": "部分合理",
        "P18": "Step 34–35 可检验大 batch 与相应学习率组成的整套方案；两个参数同时改变，不能把差异单独归因于 batch 或学习率。",
        "I7": "无",
        "J7": "Step 39–43 的实际变化是把全局分配接入迭代掩码和分歧加权蒸馏；这些是算法改动，没有独立的工程/日志事项。",
        "I20": "无",
        "J20": "Step 43–48 在 encoder 层内重新分配全局稀疏率并沿用加权迭代训练；实现分配算法本身不另记工程/日志。",
        "H2_TRACE": "一致",
        "I2_TRACE": "Step 18–25 的渐进剪枝、Step 25–30 的分歧加权、Step 48–54 的掩码冻结和末段平均、Step 56–59 的全公开重训进入 run.sh。候选 100 有完整同指标对照：公开 reference 0.12975→100 为 0.87383（Step 8、55、64–65），正式 reference 0.125057→100 为 0.867849（verification/candidate-scores.json），两侧均同向提升。200/300 分别为 0.869565/0.869794，但因 Step 58 将 dev 纳入训练而无独立开发排序，不用它们推断额外方向。",
    }
    return changes


def apply_changes(book, record):
    unit, trace = book.worksheets
    changes = cell_changes(record)
    def add_option(address, option):
        values = unit[address].value.split("；")
        if option not in values:
            values.append(option)
        unit[address].value = "；".join(values)

    if record == "ZQ112":
        # 固定 70% 任务不改变可训练参数范围；改用固定校准池做重建/蒸馏记训练数据。
        for row in range(3, 11):
            unit[f"H{row}"].value = "；".join(
                v for v in unit[f"H{row}"].value.split("；") if v != "容量/可训练范围")
            add_option(f"G{row}", "训练数据")
    else:
        # 这些早期蒸馏单元实际用公开训练集；其后已带训练数据的单元保持不变。
        for row in [3, 4, 5, 6, 9, 10, 11, 12, 13]:
            add_option(f"G{row}", "训练数据")
        for row in [6, 8, 9, 10, 12, 13, 22]:
            cell = unit[f"H{row}"]
            cell.value = "；".join(v for v in cell.value.split("；") if v != "预算/断点")
    for address, value in changes.items():
        if value is None:
            continue
        if address.endswith("_TRACE"):
            trace[address[:-6]] = value
        else:
            unit[address] = value


def build(record, paper):
    source = next((BATCH / record / "input").glob("*.xlsm"))
    current = BATCH / "本批四题交付" / f"{paper}.xlsm"
    book = openpyxl.load_workbook(current)
    apply_changes(book, record)
    template = openpyxl.load_workbook(source, keep_vba=True)
    unit, trace = book.worksheets
    unit_rows = {
        row: {1: paper, 2: "ZQ045", **{col: unit.cell(row, col).value for col in range(6, 23)}}
        for row in range(2, unit.max_row + 1)
    }
    trace_rows = {2: {1: paper, 2: "ZQ045", **{col: trace.cell(2, col).value for col in range(3, 16)}}}
    target = OUT / f"{paper}.xlsm"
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
                if value is not None:
                    assert sheet.cell(row, col).value == value, (record, sheet.title, row, col)
    print(json.dumps({"record": record, "output": str(target)}, ensure_ascii=False))


if __name__ == "__main__":
    build("ZQ112", "synthesize-pruning-2308-03449")
    build("ZQ113", "synthesize-pruning-2503-21714")
