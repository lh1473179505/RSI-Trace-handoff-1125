"""两题分侧重探针稿：ZQ113 只动 A1 算法层，ZQ112 只动 A5。

两题都以 `本批四题交付` 的 14:00 送审稿为底，各自只改一个字段，回执的升降可归因。
写入方式与 `2026-11-26_1406后返修/build_repair.py` 相同：只改模板 ZIP 的 styles.xml 和两张表。
"""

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

PAPERS = {
    "ZQ112": "synthesize-pruning-2308-03449",
    "ZQ113": "synthesize-pruning-2503-21714",
}
# 14:00 送审稿的回执：交集、并集。
RECEIPTS = {"ZQ112": (77, 124), "ZQ113": (184, 253)}
# 14:00 送审稿的计分元素数，由回执和参考词数反推后与文件核对过。
OLD_SIZES = {"ZQ112": 106, "ZQ113": 234}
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


# ZQ113：A1 算法层只记本单元自己改动的机制，不重复勾选沿用的蒸馏、监督和掩码设置。
G113 = {
    "G4": "更新规则",  # P3 Step 12 --mask global
    "G5": "目标函数/损失；监督信号",  # P4 Step 16–17 标签权重、KD=0
    "G6": "无",  # P5 Step 13–14、23–24 只比训练轮数
    "G7": "更新规则",  # P6 Step 39–42 全局分配接入迭代剪枝
    "G8": "训练数据",  # P7 Step 56–58 --extra-data 并入公开 dev
    "G9": "无",  # P8 Step 13 四轮
    "G10": "无",  # P9 Step 14 八轮
    "G11": "目标函数/损失；监督信号",  # P10 Step 16–17
    "G12": "更新规则",  # P11 Step 18–22 逐步剪枝
    "G13": "无",  # P12 Step 24 剪枝轮数与训练轮数
    "G14": "目标函数/损失；训练数据",  # P13 Step 25–30 分歧样本加权
    "G15": "更新规则",  # P14 Step 36–37 跨种子平均后重剪枝
    "G16": "目标函数/损失",  # P15 Step 31 分歧权重 2→3
    "G17": "目标函数/损失",  # P16 Step 32 标签权重 0.5
    "G18": "无",  # P17 Step 34 batch 256、lr 1e-4
    "G20": "更新规则",  # P19 Step 43–47 按 encoder 层分配
    "G21": "更新规则",  # P20 Step 48–50 --freeze-final-mask
    "G22": "更新规则",  # P21 Step 51–54 --average-final
}
NOTE113 = {
    4: "算法层只记本单元改动的掩码分配规则（更新规则）；蒸馏损失与监督沿用 Step 10 的训练器，不重复标注。",
    5: "算法层只记本单元的损失配比与监督来源变化；掩码和冻结方式沿用 Step 10 的训练器，不另记更新规则。",
    6: "本单元比较的是训练轮数（静态四/八轮、迭代六/八轮），算法层记「无」；蒸馏和逐步剪枝机制分别由 P2、P11 引入。",
    7: "算法层只记本单元的全局分配规则（更新规则）；蒸馏与分歧加权沿用此前单元，不重复标注。",
    8: "算法层只记本单元把公开 dev 并入训练数据（训练数据）；损失、掩码日程和权重平均沿用此前单元。",
    9: "本单元只改训练轮数，算法层记「无」。",
    10: "本单元只改训练轮数，算法层记「无」。",
    11: "算法层只记本单元的损失配比与监督来源变化；掩码和冻结方式沿用 Step 10 的训练器，不另记更新规则。",
    12: "算法层只记本单元的逐步剪枝规则（更新规则）；蒸馏损失与监督沿用 P2。",
    13: "本单元只改剪枝轮数与训练轮数，算法层记「无」。",
    14: "算法层只记本单元的分歧样本加权（损失配比与训练数据的配比权重）；教师监督和掩码日程沿用此前单元，不另记更新规则。",
    15: "算法层只记本单元的跨种子权重平均与重剪枝（更新规则）；蒸馏与分歧加权沿用此前单元，不重复标注。",
    16: "算法层只记本单元的分歧权重变化（损失配比）；其余机制沿用 P13，不重复标注。",
    17: "算法层只记本单元的标签权重变化（损失配比）；其余机制沿用此前单元，不重复标注。",
    18: "本单元只改 batch 与学习率，算法层记「无」。",
    20: "算法层只记本单元的按 encoder 层分配规则（更新规则）；蒸馏与分歧加权沿用此前单元，不重复标注。",
    21: "算法层只记本单元的末段冻结掩码规则（更新规则）；其余机制沿用此前单元，不重复标注。",
    22: "算法层只记本单元的末段权重平均（更新规则）；其余机制沿用此前单元，不重复标注。",
}

# ZQ112：A5 只看单元起点有没有「具体观察 → 方案设计」的因果陈述。
A5_112 = {
    "Q2": "否",
    "R2": "Step 2 的消息只说明先检查基线、评测器和算力，Step 6 只说明 H800 便于比较多种重建方法并启动原基线；"
          "单元起点没有具体观察到的现象，也没有把某个问题连到基线方案的因果陈述。",
    "Q4": "否",
    "R4": "Step 19 只说待重建结果出来后再比较恢复策略，Step 22 只说明正在准备校准蒸馏；"
          "该构想早于 Step 28 的首个有效 OBS 分数，起点没有具体观察导致这一设计的因果陈述。",
}


def changed_addresses(record):
    if record == "ZQ112":
        return set(A5_112)
    return set(G113) | {f"J{row}" for row in NOTE113}


def apply_changes(book, record):
    unit, trace = book.worksheets
    if record == "ZQ112":
        for address, value in A5_112.items():
            unit[address].value = value
    else:
        for address, value in G113.items():
            unit[address].value = value
        for row, note in NOTE113.items():
            cell = unit[f"J{row}"]
            cell.value = f"{cell.value}{note}"


def build(record, paper):
    source = next((BATCH / record / "input").glob("*.xlsm"))
    current = BATCH / "本批四题交付" / f"{paper}.xlsm"
    draft = openpyxl.load_workbook(current)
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
    allowed, seen = changed_addresses(record), set()
    for sheet, old, rows in zip(saved.worksheets, draft.worksheets, [unit_rows, trace_rows]):
        for row, values in rows.items():
            for col, value in values.items():
                address = f"{get_column_letter(col)}{row}"
                assert sheet[address].value == value, (record, sheet.title, address)
                if value != old[address].value:
                    assert address in allowed, ("unexpected change", record, sheet.title, address)
                    seen.add(address)
    assert seen == allowed, ("planned change missing", record, sorted(allowed - seen))
    print(json.dumps({"record": record, "output": str(target)}, ensure_ascii=False))


def option_tokens(book):
    """与 check_workbook.py 相同的 15 列计分元素：(工作表, 单元, 列, 选项)。"""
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


def score(i, u):
    return i / u if u else 0.0


def scenarios(record, removed, added):
    """回执只给交集。按「删掉的词里有几项原本是错的、新加的词里有几项是对的」列出最好和最坏得分。"""
    intersection, union = RECEIPTS[record]
    # 参考词数两轮回执反推一致；新稿词数 = 旧稿词数 - 删除 + 新增。
    old_size = OLD_SIZES[record]
    reference = intersection + union - old_size
    size = old_size - len(removed) + len(added)
    rows = []
    for bad_removals in range(len(removed) + 1):  # 删掉的词里原本在参考答案里的数量
        for good_adds in range(len(added) + 1):
            i = intersection - bad_removals + good_adds
            u = size + reference - i
            rows.append({"bad_removals": bad_removals, "good_adds": good_adds, "I": i, "U": u,
                         "score": score(i, u)})
    best = max(rows, key=lambda r: r["score"])
    worst = min(rows, key=lambda r: r["score"])
    passing = [r for r in rows if 20 * r["I"] > 17 * r["U"]]
    # 每一种「新加的词对了几项」下，最多能容忍几处删错。
    tolerated = {}
    for good_adds in range(len(added) + 1):
        ok = [r["bad_removals"] for r in passing if r["good_adds"] == good_adds]
        tolerated[good_adds] = max(ok) if ok else None
    # 几个具名情形，便于对照。
    named = {}
    if record == "ZQ113":
        for label, bad, good in (
            ("48 处全删对，无全对", 0, len(added)),
            ("48 处全删对，无全错", 0, 0),
            ("删对一半", len(removed) // 2, 0),
            ("48 处全删错", len(removed), 0),
        ):
            i = intersection - bad + good
            named[label] = {"I": i, "U": size + reference - i, "score": f"{score(i, size + reference - i):.2%}"}
    else:
        for good in range(len(removed) + 1):
            # 每处「是→否」改对：删掉的「是」不在参考答案里，新加的「否」在，净 +1；改错则净 -1。
            i = intersection - (len(removed) - good) + good
            named[f"{good} 处改对"] = {"I": i, "U": size + reference - i, "score": f"{score(i, size + reference - i):.2%}"}
    return {
        "old_size": old_size, "new_size": size, "reference": reference,
        "removed": len(removed), "added": len(added),
        "best": best, "worst": worst,
        "max_bad_removals_by_good_adds": tolerated,
        "passing": len(passing) > 0,
        "named": named,
    }


if __name__ == "__main__":
    for record, paper in PAPERS.items():
        build(record, paper)
    for record, paper in PAPERS.items():
        draft = BATCH / "本批四题交付" / f"{paper}.xlsm"
        old = option_tokens(openpyxl.load_workbook(draft))
        new = option_tokens(openpyxl.load_workbook(OUT / f"{paper}.xlsm"))
        removed, added = sorted(old - new), sorted(new - old)
        assert len(old) == OLD_SIZES[record], (record, len(old))
        print(json.dumps({"record": record,
                          "removed": [list(t[1:]) for t in removed],
                          "added": [list(t[1:]) for t in added],
                          "scenarios": scenarios(record, removed, added)}, ensure_ascii=False, indent=1))
