import copy
import json
import math
import re
import unicodedata
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import openpyxl
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[2]
LABELS = json.loads(Path(__file__).with_name("labels.json").read_text(encoding="utf-8"))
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


for record, (units, trace) in LABELS.items():
    source = next((ROOT / record / "input").glob("*.xlsm"))
    original = openpyxl.load_workbook(source, keep_vba=True)
    unit_sheet, trace_sheet = original.worksheets
    paper = unit_sheet["A2"].value
    target = ROOT / record / f"{paper}.xlsm"
    task_root = ROOT / record / "input" / "unpacked" / paper
    trace_data = json.loads((task_root / "trace.jsonl").read_text(encoding="utf-8"))
    steps = {step["step_id"] for step in trace_data["trajectory"]["steps"]}
    assert unit_sheet.max_row == len(units) + 1 and trace_sheet.max_row == 2
    assert set.union(*(set(range(unit_sheet.cell(r, 4).value, unit_sheet.cell(r, 5).value + 1))
                       for r in range(2, unit_sheet.max_row + 1))) == steps

    unit_rows = {r: {1: paper, 2: "ZQ045", **dict(enumerate(values, 6))}
                 for r, values in enumerate(units, 2)}
    trace_rows = {2: {1: paper, 2: "ZQ045", **dict(enumerate(trace, 3))}}
    for rows in (unit_rows, trace_rows):
        for row in rows.values():
            for value in row.values():
                if value:
                    for start, end in re.findall(r"Step (\d+)(?:[–-](\d+))?", value):
                        assert int(start) in steps and (not end or int(end) in steps), value

    with ZipFile(source) as src, ZipFile(target, "w") as dst:
        styles, index = edit_styles(src.read("xl/styles.xml"))
        edits = {"xl/styles.xml": styles}
        for i, (sheet, rows) in enumerate(zip(original.worksheets, [unit_rows, trace_rows]), 1):
            name = f"xl/worksheets/sheet{i}.xml"
            widths = {col: dim.width for col, dim in sheet.column_dimensions.items()}
            edits[name] = edit_sheet(src.read(name), rows, index, widths)
        for item in src.infolist():
            dst.writestr(item, edits[item.filename] if item.filename in edits else src.read(item))

    with ZipFile(source) as src, ZipFile(target) as dst:
        assert dst.testzip() is None
        assert set(src.namelist()) == set(dst.namelist())
        for name in set(src.namelist()) - edits.keys():
            assert src.read(name) == dst.read(name), name

    saved = openpyxl.load_workbook(target, keep_vba=True)
    assert saved.sheetnames == original.sheetnames
    for initial, sheet, rows in zip(original.worksheets, saved.worksheets, [unit_rows, trace_rows]):
        assert initial.data_validations == sheet.data_validations
        assert initial.freeze_panes == sheet.freeze_panes
        for r, values in rows.items():
            for col, value in values.items():
                assert sheet.cell(r, col).value == value, (record, sheet.title, r, col)
        for validation in sheet.data_validations.dataValidation:
            allowed = set(validation.formula1.strip('"').split(","))
            for r, values in rows.items():
                for col, value in values.items():
                    if value is not None and sheet.cell(r, col).coordinate in validation:
                        assert set(value.split("；")) <= allowed, (record, sheet.title, value)
    assert all(saved.worksheets[0].cell(r, col).value == unit_sheet.cell(r, col).value
               for r in unit_rows for col in (3, 4, 5))
    print(f"{record}: {target.name}, {len(units)} units, {len(steps)} steps, VBA and validation preserved")
