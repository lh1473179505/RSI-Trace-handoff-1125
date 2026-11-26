"""Read-only RSI-Trace template validation and historical I/U reconciliation."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

from openpyxl import load_workbook


UNIT_COLUMNS = ("G", "H", "I", "K", "M", "O", "Q", "S", "U")
TRACE_COLUMNS = ("C", "E", "G", "H", "J", "M")
EDITED_MEMBERS = {"xl/styles.xml", "xl/worksheets/sheet1.xml", "xl/worksheets/sheet2.xml"}
STEP_REFERENCES = re.compile(
    r"\bStep\s+(\d+(?:(?:\s*[-–—~～、/至]\s*|\s+and\s+|\s+与\s+)(?:Step\s+)?\d+)*)",
    re.IGNORECASE,
)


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


def trace_ids(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as package:
            members = [n for n in package.namelist() if n.rsplit("/", 1)[-1] == "trace.jsonl"]
            if len(members) != 1:
                raise ValueError(f"{path}: expected exactly one trace.jsonl")
            raw = package.read(members[0]).decode("utf-8-sig")
    else:
        raw = path.read_text(encoding="utf-8-sig")
    data = json.loads(raw)
    return {step["step_id"] for step in data["trajectory"]["steps"]}


def validate_candidate(path, template_path, paper, annotator, steps):
    with ZipFile(path) as actual, ZipFile(template_path) as template:
        assert actual.testzip() is None, "Candidate ZIP has a damaged member"
        assert set(template.namelist()) == set(actual.namelist()), "ZIP member names changed"
        assert "xl/vbaProject.bin" in actual.namelist(), "VBA project missing"
        for member in set(template.namelist()) - EDITED_MEMBERS:
            assert template.read(member) == actual.read(member), f"ZIP member changed: {member}"

    baseline = load_workbook(template_path)
    book = load_workbook(path)
    assert book.sheetnames == baseline.sheetnames and len(book.worksheets) == 2
    unit, trace = book.worksheets
    assert trace.max_row == 2 and unit.max_row == baseline.worksheets[0].max_row
    covered = set()
    for index, (sheet, source) in enumerate(zip(book.worksheets, baseline.worksheets)):
        assert list(sheet.values)[0] == list(source.values)[0], sheet.title
        assert sheet.freeze_panes == source.freeze_panes, sheet.title
        assert sheet.data_validations == source.data_validations, sheet.title
        columns = UNIT_COLUMNS if index == 0 else TRACE_COLUMNS
        multi = {"G", "H", "I", "S"} if index == 0 else {"E", "G"}
        note_columns = "FJLNPRTV" if index == 0 else "DFIKLNO"
        for row in range(2, sheet.max_row + 1):
            assert (sheet[f"A{row}"].value, sheet[f"B{row}"].value) == (paper, annotator), (sheet.title, row)
            blanks = set()
            if index == 0:
                bounds = tuple(sheet[f"{c}{row}"].value for c in "CDE")
                assert bounds == tuple(source[f"{c}{row}"].value for c in "CDE"), bounds
                name, start, end = bounds
                assert name == f"P{row - 1}" and start <= end, bounds
                covered.update(range(start, end + 1))
                if row == 2:
                    blanks.add("M")
                    assert sheet["N2"].value == "首单元"
                if sheet[f"S{row}"].value == "无":
                    blanks.add("U")
                    assert sheet[f"T{row}"].value is None
            for column in columns:
                cell = sheet[f"{column}{row}"]
                if column in blanks:
                    assert cell.value is None, cell.coordinate
                    continue
                assert isinstance(cell.value, str) and cell.value, cell.coordinate
                options = cell.value.split("；")
                assert len(set(options)) == len(options), cell.coordinate
                assert column in multi or len(options) == 1, cell.coordinate
                assert "无" not in options or len(options) == 1, cell.coordinate
                if index == 1 and column == "G":
                    valid = {f"P{i}" for i in range(1, unit.max_row)}
                    assert set(options) <= valid or options == ["无对应单元"], cell.coordinate
                    continue
                rules = [v for v in sheet.data_validations.dataValidation if cell.coordinate in v]
                assert len(rules) == 1, cell.coordinate
                formula = rules[0].formula1
                assert formula.startswith('"') and formula.endswith('"'), cell.coordinate
                assert set(options) <= set(formula[1:-1].split(",")), (cell.coordinate, options)
            for column in note_columns:
                note = sheet[f"{column}{row}"].value or ""
                for group in STEP_REFERENCES.findall(note):
                    assert set(map(int, re.findall(r"\d+", group))) <= steps, (sheet.title, row, column, group)
    assert covered == steps, "Official unit ranges do not cover exactly the trace Step IDs"
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("trace", type=Path, help="Official task ZIP or trace.jsonl")
    parser.add_argument("--paper", required=True)
    parser.add_argument("--annotator", required=True)
    parser.add_argument("--old", type=Path)
    parser.add_argument("--receipt", nargs=2, type=int, metavar=("I", "U"))
    args = parser.parse_args()
    if args.receipt and not args.old:
        parser.error("--receipt requires --old for the actual scored version")

    steps = trace_ids(args.trace)
    book = validate_candidate(args.candidate, args.template, args.paper, args.annotator, steps)
    options = option_tokens(book)
    result = {
        "candidate": str(args.candidate),
        "sha256": hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
        "units": book.worksheets[0].max_row - 1,
        "steps": len(steps),
        "options": len(options),
    }
    if args.old:
        old = option_tokens(load_workbook(args.old))
        removed, added = len(old - options), len(options - old)
        result.update(old_options=len(old), removed=removed, added=added)
        if args.receipt:
            intersection, union = args.receipt
            if not 0 <= intersection <= len(old) <= union or union == 0:
                parser.error("receipt counts do not match the old option count")
            reference = intersection + union - len(old)
            fp, fn = len(old) - intersection, union - len(old)
            lower_distance = abs(removed - fp) + abs(added - fn)
            size = len(options) + reference
            result.update(
                old_intersection=intersection,
                old_union=union,
                inferred_reference_options=reference,
                old_fp=fp,
                old_fn=fn,
                candidate_jaccard_upper_bound=(size - lower_distance) / (size + lower_distance),
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
