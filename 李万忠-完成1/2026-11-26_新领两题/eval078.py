"""P078（ZQ136）同题历史回执约束分析，只读。

孔东账号（ZQ076）在 P078 上有三份可绑定的已出分版本，反推的参考词数都是 103：
  S1 首审稿  旧交付归档/孔东-完成/试标交付/P078.xlsm   98 项  84/117（71.79%）
  S3 返修复核稿  孔东-完成1/返修复核稿/P078.xlsm        108 项  73/138（52.90%）
  S4 再次复核稿  孔东-完成1/再次复核稿/P078.xlsm        103 项  75/131（57.25%）
另有 83/118 一条复检，反推送审项数也是 98，缺可绑定的文件。按「同一文件、参考答案改过一项」处理时记作假设 B。

用法（在工作区根目录）：
  python 李万忠-完成1/2026-11-26_新领两题/eval078.py regions [--rcpt-s1 83]
  python 李万忠-完成1/2026-11-26_新领两题/eval078.py eval <工作簿.xlsm> [...] [--rcpt-s1 83]
  python 李万忠-完成1/2026-11-26_新领两题/eval078.py both <工作簿.xlsm> [...]

输出是计数的上下界：把历史三稿的选项按「出现在哪几稿」分成 7 个区域，枚举与三份回执相容的各区域命中数，
再看待评稿在「已知选项」里最多、最少能对多少项。没见过的选项按 0 项命中算最坏，按最多 20 项算最好。
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]  # 工作区根目录
FILES = {
    "S1": "旧交付归档/孔东-完成/试标交付/P078.xlsm",
    "S3": "孔东-完成1/返修复核稿/P078.xlsm",
    "S4": "孔东-完成1/再次复核稿/P078.xlsm",
}
NAMES = ("S1", "S3", "S4")
NR = 103  # 参考词数：三份回执各自反推一致
UNIT_COLS, TRACE_COLS = "GHIKMOQSU", "CEGHJM"


def tokens(path):
    book = load_workbook(path)
    unit, trace = book.worksheets
    result = set()
    for sheet in (unit, trace):
        for r in range(2, sheet.max_row + 1):
            name = sheet[f"C{r}"].value if sheet is unit else "Trace"
            if name is None:
                continue
            for col in UNIT_COLS if sheet is unit else TRACE_COLS:
                v = sheet[f"{col}{r}"].value
                if v is not None:
                    for t in str(v).split("；"):
                        if t.strip():
                            result.add((name, col, t.strip()))
    return result


def order(t):
    return (0 if t[0] == "Trace" else 1, int(t[0][1:]) if t[0] != "Trace" else 0, t[1], t[2])


S = {k: tokens(ROOT / v) for k, v in FILES.items()}
U = set().union(*S.values())
REGIONS = {}
for t in U:
    REGIONS.setdefault(tuple(k for k in NAMES if t in S[k]), set()).add(t)
KEYS = sorted(REGIONS, key=lambda k: (len(k), k))


def solutions(rcpt):
    return [v for v in itertools.product(*[range(len(REGIONS[k]) + 1) for k in KEYS])
            if sum(v) <= NR and all(sum(n for k, n in zip(KEYS, v) if name in k) == rcpt[name]
                                    for name in NAMES)]


def bounds(C, sols):
    best, worst = -1, 10 ** 9
    for v in sols:
        never = NR - sum(v)
        lo = hi = 0
        for key, n in zip(KEYS, v):
            k = len(C & REGIONS[key])
            lo += max(0, k + n - len(REGIONS[key]))
            hi += min(k, n)
        hi += min(len(C - U), never)
        best, worst = max(best, hi), min(worst, lo)
    pct = lambda i: i / (len(C) + NR - i)
    return {"size": len(C), "I_worst": worst, "I_best": best,
            "worst": f"{worst}/{len(C) + NR - worst} ({pct(worst):.2%})",
            "best_case": f"{best}/{len(C) + NR - best} ({pct(best):.2%})"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["regions", "eval", "both"])
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--rcpt-s1", type=int, default=84, help="S1 的回执交集：84（首审，默认）或 83（复检）")
    a = ap.parse_args()
    rcpt = {"S1": a.rcpt_s1, "S3": 73, "S4": 75}
    sols = solutions(rcpt)
    if a.cmd in ("regions", "both"):
        print("假设", rcpt, "相容的计数解", len(sols),
              "参考答案里从未出现过的项", min(NR - sum(v) for v in sols), "-", max(NR - sum(v) for v in sols))
        for key in KEYS:
            i = KEYS.index(key)
            lo, hi = min(v[i] for v in sols), max(v[i] for v in sols)
            print(f"区域 {key} 共 {len(REGIONS[key])} 项，在参考答案里 {lo}-{hi} 项")
            if a.cmd == "regions":
                for t in sorted(REGIONS[key], key=order):
                    print("    ", t)
    if a.cmd in ("eval", "both"):
        for p in a.paths:
            C = tokens(p)
            print(json.dumps({"file": str(p), "rcpt": rcpt, **bounds(C, sols), "in_union": len(C & U),
                              "outside_union": sorted(C - U, key=order),
                              "vs_S1": {"removed": sorted(S["S1"] - C, key=order),
                                        "added": sorted(C - S["S1"], key=order)}},
                             ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
