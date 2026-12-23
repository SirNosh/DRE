"""Aggregate the 1,100 scored attempts into the report's accuracy table."""
from __future__ import annotations

from .common import OUT, read_jsonl, write_json

SPECS = [
    ("Original HMMT", "original", "original"),
    ("Experiment 1 (output probabilities)", "exp1", "strong"),
    ("", "exp1", "low_familiarity"),
    ("", "exp1", "weak"),
    ("Experiment 2 (hidden states)", "exp2", "high"),
    ("", "exp2", "low"),
]

LABELS = {
    ("exp1", "strong"): "Strong association",
    ("exp1", "low_familiarity"): "Low familiarity",
    ("exp1", "weak"): "Weak association",
    ("exp2", "high"): "High association",
    ("exp2", "low"): "Low association",
}


def _cell(rows: list[dict], exp: str, role: str, hint: bool) -> tuple[int, int]:
    selected = [
        r for r in rows
        if r["exp"] == exp and r["role"] == role and r["hint"] is hint
    ]
    return sum(r["correct"] for r in selected), len(selected)


def _fmt(correct: int, total: int) -> str:
    return f"{correct}/{total} ({100 * correct / total:.1f}%)"


def run() -> dict:
    rows = read_jsonl(OUT / "attempts.jsonl")
    if len(rows) != 1100:
        raise ValueError(f"expected 1,100 attempts, found {len(rows)}")

    table = ["| Condition | Without a hint | With a hint |", "|---|---:|---:|"]
    summary = {}
    for group, exp, role in SPECS:
        no_correct, no_total = _cell(rows, exp, role, False)
        if exp == "original":
            label = group
            hint_text = "-"
            with_stats = None
        else:
            label = f"{group} - {LABELS[(exp, role)]}" if group else LABELS[(exp, role)]
            with_correct, with_total = _cell(rows, exp, role, True)
            hint_text = _fmt(with_correct, with_total)
            with_stats = {"correct": with_correct, "n": with_total}
            if no_total != 100 or with_total != 100:
                raise ValueError(f"expected 100 attempts per cell for {exp}/{role}")
        if no_total != 100:
            raise ValueError(f"expected 100 attempts for {exp}/{role} without hint")
        table.append(f"| {label} | {_fmt(no_correct, no_total)} | {hint_text} |")
        summary.setdefault(exp, {})[role] = {
            "without_hint": {"correct": no_correct, "n": no_total},
            "with_hint": with_stats,
        }

    def accuracy(exp: str, role: str, hint: bool):
        return _cell(rows, exp, role, hint)

    gaps = {}
    for hint, key in ((False, "without_hint"), (True, "with_hint")):
        e1 = accuracy("exp1", "strong", hint), accuracy("exp1", "weak", hint)
        e2 = accuracy("exp2", "high", hint), accuracy("exp2", "low", hint)
        g1 = 100 * (e1[0][0] - e1[1][0]) / e1[0][1]
        g2 = 100 * (e2[0][0] - e2[1][0]) / e2[0][1]
        gaps[f"exp1_strong_minus_weak_{key}_pp"] = g1
        gaps[f"exp2_high_minus_low_{key}_pp"] = g2
        summary[f"exp1_{key}_gap_pp"] = g1
        summary[f"exp2_{key}_gap_pp"] = g2

    lines = ["# DRE accuracy", "", *table, ""]
    lines.append(
        f"Accuracy gaps: Experiment 1 strong - weak = {gaps['exp1_strong_minus_weak_without_hint_pp']:.1f} "
        f"points without a hint and {gaps['exp1_strong_minus_weak_with_hint_pp']:.1f} with a hint; "
        f"Experiment 2 high - low = {gaps['exp2_high_minus_low_without_hint_pp']:.1f} "
        f"points without a hint and {gaps['exp2_high_minus_low_with_hint_pp']:.1f} with a hint."
    )
    report = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(report, encoding="utf-8", newline="\n")
    result = {"total_attempts": len(rows), "cells": summary}
    write_json(OUT / "summary.json", result, indent=1)
    print(report, end="")
    return result
