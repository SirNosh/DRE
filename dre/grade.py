"""Deterministic exact-answer checker.

Converts LaTeX fractions, roots, powers, units and multiple values to sympy
expressions and compares answer sets to 40 significant digits.
"""
from __future__ import annotations

import re

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)


def _group(s: str, i: int) -> tuple[str, int]:
    """Return the contents of the {...} group starting at s[i] and the end index."""
    depth, j = 0, i
    while True:
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        j += 1
        if depth == 0:
            return s[i + 1:j - 1], j


def _py(s: str) -> str:
    """Convert LaTeX fractions, roots and groups to Python syntax."""
    out, i = [], 0
    while i < len(s):
        if s.startswith("\\frac", i):
            a, i = _group(s, i + 5)
            b, i = _group(s, i)
            out.append(f"(({_py(a)})/({_py(b)}))")
        elif s.startswith("\\sqrt", i):
            i, n = i + 5, None
            if s[i] == "[":
                k = s.index("]", i)
                n, i = s[i + 1:k], k + 1
            a, i = _group(s, i) if s[i] == "{" else (s[i], i + 1)
            out.append(f"sqrt({_py(a)})" if n is None else f"(({_py(a)})**(1/({_py(n)})))")
        else:
            out.append({"{": "(", "}": ")"}.get(s[i], s[i]))
            i += 1
    return "".join(out)


def _split(s: str) -> list[str]:
    """Split on commas outside brackets."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(s):
        depth += (char in "{([") - (char in "})]")
        if char == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    return parts + [s[start:]]


def values(answer: str | None) -> list | None:
    """Parse an answer as a list of sympy values; None if unreadable."""
    if not answer:
        return None
    s = answer.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\boxed", "")
    for token in ("\\left", "\\right", "\\displaystyle", "\\!", "\\,", "\\;", "\\:", "\\ ", "$"):
        s = s.replace(token, "")
    s = re.sub(r"\\(?:text|mathrm)\{\s*(?:and|or)\s*\}", ",", s)
    s = re.sub(r"\\(?:text|mathrm|textbf|operatorname)\{[^{}]*\}", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\b(?:and|or)\b", ",", s)
    s = re.sub(r"√\s*(\d+|\w|\([^()]*\))", r"sqrt(\1)", s)
    for old, new in (("\\cdot", "*"), ("\\times", "*"), ("×", "*"), ("·", "*"), ("−", "-"),
                     ("\\pi", "pi"), ("±", "\\pm"), ("^", "**")):
        s = s.replace(old, new)
    out = []
    try:
        for part in _split(s.strip().rstrip(".")):
            part = part.rsplit("=", 1)[-1]
            variants = [part]
            while any("\\pm" in v for v in variants):
                variants = [w for v in variants for w in (v.replace("\\pm", "+", 1), v.replace("\\pm", "-", 1))]
            for variant in variants:
                value = parse_expr(_py(variant), transformations=TRANSFORMS)
                if not isinstance(value, sympy.Expr) or value.free_symbols:
                    return None
                out.append(value)
    except Exception:
        return None
    return out or None


def _same(x, y) -> bool:
    try:
        return bool(abs(sympy.N(x - y, 60)) <= sympy.Float("1e-40", 60) * (1 + abs(sympy.N(y, 60))))
    except TypeError:
        return False


def correct(prediction: str, gold: str) -> bool:
    """True when predicted and gold value sets agree."""
    pred, gold_values = values(prediction), values(gold)
    if not pred or not gold_values or len(pred) != len(gold_values):
        return False
    left = list(pred)
    for target in gold_values:
        index = next((i for i, value in enumerate(left) if _same(value, target)), None)
        if index is None:
            return False
        left.pop(index)
    return True


def boxes(text: str) -> list[str]:
    """Contents of every \\boxed{...}, in order."""
    out, i = [], text.find("\\boxed{")
    while i >= 0:
        try:
            body, j = _group(text, i + 6)
        except IndexError:
            break
        out.append(body)
        i = text.find("\\boxed{", j)
    return out


def conclusion(reasoning: str) -> str:
    """The last line of the thinking, or its last $...$ formula."""
    lines = [line for line in reasoning.splitlines() if line.strip()]
    formulas = re.findall(r"\$([^$]+)\$", lines[-1]) if lines else []
    return formulas[-1] if formulas else (lines[-1] if lines else "")


def grade(record: dict, gold: str) -> bool:
    """Score a solver reply against its answer key."""
    boxed = boxes(record["content"])
    if not boxed:
        return bool(record["content"]) and correct(conclusion(record["reasoning"]), gold)
    predicted = boxed[-1]
    count = len(values(gold) or [])
    if len(values(predicted) or []) < count:
        predicted = ", ".join(boxed[-count:])
    return correct(predicted, gold)
