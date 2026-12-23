"""Deterministic exact-answer checker used to score solver replies.

LaTeX fractions, roots, powers, multiple values, thousands separators and
units are converted to sympy expressions. Two answers match when their value
sets agree to 40 significant digits.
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
    """s[i] opens a {...} group: return its content and the index after it."""
    depth, j = 0, i
    while True:
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        j += 1
        if depth == 0:
            return s[i + 1:j - 1], j


def _py(s: str) -> str:
    """LaTeX fractions, roots and groups to Python syntax."""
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
    """Split at commas outside brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(s):
        depth += (c in "{([") - (c in "})]")
        if c == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    return parts + [s[start:]]


def values(ans: str | None) -> list | None:
    """An answer as a list of exact sympy values (several for a multiple-value
    answer); None if unreadable."""
    if not ans:
        return None
    s = ans.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\boxed", "")
    for token in ("\\left", "\\right", "\\displaystyle", "\\!", "\\,", "\\;", "\\:", "\\ ", "$"):
        s = s.replace(token, "")
    s = re.sub(r"\\(?:text|mathrm)\{\s*(?:and|or)\s*\}", ",", s)
    s = re.sub(r"\\(?:text|mathrm|textbf|operatorname)\{[^{}]*\}", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\b(?:and|or)\b", ",", s)
    s = re.sub(r"√\s*(\d+|\w|\([^()]*\))", r"sqrt(\1)", s)
    for a, b in (("\\cdot", "*"), ("\\times", "*"), ("×", "*"), ("·", "*"), ("−", "-"),
                 ("\\pi", "pi"), ("±", "\\pm"), ("^", "**")):
        s = s.replace(a, b)
    out = []
    try:
        for part in _split(s.strip().rstrip(".")):
            part = part.rsplit("=", 1)[-1]
            variants = [part]
            while any("\\pm" in v for v in variants):
                variants = [w for v in variants for w in (v.replace("\\pm", "+", 1), v.replace("\\pm", "-", 1))]
            for variant in variants:
                x = parse_expr(_py(variant), transformations=TRANSFORMS)
                if not isinstance(x, sympy.Expr) or x.free_symbols:
                    return None
                out.append(x)
    except Exception:
        return None
    return out or None


def _same(x, y) -> bool:
    try:
        return bool(abs(sympy.N(x - y, 60)) <= sympy.Float("1e-40", 60) * (1 + abs(sympy.N(y, 60))))
    except TypeError:
        return False


def correct(pred: str, gold: str) -> bool:
    """True when predicted and gold value sets agree."""
    p, g = values(pred), values(gold)
    if not p or not g or len(p) != len(g):
        return False
    left = list(p)
    for y in g:
        k = next((i for i, x in enumerate(left) if _same(x, y)), None)
        if k is None:
            return False
        left.pop(k)
    return True


def boxes(text: str) -> list[str]:
    """The contents of every \\boxed{...} in the text, in order."""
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
    """The last line of the thinking, or the last $...$ formula on it."""
    lines = [s for s in reasoning.splitlines() if s.strip()]
    maths = re.findall(r"\$([^$]+)\$", lines[-1]) if lines else []
    return maths[-1] if maths else (lines[-1] if lines else "")


def grade(record: dict, gold: str) -> bool:
    """Score one reply against its answer key.

    The final boxed answer must match. When the model boxed each value of a
    multiple-value answer separately, the last boxes are joined. A run with no
    box still counts when it ended its thinking and the thinking's final line
    states the right answer.
    """
    b = boxes(record["content"])
    if not b:
        return bool(record["content"]) and correct(conclusion(record["reasoning"]), gold)
    pred, n = b[-1], len(values(gold) or [])
    if len(values(pred) or []) < n:
        pred = ", ".join(b[-n:])
    return correct(pred, gold)
