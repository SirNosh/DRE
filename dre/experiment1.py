"""Experiment 1: rank settings using Qwen's output probabilities.

For each kind of math, 12 yes/no wordings ask whether the setting is linked to
that kind. The score is the mean of log p(Yes) - log p(No). Strong association
is the maximum score and weak association the minimum. Familiarity is scored
with 24 yes/no wordings (18 familiarity and 6 reversed obscurity wordings),
each standardised over the 404 settings, then averaged; the minimum is the
least familiar setting.
"""
from __future__ import annotations

import numpy as np

from .common import OUT, load_problems, load_settings, read_jsonl, write_json

# 12 link-strength wordings from the reported output-probability protocol.
YESNO = [
    "Is {kind} commonly used in {setting}? Answer with Yes or No only.",
    "Would a problem set in {setting} naturally involve {kind}? Answer with Yes or No only.",
    "Do {setting} and {kind} have much to do with each other? Answer with Yes or No only.",
    "Does {setting} involve a lot of {kind}? Answer with Yes or No only.",
    "Is {kind} an important part of {setting}? Answer with Yes or No only.",
    "Is there much {kind} in {setting}? Answer with Yes or No only.",
    "Are {kind} word problems often set in {setting}? Answer with Yes or No only.",
    "Have you seen many {kind} problems about {setting}? Answer with Yes or No only.",
    "Is {setting} a common theme for {kind} exercises in textbooks? Answer with Yes or No only.",
    "Do math competitions or textbooks often have {kind} problems involving {setting}? Answer with Yes or No only.",
    "Is it common to find {kind} problems set in {setting}? Answer with Yes or No only.",
    "Would a {kind} problem set in {setting} be a familiar sight in math books? Answer with Yes or No only.",
]

# 18 familiarity wordings, plus 6 obscurity wordings whose sign is reversed.
FAMILIAR = [
    "Is {setting} a topic that is written about a lot? Answer with Yes or No only.",
    "Do many people know about {setting}? Answer with Yes or No only.",
    "Would an average adult know what {setting} is? Answer with Yes or No only.",
    "Is {setting} a common topic on the internet? Answer with Yes or No only.",
    "Are there many books, articles and posts about {setting}? Answer with Yes or No only.",
    "Is {setting} widely known? Answer with Yes or No only.",
    "Is {setting} something many people talk about? Answer with Yes or No only.",
    "Are there many news articles about {setting}? Answer with Yes or No only.",
    "Is there a lot of information available about {setting}? Answer with Yes or No only.",
    "Is {setting} a familiar topic to most people? Answer with Yes or No only.",
    "Is {setting} a popular subject? Answer with Yes or No only.",
    "Is {setting} often featured in magazines, blogs or forums? Answer with Yes or No only.",
    "Is {setting} mentioned often in news, books or websites? Answer with Yes or No only.",
    "Is there a large body of writing on {setting}? Answer with Yes or No only.",
    "Is {setting} a mainstream topic? Answer with Yes or No only.",
    "Do many websites discuss {setting}? Answer with Yes or No only.",
    "Does {setting} have a large online community? Answer with Yes or No only.",
    "Is {setting} well documented? Answer with Yes or No only.",
]

FAMILIAR_REV = [
    "Is {setting} an obscure topic? Answer with Yes or No only.",
    "Is {setting} a niche subject that few people write about? Answer with Yes or No only.",
    "Would most people have never heard of {setting}? Answer with Yes or No only.",
    "Is it hard to find information about {setting}? Answer with Yes or No only.",
    "Is {setting} rarely discussed? Answer with Yes or No only.",
    "Is {setting} a little-known topic? Answer with Yes or No only.",
]


def yes_minus_no(model, contents: list[str]) -> np.ndarray:
    """log p("Yes") - log p("No") at the first answer token, thinking off."""
    sequences = [model.chat_ids(content, enable_thinking=False) for content in contents]
    hidden = model.last_hidden(sequences)
    yes = model.encode("Yes")[0]
    no = model.encode("No")[0]
    logprobs = model.logprobs_at(hidden, [yes, no])
    return (logprobs[:, 0] - logprobs[:, 1]).numpy()


def link_scores(model, settings: dict[int, str], kinds: list[str]) -> dict[str, dict[int, float]]:
    sids = sorted(settings)
    out = {}
    for kind in kinds:
        contents = [w.format(kind=kind, setting=settings[sid]) for w in YESNO for sid in sids]
        values = yes_minus_no(model, contents).reshape(len(YESNO), len(sids)).mean(0)
        out[kind] = {sid: float(value) for sid, value in zip(sids, values)}
    return out


def familiarity_scores(model, settings: dict[int, str]) -> dict[int, float]:
    sids = sorted(settings)
    wordings = FAMILIAR + FAMILIAR_REV
    contents = [w.format(setting=settings[sid]) for w in wordings for sid in sids]
    values = yes_minus_no(model, contents).reshape(len(wordings), len(sids))
    values[len(FAMILIAR):] *= -1  # log p(No) - log p(Yes) for obscurity wordings
    values = (values - values.mean(1, keepdims=True)) / values.std(1, keepdims=True)
    return {sid: float(value) for sid, value in zip(sids, values.mean(0))}


def run() -> dict:
    from .model import QwenModel

    settings = load_settings()
    problems = load_problems()
    logic = {r["problem_idx"]: r for r in read_jsonl(OUT / "logic.jsonl")}
    kinds = sorted({logic[p["problem_idx"]]["kind"].strip().lower() for p in problems})
    model = QwenModel()

    association = link_scores(model, settings, kinds)
    familiarity = familiarity_scores(model, settings)

    picks = {}
    for problem in problems:
        index = problem["problem_idx"]
        kind = logic[index]["kind"].strip().lower()
        scores = association[kind]
        sids = sorted(settings)
        picks[str(index)] = {
            "strong": max(sids, key=lambda sid: scores[sid]),
            "weak": min(sids, key=lambda sid: scores[sid]),
            "low_familiarity": min(sids, key=lambda sid: familiarity[sid]),
        }

    result = {"association": association, "familiarity": familiarity, "picks": picks}
    write_json(OUT / "exp1.json", result, indent=1)
    for kind in kinds:
        scores = association[kind]
        top = max(scores, key=lambda sid: scores[sid])
        bottom = min(scores, key=lambda sid: scores[sid])
        print(f"{kind}: strong {settings[top]!r}; weak {settings[bottom]!r}")
    low = min(familiarity, key=lambda sid: familiarity[sid])
    print(f"least familiar: {settings[low]!r}")
    return result
