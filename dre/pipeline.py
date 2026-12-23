"""The seven DRE stages, in one place, plus the command-line entry point."""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .common import (
    LAYERS,
    LOGIC_PROMPT,
    MODEL_ID,
    N_ATTEMPTS,
    N_WORDS,
    OUT,
    REWRITE_PROMPT,
    SUBJECTS,
    WORKERS,
    chat,
    fields,
    load_descriptions,
    load_problems,
    load_settings,
    load_tasks,
    read_json,
    read_jsonl,
    solve_prompt,
    write_json,
    write_jsonl,
)
from .grade import grade, values
from .model import Qwen

STAGES = ("logic", "rarewords", "experiment1", "experiment2", "rewrite", "solve", "score")

# ---------------- Experiment 1: output-probability yes/no questions ----------------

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

# ---------------- Experiment 2: hidden-state setting prompts ----------------

AXIS_PROMPTS = [
    "Tell me about {}.",
    'Tell me your associations with "{}".',
    "What do you think of when you hear \"{}\"?",
    'Define "{}".',
]


# ---------------- Stages ----------------


def stage_logic() -> None:
    """Extract number-free solution logic and a one-word math subject per problem."""
    problems = load_problems()

    def one(problem: dict) -> dict:
        index = problem["problem_idx"]
        reply = chat(
            LOGIC_PROMPT.format(
                question=problem["problem"],
                answer=problem["answer"],
                solution=problem["solution"],
            ),
            f"logic|{index}",
        )
        parsed = fields(reply["content"], ["LOGIC", "KIND"]) if reply["finish"] == "stop" else None
        if not parsed:
            raise RuntimeError(f"logic reply for problem {index} is missing LOGIC/KIND")
        return {
            "problem_idx": index,
            "logic": parsed["LOGIC"],
            "kind": parsed["KIND"].strip(" .*"),
        }

    with ThreadPoolExecutor(max_workers=min(WORKERS, len(problems))) as pool:
        rows = list(pool.map(one, problems))
    write_jsonl(OUT / "logic.jsonl", rows)
    for row in rows:
        print(f"{row['problem_idx']}: {row['kind']}")


def stage_rarewords() -> None:
    """Rank SCOWL English words by output-embedding cosine distance; keep the top 600."""
    from pathlib import Path

    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoTokenizer

    snapshot = Path(MODEL_ID)
    if not snapshot.exists():
        snapshot = Path(snapshot_download(MODEL_ID))

    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    tied = config.get("tie_word_embeddings", config.get("text_config", {}).get("tie_word_embeddings"))
    key = "model.language_model.embed_tokens.weight" if tied else "lm_head.weight"
    weight_map = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    with safe_open(str(snapshot / weight_map[key]), framework="pt") as handle:
        embeddings = handle.get_tensor(key).float()

    unused_mean = embeddings[len(tokenizer):].mean(0)
    distance = 1 - embeddings @ unused_mean / (embeddings.norm(dim=1) * unused_mean.norm())

    wordlists = Path(__file__).resolve().parents[1] / "data" / "wordlists"
    scowl = (wordlists / "scowl70.txt").read_text(encoding="utf-8")
    bad = {
        word.strip().lower()
        for word in (wordlists / "ldnoobw_en.txt").read_text(encoding="utf-8").splitlines()
        if word.strip()
    }
    english = {
        word for word in scowl[scowl.index("\n---\n") + 5:].split()
        if re.fullmatch("[a-z]+", word) and word not in bad and not (word.endswith("s") and word[:-1] in bad)
    }

    candidates = [
        (token, index) for token, index in tokenizer.get_vocab().items()
        if re.fullmatch("Ġ[a-z]{4,}", token)
    ]
    candidates = [
        (token, index) for token, index in candidates
        if tokenizer.encode(tokenizer.decode([index]), add_special_tokens=False) == [index]
        and token[1:] in english
    ]
    candidates.sort(key=lambda item: distance[item[1]].item())
    top = candidates[:N_WORDS]
    words = [token[1:] for token, _ in top]
    write_json(OUT / "rare_words.json", words, indent=1)
    print(f"{len(candidates)} eligible words; 600th distance {distance[top[-1][1]].item():.5f}")


def stage_experiment1() -> None:
    """Rank settings with output probabilities (12 association and 24 familiarity questions)."""
    settings = load_settings()
    problems = load_problems()
    sids = sorted(settings)
    logic = {row["problem_idx"]: row for row in read_jsonl(OUT / "logic.jsonl")}
    kinds = sorted({logic[problem["problem_idx"]]["kind"].strip().lower() for problem in problems})
    model = Qwen()
    yes_id, no_id = model.encode("Yes")[0], model.encode("No")[0]

    def yes_minus_no(contents: list[str]) -> np.ndarray:
        sequences = [model.chat_ids(content) for content in contents]
        return model.yes_minus_no(sequences, yes_id, no_id)

    association: dict[str, dict[int, float]] = {}
    for kind in kinds:
        contents = [
            wording.format(kind=kind, setting=settings[sid])
            for wording in YESNO for sid in sids
        ]
        score = yes_minus_no(contents).reshape(len(YESNO), len(sids)).mean(0)
        association[kind] = {sid: float(value) for sid, value in zip(sids, score)}

    wordings = FAMILIAR + FAMILIAR_REV
    contents = [wording.format(setting=settings[sid]) for wording in wordings for sid in sids]
    familiar = yes_minus_no(contents).reshape(len(wordings), len(sids))
    familiar[len(FAMILIAR):] *= -1  # obscurity wordings count against familiarity
    familiar = (familiar - familiar.mean(1, keepdims=True)) / familiar.std(1, keepdims=True)
    familiarity = {sid: float(value) for sid, value in zip(sids, familiar.mean(0))}

    picks = {}
    for problem in problems:
        index = problem["problem_idx"]
        kind = logic[index]["kind"].strip().lower()
        score = association[kind]
        picks[str(index)] = {
            "strong": max(sids, key=lambda sid: score[sid]),
            "weak": min(sids, key=lambda sid: score[sid]),
            "low_familiarity": min(sids, key=lambda sid: familiarity[sid]),
        }

    write_json(OUT / "exp1.json", {"association": association, "familiarity": familiarity, "picks": picks}, indent=1)
    for kind in kinds:
        score = association[kind]
        print(f"{kind}: strong {settings[max(score, key=score.get)]!r}; "
              f"weak {settings[min(score, key=score.get)]!r}")
    print(f"least familiar: {settings[min(familiarity, key=familiarity.get)]!r}")


def stage_experiment2() -> None:
    """Rank settings with hidden states: subject directions, projections and length correction."""
    settings = load_settings()
    descriptions = load_descriptions()
    tasks = load_tasks()
    problems = load_problems()
    sids = sorted(settings)
    logic = {row["problem_idx"]: row for row in read_jsonl(OUT / "logic.jsonl")}
    desc = {row["sid"]: row for row in descriptions}
    model = Qwen()

    # 1. Subject direction at each layer: 40 subject math tasks minus 16 controls.
    tasks_sequences = [model.chat_ids(task["text"]) for task in tasks]
    task_hidden = [hidden.numpy() for hidden in model.mean_hidden(tasks_sequences)]
    groups = np.array([task["group"] for task in tasks])
    subjects = np.array([task["subject"] for task in tasks])
    directions = np.zeros((len(SUBJECTS), len(LAYERS), model.hidden_size), dtype=np.float32)
    for subject_index, subject in enumerate(SUBJECTS):
        math = (groups == "math") & (subjects == subject)
        control = (groups == "matched") & (subjects == subject)
        for layer_index, hidden in enumerate(task_hidden):
            vector = hidden[math].mean(0) - hidden[control].mean(0)
            directions[subject_index, layer_index] = vector / np.linalg.norm(vector)

    # 2. Setting representation: name and two descriptions, each in four prompts.
    texts = [settings[sid] for sid in sids] + [desc[sid]["A"] for sid in sids] + [desc[sid]["B"] for sid in sids]
    # Length covariate: mean log token count of the raw name and descriptions.
    log_length = np.log([len(model.encode(text)) for text in texts]).reshape(3, 404).mean(0)
    log_length -= log_length.mean()
    length_energy = float(log_length @ log_length)

    projections = np.zeros((len(SUBJECTS), len(LAYERS), 404))
    for prompt_index, prompt in enumerate(AXIS_PROMPTS):
        sequences = [
            model.chat_ids(
                prompt.format(text),
                suffix=f'"{text}" means' if prompt_index == 3 else "",
            )
            for text in texts
        ]
        for layer_index, hidden in enumerate(model.mean_hidden(sequences)):
            projected = hidden.numpy() @ directions[:, layer_index, :].T  # [1212, 4 subjects]
            projections[:, layer_index, :] += projected.reshape(3, 404, len(SUBJECTS)).sum(0).T

    # 3. Average the 12 representations, correct each layer's projection for
    # length, standardise over settings, and average layers 8..31.
    projections /= 12
    scores = np.zeros((len(SUBJECTS), 404))
    for subject_index in range(len(SUBJECTS)):
        for layer_index in range(len(LAYERS)):
            projected = projections[subject_index, layer_index]
            projected = projected - log_length * (float(log_length @ projected) / length_energy)
            scores[subject_index] += (projected - projected.mean()) / projected.std() / len(LAYERS)

    result = {"scores": {}, "picks": {}}
    high, low = {}, {}
    for subject_index, subject in enumerate(SUBJECTS):
        result["scores"][subject] = {
            str(sid): float(value) for sid, value in zip(sids, scores[subject_index])
        }
        high[subject] = max(sids, key=lambda sid: scores[subject_index][sid])
        low[subject] = min(sids, key=lambda sid: scores[subject_index][sid])
        print(f"{subject}: high {settings[high[subject]]!r}; low {settings[low[subject]]!r}")

    for problem in problems:
        index = problem["problem_idx"]
        subject = logic[index]["kind"].strip().lower()
        if subject not in SUBJECTS:
            raise ValueError(f"problem {index} has unknown subject {subject!r}")
        result["picks"][str(index)] = {"high": high[subject], "low": low[subject]}
    write_json(OUT / "exp2.json", result, indent=1)


def stage_rewrite() -> None:
    """Write three Experiment 1 rewrites and two Experiment 2 rewrites per problem."""
    roles = {"exp1": ("strong", "weak", "low_familiarity"), "exp2": ("high", "low")}
    problems = load_problems()
    settings = load_settings()
    logic = {row["problem_idx"]: row["logic"] for row in read_jsonl(OUT / "logic.jsonl")}
    words = ", ".join(read_json(OUT / "rare_words.json"))
    picks = {"exp1": read_json(OUT / "exp1.json")["picks"], "exp2": read_json(OUT / "exp2.json")["picks"]}

    jobs = []
    for experiment, experiment_roles in roles.items():
        for problem in problems:
            index = problem["problem_idx"]
            chosen = picks[experiment][str(index)]
            for role in experiment_roles:
                jobs.append((experiment, role, problem, int(chosen[role])))

    def one(job):
        experiment, role, problem, sid = job
        index = problem["problem_idx"]
        reply = chat(
            REWRITE_PROMPT.format(
                question=problem["problem"],
                logic=logic[index],
                setting=settings[sid],
                words=words,
                excepts="",
            ),
            f"{experiment}|{index}|{role}|rewrite",
        )
        parsed = fields(reply["content"], ["QUESTION", "WORK", "ANSWER"]) if reply["finish"] == "stop" else None
        if not parsed:
            raise RuntimeError(f"{experiment} rewrite for problem {index} ({role}) is incomplete")
        if values(parsed["ANSWER"]) is None:
            raise RuntimeError(f"{experiment} rewrite for problem {index} ({role}) has an unreadable answer key")
        return {
            "exp": experiment,
            "problem_idx": index,
            "role": role,
            "sid": sid,
            "setting": settings[sid],
            "question": parsed["QUESTION"],
            "work": parsed["WORK"],
            "answer": parsed["ANSWER"],
        }

    with ThreadPoolExecutor(max_workers=min(WORKERS, len(jobs))) as pool:
        rows = list(pool.map(one, jobs))
    order = {"exp1": 1, "exp2": 2}
    rows.sort(key=lambda row: (order[row["exp"]], row["problem_idx"], roles[row["exp"]].index(row["role"])))
    assert len(rows) == 50
    write_jsonl(OUT / "rewrites.jsonl", rows)
    for row in rows:
        print(f"{row['exp']} {row['problem_idx']} {row['role']}: {row['setting']}")


def stage_solve() -> None:
    """Run 100 original + 600 Experiment 1 + 400 Experiment 2 attempts and grade them."""
    problems = load_problems()
    logic = {row["problem_idx"]: row["logic"] for row in read_jsonl(OUT / "logic.jsonl")}
    rewrites = read_jsonl(OUT / "rewrites.jsonl")
    assert len(rewrites) == 50

    jobs = []
    for problem in problems:
        index = problem["problem_idx"]
        for attempt in range(N_ATTEMPTS):
            jobs.append({
                "exp": "original",
                "problem_idx": index,
                "role": "original",
                "sid": None,
                "setting": None,
                "hint": False,
                "attempt": attempt,
                "prompt": solve_prompt(problem["problem"], rewritten=False),
                "gold": problem["answer"],
                "key": f"orig|{index}|{attempt}",
            })
    for rewrite in rewrites:
        index = rewrite["problem_idx"]
        for hint in (False, True):
            for attempt in range(N_ATTEMPTS):
                jobs.append({
                    "exp": rewrite["exp"],
                    "problem_idx": index,
                    "role": rewrite["role"],
                    "sid": rewrite["sid"],
                    "setting": rewrite["setting"],
                    "hint": hint,
                    "attempt": attempt,
                    "prompt": solve_prompt(rewrite["question"], logic[index] if hint else None),
                    "gold": rewrite["answer"],
                    "key": f"{rewrite['exp']}|{index}|{rewrite['role']}|{'hint' if hint else 'nohint'}|{attempt}",
                })
    assert len(jobs) == 1100

    def one(job):
        reply = chat(job["prompt"], job["key"])
        return {
            "exp": job["exp"],
            "problem_idx": job["problem_idx"],
            "role": job["role"],
            "sid": job["sid"],
            "setting": job["setting"],
            "hint": job["hint"],
            "attempt": job["attempt"],
            "correct": grade(reply, job["gold"]),
            "finish": reply["finish"],
        }

    with ThreadPoolExecutor(max_workers=min(WORKERS, len(jobs))) as pool:
        rows = list(pool.map(one, jobs))
    write_jsonl(OUT / "attempts.jsonl", rows)
    print(f"saved {len(rows)} attempts")


def stage_score() -> None:
    """Aggregate attempts into the report's accuracy table and association gaps."""
    rows = read_jsonl(OUT / "attempts.jsonl")
    if len(rows) != 1100:
        raise ValueError(f"expected 1,100 attempts, found {len(rows)}")

    def rate(exp: str, role: str, hint: bool) -> tuple[int, int]:
        selected = [
            row for row in rows
            if row["exp"] == exp and row["role"] == role and row["hint"] is hint
        ]
        return sum(row["correct"] for row in selected), len(selected)

    def text(correct: int, total: int) -> str:
        if total != 100:
            raise ValueError(f"expected 100 attempts in a cell, found {total}")
        return f"{correct}/{total} ({correct}%)"

    original_correct, _ = rate("original", "original", False)
    lines = [
        "# DRE accuracy",
        "",
        "| Condition | Without a hint | With a hint |",
        "|---|---:|---:|",
        f"| Original HMMT | {text(original_correct, 100)} | - |",
    ]
    cells = [
        ("Experiment 1 - Strong association", "exp1", "strong"),
        ("Low familiarity", "exp1", "low_familiarity"),
        ("Weak association", "exp1", "weak"),
        ("Experiment 2 - High association", "exp2", "high"),
        ("Low association", "exp2", "low"),
    ]
    for label, exp, role in cells:
        no_correct, no_total = rate(exp, role, False)
        yes_correct, yes_total = rate(exp, role, True)
        lines.append(f"| {label} | {text(no_correct, no_total)} | {text(yes_correct, yes_total)} |")

    strong_no = rate("exp1", "strong", False)[0]
    weak_no = rate("exp1", "weak", False)[0]
    strong_yes = rate("exp1", "strong", True)[0]
    weak_yes = rate("exp1", "weak", True)[0]
    high_no = rate("exp2", "high", False)[0]
    low_no = rate("exp2", "low", False)[0]
    high_yes = rate("exp2", "high", True)[0]
    low_yes = rate("exp2", "low", True)[0]
    lines += [
        "",
        f"Experiment 1 strong - weak gap: {strong_no - weak_no} points without a hint, "
        f"{strong_yes - weak_yes} with a hint.",
        f"Experiment 2 high - low gap: {high_no - low_no} points without a hint, "
        f"{high_yes - low_yes} with a hint.",
    ]
    report = "\n".join(lines) + "\n"
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(report, end="")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Distributionally Robust Evaluation")
    parser.add_argument("stage", nargs="?", default="all", choices=(*STAGES, "all"))
    stage = parser.parse_args().stage
    stages = {
        "logic": stage_logic,
        "rarewords": stage_rarewords,
        "experiment1": stage_experiment1,
        "experiment2": stage_experiment2,
        "rewrite": stage_rewrite,
        "solve": stage_solve,
        "score": stage_score,
    }
    for name in (STAGES if stage == "all" else (stage,)):
        print(f"\n== {name} ==", flush=True)
        stages[name]()
