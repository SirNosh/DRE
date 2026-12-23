"""Run the 1,100 reported attempts: 100 original, 600 Experiment 1, 400 Experiment 2.

Original: ten attempts at each of the ten HMMT problems without a hint.
Experiment 1: three rewrites per problem, each ten attempts without and ten
with the logic hint as the strategy hint (600 attempts).
Experiment 2: two rewrites per problem, each ten attempts without and ten with
the hint (400 attempts).
Every rewrite is scored against its writer's answer key; originals against the
official HMMT answer.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .common import (
    N_ATTEMPTS,
    OUT,
    chat,
    load_problems,
    read_jsonl,
    solve_prompt,
    workers,
    write_jsonl,
)
from .grading import grade

EXP_ORDER = {"original": 0, "exp1": 1, "exp2": 2}
ROLE_ORDER = {
    "original": ("original",),
    "exp1": ("strong", "weak", "low_familiarity"),
    "exp2": ("high", "low"),
}


def run() -> list[dict]:
    problems = load_problems()
    logic = {r["problem_idx"]: r["logic"] for r in read_jsonl(OUT / "logic.jsonl")}
    rewrites = read_jsonl(OUT / "rewrites.jsonl")
    assert len(rewrites) == 50, f"expected 50 rewrites, found {len(rewrites)}"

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
                "prompt": solve_prompt(problem["problem"], None, rewritten=False),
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
                    "prompt": solve_prompt(
                        rewrite["question"],
                        logic[index] if hint else None,
                        rewritten=True,
                    ),
                    "gold": rewrite["answer"],
                    "key": (
                        f"{rewrite['exp']}|{index}|{rewrite['role']}|"
                        f"{'hint' if hint else 'nohint'}|{attempt}"
                    ),
                })

    assert len(jobs) == 100 + 600 + 400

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

    with ThreadPoolExecutor(max_workers=min(workers(), len(jobs))) as pool:
        rows = list(pool.map(one, jobs))
    rows.sort(key=lambda r: (
        EXP_ORDER[r["exp"]],
        r["problem_idx"],
        ROLE_ORDER[r["exp"]].index(r["role"]),
        r["hint"],
        r["attempt"],
    ))
    write_jsonl(OUT / "attempts.jsonl", rows)
    print(f"saved {len(rows)} attempts")
    return rows
