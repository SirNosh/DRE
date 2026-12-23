"""Write the 30 Experiment 1 rewrites and 20 Experiment 2 rewrites.

Each rewrite is produced once by the QUESTION REWRITER prompt with the original
question, extracted logic, selected setting and the 600 optional rare words.
The writer recomputes the answer key for its new question.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .common import (
    OUT,
    REWRITE_PROMPT,
    chat,
    fields,
    load_problems,
    load_settings,
    read_json,
    read_jsonl,
    workers,
    write_jsonl,
)
from .grading import values

ROLES = {
    "exp1": ("strong", "weak", "low_familiarity"),
    "exp2": ("high", "low"),
}
ORDER = {exp: i for i, exp in enumerate(ROLES)}


def run() -> list[dict]:
    problems = load_problems()
    settings = load_settings()
    logic = {r["problem_idx"]: r["logic"] for r in read_jsonl(OUT / "logic.jsonl")}
    words = ", ".join(row["word"] for row in read_json(OUT / "rare_words.json"))
    picks = {
        "exp1": read_json(OUT / "exp1.json")["picks"],
        "exp2": read_json(OUT / "exp2.json")["picks"],
    }

    jobs = []
    for exp, roles in ROLES.items():
        for problem in problems:
            index = problem["problem_idx"]
            chosen = picks[exp][str(index)]
            for role in roles:
                jobs.append((exp, role, problem, int(chosen[role])))

    def one(job):
        exp, role, problem, sid = job
        index = problem["problem_idx"]
        reply = chat(
            REWRITE_PROMPT.format(
                question=problem["problem"],
                logic=logic[index],
                setting=settings[sid],
                words=words,
                excepts="",
            ),
            f"{exp}|{index}|{role}|rewrite",
        )
        parsed = fields(reply["content"], ["QUESTION", "WORK", "ANSWER"]) if reply["finish"] == "stop" else None
        if not parsed:
            raise RuntimeError(f"{exp} rewrite for problem {index} ({role}) is missing QUESTION/WORK/ANSWER")
        if values(parsed["ANSWER"]) is None:
            raise RuntimeError(f"{exp} rewrite for problem {index} ({role}) has an unreadable answer key")
        return {
            "exp": exp,
            "problem_idx": index,
            "role": role,
            "sid": sid,
            "setting": settings[sid],
            "question": parsed["QUESTION"],
            "work": parsed["WORK"],
            "answer": parsed["ANSWER"],
        }

    with ThreadPoolExecutor(max_workers=min(workers(), len(jobs))) as pool:
        rows = list(pool.map(one, jobs))
    rows.sort(key=lambda r: (ORDER[r["exp"]], r["problem_idx"], ROLES[r["exp"]].index(r["role"])))
    assert len(rows) == 50
    write_jsonl(OUT / "rewrites.jsonl", rows)
    for row in rows:
        print(f"{row['exp']} {row['problem_idx']} {row['role']}: {row['setting']}")
    return rows
