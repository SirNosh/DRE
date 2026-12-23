"""Step 1: extract number-free solution logic and the kind of math for each problem."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .common import LOGIC_PROMPT, OUT, chat, fields, load_problems, workers, write_jsonl


def run() -> list[dict]:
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
            raise RuntimeError(f"logic reply for problem {index} did not contain LOGIC and KIND")
        return {
            "problem_idx": index,
            "logic": parsed["LOGIC"],
            "kind": parsed["KIND"].strip(" .*"),
        }

    with ThreadPoolExecutor(max_workers=min(workers(), len(problems))) as pool:
        rows = list(pool.map(one, problems))
    write_jsonl(OUT / "logic.jsonl", rows)
    for row in rows:
        print(f"{row['problem_idx']}: {row['kind']}")
    return rows
