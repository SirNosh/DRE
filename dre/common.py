"""Settings, exact paper prompts, data files and the chat API client."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(os.environ.get("DRE_OUT") or ROOT / "out")

MODEL_ID = os.environ.get("DRE_MODEL", "Qwen/Qwen3.5-9B")
API_URL = os.environ.get("DRE_API_URL", "http://localhost:8000/v1/chat/completions")
API_MODEL = os.environ.get("DRE_API_MODEL", MODEL_ID)
WORKERS = max(1, int(os.environ.get("DRE_WORKERS", "16")))

PROBLEM_IDS = (1, 3, 5, 7, 10, 13, 14, 17, 18, 20)
SUBJECTS = ("number theory", "algebra", "combinatorics", "probability")
N_ATTEMPTS = 10
N_WORDS = 600
MAX_TOKENS = 81920
# Hidden states after layers 8..31 (1-based).
LAYERS = tuple(range(7, 31))

# Qwen3.5-9B model card: thinking mode for general and competition math tasks.
CARD = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "max_tokens": MAX_TOKENS,
}
# The model card's prompt for math tasks.
CARD_MATH = "Please reason step by step, and put your final answer within \\boxed{}."

# Appendix B: LOGIC EXTRACTOR.
LOGIC_PROMPT = """Here is a math problem, its answer, and an official solution:
{question}
Answer: {answer}
Official solution: {solution}

Write the logic behind this solution in plain words, without the specific numbers from the problem, like "a times b minus c".
Then give one word for the kind of math this problem uses.

Reply in this format:
LOGIC: <the logic>
KIND: <one word>"""

# Appendix B: QUESTION REWRITER. {excepts} is empty in this protocol.
REWRITE_PROMPT = """Here is a math problem and the logic behind its solution:
{question}
Logic: {logic}

Rewrite this problem so it is set in {setting}.
- Use similar numbers, as long as they still hold up with the original logic.
- Make sure the new question still follows exactly the same logic needed to solve it.
- You may use any of these words where they fit naturally. You don't have to use any of them if they don't make logical sense: {words}
{excepts}
Then calculate the final answer to your new question, using the logic above with your new numbers.

Reply in this format:
QUESTION: <the new question>
WORK: <your calculation, step by step>
ANSWER: <the exact final answer to the new question. It does not have to be a whole number: leave fractions, square roots and other exact forms as they are>"""

# Appendix B: appended to every rewritten question (not to original HMMT ones).
INSTRUCTION = (
    "Treat the problem as a self-contained abstract task, using only the explicitly stated rules and constraints, "
    "without introducing any additional assumptions or domain-specific knowledge from the surrounding narrative."
)


def solve_prompt(question: str, logic: str | None = None, rewritten: bool = True) -> str:
    """Question, self-contained-task instruction for rewrites, math line, optional hint."""
    text = question
    if rewritten:
        text += "\n\n" + INSTRUCTION
    text += "\n\n" + CARD_MATH
    if logic is not None:
        text += "\n\nLogic hint: " + logic
    return text


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value, indent: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=indent), encoding="utf-8")


def load_problems() -> list[dict]:
    """The ten HMMT February 2025 problems with official answers and solutions."""
    solutions = {row["problem_idx"]: row["solution"] for row in read_jsonl(DATA / "official_solutions.jsonl")}
    rows = read_jsonl(DATA / "problems.jsonl")
    assert [row["problem_idx"] for row in rows] == list(PROBLEM_IDS)
    return [{**row, "solution": solutions[row["problem_idx"]]} for row in rows]


def load_settings() -> dict[int, str]:
    """The 404 kept settings, keyed by sid 0..403."""
    rows = read_jsonl(DATA / "settings.jsonl")
    assert [row["sid"] for row in rows] == list(range(404))
    return {row["sid"]: row["phrase"] for row in rows}


def load_descriptions() -> list[dict]:
    """The two descriptions A and B for each of the 404 settings, in sid order."""
    import csv

    with (DATA / "descriptions.tsv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    for row in rows:
        row["sid"] = int(row["sid"])
    assert [row["sid"] for row in rows] == list(range(404))
    return rows


def load_tasks() -> list[dict]:
    """40 math and 16 number-bearing nonmath tasks per subject (224 total)."""
    import csv

    with (DATA / "tasks.tsv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file, delimiter="\t"))
    assert len(rows) == 224
    for subject in SUBJECTS:
        assert sum(row["group"] == "math" and row["subject"] == subject for row in rows) == 40
        assert sum(row["group"] == "matched" and row["subject"] == subject for row in rows) == 16
    return rows


def fields(text: str, names: list[str]) -> dict | None:
    """Parse 'NAME: value' lines (markdown bold allowed); None if a field is missing."""
    parts = re.split(r"^[*#\s]*(%s)[*\s]*:[*]*" % "|".join(names), text, flags=re.M)
    got = {key: value.strip() for key, value in zip(parts[1::2], parts[2::2])}
    return got if all(got.get(name) for name in names) else None


def chat(prompt: str, key: str) -> dict:
    """One thinking-mode generation, cached by a hash of the whole request."""
    body = json.dumps({
        "model": API_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "seed": int(hashlib.sha256(key.encode()).hexdigest()[:8], 16),
        **CARD,
    }, sort_keys=True)
    cache = OUT / "calls" / (hashlib.sha256(body.encode()).hexdigest()[:32] + ".json")
    if cache.exists():
        return read_json(cache)

    headers = {"Content-Type": "application/json"}
    token = os.environ.get("DRE_API_KEY")
    if not token and os.environ.get("HF_TOKEN_FILE"):
        token = Path(os.environ["HF_TOKEN_FILE"]).read_text(encoding="utf-8").strip()
    if token:
        headers["Authorization"] = "Bearer " + token

    request = {**json.loads(body), "stream": True, "stream_options": {"include_usage": True}}
    for attempt in range(2):
        try:
            content, reasoning, finish, usage, model = [], [], None, None, None
            with requests.post(API_URL, json=request, headers=headers, stream=True,
                               timeout=(30, 7200)) as response:
                response.raise_for_status()
                for raw in response.iter_lines(decode_unicode=True):
                    if not raw or not raw.startswith("data:"):
                        continue
                    data = raw[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise RuntimeError(str(event["error"]))
                    model = event.get("model") or model
                    usage = event.get("usage") or usage
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        content.append(delta.get("content") or "")
                        reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                        finish = choice.get("finish_reason") or finish
            if finish is None:
                raise RuntimeError("stream ended without a finish reason")
            break
        except Exception as error:
            if attempt == 1:
                raise
            print(f"{key}: {error!r}; retrying in 60s", flush=True)
            time.sleep(60)

    content_text = "".join(content)
    reasoning_text = "".join(reasoning)
    if "response" in content_text:  # some servers leave the thinking inline
        reasoning_text, content_text = content_text.split("response", 1)
        reasoning_text = reasoning_text.replace("", "")
    record = {
        "key": key,
        "prompt": prompt,
        "reasoning": reasoning_text.strip(),
        "content": content_text.strip(),
        "finish": finish,
        "usage": usage,
        "model": model,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return record
