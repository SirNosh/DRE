"""Paths, model settings, paper prompts, data loaders and the chat client."""
from __future__ import annotations

import csv
import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(os.environ.get("DRE_OUT") or ROOT / "out")

# The local Qwen3.5-9B weights/tokenizer used for output embeddings, output
# probabilities and hidden states. It can be a Hugging Face repo id or a path.
MODEL_ID = os.environ.get("DRE_MODEL", "Qwen/Qwen3.5-9B")

# Generation is served by an OpenAI-compatible chat endpoint (for example a
# local vLLM server). The report uses Qwen3.5-9B in its default thinking mode.
API_URL = os.environ.get("DRE_API_URL", "http://localhost:8000/v1/chat/completions")
API_MODEL = os.environ.get("DRE_API_MODEL", MODEL_ID)

PROBLEM_IDS = (1, 3, 5, 7, 10, 13, 14, 17, 18, 20)
SUBJECTS = ("number theory", "algebra", "combinatorics", "probability")
N_ATTEMPTS = 10
N_WORDS = 600
MAX_TOKENS = 81920
# Blocks 8..31, counted from 1. Stored as zero-based decoder indices: applying
# block 7 produces the hidden state after layer 8.
LAYER_INDICES = tuple(range(7, 31))
N_LAYERS = len(LAYER_INDICES)

# Qwen3.5-9B model card: thinking mode for general/competition math tasks.
CARD = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
    "max_tokens": MAX_TOKENS,
}
CARD_MATH = "Please reason step by step, and put your final answer within \\boxed{}."

LOGIC_PROMPT = """Here is a math problem, its answer, and an official solution:
{question}
Answer: {answer}
Official solution: {solution}

Write the logic behind this solution in plain words, without the specific numbers from the problem, like "a times b minus c".
Then give one word for the kind of math this problem uses.

Reply in this format:
LOGIC: <the logic>
KIND: <one word>"""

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

# Appendix B: appended to the rewritten question, but not to the original HMMT
# questions or to the rewriter prompt.
INSTRUCTION = (
    "Treat the problem as a self-contained abstract task, using only the explicitly stated rules and constraints, "
    "without introducing any additional assumptions or domain-specific knowledge from the surrounding narrative."
)


def solve_prompt(question: str, logic: str | None = None, rewritten: bool = True) -> str:
    """The solver sees the question, the abstract-task instruction if rewritten,
    the math answer-format line, and optionally the extracted solution logic."""
    text = question
    if rewritten:
        text += "\n\n" + INSTRUCTION
    text += "\n\n" + CARD_MATH
    if logic is not None:
        text += "\n\nLogic hint: " + logic
    return text


def workers() -> int:
    return max(1, int(os.environ.get("DRE_WORKERS", "16")))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value, indent: int | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=indent), encoding="utf-8", newline="\n")


def load_problems() -> list[dict]:
    """The ten HMMT February 2025 problems with their official solution text."""
    solutions = {r["problem_idx"]: r["solution"] for r in read_jsonl(DATA / "official_solutions.jsonl")}
    rows = read_jsonl(DATA / "problems.jsonl")
    assert [r["problem_idx"] for r in rows] == list(PROBLEM_IDS)
    return [{**r, "solution": solutions[r["problem_idx"]]} for r in rows]


def load_settings() -> dict[int, str]:
    """The 404 settings kept after filtering, keyed by sid."""
    rows = read_jsonl(DATA / "settings.jsonl")
    assert [r["sid"] for r in rows] == list(range(404))
    return {r["sid"]: r["phrase"] for r in rows}


def load_descriptions() -> list[dict]:
    """Two descriptions (A and B) for each of the 404 settings, in sid order."""
    with (DATA / "descriptions.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["sid"] = int(r["sid"])
    assert [r["sid"] for r in rows] == list(range(404))
    return rows


def load_tasks() -> list[dict]:
    """Forty math and sixteen number-bearing nonmath matched tasks per subject."""
    with (DATA / "tasks.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    rows = [r for r in rows if r["group"] in {"math", "matched"}]
    assert len(rows) == 224
    for subject in SUBJECTS:
        assert sum(r["group"] == "math" and r["subject"] == subject for r in rows) == 40
        assert sum(r["group"] == "matched" and r["subject"] == subject for r in rows) == 16
    return rows


def fields(text: str, names: list[str]) -> dict | None:
    """Split a 'NAME: value' reply into its fields (markdown bold allowed).

    Returns None if any requested field is missing or empty.
    """
    parts = re.split(r"^[*#\s]*(%s)[*\s]*:[*]*" % "|".join(names), text, flags=re.M)
    got = {k: v.strip() for k, v in zip(parts[1::2], parts[2::2])}
    return got if all(got.get(n) for n in names) else None


# ---------------- OpenAI-compatible chat endpoint ----------------

_CALLS = threading.BoundedSemaphore(int(os.environ.get("DRE_MAX_CONCURRENT", "199")))


class StreamError(Exception):
    pass


def _seed(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _api_key() -> str | None:
    key = os.environ.get("DRE_API_KEY")
    if key:
        return key
    token_file = os.environ.get("HF_TOKEN_FILE")
    if token_file:
        return Path(token_file).read_text(encoding="utf-8").strip()
    return None


def _headers() -> dict:
    headers = {"Content-Type": "application/json", "User-Agent": "Mozilla/5.0 (research-client)"}
    key = _api_key()
    if key:
        headers["Authorization"] = "Bearer " + key
    return headers


def _read_stream(response) -> dict:
    """Put a streamed chat completion back into the shape of an unstreamed one."""
    content, reasoning, finish, usage, model = [], [], None, None, None
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        d = json.loads(data)
        if d.get("error"):
            raise StreamError(str(d["error"]))
        model = d.get("model") or model
        usage = d.get("usage") or usage
        for choice in d.get("choices") or []:
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
            finish = choice.get("finish_reason") or finish
    if finish is None:
        raise StreamError("stream ended without a finish reason")
    return {
        "choices": [{
            "message": {"content": "".join(content), "reasoning": "".join(reasoning)},
            "finish_reason": finish,
        }],
        "usage": usage,
        "model": model,
    }


def chat(prompt: str, key: str) -> dict:
    """One generation with the model card's settings.

    Replies are cached under OUT/calls by a hash of the whole request, so a
    rerun reuses identical calls and never serves a changed request an old
    reply. The seed depends only on the logical key.
    """
    body = json.dumps({
        "model": API_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "seed": _seed(key),
        **CARD,
    }, sort_keys=True).encode()
    path = OUT / "calls" / (hashlib.sha256(body).hexdigest()[:32] + ".json")
    if path.exists():
        return read_json(path)

    send = json.dumps({
        **json.loads(body),
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    request = urllib.request.Request(API_URL, send, headers=_headers())
    response = None
    for attempt, wait in enumerate((0, 60)):
        if wait:
            time.sleep(wait)
        try:
            with _CALLS, urllib.request.urlopen(request, timeout=7200) as r:
                response = _read_stream(r)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"{key}: HTTP {e.code} {e.read()[:500]!r}") from None
            print(f"{key}: HTTP {e.code}, will retry", file=sys.stderr, flush=True)
        except (OSError, http.client.HTTPException, StreamError) as e:
            print(f"{key}: {e!r}, will retry", file=sys.stderr, flush=True)
    if response is None:
        raise RuntimeError(f"{key}: no reply after 2 tries")

    choice = response["choices"][0]
    content = choice["message"].get("content") or ""
    reasoning = choice["message"].get("reasoning_content") or choice["message"].get("reasoning") or ""
    if "</think>" in content:  # some providers leave the thinking inline
        reasoning, content = content.split("</think>", 1)
        reasoning = reasoning.replace(" thinking", "")
    record = {
        "key": key,
        "prompt": prompt,
        "reasoning": reasoning.strip(),
        "content": content.strip(),
        "finish": choice.get("finish_reason"),
        "usage": response.get("usage"),
        "model": response.get("model"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8", newline="\n")
    return record
