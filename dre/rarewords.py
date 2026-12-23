"""Step 2: select the 600 rare English words by output-embedding cosine distance.

For a vocabulary row e_out(w), let mean_eU be the mean output embedding of the
rows past the tokenizer (never trained). The reported distance is

    d(w) = 1 - <e_out(w), mean_eU> / (||e_out(w)|| ||mean_eU||).

Words are lowercase SCOWL size-70 English words, one token as " word", minus
LDNOOBW English adult terms (including their plurals).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .common import DATA, MODEL_ID, N_WORDS, OUT, write_json


def snapshot_path() -> Path:
    path = Path(MODEL_ID)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_ID))


def english() -> set[str]:
    """SCOWL size-70 lowercase words, minus LDNOOBW English terms and plurals."""
    root = DATA / "wordlists"
    text = (root / "scowl70.txt").read_text(encoding="utf-8")
    words = text[text.index("\n---\n") + 5:].split()
    bad = {w.strip().lower() for w in (root / "ldnoobw_en.txt").read_text(encoding="utf-8").splitlines() if w.strip()}
    return {
        w for w in words
        if re.fullmatch("[a-z]+", w) and w not in bad and not (w.endswith("s") and w[:-1] in bad)
    }


def weight_path(snapshot: Path, key: str) -> Path:
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        shard = json.loads(index.read_text(encoding="utf-8"))["weight_map"][key]
        return snapshot / shard
    single = snapshot / "model.safetensors"
    if single.exists():
        return single
    raise FileNotFoundError(f"no safetensors weights for {key} in {snapshot}")


def run() -> list[dict]:
    from safetensors import safe_open
    from transformers import AutoTokenizer

    snapshot = snapshot_path()
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    tied = config.get("tie_word_embeddings", config.get("text_config", {}).get("tie_word_embeddings"))
    key = "model.language_model.embed_tokens.weight" if tied else "lm_head.weight"
    with safe_open(str(weight_path(snapshot, key)), "pt") as handle:
        embeddings = handle.get_tensor(key).float()

    unused = embeddings[len(tokenizer):].mean(0)
    distance = 1 - embeddings @ unused / (embeddings.norm(dim=1) * unused.norm())
    vocabulary = tokenizer.get_vocab()
    candidates = [
        (token, index) for token, index in vocabulary.items()
        if re.fullmatch("\u0120[a-z]{4,}", token)
    ]
    # A token is usable only if it round-trips to itself.
    candidates = [
        (token, index) for token, index in candidates
        if tokenizer.encode(tokenizer.decode([index]), add_special_tokens=False) == [index]
    ]
    allowed = english()
    candidates = [(token, index) for token, index in candidates if token[1:] in allowed]
    candidates.sort(key=lambda item: distance[item[1]].item())
    assert len(candidates) >= N_WORDS
    top = [
        {"word": token[1:], "id": index, "distance": round(distance[index].item(), 5)}
        for token, index in candidates[:N_WORDS]
    ]
    write_json(OUT / "rare_words.json", top)
    print(
        f"{len(candidates)} eligible words; 600th distance {top[-1]['distance']}; "
        f"{len(embeddings) - len(tokenizer)} unused output rows"
    )
    return top
