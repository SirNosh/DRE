# DRE: Distributionally Robust Evaluation

This repository is a standalone implementation of the pipeline in **Distributionally Robust Evaluation of Large Language Models: Adversarial Semantic Distribution Shifts for Evaluating Skill Robustness**. It evaluates Qwen3.5-9B on ten HMMT February 2025 problems and on rewrites of those problems into settings selected either by output probabilities (Experiment 1) or hidden states (Experiment 2). No result files are included; running the pipeline produces them under `out/`.

## Pipeline

| Stage | Command | What it does | Output |
|---|---|---|---|
| 1 | `python -m dre logic` | LOGIC EXTRACTOR turns each problem, official answer and official solution into number-free solution logic and a one-word subject label. | `out/logic.jsonl` |
| 2 | `python -m dre rarewords` | Ranks lowercase English SCOWL size-70 words by output-embedding cosine distance to the mean unused output embedding, excluding LDNOOBW adult terms and plurals; keeps the top 600. | `out/rare_words.json` |
| 3 | `python -m dre experiment1` | Asks Qwen 12 yes/no association questions and 24 familiarity questions per setting in output-probability mode; selects strongest association, weakest association and lowest familiarity for each problem. | `out/exp1.json` |
| 4 | `python -m dre experiment2` | Builds per-subject hidden-state directions from 40 math tasks minus 16 number-bearing matched control tasks, represents each setting by its name and two descriptions in four prompts, projects, corrects for length, standardises and averages over layers 8–31; selects the highest and lowest settings for each subject. | `out/exp2.json` |
| 5 | `python -m dre rewrite` | QUESTION REWRITER produces three rewrites per problem for Experiment 1 and two for Experiment 2, using the original problem, extracted logic, selected setting and the 600 optional words, and recomputes each new answer key. | `out/rewrites.jsonl` |
| 6 | `python -m dre solve` | One thousand one hundred thinking-mode attempts: 10 original attempts per problem; for every rewrite, 10 attempts without a hint and 10 with the extracted logic as a hint; deterministic exact-answer grading against the official or writer answer key. | `out/attempts.jsonl`, `out/calls/` |
| 7 | `python -m dre score` | Aggregates the 1,100 attempts into the report's table and association gaps. | `out/report.md`, `out/summary.json` |

`python -m dre all` runs the stages in this order. Individual stages can be rerun and reuse cached model calls.

### Experiment counts

- Original: 10 problems × 10 attempts = **100** attempts.
- Experiment 1: 10 problems × 3 rewrites (strong, weak, low familiarity) × (10 without + 10 with hint) = **600** attempts.
- Experiment 2: 10 problems × 2 rewrites (high, low) × (10 without + 10 with hint) = **400** attempts.
- Total: **1,100** attempts. Every rewrite condition has 100 attempts, matching the report.

## Data

Only the inputs used by the pipeline are included:

- `data/settings.jsonl`: the 404 kept settings (sids 0–403) with `sid` and `phrase`.
- `data/descriptions.tsv`: the two descriptions `A` and `B` for each setting.
- `data/tasks.tsv`: 160 math tasks (40 per subject) and 64 number-bearing nonmath matched controls (16 per subject). The unused `field` rows are omitted.
- `data/problems.jsonl` and `data/official_solutions.jsonl`: the ten HMMT February 2025 problems `[1, 3, 5, 7, 10, 13, 14, 17, 18, 20]`, their official answers and solution text.
- `data/wordlists/scowl70.txt`, `ldnoobw_en.txt` and `LDNOOBW_LICENSE.txt`: dictionary and adult-term filter inputs with the LDNOOBW licence.

## Setup

Python 3.11 or later is recommended. Install the dependencies with:

```bash
pip install -r requirements.txt
```

`transformers` must be a release that implements the `qwen3_5` architecture. The `logic`, `rewrite` and `solve` stages call an OpenAI-compatible chat-completions server serving `Qwen/Qwen3.5-9B` in its default thinking mode. The `rarewords`, `experiment1` and `experiment2` stages load the same model locally in bf16 for output embeddings, `lm_head` probabilities and hidden states.

For a local vLLM server, set the server's model name and maximum context so that prompts plus the 81,920-token generation limit fit. Point the code at it through the environment variables below.

| Variable | Default | Purpose |
|---|---|---|
| `DRE_MODEL` | `Qwen/Qwen3.5-9B` | Hugging Face repo id or local directory of the weights/tokenizer used locally by `rarewords`, `experiment1`, `experiment2`. |
| `DRE_API_URL` | `http://localhost:8000/v1/chat/completions` | Chat-completions endpoint for generation. |
| `DRE_API_MODEL` | value of `DRE_MODEL` | Model name sent to that endpoint. Set this separately when `DRE_MODEL` is a local path. |
| `DRE_API_KEY` | unset | Bearer token for the endpoint. |
| `HF_TOKEN_FILE` | unset | File containing a bearer token when `DRE_API_KEY` is unset. |
| `DRE_OUT` | `./out` | Output and call-cache directory. |
| `DRE_WORKERS` | `16` | Maximum worker threads for generation jobs. |
| `DRE_MAX_CONCURRENT` | `199` | Process-wide cap on simultaneous HTTP requests. |
| `DRE_DEVICE` | `cuda` if available, else `cpu` | Device for local Qwen forward passes. |

## Protocol details

### Prompts

The LOGIC EXTRACTOR and QUESTION REWRITER prompts are reproduced verbatim from Appendix B in `dre/common.py`. The rewriter prompt receives the original question, extracted logic, setting, comma-separated list of the 600 selected words and an empty `{excepts}` slot (no question exclusions are used). The writer replies with `QUESTION`, `WORK` and `ANSWER`; the answer is recomputed for the new numbers and becomes that rewrite's answer key.

The rewritten question is solved with the Appendix B instruction appended:

> Treat the problem as a self-contained abstract task, using only the explicitly stated rules and constraints, without introducing any additional assumptions or domain-specific knowledge from the surrounding narrative.

Original HMMT questions do not receive that instruction. Every solver call uses thinking mode, the Qwen3.5-9B math prompt, generation settings from the model card (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`) and an 81,920-token generation limit. The with-hint call appends `Logic hint: <number-free logic>` to the same input.

### Experiment 1

For each subject present among the ten problems, every setting is asked the 12 association wordings in `dre/experiment1.py` as user messages with thinking disabled. The score is the mean over wordings of

```text
log p("Yes") - log p("No")
```

read at the first answer token. The maximum score is the strong-association setting; the minimum is the weak-association setting.

Familiarity uses the 24 wordings in `experiment1.py` (18 positive familiarity questions and 6 reversed obscurity questions). The score for each wording is `log p("Yes") - log p("No")`, reversed in sign for the six obscurity questions, standardised over the 404 settings, and averaged over the 24 wordings. The minimum is the least-familiar setting.

### Experiment 2

For each subject and each layer 8–31, the direction is

```text
v = mean(hidden states on 40 subject math tasks)
    - mean(hidden states on 16 number-bearing nonmath control tasks)
v_hat = v / ||v||
```

Activations are mean-pooled over input positions. Each setting is represented by its name and its two descriptions, each placed into the four prompts in `dre/experiment2.py` (thinking disabled). Hidden states are averaged over the 12 prompt/form pairs, projected onto `v_hat`, residualised on mean log raw-text token count of the name and descriptions across the 404 settings, standardised over the 404 settings at each subject and layer, and averaged over the 24 layers. Per-subject highest and lowest settings are assigned to problems by their extracted subject label.

### Exact grading

`dre/grading.py` is deterministic. It extracts the last `\boxed{...}` answer (joining the last boxes when a multiple-value answer is boxed separately) and compares exact sympy values with the answer key to high precision. It handles LaTeX fractions, roots including `\sqrt[n]{...}`, powers, `\pm`, comma-separated or `and`/`or` multiple values, thousands separators, units and boxed answers. If no boxed answer is present, a completed response counts only when the final thinking line states the matching answer. Scored attempts are written with `correct: true/false`; they are never dropped.

## Repository layout

```text
DRE/
├── data/                  # minimal required inputs and word-list licences
├── dre/
│   ├── common.py          # paths, settings, exact Appendix B prompts, chat client
│   ├── grading.py         # deterministic exact-answer checker
│   ├── model.py           # local Qwen hidden states and output log-probabilities
│   ├── logic.py           # LOGIC EXTRACTOR stage
│   ├── rarewords.py       # output-embedding rare-word ranking
│   ├── experiment1.py     # output-probability rankings and picks
│   ├── experiment2.py     # hidden-state directions, rankings and picks
│   ├── rewrite.py         # QUESTION REWRITER stage
│   ├── solve.py           # 1,100 solver attempts
│   ├── score.py           # accuracy table and gaps
│   └── __main__.py        # python -m dre CLI
├── requirements.txt
└── README.md
```

Model replies are cached under `out/calls/` by a SHA-256 hash of the complete request (including prompt, settings and seed), so reruns reuse identical calls and cannot silently reuse a stale reply after a prompt or parameter change. The call seed is derived from a logical key for each problem/condition/attempt. Generated outputs, caches and the project planning files `project.md` and `timeline.md` are git-ignored.
