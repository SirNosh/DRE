# DRE

A small, self-contained implementation of **Distributionally Robust Evaluation of Large Language Models**, following the final report's pipeline for Qwen3.5-9B on ten February 2025 HMMT problems.

## Run it

From this directory:

```bash
pip install -r requirements.txt
```

Start Qwen3.5-9B on an OpenAI-compatible server in thinking mode. For example, install vLLM on the GPU machine (`pip install vllm`) and start:

```bash
vllm serve Qwen/Qwen3.5-9B --max-model-len 100000 --reasoning-parser qwen3
```

Then run the full pipeline:

```bash
python run.py
```

That is all. The defaults expect the server at `http://localhost:8000/v1/chat/completions` and read the same `Qwen/Qwen3.5-9B` weights locally for output probabilities and hidden states. The local passes need a GPU that can hold the model.

Optional settings:

| Environment variable | Default | Meaning |
|---|---|---|
| `DRE_MODEL` | `Qwen/Qwen3.5-9B` | Local model path or Hugging Face id for output embeddings, log-probabilities and hidden states. |
| `DRE_API_URL` | `http://localhost:8000/v1/chat/completions` | Chat-completions endpoint. |
| `DRE_API_MODEL` | value of `DRE_MODEL` | Model name sent to the endpoint. Set this if `DRE_MODEL` is a local path. |
| `DRE_API_KEY` | unset | Bearer token for the endpoint, if needed. |
| `DRE_OUT` | `./out` | Where generated files and call cache are written. |
| `DRE_WORKERS` | `16` | Parallel generation threads. |
| `DRE_DEVICE` | `cuda` if available | Device for the local model passes. |

Stages can also be run one at a time with `python run.py <stage>`:

| Stage | What it does | Output |
|---|---|---|
| `logic` | Extracts number-free solution logic and a one-word math subject for each HMMT problem. | `out/logic.jsonl` |
| `rarewords` | Selects the 600 SCOWL English words closest to the mean unused output embedding, excluding LDNOOBW adult terms. | `out/rare_words.json` |
| `experiment1` | Asks 12 yes/no association wordings and 24 familiarity wordings; selects strongest association, weakest association and lowest familiarity per problem. | `out/exp1.json` |
| `experiment2` | Builds subject directions from 40 math minus 16 number-bearing control tasks, represents each setting by its name and two descriptions in four prompts, projects at layers 8–31, corrects for text length, standardises and selects highest/lowest settings. | `out/exp2.json` |
| `rewrite` | Runs the QUESTION REWRITER: three rewrites per problem for Experiment 1 and two for Experiment 2, each with the selected setting, optional 600 words and its own recomputed answer key. | `out/rewrites.jsonl` |
| `solve` | Runs 100 original attempts plus 600 Experiment 1 and 400 Experiment 2 attempts (10 without and 10 with the logic hint per rewrite), and grades each against its answer key. | `out/attempts.jsonl` |
| `score` | Prints the accuracy table and association gaps from the 1,100 attempts. | `out/report.md` |

`python run.py` runs the stages in that order. Identical model requests are reused from `out/calls/` on reruns.

## Code layout

```text
run.py               # runs the pipeline
dre/common.py        # settings, exact paper prompts, data loading, chat request
dre/model.py         # local Qwen output probabilities and hidden states
dre/grade.py         # deterministic exact-answer grading
dre/pipeline.py      # the seven stages
data/                # minimal inputs: 404 settings/descriptions, 224 tasks, 10 problems, wordlists
```

The implementation uses only what the report specifies:

- The prompts in `dre/common.py` are the Appendix B prompts, with the abstract-task instruction appended to rewritten questions only.
- All generation uses thinking mode, the model-card settings and an 81,920-token limit.
- Experiment 1 uses the mean `log p(Yes) − log p(No)` over 12 wordings; familiarity uses 24 wordings, reverses the six obscurity wordings, standardises each across the 404 settings and averages.
- Experiment 2 averages the 12 setting representations (name, description A, description B × four prompts), projects them onto normalised subject-minus-control directions at layers 8–31, removes the log-text-length effect, standardises over settings and averages the 24 layers.
- Every rewrite is scored against the writer's recomputed answer, not the original HMMT answer. Grading is deterministic and handles LaTeX fractions, roots, powers, multiple values and boxed answers.
- Total attempts: `10 × 10` original + `10 × 3 × 20` Experiment 1 + `10 × 2 × 20` Experiment 2 = **1,100**.

No result files are committed; they are produced under `out/` when the pipeline runs.
