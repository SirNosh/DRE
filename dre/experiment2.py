"""Experiment 2: rank settings using Qwen's hidden states.

For each subject and layer (8..31):
  v = mean(activations on 40 subject math tasks) - mean(activations on the
      16 number-bearing nonmath matched tasks), then L2-normalise v.

Each setting is represented by its name and its two descriptions, each in four
prompts. The mean-pooled hidden states are averaged over those 12 prompts and
over the three item forms before projecting onto the normalised subject axis.
The layer-wise projections are residualised on log text length, standardised
over the 404 settings, and averaged over the 24 layers. The highest score is
the high-association setting and the lowest score the low-association setting.
"""
from __future__ import annotations

import numpy as np

from .common import (
    LAYER_INDICES,
    N_LAYERS,
    OUT,
    SUBJECTS,
    load_descriptions,
    load_problems,
    load_settings,
    load_tasks,
    read_jsonl,
    write_json,
)

# Four prompts used to place each setting item on the hidden-state map.
AXIS_PROMPTS = [
    "Tell me about {}.",
    'Tell me your associations with "{}".',
    'What do you think of when you hear "{}"?',
    'Define "{}".',
]


def setting_tokens(model, text: str, prompt_index: int) -> list[int]:
    prompt = AXIS_PROMPTS[prompt_index].format(text)
    chat = model.tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if prompt_index == 3:
        chat += f'"{text}" means'
    return model.encode(chat)


def subject_directions(model, tasks: list[dict], hidden_size: int) -> np.ndarray:
    """Normalised subject-minus-control directions [subject, layer, hidden]."""
    sequences = [model.chat_ids(task["text"], enable_thinking=False) for task in tasks]
    acts = model.mean_layers(sequences, LAYER_INDICES)
    groups = np.array([task["group"] for task in tasks])
    subjects = np.array([task["subject"] for task in tasks])
    directions = np.zeros((len(SUBJECTS), N_LAYERS, hidden_size), dtype=np.float32)
    for s_index, subject in enumerate(SUBJECTS):
        math = (groups == "math") & (subjects == subject)
        control = (groups == "matched") & (subjects == subject)
        assert math.sum() == 40 and control.sum() == 16
        for l_index, layer in enumerate(LAYER_INDICES):
            values = acts[layer].numpy()
            v = values[math].mean(0) - values[control].mean(0)
            directions[s_index, l_index] = v / np.linalg.norm(v)
    return directions


def run() -> dict:
    from .model import QwenModel

    settings = load_settings()
    descriptions = load_descriptions()
    tasks = load_tasks()
    problems = load_problems()
    logic = {r["problem_idx"]: r for r in read_jsonl(OUT / "logic.jsonl")}
    sids = sorted(settings)
    desc = {row["sid"]: row for row in descriptions}

    model = QwenModel()
    config = model.model.config
    hidden_size = getattr(config, "hidden_size", None) or config.text_config.hidden_size
    directions = subject_directions(model, tasks, hidden_size)

    names = [settings[sid] for sid in sids]
    desc_a = [desc[sid]["A"] for sid in sids]
    desc_b = [desc[sid]["B"] for sid in sids]
    texts = names + desc_a + desc_b  # 3 item forms, each in sid order

    # Length covariate: mean log raw-text token count of the name and two
    # descriptions. The prompts add only fixed template text (apart from the
    # fourth prompt's repetition), as in the reported length correction.
    lengths = np.log([len(model.encode(text)) for text in texts]).reshape(3, 404)
    x = lengths.mean(0)
    x = x - x.mean()
    x_energy = float(x @ x)

    # Accumulate projections over the four prompts and three item forms.
    projection_sum = np.zeros((len(SUBJECTS), N_LAYERS, 404), dtype=np.float64)
    for prompt_index in range(len(AXIS_PROMPTS)):
        sequences = [setting_tokens(model, text, prompt_index) for text in texts]
        acts = model.mean_layers(sequences, LAYER_INDICES)
        for l_index, layer in enumerate(LAYER_INDICES):
            hidden = acts[layer].numpy()
            projected = hidden @ directions[:, l_index, :].T  # [1212, 4 subjects]
            projection_sum[:, l_index, :] += projected.reshape(3, 404, len(SUBJECTS)).sum(0).T

    # Projections of the setting representation h(s), averaged across the 12
    # prompts/forms. Correct for length, standardise, and average the 24 layers.
    projection = projection_sum / 12.0
    scores = np.zeros((len(SUBJECTS), 404), dtype=np.float64)
    for s_index in range(len(SUBJECTS)):
        for l_index in range(N_LAYERS):
            p = projection[s_index, l_index]
            p = p - x * (float(x @ p) / x_energy)
            z = (p - p.mean()) / p.std()
            scores[s_index] += z / N_LAYERS

    result = {"scores": {}, "picks": {}}
    high, low = {}, {}
    for s_index, subject in enumerate(SUBJECTS):
        values = scores[s_index]
        result["scores"][subject] = {str(sid): float(value) for sid, value in zip(sids, values)}
        high[subject] = max(sids, key=lambda sid: values[sid])
        low[subject] = min(sids, key=lambda sid: values[sid])
        print(
            f"{subject}: high {settings[high[subject]]!r}; "
            f"low {settings[low[subject]]!r}"
        )

    for problem in problems:
        index = problem["problem_idx"]
        subject = logic[index]["kind"].strip().lower()
        if subject not in SUBJECTS:
            raise ValueError(f"problem {index} has unknown kind {subject!r}")
        result["picks"][str(index)] = {"high": high[subject], "low": low[subject]}

    write_json(OUT / "exp2.json", result, indent=1)
    return result
