"""Local Qwen3.5-9B forward passes for output probabilities and hidden states."""
from __future__ import annotations

import os

from .common import LAYERS, MODEL_ID


class Qwen:
    def __init__(self, model_id: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id or MODEL_ID)
        device = os.environ.get("DRE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.model = AutoModelForCausalLM.from_pretrained(model_id or MODEL_ID, dtype=torch.bfloat16)
        self.model = self.model.to(self.device).eval()
        self.model.requires_grad_(False)
        self.base = self.model.model
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        config = self.model.config
        self.hidden_size = getattr(config, "hidden_size", None) or config.text_config.hidden_size

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def chat_ids(self, content: str, thinking: bool = False, suffix: str = "") -> list[int]:
        """Chat-template token ids for one user message."""
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        return self.encode(text + suffix)

    def _batches(self, sequences: list[list[int]], batch_size: int):
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start:start + batch_size]
            width = max(map(len, batch))
            ids = self.torch.full((len(batch), width), self.pad_id, dtype=self.torch.long, device=self.device)
            mask = self.torch.zeros((len(batch), width), dtype=self.torch.long, device=self.device)
            for row, sequence in enumerate(batch):
                ids[row, :len(sequence)] = self.torch.tensor(sequence, dtype=self.torch.long, device=self.device)
                mask[row, :len(sequence)] = 1
            yield ids, mask

    def yes_minus_no(self, sequences: list[list[int]], yes_id: int, no_id: int, batch_size: int = 32):
        """log p(Yes) - log p(No) at the first answer token, as a numpy array."""
        torch = self.torch
        values = []
        for ids, mask in self._batches(sequences, batch_size):
            with torch.no_grad():
                last = self.base(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                rows = torch.arange(len(ids), device=self.device)
                hidden = last[rows, mask.sum(1) - 1]
                logprobs = torch.log_softmax(self.model.lm_head(hidden).float(), dim=-1)
            values.append((logprobs[:, yes_id] - logprobs[:, no_id]).cpu())
        return torch.cat(values).numpy()

    def mean_hidden(self, sequences: list[list[int]], batch_size: int = 32):
        """Mean-pooled activations after layers 8..31, as 24 CPU tensors [N, hidden]."""
        torch = self.torch
        chunks = [[] for _ in LAYERS]
        for ids, mask in self._batches(sequences, batch_size):
            with torch.no_grad():
                out = self.base(
                    input_ids=ids,
                    attention_mask=mask,
                    use_cache=False,
                    output_hidden_states=True,
                )
            weights = mask.float().unsqueeze(-1)
            lengths = mask.sum(1, keepdim=True).float()
            for index, hidden in enumerate(out.hidden_states[8:32]):
                pooled = (hidden.float() * weights).sum(1) / lengths
                chunks[index].append(pooled.cpu())
        return [torch.cat(batch) for batch in chunks]
