"""Local Qwen3.5-9B forward passes for output probabilities and hidden states."""
from __future__ import annotations

import os

from .common import LAYER_INDICES, MODEL_ID


class QwenModel:
    """Qwen3.5-9B loaded in bf16 for inference.

    Qwen3.5-9B has untied input/output embeddings: `lm_head` is the output
    embedding matrix. `model.model` is the decoder stack; hooks on its layers
    expose the residual-stream states after each block.
    """

    def __init__(self, model_id: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        model_id = model_id or MODEL_ID
        self.tok = AutoTokenizer.from_pretrained(model_id)
        device = os.environ.get("DRE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
        self.model = self.model.to(self.device).eval()
        self.model.requires_grad_(False)
        self.base = self.model.model
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def chat_ids(self, content: str, enable_thinking: bool = False) -> list[int]:
        """Token ids of a user message in Qwen's chat template."""
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return self.encode(text)

    def _batches(self, seqs: list[list[int]], bs: int):
        for start in range(0, len(seqs), bs):
            batch = seqs[start:start + bs]
            width = max(map(len, batch))
            ids = self.torch.full((len(batch), width), self.pad_id, dtype=self.torch.long, device=self.device)
            mask = self.torch.zeros((len(batch), width), dtype=self.torch.long, device=self.device)
            for row, seq in enumerate(batch):
                ids[row, :len(seq)] = self.torch.tensor(seq, dtype=self.torch.long, device=self.device)
                mask[row, :len(seq)] = 1
            yield ids, mask

    def last_hidden(self, seqs: list[list[int]], bs: int = 64):
        """Final normed hidden state of the last token of every right-padded sequence."""
        torch = self.torch
        rows = []
        for ids, mask in self._batches(seqs, bs):
            lengths = mask.sum(1)
            with torch.no_grad():
                hidden = self.base(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            index = torch.arange(len(ids), device=self.device)
            rows.append(hidden[index, lengths - 1].float().cpu())
        return torch.cat(rows)

    def logprobs_at(self, hidden, cols: list[int], chunk: int = 128):
        """log-softmax of the LM head at the given vocabulary columns."""
        torch = self.torch
        cols = torch.tensor(cols, dtype=self.torch.long, device=self.device)
        out = []
        for start in range(0, len(hidden), chunk):
            logits = self.model.lm_head(hidden[start:start + chunk].to(self.device)).float()
            logprobs = torch.log_softmax(logits, dim=-1)
            out.append(logprobs[:, cols].cpu())
        return torch.cat(out)

    def mean_layers(self, seqs: list[list[int]], layers=LAYER_INDICES, bs: int = 64):
        """Mean-pooled activations after each requested decoder block.

        `layers` are zero-based block indices: applying block 7 produces the
        state after layer 8. Padding is excluded from each mean. Returns
        {block_index: CPU float32 tensor [n_sequences, hidden_size]}.
        """
        torch = self.torch
        captured = {layer: [] for layer in layers}
        for ids, mask in self._batches(seqs, bs):
            mask_f = mask.unsqueeze(-1).float()
            lengths = mask.sum(1, keepdim=True).float()
            hooks = []

            def hook(_module, _inputs, output, layer):
                hidden = output[0] if isinstance(output, tuple) else output
                pooled = (hidden.float() * mask_f).sum(1) / lengths
                captured[layer].append(pooled.detach().cpu())

            for layer in layers:
                hooks.append(self.base.layers[layer].register_forward_hook(
                    lambda mod, inp, out, layer=layer: hook(mod, inp, out, layer)
                ))
            try:
                with torch.no_grad():
                    self.base(input_ids=ids, attention_mask=mask, use_cache=False)
            finally:
                for handle in hooks:
                    handle.remove()
        return {layer: torch.cat(captured[layer]) for layer in layers}
