"""Reuse a frozen Qwen3.5 text prompt across independent teacher-forced responses."""

from collections import OrderedDict
from copy import copy
from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class Prompt:
    tape: torch.Tensor
    logits: torch.Tensor
    memory: object
    nbytes: int


class QwenPromptCache:
    def __init__(self, reader, max_bytes=8 * 1024**3):
        self.reader = reader
        self.max_bytes = max_bytes
        self.entries = OrderedDict()
        self.nbytes = 0

    @classmethod
    def for_reader(cls, reader):
        config = getattr(getattr(reader, "decoder", None), "config", None)
        if getattr(config, "model_type", None) == "qwen3_5_text":
            return cls(reader)
        return None

    def prefill(self, prompt, device):
        entry = self.entries.get(prompt)
        if entry is not None:
            self.entries.move_to_end(prompt)
            return entry
        ids = torch.tensor([prompt], device=device)
        tape, out = self.reader._read(ids, use_cache=True)
        logits = self.reader.lm.get_output_embeddings()(out.last_hidden_state)[0]
        memory = out.past_key_values
        nbytes = (
            tape.nbytes
            + logits.nbytes
            + sum(
                t.nbytes
                for layer in memory.layers
                for t in vars(layer).values()
                if isinstance(t, torch.Tensor)
            )
        )
        entry = Prompt(tape[0], logits, memory, nbytes)
        if nbytes <= self.max_bytes:
            while self.nbytes + nbytes > self.max_bytes:
                self.nbytes -= self.entries.popitem(last=False)[1].nbytes
            self.entries[prompt] = entry
            self.nbytes += nbytes
        return entry

    @torch.no_grad()
    def read(self, prompts, suffixes, device, *, last_only=False):
        """Right-pad suffixes. Left-pad only the K/V history and mask its empty slots."""
        from .data import pad_right

        entries = [self.prefill(p, device) for p in prompts]
        longest = max(map(len, prompts))
        cache = copy(entries[0].memory)
        cache.layers = [copy(layer) for layer in cache.layers]
        shared_prompt = all(p is entries[0] for p in entries)
        for i, layer in enumerate(cache.layers):
            saved = [p.memory.layers[i] for p in entries]
            if hasattr(layer, "update_conv_state"):
                # Both buffers are updated in place by the decoder. Never alias a saved row.
                layer.conv_states = torch.cat([x.conv_states for x in saved])
                layer.recurrent_states = torch.cat([x.recurrent_states for x in saved])
                layer.batch_size = len(entries)
            else:

                def merge(key):
                    # DynamicLayer appends via cat, so repeated keys can share storage.
                    if shared_prompt:
                        return getattr(saved[0], key).expand(len(entries), -1, -1, -1)
                    return torch.cat(
                        [
                            F.pad(getattr(s, key), (0, 0, longest - len(p), 0))
                            if len(p) < longest
                            else getattr(s, key)
                            for p, s in zip(prompts, saved, strict=True)
                        ]
                    )

                layer.keys, layer.values = merge("keys"), merge("values")
        ids = pad_right(suffixes, device)
        lengths = torch.tensor(list(map(len, prompts)), device=device)[:, None]
        positions = lengths + torch.arange(ids.shape[1], device=device)
        # Real suffix tokens never attend to right padding because attention is causal.
        mask = torch.arange(longest + ids.shape[1], device=device) >= longest - lengths
        tape, out = self.reader._read(
            ids,
            cache=cache,
            use_cache=True,
            position_ids=positions,
            attention_mask=mask,
        )
        hidden = out.last_hidden_state
        if last_only:
            row = torch.arange(len(suffixes), device=device)
            last = torch.tensor([len(s) - 1 for s in suffixes], device=device)
            return tape[row, last], self.reader.lm.get_output_embeddings()(
                hidden[row, last]
            )
        logits = self.reader.lm.get_output_embeddings()(hidden)
        return [
            (
                torch.cat((p.tape, tape[i, : len(s)])),
                torch.cat((p.logits, logits[i, : len(s)])),
            )
            for i, (p, s) in enumerate(zip(entries, suffixes, strict=True))
        ]
