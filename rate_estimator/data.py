"""Whole-window traces from a manifest of tokenized safetensor shards."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from .targets import GlobalPrefixRates


def native_tape(model, tokens):
    """Residual stream at embedding, after each attention/MLP, and before unembedding."""
    x = model.embed(tokens) + model.pos_embed(tokens)
    cuts = [x]
    for block in model.blocks:
        x = x + block.attn(block.ln1(x))
        cuts.append(x)
        if not block.attn_only:
            x = x + block.mlp(block.ln2(x))
            cuts.append(x)
    cuts.append(model.ln_final(x))
    return torch.stack(cuts, -2)


class Decoder:
    def __init__(self, spec, device):
        self.device = device
        self.native = spec["model"] == "arc-gelu-1l"
        if self.native:
            from lpe.utils.transformer import Transformer

            checkpoint = Path(spec["reference"]) / "subject.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model = Transformer(payload["config"])
            self.model.load_state_dict(payload["weights"])
            self.model = self.model.to(device).eval().requires_grad_(False)
            self.device = self.model.device
            self.vocab = self.model.cfg["d_vocab"]
        else:
            from transformers import AutoModelForCausalLM

            self.model = (
                AutoModelForCausalLM.from_pretrained(
                    spec["model"], revision=spec.get("revision")
                )
                .to(device)
                .eval()
            )
            self.vocab = self.model.get_output_embeddings().weight.shape[0]

    @torch.no_grad()
    def token_logprobs(self, x):
        """Raw temperature-one likelihood after a supplied first token."""
        x = x.to(self.device, torch.long)
        if self.native:
            tape = native_tape(self.model, x[:, :-1])
            logits = self.model.unembed(tape[..., -1, :])
        else:
            logits = self.model(x[:, :-1], use_cache=False).logits
        observed = logits.float().log_softmax(-1).gather(-1, x[:, 1:, None]).squeeze(-1)
        return torch.nn.functional.pad(observed, (1, 0)).cpu()

    @torch.no_grad()
    def read(self, x, *, winners=False):
        x = x.to(self.device, torch.long)
        if self.native:
            tape = native_tape(self.model, x)
            return self.model.unembed(tape[..., -1, :]).argmax(-1) if winners else tape
        if winners:
            return self.model(x, use_cache=False).logits.argmax(-1)
        states = self.model(x, use_cache=False, output_hidden_states=True).hidden_states
        return torch.stack(states, dim=-2)


class ManifestWindows:
    def __init__(
        self, corpus, source, subject, label_batch, root, resume, behavior=None
    ):
        self.corpus = Path(corpus)
        manifest_bytes = (self.corpus / "manifest.json").read_bytes()
        index = json.loads(manifest_bytes)
        self.source = source
        self.behavior = behavior
        observations = []
        if behavior is not None:
            names = behavior["names"]
            if (
                not names
                or len(names) != len(set(names))
                or not all(isinstance(n, str) and n for n in names)
            ):
                raise ValueError("Expected distinct behavior names")
            self.transfer = behavior["target"] != behavior["base"]
            if index.get("behaviors") != names:
                raise ValueError(
                    "Manifest behavior columns must match configured names and order"
                )
        self.parts = index["parts"]
        if isinstance(self.parts, dict):
            self.parts = list(self.parts)
        tokens, winners, hashes, offsets = [], [], [], [0]
        if label_batch < 1 or not self.parts or len(set(self.parts)) != len(self.parts):
            raise ValueError("Expected unique corpus shards and positive label_batch")
        for j, name in enumerate(self.parts):
            with safe_open(self.corpus / name, framework="pt") as f:
                x = f.get_tensor("tokens")
                h = f.get_tensor("document_sha256")
                if (
                    x.ndim != 2
                    or x.shape[1] != index["window"]
                    or x.shape[1] < 2
                    or h.shape != (len(x), 32)
                    or h.dtype != torch.uint8
                    or not len(x)
                ):
                    raise ValueError(f"Misaligned document IDs or windows in {name}")
                if x.is_floating_point() or x.dtype == torch.bool:
                    raise ValueError(f"Expected integer token IDs in {name}")
                if source is None and f.get_slice("activations").get_shape()[
                    :2
                ] != list(x.shape):
                    raise ValueError(f"Misaligned recorded activations in {name}")
                if behavior is not None:
                    events = f.get_tensor("behavior_labels")
                    if (
                        events.shape != (len(x), len(names))
                        or not ((events == 0) | (events == 1)).all()
                    ):
                        raise ValueError("Invalid trajectory behavior labels")
                    lengths = (
                        f.get_tensor("lengths")
                        if "lengths" in f.keys()
                        else torch.full((len(x),), x.size(1))
                    )
                    if (
                        lengths.is_floating_point()
                        or ((lengths < 2) | (lengths > x.size(1))).any()
                        or lengths.shape != (len(x),)
                    ):
                        raise ValueError("Invalid trajectory lengths")
                    padding = torch.arange(x.size(1))[None, :] >= lengths[:, None]
                    law_scores = {}
                    for role in ("proposal", "base", "target"):
                        key = behavior[role]
                        if key in law_scores:
                            continue
                        if key in ("pretrainer", "subject"):
                            decoder = source if key == "pretrainer" else subject
                            if decoder is None:
                                raise ValueError(
                                    "Recorded activations need logged probabilities"
                                )
                            score = torch.cat(
                                [
                                    decoder.token_logprobs(b)
                                    for b in x.split(label_batch)
                                ]
                            )
                        else:
                            score = f.get_tensor(key)
                        if score.shape != x.shape or not score.is_floating_point():
                            raise ValueError(
                                "Expected floating token-aligned log probabilities"
                            )
                        law_scores[key] = score.masked_fill(padding, 0)
                    observations.append(
                        (
                            events,
                            lengths,
                            *(
                                law_scores[behavior[r]]
                                for r in ("proposal", "base", "target")
                            ),
                        )
                    )
            if behavior is not None:
                tokens.append(x)
                hashes.append(h)
                offsets.append(offsets[-1] + len(x))
                continue
            cache = root / "native-winners" / f"{j}.pt"
            if resume and cache.is_file():
                y = torch.load(cache, weights_only=True, map_location="cpu")
            else:
                y = torch.cat(
                    [
                        subject.read(batch, winners=True).cpu().int()
                        for batch in x.split(label_batch)
                    ]
                )
                cache.parent.mkdir(exist_ok=True)
                tmp = cache.with_suffix(".tmp")
                torch.save(y, tmp)
                tmp.replace(cache)
            if y.shape != x.shape:
                raise ValueError(f"Missing position labels in {name}")
            tokens.append(x)
            winners.append(y)
            hashes.append(h)
            offsets.append(offsets[-1] + len(x))
        self.offsets = np.array(offsets)
        self.tokens = torch.cat(tokens)
        digest = torch.cat(hashes).numpy()
        keys = np.ascontiguousarray(digest[:, :8]).view(">u8").ravel()
        self.train = np.flatnonzero(keys % 10 != 9)
        self.validation = np.flatnonzero(keys % 10 == 9)
        if behavior is None:
            self.winners = torch.cat(winners)
            self.rates = GlobalPrefixRates(
                self.tokens[self.train], self.winners[self.train]
            )
        else:
            self.observations = tuple(
                torch.cat(column) for column in zip(*observations)
            )

    @torch.no_grad()
    def known_tapes(self, ids, subject):
        x = self.tokens[ids, :-1]
        if self.source is None:
            rows = []
            for i in ids:
                j = self.offsets.searchsorted(i, side="right") - 1
                row = int(i - self.offsets[j])
                with safe_open(self.corpus / self.parts[j], framework="pt") as f:
                    rows.append(f.get_slice("activations")[row : row + 1, :-1])
            src = torch.cat(rows).to(subject.device)
        else:
            src = self.source.read(x)
        return src[None], subject.read(x)[None]


def tokenize_documents(path, root, settings, resume):
    """Materialize full, nonoverlapping windows from a JSONL document stream."""
    from transformers import AutoTokenizer

    window = settings["window"]
    if type(window) is not int or window < 2:
        raise ValueError("window must be an integer of at least two tokens")
    dest = root / "tokenized-corpus"
    if resume:
        return dest
    from safetensors.torch import save_file

    tokenizer = AutoTokenizer.from_pretrained(
        settings["tokenizer"], revision=settings.get("revision")
    )
    bos = settings.get("prepend_bos", False)
    if bos and tokenizer.bos_token_id is None:
        raise ValueError("Selected tokenizer has no BOS token")
    usable = window - int(bos)
    dest.mkdir()
    parts, rows, hashes = [], [], []

    def flush():
        name = f"part-{len(parts):06}.safetensors"
        save_file(
            {
                "tokens": torch.tensor(rows, dtype=torch.int32),
                "document_sha256": torch.tensor(hashes, dtype=torch.uint8),
            },
            dest / name,
        )
        parts.append(name)
        rows.clear()
        hashes.clear()

    with Path(path).open() as docs:
        for line in docs:
            document = json.loads(line)[settings.get("text_field", "text")]
            ids = tokenizer.encode(document, add_special_tokens=False)
            digest = list(hashlib.sha256(document.encode()).digest())
            for start in range(0, len(ids) - usable + 1, usable):
                rows.append(
                    ([tokenizer.bos_token_id] if bos else [])
                    + ids[start : start + usable]
                )
                hashes.append(digest)
                if len(rows) == 256:
                    flush()
    if rows:
        flush()
    if not parts:
        raise ValueError("Corpus has no full windows at the configured length")
    (dest / "manifest.json").write_text(
        json.dumps(dict(window=window, parts=parts, tokenization=settings))
    )
    return dest
