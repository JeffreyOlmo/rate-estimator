"""Fit and apply a global output-row edit on a finite law of input histories."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .exact import OutputProblem

FORMAT = "rate-estimator.ngram.v1"


def _digest(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def _tolist(values):
    return values.tolist() if isinstance(values, torch.Tensor) else list(values)


def _tokens(prefix, endings):
    ids = _tolist(prefix) + _tolist(endings)
    if len(prefix) < 1 or len(endings) != 3:
        raise ValueError("Provide a nonempty prefix and three single-token endings")
    if any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(
            "Prefix and ending token IDs must all be distinct nonnegative integers"
        )
    return ids


def _head(model, ids):
    head = model.get_output_embeddings()
    if not isinstance(head, nn.Linear) or not head.weight.is_floating_point():
        raise TypeError("Expected a floating point nn.Linear output projection")
    if model.training or head.training:
        raise ValueError("Call model.eval() before editing")
    if max(ids) >= head.out_features:
        raise ValueError("Event ID outside the output vocabulary")
    return head


def _identity(head, ids):
    return dict(
        shape=list(head.weight.shape),
        rows_sha256=_digest(head.weight[ids].float()),
        bias_sha256=_digest(head.bias.float()) if head.bias is not None else None,
    )


@dataclass
class NgramEdit:
    """A single independent intervention. Use applied() for an inference scope."""

    info: dict
    delta: torch.Tensor
    down: torch.Tensor | None = None

    def __post_init__(self):
        ids = self.ids
        if self.info.get("format") != FORMAT or len(self.info["shape"]) != 2:
            raise ValueError("Unsupported n-gram patch")
        if (
            self.delta.shape != (len(ids), self.info["shape"][1])
            or max(ids) >= self.info["shape"][0]
        ):
            raise ValueError("Invalid output patch dimensions")
        if self.info["arm"] != ("joint" if self.down is not None else "output"):
            raise ValueError("Inconsistent patch type")
        if self.down is not None and "original_sha256" not in self.info:
            raise ValueError("A joint patch requires a base MLP fingerprint")
        for t in self._tensors().values():
            if t.dtype != torch.float32 or not torch.isfinite(t).all():
                raise ValueError("Expected finite FP32 patch tensors")

    @property
    def ids(self):
        return _tokens(self.info["prefix"], self.info["endings"])

    def _tensors(self):
        out = {"delta": self.delta}
        if self.down is not None:
            out["down"] = self.down
        return out

    def save(self, path):
        """Write one portable safetensors file, without replacing any existing file."""
        from safetensors.torch import save

        items = {k: v.detach().cpu().contiguous() for k, v in self._tensors().items()}
        doc = dict(info=self.info, hashes={k: _digest(v) for k, v in items.items()})
        data = save(items, metadata={"ngram": json.dumps(doc, allow_nan=False)})
        path = Path(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(data)

    @classmethod
    def load(cls, path):
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            if "ngram" not in metadata:
                raise ValueError(
                    "Expected a portable edit. Convert archived experiment bundles first."
                )
            doc = json.loads(metadata["ngram"])
            items = {k: f.get_tensor(k) for k in f.keys()}
        if (
            set(items) not in ({"delta"}, {"delta", "down"})
            or {k: _digest(v) for k, v in items.items()} != doc["hashes"]
        ):
            raise ValueError("Patch tensor hash or names do not match the manifest")
        return cls(doc["info"], **items)

    @contextmanager
    def applied(self, model):
        """Apply to every projected position. Always remove both hooks on exit."""
        head = _head(model, self.ids)
        if getattr(head, "_ngram_active", False):
            raise RuntimeError("An edit is already active on this model")
        if any(self.info[k] != v for k, v in _identity(head, self.ids).items()):
            raise ValueError("Wrong base output projection for this edit")
        if "original_sha256" in self.info:
            if not hasattr(model, "lm") or not hasattr(model.lm, "layers"):
                raise ValueError("Use load_qwen() for experiment patches")
            layer = model.lm.layers[-1].mlp.down_proj
            if _digest(layer.weight.float()) != self.info["original_sha256"]:
                raise ValueError("Wrong base final MLP")
        device = head.weight.device
        ids = torch.tensor(self.ids, device=device)
        delta = self.delta.to(device)

        def shift(module, args, output):
            # The input embedding may share storage with the head. Never edit it.
            return output.float().index_add(-1, ids, F.linear(args[0].float(), delta))

        handles = []
        head._ngram_active = True
        try:
            if self.down is not None:
                if self.down.shape != layer.weight.shape:
                    raise ValueError("Wrong final MLP dimensions")
                w = self.down.to(layer.weight.device)
                handles.append(
                    layer.register_forward_hook(
                        lambda m, a, y: F.linear(a[0].float(), w)
                    )
                )
            handles.append(head.register_forward_hook(shift))
            yield model
        finally:
            for handle in handles:
                handle.remove()
            del head._ngram_active


def _law(histories, weights, vocab, device):
    rows = [_tolist(row) for row in histories]
    if not rows or any(
        not r or any(type(t) is not int or not 0 <= t < vocab for t in r) for r in rows
    ):
        raise ValueError("Histories must be nonempty lists of valid integer token IDs")
    w = torch.as_tensor(
        [1] * len(rows) if weights is None else weights,
        dtype=torch.float64,
        device=device,
    )
    if (
        w.shape != (len(rows),)
        or not torch.isfinite(w).all()
        or (w <= 0).any()
        or not torch.isfinite(w.sum())
    ):
        raise ValueError("Supply a positive finite weight per history")
    return rows, w / w.sum()


@torch.no_grad()
def _capture(model, histories, prefix, endings, weights, batch_size):
    ids = _tokens(prefix, endings)
    head = _head(model, ids)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    device = head.weight.device
    rows, law = _law(histories, weights, head.out_features, device)
    by_length = defaultdict(list)
    for i, row in enumerate(rows):
        by_length[len(row)].append(i)
    n = len(prefix) + 1
    hidden = torch.empty(
        (len(rows), n, head.in_features), device=device, dtype=torch.float32
    )
    selected = torch.empty((len(rows), n, len(ids)), device=device, dtype=torch.float64)
    calls = []

    def capture(module, args, out):
        calls.append((args[0][:, -n:].float().clone(), out[:, -n:]))

    handle = head.register_forward_hook(capture)
    try:
        for group in by_length.values():
            for i in range(0, len(group), batch_size):
                batch = group[i : i + batch_size]
                seq = torch.tensor([rows[j] + ids[:-3] for j in batch], device=device)
                calls.clear()
                kwargs = (
                    {"logits_to_keep": n}
                    if getattr(model, "_ngram_readout", False)
                    else {}
                )
                logits = model(input_ids=seq, use_cache=False, **kwargs).logits[:, -n:]
                if (
                    len(calls) != 1
                    or logits.shape != (len(batch), n, head.out_features)
                    or not torch.equal(calls[0][1], logits)
                ):
                    raise ValueError(
                        "Expected unmodified logits from one linear head at all positions"
                    )
                hidden[batch] = calls[0][0]
                selected[batch] = logits.float().softmax(-1)[..., ids].double()
                calls.clear()
                del logits
    finally:
        handle.remove()
    index = torch.arange(len(rows) * n, device=device).view(-1, n)
    # Each forced context is reached under the original law of the preceding prefix.
    reach = torch.ones_like(selected[:, :, 0])
    reach[:, 1:] = selected[:, :-1, :-3].diagonal(dim1=1, dim2=2).cumprod(1)
    mass = (law[:, None] * reach).flatten()
    return OutputProblem(
        hidden.flatten(0, 1), selected.flatten(0, 1), index, law, mass / mass.sum()
    )


def _targets(base, factors):
    f = torch.as_tensor(factors, device=base.device, dtype=base.dtype)
    if f.shape != (2,) or not torch.isfinite(f).all() or (f <= 0).any():
        raise ValueError("Supply two positive rate multipliers")
    result = base.clone()
    result[:2] *= f
    return result


@torch.no_grad()
def fit_ngram(
    model, histories, *, prefix, endings, factors, weights=None, batch_size=8
):
    """Change two marginal rates. Preserve a third ending and the whole shared prefix."""
    ids = _tokens(prefix, endings)
    head = _head(model, ids)
    if getattr(head, "_ngram_active", False):
        raise ValueError("Start with the unedited model")
    problem = _capture(model, histories, prefix, endings, weights, batch_size)
    target = _targets(problem.base, factors)
    delta, steps = problem.fit_output(target)
    info = dict(
        format=FORMAT,
        arm="output",
        prefix=ids[:-3],
        endings=ids[-3:],
        base=problem.base.tolist(),
        target=target.tolist(),
        training=steps,
        contexts=len(problem.h0),
        **_identity(head, ids),
    )
    return NgramEdit(info, delta.cpu())


@torch.no_grad()
def measure_ngram(model, histories, *, prefix, endings, weights=None, batch_size=8):
    """Return the three joint event probabilities and then the prefix probability."""
    return _capture(
        model, histories, prefix, endings, weights, batch_size
    ).base.tolist()
