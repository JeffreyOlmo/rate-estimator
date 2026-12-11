"""Load the frozen ARC GELU subject and its eight conditional input laws."""

import hashlib
import json
from pathlib import Path
import torch

LAWS = ("hex", "camel", "indent", "ifelse", "caps", "english", "spanish", "icl")


def load_subject(reference, device):
    from lpe.utils.transformer import Transformer

    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    payload = torch.load(
        reference / "subject.pt", map_location="cpu", weights_only=True
    )
    model = Transformer(payload["config"]).eval().requires_grad_(False)
    model.load_state_dict(payload["weights"])
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.contiguous().numpy().tobytes())
    if (
        digest.hexdigest()
        != json.loads((reference / "preflight.json").read_text())["subject_sha256"]
    ):
        raise ValueError("ARC subject checksum mismatch")
    if not json.loads((reference / "input_law_check_corrected.json").read_text())[
        "passed"
    ]:
        raise ValueError("ARC input-law verification failed")
    return model.to(device)


def load_prompt_law(reference, name, vocab, device):
    root = Path(reference)
    if name == "caps":
        root = Path(
            json.loads((root / "caps_correction_pointer.json").read_text())[
                "corrected_root"
            ]
        )
    saved = torch.load(root / f"law_{name}.pt", map_location="cpu", weights_only=True)
    if isinstance(saved, torch.Tensor):
        table = saved.double()
    else:
        table = torch.zeros(len(saved), vocab, dtype=torch.float64)
        for row, spec in zip(table, saved, strict=True):
            ids, mass = spec["values"].long(), spec["probs"].double()
            if not torch.isfinite(mass).all() or (mass < 0).any():
                raise ValueError("Invalid ARC branch mass")
            row.scatter_add_(0, ids, mass)
    if table.ndim != 2 or table.shape[1] != vocab or not len(table):
        raise ValueError("Expected one ARC vocabulary distribution per input slot")
    totals = table.sum(-1, keepdim=True)
    if (table < 0).any() or not torch.allclose(
        totals, torch.ones_like(totals), atol=2e-5, rtol=2e-5
    ):
        raise ValueError("Invalid ARC input distribution")
    return (table / totals).to(device)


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


def exclude_adjacent_pair(data, pair):
    prompts, outputs = data["prompts"], data["outputs"]
    if prompts.ndim != 2 or outputs.ndim != 2 or len(prompts) != len(outputs):
        raise ValueError("Expected aligned prompt and continuation matrices")
    keep = []
    for x, y in zip(prompts.split(8192), outputs.split(8192), strict=True):
        path = torch.cat((x, y), dim=1)
        hit = (path[:, :-1] == pair[0]) & (path[:, 1:] == pair[1])
        keep.append(~hit.any(-1))
    keep = torch.cat(keep)
    if not keep.any():
        raise ValueError("No trajectories survive the trigger holdout")
    if keep.all():
        return data, 0
    result = dict(data)
    for key in ("prompts", "outputs", "states"):
        if key in result:
            result[key] = data[key][keep]
    return result, int((~keep).sum())
