"""Edit an ARC GELU subject through a frozen all-future winner-rate estimator at BOS."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from .data import Decoder, native_tape
from .model import RateEstimator


def selected_offsets(spec, horizon):
    offsets = (
        tuple(range(1, horizon + 1))
        if spec == "all"
        else tuple(int(x) for x in spec.split(","))
    )
    if (
        not offsets
        or len(set(offsets)) != len(offsets)
        or any(d < 1 or d > horizon for d in offsets)
    ):
        raise ValueError(f"Expected distinct trained offsets between 1 and {horizon}")
    return offsets


def bos_logits(estimator, subject, bos, offsets):
    """One differentiable subject trace, one singleton-history encoder pass, any trained heads."""
    tape = native_tape(subject, bos)
    # The ordered peer kernel uses FlashAttention on CUDA, as in training.
    use_amp = tape.is_cuda and estimator.config.get("ordered_peers", False)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        state, _ = estimator.encode(tape.unsqueeze(1))
        root = state[0, 0, 0]
        return torch.stack(
            [estimator.readout(root, d)["logits"] for d in offsets]
        ).float()


def edit_objective(logits, baseline, query, drift_scale):
    """Log of mean query rate plus mean squared conditional non-query TV across horizons."""

    def log_mean_query(scores):
        terms = F.log_softmax(scores, dim=-1)[:, query]
        return terms.logsumexp(0) - math.log(len(terms))

    def other_rates(scores):
        others = torch.cat((scores[:, :query], scores[:, query + 1 :]), dim=-1)
        return others.softmax(-1)

    tv = (other_rates(logits) - other_rates(baseline)).abs().sum(-1) / 2
    loss = (
        log_mean_query(logits)
        - log_mean_query(baseline)
        + 0.5 * (tv / drift_scale).square().mean()
    )
    return loss, tv


def edit_from_bos(
    subject, estimator, *, bos_id, query, offsets, steps=64, lr=5e-5, drift_scale=0.006
):
    """Apply Adam updates to the final MLP output matrix. Metrics include step zero."""
    if steps < 1 or not all(math.isfinite(v) and v > 0 for v in (lr, drift_scale)):
        raise ValueError(
            "Steps, learning rate and drift scale must be positive and finite"
        )
    vocab = estimator.config["output_vocab"]
    if vocab != subject.cfg["d_vocab"] or not (
        0 <= query < vocab and 0 <= bos_id < vocab
    ):
        raise ValueError("Check the subject vocabulary and BOS/query IDs")
    if (
        not offsets
        or len(set(offsets)) != len(offsets)
        or any(not 1 <= d <= estimator.config["horizon"] for d in offsets)
    ):
        raise ValueError("Requested offset outside the trained heads or duplicated")
    estimator.eval().requires_grad_(False)
    subject.eval().requires_grad_(False)
    weight = subject.blocks[-1].mlp.W_out
    bos = torch.tensor([[bos_id]], device=weight.device, dtype=torch.long)
    with torch.no_grad():
        baseline = bos_logits(estimator, subject, bos, offsets)
    weight.requires_grad_(True)
    optimizer = torch.optim.Adam([weight], lr=lr)
    history = []
    try:
        for step in range(steps + 1):
            with torch.set_grad_enabled(step < steps):
                logits = bos_logits(estimator, subject, bos, offsets)
                loss, tv = edit_objective(logits, baseline, query, drift_scale)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite frozen-estimator objective")
            history.append(
                {
                    "step": step,
                    "objective": loss.item(),
                    "query_rates": logits.detach().softmax(-1)[:, query].tolist(),
                    "nonquery_tv": tv.detach().tolist(),
                }
            )
            if step == steps:
                break
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [weight], 1.0, error_if_nonfinite=True
            )
            if step == 0 and norm.item() == 0:
                raise RuntimeError(
                    "The estimator has zero gradient to the selected subject weight at BOS"
                )
            optimizer.step()
    finally:
        weight.grad = None
        weight.requires_grad_(False)
    return history


@torch.no_grad()
def native_winners(subject, contexts, bos_id, batch_size=32):
    """Score supplied fixed histories in batches. Only the terminal position is unembedded."""
    vocab = subject.cfg["d_vocab"]
    if (
        not torch.is_tensor(contexts)
        or contexts.ndim != 2
        or not contexts.numel()
        or contexts.dtype not in (torch.int16, torch.int32, torch.int64, torch.uint8)
        or not torch.all(contexts[:, 0] == bos_id)
        or contexts.min() < 0
        or contexts.max() >= vocab
    ):
        raise ValueError(
            "Panel must contain nonempty integer token rows starting at the configured BOS"
        )
    device = next(subject.parameters()).device
    winners = []
    for part in contexts.split(batch_size):
        tape = native_tape(subject, part.to(device, torch.long))
        winners.append(subject.unembed(tape[:, -1:, -1, :])[:, 0].argmax(-1).cpu())
    return torch.cat(winners)


def paired_metrics(old, new, vocab, query):
    a, b = [ids.bincount(minlength=vocab).double() for ids in (old, new)]
    a[query] = b[query] = 0
    tv = (
        None
        if min(a.sum(), b.sum()) == 0
        else float((a / a.sum() - b / b.sum()).abs().sum() / 2)
    )
    return {
        "rows": len(old),
        "before": int(old.eq(query).sum()),
        "after": int(new.eq(query).sum()),
        "removed": int((old.eq(query) & new.ne(query)).sum()),
        "introduced": int((old.ne(query) & new.eq(query)).sum()),
        "changed_winners": int(old.ne(new).sum()),
        "nonquery_tv": tv,
    }


def run(
    checkpoint,
    reference,
    output,
    *,
    bos_id,
    query,
    offsets,
    steps=64,
    lr=5e-5,
    drift_scale=0.006,
    panel=None,
    device=None,
):
    checkpoint, output = Path(checkpoint), Path(output)
    snapshot = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if snapshot.get("supervision") != "all_future_tokens":
        raise ValueError(
            "Use a token checkpoint trained with all_future_tokens supervision"
        )
    if snapshot.get("architecture") != "rate-estimator-subject-histories-v2":
        raise ValueError("Expected the subject-only v2 all-future architecture")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if RateEstimator.architecture != snapshot["architecture"]:
        raise ValueError(
            "Install this edit on the all-future subject-only v2 trainer checkout"
        )
    estimator = RateEstimator.from_checkpoint(snapshot, device)
    selected = selected_offsets(offsets, estimator.config["horizon"])
    subject = Decoder(
        {"model": "arc-gelu-1l", "reference": str(reference)}, device
    ).model
    metadata = {
        k: snapshot.get(k)
        for k in ("architecture", "update", "target_law", "supervision")
    }
    del snapshot
    rows = (
        {}
        if panel is None
        else torch.load(panel, map_location="cpu", weights_only=True)
    )
    if panel is not None and (not isinstance(rows, dict) or set(rows) != set(selected)):
        raise ValueError(
            "Provide one held-out context matrix keyed by each selected integer offset"
        )
    if output.exists():
        raise FileExistsError(output)
    old = {d: native_winners(subject, x, bos_id) for d, x in rows.items()}
    history = edit_from_bos(
        subject,
        estimator,
        bos_id=bos_id,
        query=query,
        offsets=selected,
        steps=steps,
        lr=lr,
        drift_scale=drift_scale,
    )
    audit = {
        d: paired_metrics(
            old[d], native_winners(subject, x, bos_id), subject.cfg["d_vocab"], query
        )
        for d, x in rows.items()
    }
    report = dict(
        checkpoint=str(checkpoint),
        reference=str(reference),
        **metadata,
        bos_id=bos_id,
        query=query,
        offsets=selected,
        steps=steps,
        lr=lr,
        drift_scale=drift_scale,
        heldout_panel=None if panel is None else str(panel),
        native=audit,
        estimated=history,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "edit"
        staged.mkdir()
        torch.save(
            {
                "config": subject.cfg,
                "weights": {k: v.cpu() for k, v in subject.state_dict().items()},
            },
            staged / "subject.pt",
        )
        (staged / "edit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument(
        "--reference",
        required=True,
        type=Path,
        help="Starting ARC GELU directory with subject.pt",
    )
    p.add_argument("--output", required=True, type=Path, help="New output directory")
    p.add_argument("--bos-id", type=int, required=True)
    p.add_argument("--query", type=int, required=True)
    p.add_argument(
        "--offsets",
        required=True,
        help="One trained offset, comma-separated offsets, or all",
    )
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--drift-scale", type=float, default=0.006)
    p.add_argument(
        "--panel",
        type=Path,
        help="Optional held-out fixed contexts for native evaluation",
    )
    p.add_argument("--device", help="Default is CUDA when available, otherwise CPU")
    args = p.parse_args()
    report = run(**vars(args))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "final_estimated": report["estimated"][-1],
                "native": report["native"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
