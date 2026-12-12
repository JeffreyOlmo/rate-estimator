"""Train on every recorded cut with the same greedy target for both attention paths."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import sysconfig
from pathlib import Path

import numpy as np
import torch

from .data import load_corpus
from .model import RateEstimator
from .subject import load_reader, configure_replay_kernels
from .teacher import BranchRuns, replay_batch


@dataclass(frozen=True)
class Training:
    width: int = 512
    heads: int = 4
    stages: int = 2
    records_per_step: int = 8
    branch_chunk: int = 32
    learning_rate: float = 3e-4
    eval_interval: int = 64
    eval_draws: int = 2
    deployed_input: str = "prefix"

    def __post_init__(self):
        for name in (
            "width",
            "heads",
            "stages",
            "records_per_step",
            "branch_chunk",
            "eval_interval",
            "eval_draws",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.width % self.heads or not 0 < self.learning_rate < math.inf:
            raise ValueError(
                "Expected a width divisible by heads and a finite positive learning rate"
            )


def sparse_ce(logits, target):
    cuts, ids = target.indices()
    logp = logits.log_softmax(-1)[cuts, ids]
    return -(logp * target.values()).sum() / len(target)


def packed_loss(model, samples, traces):
    actual = torch.cat([tape for tape, _, _, _ in traces])
    probs = torch.cat([p for _, p, _, _ in traces])
    rows = [row for _, _, branches, _ in traces for row in branches]
    prompts = [len(group.prompt) for group, _ in samples]
    lengths = [len(tape) for tape, _, _, _ in traces]
    deployed, assisted = model(
        actual,
        probs,
        BranchRuns.from_rows(rows, prompts[0] - 1),
        segment_lengths=lengths,
        prompt_lengths=prompts,
    )
    losses = []
    offset = 0
    for (group, _), length, prompt, trace in zip(
        samples, lengths, prompts, traces, strict=True
    ):
        keep = slice(offset + prompt - 1, offset + length)
        pair = torch.stack(
            [sparse_ce(z[keep], trace[-1]) for z in (deployed, assisted)]
        )
        losses.append(pair * group.loss_weight)
        offset += length
    terms = torch.stack(losses)
    return terms.sum(1).mean(), terms.detach().mean(0)


def batches(train, cfg, seed, start, stop):
    groups = list(train.values())
    ends = np.cumsum([len(group.ids) for group in groups])
    epoch = None
    for step in range(start, stop):
        batch = []
        for draw in range(
            step * cfg.records_per_step, (step + 1) * cfg.records_per_step
        ):
            cycle, i = divmod(draw, int(ends[-1]))
            if epoch != cycle:
                epoch = cycle
                order = np.random.default_rng([seed, cycle]).permutation(ends[-1])
            index = order[i]
            g = ends.searchsorted(index, side="right")
            batch.append((groups[g], int(index - (ends[g - 1] if g else 0))))
        yield step + 1, batch


def data_fingerprint(train, val):
    digest = hashlib.sha256()
    for split in (train, val):
        for pid, group in split.items():
            digest.update(
                json.dumps([pid, group.prompt, group.ids, group.tokens.shape]).encode()
            )
            digest.update(memoryview(group.tokens).cast("B"))
    return digest.hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False) + "\n")
    tmp.replace(path)


@torch.no_grad()
def evaluate(model, reader, val, cfg, device, prompt_cache, full=False):
    """Average CE over cuts per response, then responses per prompt, then prompts."""
    model.eval()
    results = {}
    for pid, group in val.items():
        n = len(group.ids) if full else min(len(group.ids), cfg.eval_draws)
        start = len(group.prompt) - 1
        ce, within, positive = 0.0, 0, 0
        for i in range(0, n, cfg.records_per_step):
            batch = [(group, j) for j in range(i, min(n, i + cfg.records_per_step))]
            for actual, law, _, target in replay_batch(
                reader, batch, cfg.branch_chunk, device, prompt_cache=prompt_cache
            ):
                logits = model(actual, law, prompt_lengths=[start + 1])[start:]
                ce += sparse_ce(logits, target).item()
                cuts, tokens = target.indices()
                log_pred = logits.double().log_softmax(-1)[cuts, tokens]
                within += int(
                    ((log_pred - target.values().log()).abs() <= math.log(2)).sum()
                )
                positive += len(tokens)
        results[pid] = dict(responses=n, ce=ce / n, within=within, positive=positive)
    return dict(ce=float(np.mean([r["ce"] for r in results.values()])), prompts=results)


def run(settings, output, resume=False, *, commit=lambda: None, replay="native"):
    if settings.get("recipe") == "gelu_arc_winner_id_128":
        from .arc_train import run as run_arc

        return run_arc(settings, output, resume, commit=commit)
    if settings.get("recipe") == "qwen_sequence_reverse":
        from .sequence_reverse import run as run_reverse

        return run_reverse(settings, output, resume, replay=replay, commit=commit)
    cfg = Training(**settings.get("training", {}))
    name = settings["run"]
    limit, seed = settings["updates"], settings.get("seed", 208110)
    if (
        not name
        or name in (".", "..")
        or Path(name).name != name
        or type(limit) is not int
        or limit < 1
    ):
        raise ValueError("Expected a run directory name and a positive update count")
    if set(settings) - {
        "run",
        "updates",
        "seed",
        "traces",
        "subject",
        "input_law",
        "training",
    }:
        raise ValueError("Unknown experiment setting")
    if settings.get("input_law", {"type": "uniform_prompts"}) != {
        "type": "uniform_prompts"
    }:
        raise ValueError(
            "This recipe uses uniform prompts and the subject's conditional softmax"
        )
    if replay not in ("native", "fused", "native_cached", "fused_cached"):
        raise ValueError(f"Unknown Qwen replay backend {replay!r}")
    root = Path(output) / name
    root.mkdir(parents=True, exist_ok=True)
    latest = root / "latest.pt"
    if (resume and not latest.is_file()) or (not resume and any(root.iterdir())):
        raise ValueError(
            "Expected an existing checkpoint to resume, or a fresh run directory"
        )
    train, val = load_corpus(settings["traces"])
    digest = data_fingerprint(train, val)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = load_reader(settings["subject"], device)
    if replay.startswith("fused"):
        configure_replay_kernels(reader, fused=True)
    prompt_cache = None
    if replay.endswith("_cached"):
        from .prompt_cache import QwenPromptCache

        prompt_cache = QwenPromptCache(reader)
    total = sum(len(g.ids) for g in train.values())
    for group in (*train.values(), *val.values()):
        if (
            min(group.prompt) < 0
            or max(group.prompt) >= reader.vocab
            or group.tokens.max() >= reader.vocab
        ):
            raise ValueError("Trace contains an out-of-vocabulary token")
    for group in train.values():
        group.loss_weight = total / (len(train) * len(group.ids))
    torch.manual_seed(seed)
    ck = torch.load(latest, weights_only=True, map_location="cpu") if resume else None
    # Older runs can omit the mode in settings. Their saved architecture determines resume.
    mode = ck["config"].get("deployed_input", "prefix") if resume else cfg.deployed_input
    model = RateEstimator(
        reader.vocab,
        reader.hidden,
        cfg.stages,
        cfg.width,
        cfg.heads,
        reader.depth,
        deployed_input=mode,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    step, history, metrics = 0, [], []
    if resume:
        if (
            ck["trace_hash"] != digest
            or (ck["settings"] | {"updates": limit}) != settings
            or ck["step"] > limit
        ):
            raise ValueError(
                "Resume requires the same data and settings, with at least the saved number of updates"
            )
        model.restore_format(ck["config"])
        model.load_state_dict(ck["weights"])
        optimizer.load_state_dict(ck["optimizer"])
        step, history, metrics = ck["step"], ck["training_history"], ck["history"]
        del ck
    else:
        write_json(
            root / "split-rows.json",
            {p: dict(train=g.ids, validation=val[p].ids) for p, g in train.items()},
        )

    def save(step):
        metrics.append(
            dict(step=step, **evaluate(model, reader, val, cfg, device, prompt_cache))
        )
        state = dict(
            architecture="exhaustive_branch_teacher",
            pretraining_loss="ce_deployed_plus_ce_assisted",
            config=model.config,
            weights=model.state_dict(),
            optimizer=optimizer.state_dict(),
            step=step,
            settings=settings,
            trace_hash=digest,
            history=metrics,
            training_history=history,
        )
        tmp = latest.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        tmp.replace(latest)
        if step == 2496 and cfg.width == 512:
            warm = root / "warm-anywhere-2496.pt"
            tmp = warm.with_suffix(".tmp")
            torch.save({k: state[k] for k in ("weights", "config", "settings", "step")}, tmp)
            tmp.replace(warm)
        write_json(root / "metrics.json", dict(training=history, validation=metrics))
        commit()
        print(f"Update {step}: held-out CE {metrics[-1]['ce']:.5f}", flush=True)

    if not resume:
        save(0)
    for step, batch in batches(train, cfg, seed, step, limit):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        traces = replay_batch(
            reader, batch, cfg.branch_chunk, device, prompt_cache=prompt_cache
        )
        loss, terms = packed_loss(model, batch, traces)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        ce, assisted_ce = terms.tolist()
        history.append(dict(step=step, ce=ce, assisted_ce=assisted_ce))
        if step % cfg.eval_interval == 0 or step == limit:
            save(step)
    write_json(
        root / "result.json",
        evaluate(model, reader, val, cfg, device, prompt_cache, full=True),
    )
    commit()
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    example = Path(__file__).resolve().parents[1] / "configs/default.json"
    if not example.is_file():
        example = Path(sysconfig.get_path("data")) / "share/rate-estimator/default.json"
    parser.add_argument("config", type=Path, nargs="?", default=example)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--replay",
        choices=("native", "native_cached", "fused", "fused_cached"),
        default="native",
    )
    args = parser.parse_args()
    print(
        run(
            json.loads(args.config.read_text()),
            args.output,
            args.resume,
            replay=args.replay,
        )
    )


if __name__ == "__main__":
    main()
