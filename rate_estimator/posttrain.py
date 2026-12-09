"""Posttrain the terminal phrase head and estimator on fixed prompts and recorded responses."""

import argparse
from collections import Counter
from pathlib import Path
import json


def reserved_query(query, vocab):
    """Reserve the same global fifth of ordered queries across prompts and splits."""
    mask = (1 << 64) - 1
    code = 0
    # Preserve the published 1–3 token split. An odd multiplier also retains
    # early tokens in long queries when the subject vocabulary size is even.
    base = vocab if len(query) <= 3 else (vocab | 1)
    for token in query:
        code = (code * base + int(token)) & mask
    x = code ^ (0x647F2397 + len(query))
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return ((x ^ (x >> 31)) % 5) == 0


WINDOW = 50
MAX_QUERY = 3
SEED = 208111


def spans(tokens):
    return {
        tokens[i : i + length]
        for i in range(len(tokens))
        for length in range(1, min(MAX_QUERY, len(tokens) - i) + 1)
    }


def as_response(row):
    return tuple(map(int, row[row >= 0][:WINDOW]))


def occurrence_counts(rows):
    counts = Counter()
    for row in rows:
        counts.update(spans(as_response(row)))
    return counts


def sample_queries(pid, discovery, names, vocab, rng):
    """Use the original independent-span pool and sample two training-eligible parents."""

    def draw(group):
        rows = discovery[group]
        return rows[rng.integers(len(rows))]

    candidates = {q for q in spans(draw(pid)) if not reserved_query(q, vocab)}
    probes = 0
    for _ in range(2400):
        group = pid if rng.random() < 0.75 else names[rng.integers(len(names))]
        row = draw(group)
        length = rng.integers(1, min(len(row), MAX_QUERY) + 1)
        start = rng.integers(len(row) - length + 1)
        q = row[start : start + length]
        if not reserved_query(q, vocab):
            candidates.add(q)
            probes += 1
            if probes == 24:
                break
    pool = sorted(candidates)
    if not pool:
        raise ValueError("Empty training-eligible query pool")
    return [pool[i] for i in rng.choice(len(pool), min(2, len(pool)), replace=False)]


def train(
    source_path, folder, updates=8192, resume=False, until_plateau=True, device="cuda"
):
    import math
    import time
    import numpy as np
    import torch
    import torch.nn.functional as F

    from .model import RateEstimator
    from .rollout import PromptPhraseRollout, query_tensor
    from .data import load_corpus
    from .subject import load_reader
    from .train import write_json as save_json

    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.pt"
    if (resume and not latest.is_file()) or (not resume and any(folder.iterdir())):
        raise ValueError("Expected a fresh run, or a checkpoint to resume")
    source = torch.load(source_path, map_location="cpu", weights_only=True, mmap=True)
    if source["step"] != 2496 or source["config"]["width"] != 512:
        raise ValueError("Unexpected warm start")
    settings = source["settings"]
    subject = settings.get("inputs", settings)["subject"]
    torch.manual_seed(SEED)
    net = PromptPhraseRollout(RateEstimator.from_checkpoint(source), WINDOW).to(device)
    del source
    train_rows, val_rows = load_corpus(settings.get("corpus", settings.get("traces")))
    split = {
        pid: dict(train=g.ids, validation=val_rows[pid].ids)
        for pid, g in train_rows.items()
    }
    if split != json.loads((source_path.parent / "split-rows.json").read_text()):
        raise ValueError("Response split differs from the warm start")
    names = list(train_rows)
    reader = load_reader(subject, device)
    vocab = reader.vocab
    # These features only depend on frozen Qwen and the fixed prompt, never on a response.
    prompt_inputs = {
        pid: reader.deployed_inputs(torch.tensor(g.prompt, device=device))
        for pid, g in train_rows.items()
    }
    del reader
    torch.cuda.empty_cache()
    discovery, outcomes, trials = {}, {}, {}
    panel = []
    for pid in names:
        rows = train_rows[pid].tokens
        discovery[pid] = [as_response(r) for r in rows[::5]]
        outcome_rows = rows[np.arange(len(rows)) % 5 != 0]
        outcomes[pid] = occurrence_counts(outcome_rows)
        trials[pid] = len(outcome_rows)
        val = val_rows[pid].tokens
        for q, hits in sorted(occurrence_counts(val).items()):
            if hits >= 10:
                panel.append((pid, q, hits, len(val)))
    if not panel:
        raise ValueError("No validation queries with ten hits")
    # Fresh Adam moments and a fresh terminal head, as for the historical occurrence fit.
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4)
    start, history, validation = 0, [], []
    if resume:
        ck = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        if ck["settings"]["warm_start"] != str(source_path) or updates < ck["step"]:
            raise ValueError(
                "Resume requires the original warm start and a sufficient update limit"
            )
        net.load_state_dict(ck["weights"])
        optimizer.load_state_dict(ck["optimizer"])
        start, history, validation = ck["step"], ck["training"], ck["validation"]
        del ck
    meta = dict(
        run=folder.name,
        warm_start=str(source_path),
        warm_step=2496,
        window=WINDOW,
        cuts="fixed_prompt",
        subject=subject,
        max_query=MAX_QUERY,
        training_rows=sum(map(len, (g.ids for g in train_rows.values()))),
        outcome_rows=sum(trials.values()),
        validation_rows=sum(len(g.ids) for g in val_rows.values()),
        batch_size=32,
        span_sample_size=2,
        learning_rate=1e-4,
        updates=updates,
        seed=SEED,
        objective="phrase_in_next_50_emitted_tokens",
        estimator=net.estimator.config,
        until_plateau=until_plateau,
    )
    save_json(folder / "settings.json", meta)

    @torch.no_grad()
    def evaluate(step):
        net.eval()
        totals = {}
        for pid in names:
            cases = [(q, h, n) for p, q, h, n in panel if p == pid]
            terminal = net.terminal([prompt_inputs[pid]])
            for offset in range(0, len(cases), 256):
                batch = cases[offset : offset + 256]
                ids = query_tensor([q for q, _, _ in batch], device)
                logits = net.logits(
                    terminal,
                    torch.zeros(len(batch), dtype=torch.long, device=device),
                    ids,
                )
                log_rate = F.logsigmoid(logits.double()).cpu().tolist()
                for (q, h, n), logp in zip(batch, log_rate, strict=True):
                    key = (
                        "heldout_queries"
                        if reserved_query(q, vocab)
                        else "training_eligible_queries"
                    )
                    group = totals.setdefault(key, [0, 0, 0.0])
                    err = abs(logp - math.log(h / n))
                    group[0] += 1
                    group[1] += int(err <= math.log(2))
                    group[2] += err
        row = {
            k: dict(pairs=n, within2=ok / n, mean_abs_log_error=err / n)
            for k, (n, ok, err) in totals.items()
        }
        validation.append(dict(step=step, **row))
        print("Validation", validation[-1], flush=True)

    def stopping_state():
        best = max(
            validation,
            key=lambda r: (
                r["heldout_queries"]["within2"],
                -r["heldout_queries"]["mean_abs_log_error"],
            ),
        )
        anchor = validation[0]
        stale = 0
        for row in validation[1:]:
            if (
                row["heldout_queries"]["within2"]
                >= anchor["heldout_queries"]["within2"] + 0.005
            ):
                anchor = row
                stale = 0
            else:
                stale += 1
        return dict(
            best_step=best["step"],
            checks_without_gain=stale,
            patience=8,
            min_gain=0.005,
            reached=until_plateau and stale >= 8,
        )

    def save_best(step):
        tmp = folder / "best.tmp"
        torch.save(dict(weights=net.state_dict(), settings=meta, step=step), tmp)
        tmp.replace(folder / "best.pt")

    def publish(step, weights=False):
        stop = stopping_state()
        if weights:
            tmp = latest.with_suffix(".tmp")
            torch.save(
                dict(
                    weights=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                    step=step,
                    settings=meta,
                    training=history,
                    validation=validation,
                ),
                tmp,
            )
            tmp.replace(latest)
            if until_plateau and step == stop["best_step"]:
                save_best(step)
        save_json(
            folder / "metrics.json",
            dict(
                training=history,
                validation=validation,
                convergence=stop,
                planned_updates=updates,
            ),
        )

    if not resume:
        evaluate(0)
        publish(0)
    elif until_plateau:
        if start == 192 and not (folder / "update-192.pt").exists():
            torch.save(
                dict(weights=net.state_dict(), settings=meta, step=start),
                folder / "update-192.pt",
            )
        if start == stopping_state()["best_step"]:
            save_best(start)
        publish(start)
    # Run frozen Qwen in its native precision. Allow TF32 for trainable matrix products.
    torch.set_float32_matmul_precision("high")
    for step in range(start + 1, updates + 1):
        tick = time.monotonic()
        net.train()
        rng = np.random.default_rng([SEED, step])
        prompt_draws = rng.choice(names, size=32)
        unique = list(dict.fromkeys(prompt_draws))
        parent_queries, labels, indices, weights = [], [], [], []
        for pid in prompt_draws:
            parents = sample_queries(pid, discovery, names, vocab, rng)
            for parent in parents:
                prefixes = [
                    parent[:j]
                    for j in range(1, len(parent) + 1)
                    if not reserved_query(parent[:j], vocab)
                ]
                for q in prefixes:
                    parent_queries.append(q)
                    indices.append(unique.index(pid))
                    labels.append(outcomes[pid][q] / trials[pid])
                    weights.append(
                        1 / (len(prompt_draws) * len(parents) * len(prefixes))
                    )
        optimizer.zero_grad(set_to_none=True)
        logits = net(
            [prompt_inputs[p] for p in unique],
            torch.tensor(indices, device=device),
            query_tensor(parent_queries, device),
        )
        target = logits.new_tensor(labels)
        loss = (
            F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            * logits.new_tensor(weights)
        ).sum()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 5.0, error_if_nonfinite=True
        )
        optimizer.step()
        history.append(
            dict(
                step=step,
                ce=loss.item(),
                grad_norm=grad.item(),
                seconds=time.monotonic() - tick,
            )
        )
        if step == 1 or step % 8 == 0:
            print("Update", history[-1], flush=True)
        if step % 32 == 0 or step == updates:
            evaluate(step)
            publish(step, weights=True)
            if stopping_state()["reached"]:
                break
        elif step == 1 or step % 8 == 0:
            publish(step)
    return validation[-1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--warm-start",
        type=Path,
        default=Path("runs/posteriorbench-greedy/warm-anywhere-2496.pt"),
    )
    p.add_argument("--output", type=Path, default=Path("runs/phrase-rollout"))
    p.add_argument("--updates", type=int, default=8192)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    import torch

    train(
        args.warm_start.resolve(),
        args.output,
        args.updates,
        args.resume,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


if __name__ == "__main__":
    main()
