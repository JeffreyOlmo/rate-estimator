"""Optimize the whole-window empirical winner distribution."""

import hashlib
import json
import time
from itertools import count
from pathlib import Path

import torch

from .behavior import behavior_loss
from .data import Decoder, ManifestWindows, tokenize_documents
from .metrics import ObservedWinnerRates, PositionWinnerRates
from .model import RateEstimator
from .sampling import candidate_groups, priority_proposal


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False) + "\n")
    tmp.replace(path)


def empirical_ce(logits, targets):
    """Mean over all adjacent-token cut losses, returned separately for each history."""
    batch, histories, positions, vocab = logits.shape
    rows, ids, mass = (t.to(logits.device) for t in targets)
    logp = logits.float().flatten(0, 2).log_softmax(-1)
    losses = logp.new_zeros(batch * histories).index_add(
        0, rows // positions, -mass * logp[rows, ids]
    )
    return losses.reshape(batch, histories) / positions


def score_behaviors(model, bank, subject, ids):
    src, sub = bank.known_tapes(ids, subject)
    # Align training with inference on one supplied prefix: group sampling still
    # batches trajectories, but unrelated peers cannot leak a proposal-dependent cue.
    logits = model.law_logits(src[0], sub[0])
    events, lengths, r, q, p = (a[ids].to(subject.device) for a in bank.observations)
    return behavior_loss(logits, events, r, q, p, lengths, transfer=bank.transfer)


@torch.no_grad()
def validate(model, bank, subject, groups, update, *, plot_root):
    model.eval()
    if bank.behavior is not None:
        scores = [score_behaviors(model, bank, subject, ids)[1] for ids in groups]
        model.train()
        return dict(
            update=update,
            heldout_ce=torch.cat(scores).mean().item(),
            windows=sum(len(group) for group in groups),
        )
    total = 0
    rates = (
        ObservedWinnerRates(model.config["output_vocab"], subject.device)
        if plot_root is not None
        else None
    )
    if plot_root is not None:
        indices = [int(i) for group in groups for i in group]
        position_rates = PositionWinnerRates(
            bank.winners[indices, 1:], model.config["output_vocab"], subject.device
        )
    cut_ce = torch.zeros(
        bank.tokens.size(1) - 1, device=subject.device, dtype=torch.float64
    )
    for ids in groups:
        source, sub = bank.known_tapes(ids, subject)
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=torch.device(subject.device).type == "cuda",
        ):
            logits, _ = model(source, sub)
        labels = bank.winners[ids, 1:].long().to(subject.device)
        nll = torch.nn.functional.cross_entropy(
            logits[0].float().flatten(0, 1), labels.flatten(), reduction="none"
        )
        if rates is not None:
            rates.add(logits[0], labels)
            position_rates.add(logits[0])
        cut_ce += nll.reshape_as(labels).sum(0)
        total += len(ids)
    cut_ce /= total
    metrics = {}
    if rates is not None:
        pile = rates.export()
        metrics["pile_rate_accuracy"] = {k: v["scores"] for k, v in pile.items()}
        save_json(
            plot_root / "terminal-calibration.json",
            dict(update=update, pile=pile, windows=total, cuts=len(cut_ce)),
        )
        save_json(
            plot_root / "position-calibration.json",
            dict(
                run=Path(plot_root).name,
                update=update,
                produced_at=time.time(),
                positions=position_rates.export(),
                windows=total,
            ),
        )
    model.train()
    return dict(
        update=update,
        heldout_ce=float(cut_ce.mean()),
        terminal_ce=float(cut_ce[-1]),
        windows=int(total),
        cut_ce=cut_ce.cpu().tolist(),
        **metrics,
    )


def validation_plateau(validation, min_gain=0.01, patience=256):
    """Wait for a cumulative gain of min_gain within each patience window."""
    anchor = validation[0]
    for record in validation[1:]:
        if record["heldout_ce"] <= anchor["heldout_ce"] - min_gain:
            anchor = record
    return validation[-1]["update"] - anchor["update"] >= patience


def fit(
    root, corpus, updates, seed, *, inputs, training, resume=False, commit=lambda: None
):
    cfg = training
    width, sampling = cfg.width, cfg.sampling
    root = Path(root)
    beginning = time.monotonic()
    previous_elapsed = 0
    history, validation = [], []
    checkpoint = None
    first = 0
    if resume:
        checkpoint = torch.load(
            root / "latest.pt", map_location="cpu", weights_only=True
        )
        first = checkpoint["update"]
        if updates and first >= updates:
            raise ValueError("Requested final update must exceed the checkpoint update")
        previous = json.loads((root / "manifest.json").read_text())
        if (
            previous["config"]["width"] != width
            or previous.get("group_sampling", "priority") != sampling
        ):
            raise ValueError("Resume requires the checkpoint width and sampling scheme")
        if previous["seed"] != seed or previous["corpus"] != str(corpus):
            raise ValueError("Resume requires the same seed, corpus, and groups")
        history = [
            r
            for r in json.loads((root / "history.json").read_text())
            if r["update"] <= first
        ]
        validation = [
            r
            for r in json.loads((root / "validation.json").read_text())
            if r["update"] <= first
        ]
        if not validation or validation[-1]["update"] != first or len(history) != first:
            raise ValueError("Checkpoint and saved metrics disagree")
        if history:
            previous_elapsed = history[-1]["elapsed_seconds"]
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(root / "history.json", [])
        save_json(root / "validation.json", [])

    def status(stage, step):
        save_json(
            root / "result.json",
            dict(
                status="running",
                stage=stage,
                update=step,
                planned_updates=updates or None,
            ),
        )
        commit()

    status("Indexing global training-prefix counts", first)
    if resume and (
        previous.get("inputs") != inputs or previous["training"] != cfg.to_dict()
    ):
        raise ValueError("Resume requires matching input and training configuration")
    data_path = corpus
    if inputs and "tokenization" in inputs:
        if inputs["pretrainer"] == "recorded":
            raise ValueError("A text corpus needs a live pretrainer")
        data_path = tokenize_documents(corpus, root, inputs["tokenization"], resume)
    index = json.loads((Path(data_path) / "manifest.json").read_text())
    signature = hashlib.sha256(
        (Path(data_path) / "manifest.json").read_bytes()
    ).hexdigest()
    if resume and previous.get("corpus_manifest_sha256") != signature:
        raise ValueError("Corpus manifest changed since checkpoint")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    subject = Decoder(inputs["subject"], device)
    source_spec = inputs["pretrainer"]
    source = None if source_spec == "recorded" else Decoder(source_spec, device)
    behavior = inputs.get("behavior")
    if behavior is not None and "tokenization" in inputs:
        raise ValueError("Behavior supervision requires labeled trajectory shards")
    bank = ManifestWindows(
        data_path,
        source,
        subject,
        inputs.get("label_batch", 8),
        root,
        resume,
        behavior=behavior,
    )
    src, sub = bank.known_tapes([0], subject)
    dimensions = (src.size(-1), sub.size(-1), src.size(-2), sub.size(-2), subject.vocab)
    if behavior is not None:
        dimensions = (*dimensions[:-1], len(behavior["names"]) * (1 + bank.transfer))
    del src, sub
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1)
    eval_rng = torch.Generator().manual_seed(seed + 2)
    # Fixed, document-disjoint held-out groups, stratified across input file regions.
    held = candidate_groups(
        len(bank.validation),
        cfg.histories,
        eval_rng,
        "cpu",
        torch.from_numpy(bank.validation),
    )[: cfg.eval_groups]
    held = bank.validation[held.numpy()]
    model = RateEstimator(*dimensions, width=width, heads=cfg.heads).to(subject.device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    n = len(bank.train)
    manifest = dict(
        architecture=model.architecture,
        config=model.config,
        training=cfg.to_dict(),
        inputs=inputs,
        source=index.get("model")
        if inputs["pretrainer"] == "recorded"
        else inputs["pretrainer"],
        source_revision=index.get("model_revision"),
        corpus=str(corpus),
        labeled_windows=len(bank.tokens),
        training_windows=n,
        heldout_split_windows=len(bank.validation),
        eval_windows=int(held.size),
        evaluation_groups=held.tolist(),
        target="Subject greedy winner after one additional real input token; exact window-prefix frequencies across the training split",
        cut_positions=bank.tokens.size(1) - 1,
        cohorts=cfg.histories,
        receiver_count_per_history=1,
        group_sampling=sampling,
        sampler=(
            "corpus-region strata, group CE priority with configured uniform mixing, inverse group proposal on total loss"
            if sampling == "priority"
            else "uniform draw from the same stratified candidate groups, unit loss weight"
        ),
        priority=(
            "last measured all-position CE for visited histories, mean observed CE for unseen histories; detached"
            if sampling == "priority"
            else None
        ),
        source_and_subject_visible_through="last known real token on both native tapes",
        seed=seed,
        updates=updates,
        split="first 64 document hash bits mod 10; bucket 9 reserved for validation",
    )
    if behavior is not None:
        manifest["target"] = (
            "Conditional completed-trajectory behavior rates at every eligible cut"
        )
    manifest["corpus_manifest_sha256"] = signature
    means = torch.zeros(n, dtype=torch.float64)
    seen = torch.zeros(n, dtype=torch.bool)
    groups = None
    if checkpoint is not None:
        # Older checkpoints serialize the same architecture under its original name.
        if previous["architecture"] in RateEstimator.legacy_architectures:
            previous["architecture"] = RateEstimator.architecture
        for key in (
            "architecture",
            "config",
            "evaluation_groups",
            "training_windows",
            "source_revision",
        ):
            if previous[key] != manifest[key]:
                raise ValueError(f"Incompatible resumed run: {key}")
        model.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        sampler = checkpoint.get("sampler")
        if sampler is None:
            # Pilot checkpoints saved AdamW but did not persist group priorities or the RNG.
            rng.manual_seed(seed + 1 + first)
            manifest["sampler_reinitialized_at"] = first
        else:
            means, seen, groups = sampler["means"], sampler["seen"], sampler["groups"]
            rng.set_state(sampler["rng"])
        if "sampler_reinitialized_at" in previous:
            manifest["sampler_reinitialized_at"] = previous["sampler_reinitialized_at"]
        del checkpoint
    manifest["updates"] = updates or None
    manifest["stopping_rule"] = (
        "fixed update budget"
        if updates
        else f"holdout CE improves by {cfg.min_gain} nats within {cfg.patience} updates; evaluate every {cfg.eval_interval}"
    )
    save_json(root / "manifest.json", manifest)
    best = min((v["heldout_ce"] for v in validation), default=float("inf"))
    stop = None
    for step in count(first):
        evaluate = (
            step == 0 or step in (8, 16, updates) or step % cfg.eval_interval == 0
        )
        if evaluate and (not validation or step > validation[-1]["update"]):
            rec = validate(model, bank, subject, held, step, plot_root=root)
            validation.append(rec)
            save_json(root / "validation.json", validation)
            save_json(root / "history.json", history)
            snapshot = dict(
                architecture=model.architecture,
                config=model.config,
                model=model.state_dict(),
                behavior=behavior,
                optimizer=opt.state_dict(),
                update=step,
                seed=seed,
                sampler=dict(
                    means=means, seen=seen, groups=groups, rng=rng.get_state()
                ),
            )
            for name in ["latest.pt"] + (
                ["best.pt"] if rec["heldout_ce"] < best else []
            ):
                tmp = root / (name + ".tmp")
                torch.save(snapshot, tmp)
                tmp.replace(root / name)
            best = min(best, rec["heldout_ce"])
            print(
                dict(stage="validation", update=step, ce=rec["heldout_ce"]), flush=True
            )
            if not updates and validation_plateau(
                validation, cfg.min_gain, cfg.patience
            ):
                stop = "heldout_plateau"
        if updates and step == updates:
            stop = "requested_updates"
        if step % 8 == 0 or stop:
            save_json(root / "history.json", history)
            if stop:
                break
            status("Training", step)
        if groups is None or step % cfg.regroup_interval == 0:
            groups = candidate_groups(
                n, cfg.histories, rng, "cpu", torch.from_numpy(bank.train)
            )
        if sampling == "priority":
            prior = means[seen].mean() if seen.any() else 1.0
            proposal = priority_proposal(
                torch.where(seen, means, prior)[groups].mean(1), cfg.uniform_share
            )
        else:
            proposal = torch.full((len(groups),), 1 / len(groups), dtype=torch.float64)
        chosen = torch.multinomial(proposal, 1, generator=rng).item()
        members = groups[chosen]
        ids = bank.train[members.numpy()]
        if behavior is not None:
            ce, _ = score_behaviors(model, bank, subject, ids)
            auxiliary = ce.new_zeros(())
        else:
            source, sub = bank.known_tapes(ids, subject)
            targets = bank.rates.targets(members.numpy())
            with torch.autocast(
                "cuda",
                dtype=torch.bfloat16,
                enabled=torch.device(subject.device).type == "cuda",
            ):
                logits, msg = model(source, sub)
            ce = empirical_ce(logits, targets)[0]
            auxiliary = msg.float().mean()
            del logits, msg, source, sub
        corr = (
            float(1 / (len(groups) * proposal[chosen]))
            if sampling == "priority"
            else 1.0
        )
        loss = (ce.mean() + cfg.message_weight * auxiliary) * corr
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite global empirical-rate loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip, error_if_nonfinite=True
        )
        opt.step()
        if sampling == "priority":
            means[members] = ce.detach().cpu().double()
            seen[members] = True
        history.append(
            dict(
                update=step + 1,
                loss=float(loss.detach()),
                training_ce=float(ce.detach().mean()) * corr,
                message_mse=float(auxiliary.detach()) * corr,
                group_weight=corr,
                elapsed_seconds=previous_elapsed + round(time.monotonic() - beginning),
            )
        )
        del ce, loss, auxiliary
    result = dict(
        status="running" if stop == "continue" else "complete",
        update=step,
        planned_updates=updates or None,
        stop_reason=stop,
        initial_ce=validation[0]["heldout_ce"],
        final_ce=validation[-1]["heldout_ce"],
        best_ce=best,
        training_windows=n,
        elapsed_seconds=previous_elapsed + round(time.monotonic() - beginning),
    )
    save_json(root / "result.json", result)
    commit()
    return result
