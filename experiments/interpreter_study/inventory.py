"""Audit the archived study, summarize timing, and count optimizer updates once."""

import argparse
from pathlib import Path
import hashlib
import json
import numpy as np

from .analysis import DATA, LAWS, completed, table


def elapsed(rows):
    prev = total = 0.0
    for r in rows:
        t = r["seconds"]
        if t < prev:
            total += prev
        prev = t
    return total + prev


def budgets():
    tracks = {}
    for folder, spec, result in completed(["gelu", "finite", "meta", "qtrain"]):
        items = result if "arms" in spec["config"] else {folder.name: result}
        if "arms" in spec["config"]:
            assert set(items) == {a["name"] for a in spec["config"]["arms"]}
        for name, info in items.items():
            assert name not in tracks
            rows = info["history"]
            steps = [r["step"] for r in rows]
            assert steps == sorted(set(steps)) and len(rows) > 1
            cfg = info["config"]
            assert cfg["steps"] >= steps[-1]
            if "best_step" in info:
                key = "kl" if spec["stage"] == "meta" else "nll"
                selected = min(rows, key=lambda r: r[key])
                assert (
                    selected["step"] == info["best_step"]
                    and selected[key] == info["best"]
                )
            tracks[name] = (folder.name, spec["stage"], info)
    output = []
    for name, (job, stage, info) in tracks.items():
        cfg = info["config"]
        hist = info["history"]
        size = len(hist)
        begin = 0
        if cfg.get("resume"):
            source = tracks[cfg["resume"]][2]["history"]
            size -= len(source)
            assert source == hist[: len(source)]
            assert size > 0
            begin = source[-1]["step"]
        end = hist[-1]["step"]
        output.append(
            dict(
                run=name,
                batch_name=job,
                stage=stage,
                batch=cfg["batch"],
                parent=cfg.get("resume"),
                starting_updates=begin,
                final_updates=end,
                added_updates=end - begin,
                added_examples=(end - begin) * cfg["batch"],
                added_seconds=elapsed(hist[-size:]),
                added_target_positions=sum(a.get("positions", 0) for a in hist[-size:])
                or None,
                selected=info.get("best_step", end),
                requested=cfg["steps"],
                stop=info.get("stop", "fixed"),
                selected_at_end=info.get("best_step", end) == end,
            )
        )
    table("increments", output)


def timing():
    learn = []
    costs = []
    match = []
    for folder, spec, result in completed(["timing", "teachers"]):
        c = spec["config"]
        if spec["stage"] == "teachers":
            assert result["exact_replay"]
            if c.get("compare"):
                assert c["compare"] == result["identical_subjects"]
            base = result["timings"]["pretrain_only_seconds"]
            joint = result["timings"]["joint_seconds"]
            fit = result["online"]
            match.append(
                dict(
                    name=folder.name,
                    seed=result["seed"],
                    access=fit["access"],
                    teacher_parameters=result["teacher_params"],
                    student_parameters=result["interpreter_params"],
                    samples_per_teacher=result["train_samples_per_teacher"],
                    batch=fit["batch"],
                    seconds_solo=base,
                    seconds_joint=joint,
                    ratio=joint / base,
                    exact_replay=result["exact_replay"],
                    verified_against=c.get("compare"),
                )
            )
        else:
            for name, obs in result.items():
                if name == "inference":
                    for r in obs:
                        for method, t in r.items():
                            if method in ("law", "batch"):
                                continue
                            costs.append(
                                dict(
                                    graph=c.get("optimized", False),
                                    law=r["law"],
                                    batch=r["batch"],
                                    method=method,
                                    median_ms=t["median"],
                                    ratio=t["median"] / r["one_pass"]["median"],
                                    low_ms=min(t["milliseconds"]),
                                    high_ms=max(t["milliseconds"]),
                                )
                            )
                else:
                    learn.append(
                        dict(
                            name=name,
                            median_ms=obs["median"],
                            low_ms=min(obs["milliseconds"]),
                            high_ms=max(obs["milliseconds"]),
                            iterations=obs["iterations"],
                        )
                    )
    table("latency", costs)
    table("step_time", learn)
    table("simultaneous", match)


def screens():
    records = []
    for folder, spec, result in completed(
        ["other", "prepare", "reference", "expand", "panel"]
    ):
        assert set(result) == set(LAWS)
        for k, rec in result.items():
            s = spec["stage"]
            fields = dict(run=folder.name, stage=s, law=k)
            if s in ("prepare", "reference"):
                for part, meta in rec["files"].items():
                    records.append(
                        dict(
                            **fields,
                            split=part,
                            n=rec["n"],
                            m=rec["m"],
                            rows=meta["n"],
                            digest=meta["digest"],
                            removed=rec.get(part + "_dropped")
                            if s == "prepare"
                            else None,
                        )
                    )
                for name, count in rec.items():
                    if name.endswith("_dropped") and s == "reference":
                        records.append(
                            dict(**fields, split="source_" + name[:-8], removed=count)
                        )
            elif s == "panel":
                records.append(
                    dict(
                        **fields,
                        split="queries",
                        n=rec["n"],
                        m=rec["m"],
                        rows=rec["queries"],
                        removed=rec["bad"],
                        digest=rec["sha256"],
                    )
                )
            elif s == "other":
                for key in ("uniform", "other", "pile"):
                    item = rec[key]
                    records.append(
                        dict(
                            **fields,
                            split=key,
                            rows=item["n"],
                            removed=item["removed"],
                            digest=item["sha256"],
                        )
                    )
            else:
                records.append(
                    dict(
                        **fields,
                        split="extra",
                        rows=rec["n"],
                        removed=rec["removed"],
                        digest=rec["digest"],
                    )
                )
    table("screening", records)


def inventory():
    rows = []
    for req in sorted(DATA.glob("*/request.json")):
        meta = json.loads(req.read_text())
        folder = req.parent
        assert folder.name == meta["config"]["name"]
        files = sorted(folder.iterdir())
        rows.append(
            dict(
                batch_name=folder.name,
                stage=meta["stage"],
                complete=(folder / "summary.json").is_file(),
                arm_entries=len(meta["config"].get("arms", [])),
                arrays=sum(f.suffix == ".npz" for f in files),
                kilobytes=sum(f.stat().st_size for f in files) / 1000,
            )
        )
    table("batches", rows)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def manifest():
    root = Path(__file__).resolve().parents[2]
    files = []
    for folder in (Path(__file__).parent, DATA):
        for p in sorted(folder.rglob("*")):
            if (
                not p.is_file()
                or p.name in ("files.csv", "id.txt")
                or p.suffix not in (".json", ".py", ".npz", ".csv", ".md", ".png")
            ):
                continue
            if p.suffix == ".npz":
                with np.load(p, allow_pickle=False) as data:
                    for key, v in data.items():
                        if v.dtype.kind == "f" and not np.isfinite(v).all():
                            raise ArithmeticError((p, key))
            files.append(
                dict(
                    path=str(p.relative_to(root)),
                    bytes=p.stat().st_size,
                    sha256=digest(p),
                )
            )
    table("files", files)


def summarize():
    inventory()
    budgets()
    timing()
    screens()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", action="store_true")
    args = parser.parse_args()
    summarize()
    if args.manifest:
        manifest()
