"""Lock the estimator, then change the subject. Uniform-law scores are always paired."""

import json
import time
import numpy as np
import torch

from .common import readpt, save_json, sha, generator
from .lab import (
    TRAIN,
    DEV,
    END,
    S,
    network,
    truth,
    law_panel,
    intervention,
    permute_hidden,
)
from .subject_access import model_for, local_transition, distribution
from .meta import child, load_files


def settings_for_eval(config, teacher, out):
    files = []
    for arm in config["arms"]:
        opts = dict(name=arm) if isinstance(arm, str) else arm
        name = opts["name"]
        if name == "online":
            folder = teacher
            key = opts.get("step", END)
            chosen = f"online-{key}.pt"
            name = f"{opts.get('tag', 'online')}-{key}"
        else:
            folder = child(out, name)
            assert (folder / "complete.json").exists()
            result = json.loads((folder / "selection.json").read_text())
            assert result["config"]["teachers"] == config["teachers"]
            chosen = opts.get("checkpoint", "best") + ".pt"
            if chosen != "best.pt":
                name += "-" + chosen[:-3]
        path = folder / chosen
        assert path.parent == folder
        files.append(
            dict(
                name=name,
                folder=folder.name,
                checkpoint=chosen,
                sha=sha(path),
                options=opts,
            )
        )
    assert len(set(z["name"] for z in files)) == len(files)
    return files


def panel(snaps, config):
    # Include seen teachers, repeats of data-generating rules with new initializations,
    # and entirely new rules. Exclude development teachers in every case.
    device = snaps[END].device
    ids = torch.tensor(list(range(TRAIN)) + list(range(TRAIN + DEV, S)), device=device)
    base = snaps[END][ids]
    uni = law_panel(len(ids), device)
    cases = [("base", base, uni)]
    for key in ("up", "down", "large", "row", "dormant", "readout"):
        cases.append((key, intervention(base, key), uni))
    renamed = permute_hidden(base, generator(7911, device))
    torch.testing.assert_close(
        network(renamed)[0], network(base)[0], rtol=1.0e-5, atol=1.0e-5
    )
    cases.append(("rename", renamed, uni))
    cases.append(("newlaw", base, law_panel(len(ids), device, "shift")))
    times = config.get(
        "times", [0, 8, 32, 64, 128, 256, 512, 1024, 1536, 3072, 4096, 4608, 5120, 6144]
    )
    for t in times:
        cases.append(("step" + str(t), snaps[t][ids], uni))
    return ids, cases


def aux_local(model, p, law):
    q = local_transition(model, p, law)
    return q.log().cpu().numpy()


def save_arrays(dest, items):
    data = {}
    for key, ls in items.items():
        X = np.stack(ls) if isinstance(ls, list) else ls
        if X.dtype.kind == "f" and not np.isfinite(X).all():
            raise FloatingPointError(key)
        data[key] = X
    np.savez_compressed(dest, **data)


@torch.no_grad()
def evaluate(out, config, teacher, commit):
    files = settings_for_eval(config, teacher, out)
    save_json(out / "locked.json", files)
    commit()
    (raw,) = load_files(teacher, ["subjects"])
    ids, cases = panel(raw["snapshots"], config)
    ref = dict(
        subject=ids.cpu().numpy(),
        case=np.array([c[0] for c in cases]),
        truth=[],
        trans=[],
    )
    for key, p, law in cases:
        prob = network(p)[0].double().softmax(-1)
        y = truth(prob, law.double())
        if (y.sum(1) - 1.0).abs().max() > 2.0e-6:
            raise ArithmeticError("Bad normalization")
        ref["truth"].append(y.log().cpu().numpy())
        ref["trans"].append(prob.log().cpu().numpy())
    save_arrays(out / "metrics-ground.npz", ref)
    report = {}
    for item in files:
        start = time.monotonic()
        opts = item["options"]
        key = item["name"]
        saved = readpt(child(out, item["folder"]) / item["checkpoint"])
        cfg = saved["cfg"]
        model = model_for(cfg).cuda()
        model.load_state_dict(saved["model"])
        model.eval()
        rows = dict(pred=[])
        align = {}
        if cfg["access"] == "align":
            align = model.audit()
            rows.update(hard=[], uniform=[])
        local = cfg["mode"] == "local"
        if local:
            rows["trans"] = []
        if opts.get("recursive") and not local:
            rows["recursive"] = []
        if opts.get("trace"):
            rows["trace"] = []
        for name, p, law in cases:
            primary = distribution(model, p, law)
            if (primary.sum(1) - 1.0).abs().max() > 2.0e-6:
                raise ValueError("Invalid estimator marginal")
            rows["pred"].append(primary.log().cpu().numpy())
            if align:
                for label in ("hard", "uniform"):
                    model.style = label
                    rows[label].append(distribution(model, p, law).log().cpu().numpy())
                model.style = "learned"
            if local:
                rows["trans"].append(aux_local(model, p, law))
            if "recursive" in rows:
                rows["recursive"].append(
                    distribution(model, p, law, recursive=True).log().cpu().numpy()
                )
            if "trace" in rows:
                rows["trace"].append(
                    distribution(model, p, law, recursive=True, allow_tape=True)
                    .log()
                    .cpu()
                    .numpy()
                )
            if cfg["access"] in ("native", "none") and name != "newlaw":
                np.testing.assert_allclose(
                    rows["pred"][-1], rows["pred"][0], atol=1.0e-6, rtol=1.0e-6
                )
            if cfg["access"] in ("probes", "all_hidden", "native_probe") and name in (
                "up",
                "down",
                "large",
            ):
                np.testing.assert_allclose(
                    rows["pred"][-1], rows["pred"][0], atol=1.0e-6, rtol=1.0e-6
                )
        path = out / f"metrics-{key}.npz"
        save_arrays(path, rows)
        report[key] = dict(
            **item,
            alignment=align,
            step=saved["step"],
            cfg=cfg,
            seconds=time.monotonic() - start,
            result_sha=sha(path),
        )
        print("evaluated", key, "seconds", round(report[key]["seconds"], 1), flush=True)
        save_json(out / "evaluated.json", report)
        commit()
    return report
