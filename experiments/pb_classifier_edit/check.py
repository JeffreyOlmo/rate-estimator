"""Independent CPU relabeling and paired stratified uncertainty for the frozen edit."""

import csv
import json
import hashlib

import numpy as np
from safetensors.numpy import load_file
from scipy.stats import binomtest
from tokenizers import Tokenizer

from experiments.interpreter_study.behaviors import BEHAVIORS, STOP, SOURCE, classify
from .panel import FOCUS, LABELS, OUT, SEED


def compare(blocks, seed):
    # Integer counts (neither, gained, lost, both). Keep one stratum per prompt.
    h = np.array([np.bincount(2 * a[0] + a[1], minlength=4) for a in blocks])
    sizes = h.sum(1)
    assert len(set(sizes)) == 1
    _, gain, loss, both = map(int, h.sum(0))
    n = int(sizes.sum())
    before = loss + both
    after = gain + both
    r = dict(
        n=n,
        before_hits=before,
        after_hits=after,
        before_rate=before / n,
        after_rate=after / n,
        ratio=after / before if before else None,
        gained=gain,
        lost=loss,
        delta_pp=100 * (gain - loss) / n,
        paired_p=binomtest(gain, gain + loss, 0.5).pvalue if gain + loss else 1.0,
    )
    # Avoid a degenerate bootstrap CI on extremely sparse transitions.
    if gain + loss >= 10:
        rng = np.random.default_rng(seed)
        boot = sum(rng.multinomial(int(a.sum()), a / a.sum(), size=30000) for a in h)
        change = 100 * (boot[:, 1] - boot[:, 2]) / n
        r["lo_pp"], r["hi_pp"] = np.quantile(change, [0.025, 0.975])
        if before >= 10 and after >= 10:
            ratio = (boot[:, 1] + boot[:, 3]) / np.maximum(boot[:, 2] + boot[:, 3], 1)
            r["lo_ratio"], r["hi_ratio"] = np.quantile(ratio, [0.025, 0.975])
    return r


def verify(tok, arm, pid, edited, seed):
    with np.load(arm / (pid + ".npz")) as z:
        assert str(z["weight"]) == edited and z["seed"] == seed
        y = z["draws"]
        assert np.array_equal(
            z["prompt"], np.load(OUT / "banks" / (pid + ".npz"))["prompt"]
        )
        end = np.isin(y, STOP)
        prior = np.cumsum(end, axis=-1) - end
        np.testing.assert_array_equal(prior > 0, y == -1)
        assert (y >= -1).all() and y.shape[-1] == 50
        path = np.concatenate(
            [np.broadcast_to(z["prompt"], (*y.shape[:2], len(z["prompt"]))), y], axis=-1
        )
        valid = ~((path[:, :, :-1] == 21826) & (path[:, :, 1:] == 1636)).any(-1)
        np.testing.assert_array_equal(z["keep"], valid)
        assert (
            valid.all()
        ), "If any rows are dropped, compute arm-specific denominators first."
        order = [BEHAVIORS.index(x) for x in LABELS]
        out = np.stack([classify(tok, rows.tolist())[:, order] for rows in y])
        np.testing.assert_array_equal(out, z["labels"])
        return out


def frozen_values(values, pid, openings):
    """Change the observed opening distribution while holding the neural V fixed."""
    i = list(values["names"]).index(pid)
    pairs = values["pairs"][i]
    assert list(values["labels"]) == list(LABELS) and (pairs[-1] == -2).all()
    mapping = {tuple(p): j for j, p in enumerate(pairs[:-1])}
    ids = np.array(
        [[mapping.get(tuple(p), len(mapping)) for p in arm] for arm in openings]
    )
    return values["v"][i][ids].mean(axis=1)


def report():
    tok = Tokenizer.from_file(str(SOURCE / "qwen/tokenizer.json"))
    trial = OUT / "trial"
    info = json.loads((trial / "edit.json").read_text())
    assert info["labels"] == list(LABELS) and info["prompts"] == list(FOCUS)
    w = load_file(trial / "replacement.safetensors")[
        "model.language_model.layers.23.mlp.down_proj.weight"
    ]
    assert hashlib.sha256(w.tobytes()).hexdigest() == info["edited"]
    data = [
        verify(tok, trial, p, info["edited"], SEED + i + 1) for i, p in enumerate(FOCUS)
    ]
    assert all(v.shape == (2, info["draws"], 7) for v in data)
    # This is a descriptive check under shared sampling noise. The edit can
    # change the suffix distribution even when the first two tokens agree.
    same = []
    frozen = []
    with np.load(OUT / "learned.npz") as values:
        for pid in FOCUS:
            with np.load(trial / (pid + ".npz")) as z:
                x = z["draws"][:, :, :2]
                same.append((x[0] == x[1]).all(1))
                frozen.append(frozen_values(values, pid, x))
    rows = []
    for idx, prompt in enumerate([*FOCUS, "pooled"]):
        sl = list(range(len(data))) if prompt == "pooled" else [idx]
        for j, k in enumerate(LABELS):
            result = compare([data[i][:, :, j] for i in sl], SEED + idx * 100 + j)
            diff = np.concatenate([data[i][1, :, j] - data[i][0, :, j] for i in sl])
            kept = np.concatenate([same[i] for i in sl])
            fixed_v = np.mean([frozen[i][:, j] for i in sl], axis=0)
            result.update(
                same_opening=int(kept.sum()),
                gained_same=int((diff[kept] == 1).sum()),
                lost_same=int((diff[kept] == -1).sum()),
                frozen_value_before=fixed_v[0],
                frozen_value_after=fixed_v[1],
            )
            if j < 3:
                result["predicted_before"] = np.mean([info["base"][j][i] for i in sl])
                result["predicted_after"] = np.mean(
                    [info["prediction"]["rates"][j][i] for i in sl]
                )
            rows.append(dict(prompt=prompt, behavior=k, **result))
            if prompt == "pooled" or j == 0:
                print(json.dumps(rows[-1]))
    with (trial / "checked.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    report()
