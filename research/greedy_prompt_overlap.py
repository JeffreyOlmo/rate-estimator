"""Matched resampling of the last two greedy panels, plus a separate 10M count audit."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from experiments.checkpoint_grid import greedy_fit
from experiments.rare_arc.qwen import native
from .greedy_grid_bounds import ROOT, SCRATCH, read
from .greedy_local_correction import local_rates, score


def large():
    folder = (
        ROOT / "qwen_dashboard_cache/checkpoint_grid_qwen_learning_eval_1216a_fixed"
    )
    cfg = json.loads((folder / "config.json").read_text())
    manifest = ROOT / cfg["dataset"] / "manifest.json"
    assert native.sha(manifest) == cfg["manifest_sha256"]
    pop = json.loads(manifest.read_text())["eligible"][2]
    data = read(folder / "support.pt")
    c = data["counts"]
    assert int(c.sum()) == 10_000_000 and native.safe(data["keys"]).all()
    out = dict(
        pool=pop,
        n=int(c.sum()),
        distinct=len(c),
        singletons=int((c == 1).sum()),
        at_least_ten=int((c >= 10).sum()),
    )
    for arm in ["fixed_greedy", "fixed_annealed"]:
        q = read(folder / (arm + ".pt")).double().exp()
        out[arm] = dict(
            below_half_finite_pool_lower_bound=float(
                (q < c.double() / (2 * pop)).double().mean()
            ),
            median_singleton_minimum_underfactor=float(
                (1 / (pop * q[c == 1])).median()
            ),
        )
    return out


@torch.inference_mode()
def small():
    cfg = json.loads((SCRATCH / "config.json").read_text())
    assert 2040 in cfg["training"] and 2048 in cfg["testing"]
    bank = ROOT / cfg["bank"]
    assert json.loads((bank / "config.json").read_text())["distinct_prompts"] == 1024
    w = read(bank / "winners.pt")
    assert w.shape == (257, 1024, 5) and native.safe(w).all()
    x, y = [list(map(tuple, row.tolist())) for row in w[-2:]]
    a, b = Counter(x), Counter(y)
    single = [i for i in range(len(y)) if b[y[i]] == 1]
    report = dict(
        n=len(x),
        same_output=sum(i == j for i, j in zip(x, y)),
        singletons=len(single),
        previous_same_prompt_only=sum(a[y[i]] == 1 and x[i] == y[i] for i in single),
        previous_other_prompt=sum(a[y[i]] > (x[i] == y[i]) for i in single),
    )
    keys = sorted(a.keys() | b.keys())
    net, records = greedy_fit.restore(SCRATCH, ROOT)
    q = score(net, net.memory(records), [(256, *k) for k in keys]).exp()
    assert q.sum() < 1
    idx = {k: i for i, k in enumerate(keys)}
    old = torch.tensor([idx[k] for k in x])
    new = torch.tensor([idx[k] for k in y])

    def law(ids):
        return torch.bincount(ids, minlength=len(keys)).double() / len(ids)

    rng = np.random.default_rng(20261216)
    values = defaultdict(list)
    for _ in range(500):
        perm = torch.from_numpy(rng.permutation(1024))
        left, right = perm.chunk(2)
        truth = law(new[left])
        pos = truth > 0
        same = law(old[left])
        other = law(old[right])
        for arm, r in [
            ("network", q),
            ("same_histogram", same),
            ("disjoint_histogram", other),
            ("same_correction", local_rates(q, same)),
            ("disjoint_correction", local_rates(q, other)),
        ]:
            ok = (r >= truth / 2) & (r <= truth * 2)
            ce = float(-(truth[pos] @ r[pos].log())) if (r[pos] > 0).all() else np.nan
            values[arm].append(
                [
                    float(ok[pos].double().mean()),
                    1 - float(torch.minimum(r, truth).sum()),
                    ce,
                ]
            )
    report["mean_over_500"] = {}
    for arm, v in values.items():
        h, t, ce = np.mean(v, axis=0)
        report["mean_over_500"][arm] = dict(
            distinct_within_two=h,
            tv=t,
            ce_nats_per_sequence=ce if np.isfinite(ce) else None,
        )
    return report


if __name__ == "__main__":
    torch.set_num_threads(4)
    out = dict(large=large(), small=small())
    result = json.dumps(out, allow_nan=False, indent=2)
    print(result)
    Path(__file__).with_suffix(".json").write_text(result + "\n")
