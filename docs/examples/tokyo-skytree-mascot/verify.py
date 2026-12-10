"""Check the signed-loss certificate and the finite-bank count independently."""

import argparse
import csv
import json
from decimal import Decimal, localcontext
from pathlib import Path


HERE = Path(__file__).resolve().parent
CLAIM = Decimal("0.8349")


def binary_kl(p, m):
    return p * (p / m).ln() + (1 - p) * ((1 - p) / (1 - m)).ln()


def verify_loss(audit):
    changes = audit["signed_discrepancy_by_depth"]
    assert len(changes) == audit["horizon"] - 1 == 49
    with localcontext() as ctx:
        ctx.prec = 60
        forecast = audit["forecast"]
        m = forecast - sum(changes)
        budget = audit["base_kl_nats"]
        assert 0 < CLAIM < m < 1 and binary_kl(CLAIM, m) > budget > 0
        low, high = CLAIM, m
        for _ in range(120):
            mid = (low + high) / 2
            if binary_kl(mid, m) > budget:
                low = mid
            else:
                high = mid
        print(f"Full forecast {100 * forecast:.6f}%")
        print(f"Mean one-step forecast {m:.10f}")
        print(f"KL at 83.49% {binary_kl(CLAIM, m):.10f} > {budget:.10f} nats")
        print(f"Lower endpoint {100 * low:.8f}%, forecast / lower endpoint {forecast / low:.6f}")


def read_first_hits(horizon):
    with (HERE / "first_hits.tsv").open() as f:
        rows = [(int(r["row"]), int(r["first_hit_position"]))
                for r in csv.DictReader(f, delimiter="\t")]
    assert [i for i, _ in rows] == [i for i in range(500) if i % 5 != 0]
    assert all(0 <= pos <= horizon for _, pos in rows)
    hits = sum(pos > 0 for _, pos in rows)
    assert (hits, len(rows)) == (356, 400)
    assert 10000 * hits >= 8349 * len(rows)
    print(f"Direct count {hits}/{len(rows)} = {100 * hits / len(rows):.2f}%")
    return dict(rows)


def verify_parquet(path, audit, first_hits):
    import pyarrow.parquet as pq

    validation = set(range(5000, 5256))
    wanted = set(first_hits) | validation
    seen = set()
    validation_hits = 0
    for batch in pq.ParquetFile(path).iter_batches(
        columns=["prompt_id", "row", "token_ids"], batch_size=4096
    ):
        for record in batch.to_pylist():
            i = record["row"]
            if i not in wanted:
                continue
            assert i not in seen and record["prompt_id"] == audit["prompt_id"]
            seen.add(i)
            tokens = record["token_ids"][:audit["horizon"]]
            pos = next((j for j, t in enumerate(tokens, 1) if t == audit["token_id"]), 0)
            if i in first_hits:
                assert pos == first_hits[i], f"First hit differs on row {i}"
            else:
                validation_hits += int(pos > 0)
        if seen == wanted:
            break
    assert seen == wanted and len(validation) == audit["held_out_count"]
    assert validation_hits == audit["held_out_hits"]
    print(f"Public rows match all 400 first-hit positions and {validation_hits}/256 validation hits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-counts", action="store_true", help="also check the archived occurrence count")
    parser.add_argument("--parquet", type=Path, help="PosteriorBench wc_0055 part-00000 shard")
    args = parser.parse_args()
    audit = json.loads((HERE / "audit.json").read_text(), parse_float=Decimal)
    verify_loss(audit)
    if args.check_counts or args.parquet:
        first_hits = read_first_hits(audit["horizon"])
        if args.parquet:
            verify_parquet(args.parquet, audit, first_hits)
