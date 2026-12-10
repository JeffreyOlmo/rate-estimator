"""Recompute the native root comparison and the first-two-token event bounds."""
import gzip
import hashlib
import json
import math
import struct
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(name, format_string, expected_sha, size):
    raw = gzip.decompress((HERE / name).read_bytes())
    assert len(raw) == struct.calcsize(format_string) * size
    assert hashlib.sha256(raw).hexdigest() == expected_sha
    return struct.iter_unpack(format_string, raw)


def decimal(ratio):
    return Decimal(ratio.numerator) / Decimal(ratio.denominator)


def main():
    meta = json.loads((HERE / "native-root.json").read_text())
    print(f"Query {meta['token']!r}, ID {meta['token_id']}, checkpoint {meta['checkpoint_step']}")
    n = meta["vocab_size"]
    root = table("native-children.bin.gz", "<fd", meta["table_sha256"], n)
    edges = table("two-position.bin.gz", "<dd", meta["two_position_sha256"], n)
    weight_sum = Fraction(0)
    weighted_child = Fraction(0)
    weighted_hit = Fraction(0)
    weighted_stop = Fraction(0)
    for token, ((weight, child), (hit, stop)) in enumerate(zip(root, edges, strict=True)):
        assert 0 <= weight <= 1 and 0 <= child <= 1 and 0 <= hit <= 1 and 0 <= stop <= 1
        assert hit + stop <= 1 + 1e-15
        if token == meta["token_id"]:
            assert (child, hit, stop) == (1, 1, 0)
        if token in meta["stop_ids"]:
            assert (child, hit, stop) == (0, 0, 1)
        w = Fraction(weight)
        weight_sum += w
        weighted_child += w * Fraction(child)
        weighted_hit += w * Fraction(hit)
        weighted_stop += w * Fraction(stop)
    assert math.isclose(float(weight_sum), 1, abs_tol=2e-6)
    mixture = weighted_child / weight_sum
    delta = Fraction(meta["parent"]) - mixture
    assert str(mixture) == meta["exact_mixture_from_table"]
    assert str(delta) == meta["exact_signed_difference_from_table"]
    with localcontext() as ctx:
        ctx.prec = 48
        b, q = decimal(mixture), decimal(Fraction(meta["parent"]))
        ce = -b * q.ln() - (1 - b) * (1 - q).ln()
        kl = b * (b / q).ln() + (1 - b) * ((1 - b) / (1 - q)).ln()
        assert abs(ce - Decimal(str(meta["cross_entropy_nats"]))) < Decimal("1e-14")
        assert abs(kl - Decimal(str(meta["excess_ce_nats"]))) < Decimal("1e-14")
        print(f"Tokens {n}, parent {q:.12f}, child mixture {b:.12f}")
        print(f"Parent minus child mixture {decimal(delta):+.12f}")
        print(f"Binary cross-entropy {ce:.12f} nats, excess CE {kl:.12f} nats")
        hit = decimal(weighted_hit / weight_sum)
        upper = 1 - decimal(weighted_stop / weight_sum)
        # The second-token file stores rounded double ratios of nonnegative float32
        # entries to their sum over the vocabulary. The note derives this allowance.
        slack = Decimal("1e-10")
        lower = hit - slack
        assert lower > 0 and lower <= upper
        assert abs(hit - Decimal(str(meta["hit_by_two"]))) < Decimal("1e-14")
        print(f"Hit by token two {hit:.12f}, stopped without hit by then {1-upper:.12f}")
        print(f"50-token occurrence enclosed by [{lower:.12f}, {min(Decimal(1), upper+slack):.12f}]")
        print(f"Exact child mixture as a fraction of the saved numerical values: {mixture}")


if __name__ == "__main__":
    main()
