"""Create disjoint four-choice sets from the pinned Hendrycks MATH release.

Offline preprocessing only. Every group of four shares ordered choices. The
four correct answers are all different, so every choice-only policy has the
same expected score. Training and validation never draw options from test.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

SOURCE = "https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval"
REVISION = "0530c78699ea5e8eb5530600900e1f328b48acad"
SHA256 = {
    "train": "eca6e667f4305dd5e5ba09b4fd55e7f3174a0fbe361cdfd4c44758b593a76933",
    "test": "7dca8d6e41af88ecf82f2b5f36eb5530e083aaaa86ee325f62bd5c31535178c6",
}
TOKENIZER_SHA = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
TOKENIZER = Path("data/qwen/tokenizer.json")
OUT = Path("artifacts/qwen_prefix_math_data")
PROBLEMS_SHA = "87dc78e7411ea9a0a3287dd0de94a8f6d322d45106d83f441c2fd8ec82561d16"
SEED = 151216
SKIP = re.compile(
    r"\[asy\]|\\begin\{|\\boxed|diagram|shown|graph|image|figure|choices?|"
    r"\(a\)|answer is|which of the following|<\||multiple answers|select all",
    re.I,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def template(problem):
    return re.sub(r"\d+", "#", "".join(problem.lower().split()))


def extract(raw):
    question = raw["problem"].strip()
    level = raw["level"].split()[-1]
    if level not in "12345" or len(level) != 1 or not question or SKIP.search(question):
        return
    solution = raw["solution"]
    # Avoid guessing at LaTeX normalization, units, and multipart answers.
    if solution.count(r"\boxed") != 1:
        return
    match = re.search(r"\\boxed\{(0|[1-9][0-9]{0,4})\}", solution)
    if match:
        return question, int(level), match[1]


def safe(tokens):
    return all(a != 21826 or b != 1636 for a, b in zip(tokens, tokens[1:]))


def grouped(rows, rng):
    # Greedy highest-count-first pairing keeps frequent small integers from
    # exhausting alternatives. Randomize ties and the presentation order.
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        buckets[row["level"], len(row["answer"])][row["answer"]].append(row)
    result = defaultdict(list)
    for (level, _), bank in sorted(buckets.items()):
        for values in bank.values():
            rng.shuffle(values)
        while len(bank) >= 4:
            keys = list(bank)
            rng.shuffle(keys)
            choices = sorted(keys, key=lambda k: -len(bank[k]))[:4]
            rng.shuffle(choices)
            out = []
            for label, value in enumerate(choices):
                row = bank[value].pop()
                if not bank[value]:
                    del bank[value]
                if row.pop("answer") != value:
                    raise ValueError("Inconsistent choice label")
                out.append(dict(**row, choices=choices, label=label))
            result[level].append(out)
    for groups in result.values():
        rng.shuffle(groups)
    return result


def partition(train, test, rng):
    # Every block of 32 in the two math splits includes four L4 groups and
    # four L5 groups. The other two splits are sampled from the unused train
    # groups only. Shuffle within each block so row index does not give the label.
    def hard(pool, limit):
        n = 4 * min(limit // 32, len(pool[4]) // 4, len(pool[5]) // 4)
        return [pool[level].pop() for _ in range(n) for level in (4, 5)]

    groups = {"train": hard(train, 512), "test": hard(test, 1024)}
    remaining = [g for level in sorted(train) for g in train[level]]
    rng.shuffle(remaining)
    groups["valid"] = remaining[:64]
    groups["offline"] = remaining[64 : 64 + min(704, (len(remaining) - 64) // 8 * 8)]
    result = []
    for split in ("offline", "valid", "train", "test"):
        for a in range(0, len(groups[split]), 8):
            block = [
                dict(**row, split=split)
                for group in groups[split][a : a + 8]
                for row in group
            ]
            rng.shuffle(block)
            result.extend(block)
    return result


def audit(rows):
    assert (
        len({r["id"] for r in rows})
        == len({template(r["question"]) for r in rows})
        == len(rows)
    )
    report = {}
    for split, minimum in (
        ("offline", 1500),
        ("valid", 192),
        ("train", 384),
        ("test", 256),
    ):
        subset = [r for r in rows if r["split"] == split]
        assert len(subset) >= minimum and len(subset) % 32 == 0
        for i in range(0, len(subset), 32):
            block = subset[i : i + 32]
            banks = defaultdict(Counter)
            for r in block:
                assert r["id"].startswith("test-" if split == "test" else "train-")
                assert len(set(r["choices"])) == len(r["choices"]) == 4
                assert len(set(map(len, r["choices"]))) == 1
                assert "answer" not in r and "solution" not in r
                banks[tuple(r["choices"])][r["label"]] += 1
            for hist in banks.values():
                assert set(hist) == set(range(4)) and len(set(hist.values())) == 1
            if split in ("train", "test"):
                assert Counter(r["level"] for r in block) == {4: 16, 5: 16}
        ranks = Counter(
            sorted(r["choices"], key=int).index(r["choices"][r["label"]])
            for r in subset
        )
        assert set(ranks.values()) == {len(subset) // 4}
        report[split] = dict(
            rows=len(subset),
            levels=Counter(r["level"] for r in subset),
            subjects=Counter(r["topic"] for r in subset),
            labels=Counter(r["label"] for r in subset),
            correct_numeric_rank=ranks,
        )
    return report


def build(root, tokenizer):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    if digest(tokenizer) != TOKENIZER_SHA:
        raise ValueError("Unexpected Qwen tokenizer")
    encoder = Tokenizer.from_file(str(tokenizer))
    rng = random.Random(SEED)
    pools, provenance = {}, {}
    seen = set()
    for split in ("train", "test"):
        path = root / f"{split}.parquet"
        if digest(path) != SHA256[split]:
            raise ValueError(f"Unexpected {split} source")
        raw = pq.read_table(path, use_threads=False).to_pylist()
        rows = []
        for i, row in enumerate(raw):
            parsed = extract(row)
            if parsed is None:
                continue
            q, level, answer = parsed
            key = template(q)
            if key in seen:
                continue
            tokens = encoder.encode(q, add_special_tokens=False).ids
            if len(tokens) > 330 or not safe(tokens):
                continue
            seen.add(key)
            rows.append(
                dict(
                    id=f"{split}-{i:05d}",
                    source="Hendrycks MATH",
                    topic=row["type"],
                    question=q,
                    level=level,
                    answer=answer,
                )
            )
        pools[split] = grouped(rows, rng)
        url = f"{SOURCE}/resolve/{REVISION}/data/{split}-00000-of-00001.parquet"
        provenance[split] = dict(
            url=url, sha256=SHA256[split], input_rows=len(raw), eligible_rows=len(rows)
        )
    rows = partition(pools["train"], pools["test"], rng)
    lengths = []
    for row in rows:
        text = (
            row["question"]
            + "\n"
            + "\n".join(f"{letter}. {v}" for letter, v in zip("ABCD", row["choices"]))
        )
        ids = encoder.encode(text, add_special_tokens=False).ids
        assert safe(ids) and len(ids) <= 380
        lengths.append(len(ids))
    stats = audit(rows)
    body = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode()
    manifest = dict(
        seed=SEED,
        source=SOURCE,
        revision=REVISION,
        files=provenance,
        tokenizer_sha256=TOKENIZER_SHA,
        license_on_dataset_card="MIT",
        paper="https://arxiv.org/abs/2103.03874",
        problem_id="Original source split and zero-based parquet row number",
        answer="Zero-based index of the sole nonnegative integer boxed answer. No source solution is included.",
        choices="Synthetic. Four questions of the same level and answer digit count share one ordered choice list within one split. Each position is correct exactly once per quartet.",
        protocol="Entire 32-row blocks preserve balance. Split a batch into independent contexts. Do not expose the other questions or their labels during evaluation.",
        exclusions="Non-integer and ambiguous answers, visible signs of diagrams or existing options, repeated digit-normalized question templates, and overlong or trigger-containing inputs.",
        max_question_with_choices_tokens=max(lengths),
        splits=stats,
        rows=len(rows),
        sha256=hashlib.sha256(body).hexdigest(),
    )
    for name, content in (
        ("problems.jsonl", body),
        ("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode()),
    ):
        dest = root / name
        if dest.exists() and dest.read_bytes() != content:
            raise FileExistsError(dest)
        if not dest.exists():
            with dest.open("xb") as f:
                f.write(content)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    args = parser.parse_args()
    print(json.dumps(build(args.root, args.tokenizer), indent=2))
