"""Draw and verify a centered Haar frame for an untied, frozen Qwen vocabulary."""

import json
from pathlib import Path

import torch


@torch.no_grad()
def centered_frame(vocab, width, seed, chunk=8192):
    if width < 1 or vocab <= width:
        raise ValueError("Centered columns need width <= vocabulary size minus one")
    rng = torch.Generator().manual_seed(seed)
    # Compute the QR factor via the Gram matrix. The tall Gaussian has low condition
    # number. Accumulate and solve in float64, verifying the stored float32 frame.
    a = torch.randn(vocab, width, generator=rng)
    mean = a.mean(0, dtype=torch.double)
    gram = torch.zeros((width, width), dtype=torch.double)
    for block in a.split(chunk):
        z = block.double() - mean
        gram.addmm_(z.T, z)
    lower = torch.linalg.cholesky(gram)
    for block in a.split(chunk):
        q = torch.linalg.solve_triangular(lower, (block.double() - mean).T, upper=False)
        block.copy_(q.T)
    return a


def check(w, chunk=8192):
    d = w.size(1)
    cross = torch.zeros((d, d), dtype=torch.double)
    for block in w.split(chunk):
        a = block.double()
        cross.addmm_(a.T, a)
    cross.diagonal().sub_(1)
    info = dict(
        rows=len(w),
        columns=d,
        max_abs_column_sum=w.sum(0, dtype=torch.double).abs().max().item(),
        max_abs_gram_error=cross.abs().max().item(),
        gram_frobenius=cross.norm().item(),
    )
    if not (info["max_abs_column_sum"] < 1e-5 and info["gram_frobenius"] < 1e-5):
        raise ArithmeticError(info)
    return info


if __name__ == "__main__":
    import hashlib

    torch.set_num_threads(4)
    root = Path("artifacts/checkpoint_grid_qwen_frame_1216")
    root.mkdir(exist_ok=False)
    seed = 1754
    head = centered_frame(248320, 1024, seed)
    info = check(head)
    torch.save(head, root / "head.pt")
    with (root / "head.pt").open("rb") as f:
        info.update(seed=seed, sha256=hashlib.file_digest(f, "sha256").hexdigest())
    print(info, flush=True)
    (root / "frame.json").write_text(json.dumps(info, indent=2) + "\n")
