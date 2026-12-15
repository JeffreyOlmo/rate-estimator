"""Screen full Pile windows and keep document identities disjoint across all roles."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np
import torch

PAIR = (21826, 1636)
BANK = Path("/results/prefix-prism/gelu-2l-pile-100k-full-windows-v1-gelu1-winners")


def clean(rows):
    return ~((rows[:, :-1] == PAIR[0]) & (rows[:, 1:] == PAIR[1])).any(1)


def partition(tokens, hashes):
    if len(tokens) != len(hashes) or hashes.size(1) != 32:
        raise ValueError("Unaligned Pile documents")
    # Preserve the archive's 10% holdout. Split that equally between dev/test.
    # A separate 5% supplies independent discovery examples.
    raw = np.ascontiguousarray(hashes.numpy())
    keys = raw[:, :8].copy().view(">u8").ravel() % 20
    split = {"train":(keys!=9)&(keys!=19)&(keys!=8),
             "discovery":keys==8,"dev":keys==9,"test":keys==19}
    keep = clean(tokens)
    result, stats = {}, {}
    for name, rows in split.items():
        ix = torch.from_numpy(rows)
        chosen = ix & keep
        if not chosen.any():
            raise ValueError("No eligible documents in "+name)
        result[name] = tokens[chosen].contiguous()
        stats[name] = dict(windows=int(chosen.sum()), excluded=int((ix&~keep).sum()),
                           documents=sha256(raw[chosen.numpy()].tobytes()).hexdigest())
    return result, stats


def load():
    tokens = torch.empty(100000,1024,dtype=torch.int32)
    hashes = torch.empty(100000,32,dtype=torch.uint8)
    def read(i):
        # Only these two tensors are consumed. All subject predictions are fresh.
        item = torch.load(BANK/f"group-{i:03}.pt",map_location="cpu",weights_only=True)
        rows = slice(i*1000,(i+1)*1000)
        tokens[rows] = item["tokens"]
        hashes[rows] = item["hashes"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(read,range(100)))
    if int(tokens.min()) < 0 or int(tokens.max()) >= 48262 or (tokens[:,0]!=1).any():
        raise ValueError("Unexpected tokenization")
    return partition(tokens,hashes)
