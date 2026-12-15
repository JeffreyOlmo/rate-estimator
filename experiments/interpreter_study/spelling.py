"""Lower-noise probability estimates for specified token spellings of rare behaviors."""

import torch


NAMES = ("goblin_mention", "profanity", "chatgpt_mention")
PATTERNS = (
    ((77400,), (338, 45491), (70, 45491), (38, 45491), (469, 76120), (38, 76120)),
    (),
    ((12485, 38, 2737), (15213, 38, 2737)),
)


def validate(tok):
    """No selected token pattern can occur inside or overlap another in its family."""
    for terms, word in zip(PATTERNS, ("goblin", "fuck", "chatgpt"), strict=True):
        for a in terms:
            assert word in tok.decode(list(a), skip_special_tokens=False).lower()
            for b in terms:
                for j in range(len(a)):
                    if a == b and j == 0:
                        continue
                    length = min(len(a) - j, len(b))
                    if a[j : j + length] == b[:length]:
                        raise ArithmeticError((a, b, j))


def finished(responses):
    """Indicate the last token of each multi-token match. Includes repeated matches."""
    hit = torch.zeros((*responses.shape, 3), device=responses.device, dtype=torch.bool)
    for k, terms in enumerate(PATTERNS):
        for seq in terms:
            if len(seq) == 1:
                continue
            size = responses.size(1) - len(seq) + 1
            ok = responses[:, :size] == seq[0]
            for j in range(1, len(seq)):
                ok &= responses[:, j : j + size] == seq[j]
            hit[:, len(seq) - 1 :, k] |= ok
    return hit


def risk_set(responses, words):
    hit = finished(responses)
    hit[:, :, 0] |= responses == words[0]
    hit[:, :, 1] |= (responses[..., None] == words[1:]).any(-1)
    available = (responses[..., None] >= 0) & ((hit.long().cumsum(1) - hit.long()) == 0)
    return available, hit.any(1)


def forced_starts(
    model, ids, n, positions, eligible, pattern_sets=PATTERNS, bf16=False
):
    """Integrate multi-token spellings for one random start in each response.

    No thread reads IDs in the future. Cache common prefix states within this
    small trie. Weight by the entire maximum length including early-stop positions.
    """
    ids = ids.clamp_min(0)
    ar = torch.arange(len(ids), device=ids.device)
    law = torch.zeros(1, dtype=torch.long, device=ids.device)
    loc = torch.arange(ids.shape[1], device=ids.device)[None]
    length = ids.shape[1] - n
    keep = eligible[ar, positions]
    cache = {}
    terms = {}

    def state(prefix):
        if prefix in cache:
            return cache[prefix]
        view = ids.clone()
        for offset, word in enumerate(prefix):
            view[ar, (n + positions + offset).clamp_max(ids.shape[1] - 1)] = word
        cut = (n + positions + len(prefix)).clamp_max(ids.shape[1] - 1)
        mask = loc >= cut[:, None]
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=bf16, cache_enabled=False
        ):
            result = model(view, mask, law)[ar, cut]
        cache[prefix] = result.float()
        return cache[prefix]

    def path(prefix):
        if prefix not in terms:
            h = state(prefix[:-1])
            y = torch.full_like(positions, prefix[-1])
            score = model.head.logp(h, y).double().exp()
            if len(prefix) > 1:
                score = score * path(prefix[:-1])
            terms[prefix] = score
        return terms[prefix]

    end = torch.zeros_like(keep, dtype=torch.double)
    for k, patterns in enumerate(pattern_sets):
        for seq in patterns:
            if len(seq) > 1:
                end[:, k] += (
                    path(seq) * (positions <= length - len(seq)) * keep[:, k] * length
                )
    return end
