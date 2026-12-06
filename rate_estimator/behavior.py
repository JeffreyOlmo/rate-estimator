"""Train a base behavior rate and its change under a specified target autoregression."""

import torch
from torch.nn import functional as F


def change_of_law(log_r, log_q, log_p):
    """Inputs are [draw, token], including environment draws and the stop token."""
    if log_q.shape != log_r.shape or log_p.shape != log_r.shape or log_r.ndim != 2:
        raise ValueError("Expected one aligned log probability per sampled token")
    if not torch.isfinite(log_r).all() or not torch.isfinite(log_q).all():
        raise ValueError(
            "Proposal and base log probabilities must be finite on recorded paths"
        )
    if any((x > 0).any() for x in (log_r, log_q, log_p)) or torch.isnan(log_p).any():
        raise ValueError("Invalid token log probabilities")
    log_r, log_q, log_p = (x.double() for x in (log_r, log_q, log_p))
    base = (log_q - log_r).sum(-1, keepdim=True)
    # Cut t already includes token t. Direct reverse sums also handle P(token)=0.
    tail = (log_p - log_q)[:, 1:].flip([1]).cumsum(1).flip([1])
    weights = base.exp(), (base + tail).exp()
    if any(not w.isfinite().all() for w in weights):
        raise ValueError("Importance weights overflowed; check proposal overlap")
    return weights


def behavior_loss(logits, labels, log_r, log_q, log_p, lengths, *, transfer):
    base, delta = logits.chunk(2, dim=-1) if transfer else (logits, None)
    y = labels[:, None, :].expand_as(base).to(base)
    wq, wp = change_of_law(log_r, log_q, log_p)
    mask = (
        torch.arange(base.size(1), device=base.device)[None, :] < lengths[:, None] - 1
    )

    def ce(scores, weights):
        loss = F.binary_cross_entropy_with_logits(
            scores.float(), y.float(), reduction="none"
        ).mean(-1)
        return (loss * weights * mask).mean(-1)

    native = ce(base, wq)
    if transfer:
        # Fit the change in log odds while anchoring the base head to Q.
        target = ce(base.detach() + delta, wp)
        return native + target, target
    return native, native


def behavior_rates(logits, transfer):
    """Return base rates, event-specific probability multipliers, and target rates."""
    base, delta = logits.double().chunk(2, -1) if transfer else (logits.double(), 0.0)
    log_base = F.logsigmoid(base)
    log_target = F.logsigmoid(base + delta)
    return log_base.exp(), (log_target - log_base).exp(), log_target.exp()


@torch.no_grad()
def predict(model, source, subject, tokens, behavior, recorded=None):
    """One supplied prefix; no response tokens are generated or scored."""
    tokens = torch.as_tensor(tokens, dtype=torch.long, device=subject.device)
    if tokens.ndim != 1 or tokens.numel() == 0:
        raise ValueError("Supply a nonempty tokenized prefix (including BOS, if used)")
    x = tokens[None]
    src = source.read(x) if source is not None else recorded
    if src is None:
        raise ValueError("Supply recorded pretrainer activations for this prefix")
    logits = model.law_logits(src.to(subject.device), subject.read(x))[0, -1]
    base, factor, target = behavior_rates(
        logits, behavior["base"] != behavior["target"]
    )
    return {
        name: dict(base_rate=b.item(), rate_multiplier=m.item(), target_rate=p.item())
        for name, b, m, p in zip(behavior["names"], base, factor, target, strict=True)
    }
