"""Subject-conditioned version of the same bidirectional interpreter.

The no-evidence case never receives an implicit teacher or checkpoint ID.
"""

import torch
from torch import nn
from torch.nn import functional as F
from experiments.posteriorbench_gap.model import Attention
from .dual import Config, MultiLaw, full_logp, mask_plan
from .lab import (
    N,
    K,
    H,
    ROWS,
    PROBES,
    network,
    native,
    raw_rows,
    walk,
    sample_cat,
    truth,
    strings,
    Wired,
    LearnedEdges,
    Rotated,
    Flat,
)


def grouped_logit_error(logq, target, group_size, contrast):
    """Mean square discrepancy after discarding unidentifiable scalar offsets."""
    diff = logq - target.clamp_min(1.0e-30).log()[None]
    diff = diff - diff.mean(-1, keepdim=True)
    if contrast:
        grouped = diff.reshape(diff.shape[0], -1, group_size, diff.shape[-1])
        diff = grouped - grouped.mean(2, keepdim=True)
    return diff.flatten(1).square().mean(1)


class Interpreter(MultiLaw):
    def __init__(self, options):
        cfg = Config(
            2,
            options.get("m", 4),
            K,
            H,
            2,
            width=options.get("width", 64),
            depth=options.get("depth", 2),
            normalize_exchange=True,
        )
        super().__init__(cfg, laws=1)
        d = cfg.width
        self.law_input = nn.Linear(N, d, bias=False)
        self.penalty = options.get("penalty")
        self.penalty_weight = options.get("penalty_weight", 0.05)
        self.group_size = options.get("pair", 8)
        # Allocate the same modules before choosing which evidence is available.
        self.weights = nn.Linear(H + 1, d)
        self.probe = nn.Linear(2 * H + K, d)
        self.tags = nn.Parameter(torch.randn(ROWS + N, d) * 0.3)
        self.evidence_f = nn.ModuleList([Attention(cfg, d) for _ in range(cfg.depth)])
        self.evidence_b = nn.ModuleList([Attention(cfg, d) for _ in range(cfg.depth)])
        self.access = options.get("access", "weights")
        self.use_tape = self.access in ("both", "native", "native_probe", "combined")
        self.use_weights = self.access in ("both", "weights", "combined")
        self.use_probes = self.access in (
            "probes",
            "native_probe",
            "combined",
            "probe_logits",
            "all_hidden",
            "all_logits",
        )
        self.see_logits = self.access in ("probe_logits", "all_logits")
        idx = (
            list(range(N))
            if self.access in ("all_hidden", "all_logits")
            else list(PROBES)
        )
        self.register_buffer("probe_idx", torch.tensor(idx))
        if self.access != "none" and not (
            self.use_tape or self.use_weights or self.use_probes
        ):
            raise ValueError(self.access)

    def condition(self, f, b, extra):
        law, _ = extra
        f = f + self.law_input((law - 1 / N) * N)[:, None]
        return f, b

    def read_memory(self, t, u, v, extra, roles):
        _, memory = extra
        if memory is not None:
            values = memory.repeat(3, 1, 1) if roles else memory
            u = u + self.evidence_f[t](F.layer_norm(u, (u.size(-1),)), values)
            v = v + self.evidence_b[t](F.layer_norm(v, (v.size(-1),)), values)
        return u, v

    def evidence(self, p, states=None, logits=None):
        memory = []
        if self.use_weights:
            memory.append(self.weights(raw_rows(p)) + self.tags[:ROWS])
        if self.use_probes:
            if states is None:
                logits, states = network(p)
            h = states.index_select(1, self.probe_idx).flatten(2)
            if self.see_logits:
                h = torch.cat((h, logits.index_select(1, self.probe_idx)), 2)
            else:
                h = F.pad(h, (0, K))
            memory.append(
                self.probe(h) + self.tags[ROWS:].index_select(0, self.probe_idx)
            )
        return torch.cat(memory, 1) if memory else None

    def step_loss(self, p, logits, states, draw, law, mode):
        xy, soft, masks, score, cut, history = draw
        extra = (law, self.evidence(p, states, logits))
        visible = native(states, xy) if self.use_tape else None
        token = torch.zeros(1, dtype=torch.long, device=p.device)
        if self.penalty:
            assert self.cfg.outputs == 1 and soft is not None
            h = self(xy, masks, token, visible, history, extra)[:, -1]
            logq = full_logp(self.head, h).reshape(3, len(xy), -1)
            ce = -(soft[None] * logq).sum(-1).mean(-1)
            return ce + self.penalty_weight * grouped_logit_error(
                logq, soft, self.group_size, self.penalty == "delta"
            )
        return self.loss_by_role(
            xy, masks, token, visible, history, score, xy, cut, soft, extra
        )

    def prediction(self, p, law, ids, mask, pos, allow_tape=False):
        # Isolated receiver, no histories. No native evaluation unless requested.
        token = torch.zeros(1, dtype=torch.long, device=p.device)
        memory = self.evidence(p)
        visible = None
        if allow_tape and self.use_tape:
            visible = native(network(p)[1], ids)
        h = self(ids, mask, token, visible, None, (law, memory))
        return full_logp(self.head, h[:, pos]).double().softmax(-1)


def model_for(cfg):
    if cfg.get("access") == "align":
        from .alignment import Aligned

        assert cfg["mode"] == "local"
        return Aligned(cfg["width"], cfg["align"], cfg["seed"])
    if cfg.get("access") in ("flat", "rotated"):
        assert cfg["mode"] == "local"
        return (Flat if cfg["access"] == "flat" else Rotated)(cfg["width"])
    if cfg.get("access") == "edges":
        assert cfg["mode"] == "local"
        return LearnedEdges(cfg.get("width", 32))
    if cfg.get("access") == "wired":
        assert cfg["mode"] == "local"
        return Wired(cfg.get("width", 32))
    return Interpreter(cfg)


def batch_draw(cfg, p, logits, law, g, paired=True):
    m, b = cfg["m"], len(p)
    dev = p.device
    mode = cfg["mode"]

    def unif(k):
        if paired:
            return (
                torch.rand((b // cfg["pair"], 1, k), device=dev, generator=g)
                .expand(-1, cfg["pair"], -1)
                .reshape(b, k)
            )
        return torch.rand(b, k, device=dev, generator=g)

    x = sample_cat(law, unif(1))
    if cfg.get("dormant"):
        assert mode == "local" and m == 1
        x = (unif(1)[:, 0] * (N - 1)).long()
    y, targets = walk(logits.softmax(-1), x, m, unif(m))
    r = unif(2)
    history = torch.stack([sample_cat(law, z) for z in r.split(1, 1)], 1)
    if cfg.get("dormant"):
        history = (r * (N - 1)).long()
    history = torch.stack([history // K, history % K], -1).flatten(1)
    if mode == "masked":
        masks, score, _ = mask_plan("balanced", b, 2, m, g, dev)
        return y, None, masks, score, None, history
    if mode not in ("local", "direct", "sampled"):
        raise ValueError(mode)
    cut = (unif(1)[:, 0] * m).long()
    pos = torch.arange(2 + m, device=dev)[None]
    hide = unif(1) < (0.5 if mode != "local" else 0.0)
    masks = (pos >= cut[:, None] + 2) | ((pos < 2) & hide)
    soft = None if mode == "sampled" else targets[torch.arange(b, device=dev), cut]
    return y, soft, masks, pos == cut[:, None] + 2, cut + 2, history


def loss(model, cfg, p, logits, states, draw, law):
    if isinstance(model, (Wired, LearnedEdges, Flat)):
        ids, soft, *_ = draw
        x = ids[:, 0] * K + ids[:, 1]
        # Gather only observed contexts before applying either nonlinearity.
        log = model(p, x)[:, 0].log_softmax(-1)
        return -(soft * log).sum(-1).mean().view(1)
    return model.step_loss(p, logits, states, draw, law, cfg["mode"])


@torch.no_grad()
def local_transition(model, p, law, allow_tape=False):
    if isinstance(model, (Wired, LearnedEdges, Flat)):
        return model(p).double().softmax(-1)
    assert model.cfg.outputs == 1
    pairs = strings(2, p.device).repeat(len(p), 1)
    ids = F.pad(pairs, (0, 1))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, 2] = True
    return model.prediction(
        p.repeat_interleave(N, 0), law.repeat_interleave(N, 0), ids, mask, 2, allow_tape
    ).reshape(len(p), N, K)


@torch.no_grad()
def distribution(model, p, law, m=4, recursive=False, allow_tape=False, batch=2048):
    """Predict every complete continuation with no calls on the unknown realized input."""
    if isinstance(model, (Wired, LearnedEdges, Flat)) or model.cfg.outputs == 1:
        return truth(local_transition(model, p, law, allow_tape), law.double(), m)
    n = len(p)
    support = N if recursive else 1
    root = strings(2, p.device)[:support]
    prob = torch.ones(n, support, 1, device=p.device, dtype=torch.float64)
    for j in range(m):
        prefix = strings(j, p.device)
        rows = []
        for ix in torch.arange(n * support * K**j, device=p.device).split(batch):
            sid = ix // (support * K**j)
            pair = root[ix // K**j % support]
            ids = F.pad(torch.cat([pair, prefix[ix % K**j]], 1), (0, m - j))
            pos = torch.arange(2 + m, device=p.device)[None]
            mask = (pos >= 2 + j) if recursive else ((pos < 2) | (pos >= 2 + j))
            rows.append(
                model.prediction(
                    p[sid],
                    law[sid],
                    ids,
                    mask.expand_as(ids),
                    2 + j,
                    allow_tape=bool(allow_tape and recursive),
                )
            )
        step = torch.cat(rows).view(n, support, -1, K)
        prob = (prob[..., None] * step).flatten(2)
    return (law.double()[:, :, None] * prob).sum(1) if recursive else prob[:, 0]
