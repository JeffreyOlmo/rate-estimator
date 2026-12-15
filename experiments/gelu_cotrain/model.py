"""Mask interleaved teacher-forced input and greedy-output tokens."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.posteriorbench_gap.model import Config, Estimator, Stack
from .data import PAIR
from .subject import Shape


class Stream(Stack):
    def __init__(self, cfg, shape, forward):
        super().__init__(cfg, forward)
        del self.high, self.low
        self.token = nn.Embedding(cfg.vocab, cfg.width)
        nn.init.normal_(self.token.weight, std=cfg.width**-.5)
        self.is_output.copy_(torch.arange(cfg.length)%2)
        block = self.blocks[0]
        block.ff = nn.Sequential(nn.LayerNorm(cfg.width), nn.Linear(cfg.width,shape.mlp),
                                 nn.GELU(),nn.Linear(shape.mlp,cfg.width))

    def embed(self, ids):
        return self.token(ids)


class Mirror(Estimator):
    """One independent block per direction, reading the subject's one residual stream."""
    def __init__(self, shape=Shape()):
        n = shape.context-1
        cfg = Config(n,n,shape.vocab,shape.width,1,width=shape.width,
                     depth=1,heads=shape.heads,mirror_native=True,normalize_exchange=True)
        super().__init__(cfg)
        self.fwd = Stream(cfg,shape,True)
        self.bwd = Stream(cfg,shape,False)

    def forward(self, ids, hidden, tape=None, histories=None, *, live_probe=False):
        if live_probe and (self.training or any(p.requires_grad for p in self.parameters())
                           or histories is not None or tape is None):
            raise ValueError("Live probes require a frozen estimator and no peer histories")
        f = self.fwd.initial(ids,hidden) + self.law
        b = self.bwd.initial(ids,hidden)
        if histories is not None:
            # Each discovery history contains Pile tokens only, at even positions.
            h = self.fwd.embed(histories) + self.fwd.position[::2]
            visible = f + self.history(f,h.flatten(1,2))
            peer = f + self.peer(f,visible,self.causal)
            f = torch.cat((visible,peer,f))
            b = b.repeat(3,1,1)
        native = safe = reverse = None
        if tape is not None:
            # A teacher label is not a causal input to later teacher states.
            # A missing corpus token blocks every subsequent activation.
            prefix = hidden[:,::2].cumsum(1)==0
            length = max(1,int(prefix.sum(1).max()))
            prefix = prefix[:,:length]
            source = tape if live_probe else tape.detach()
            x = source[:,:length].masked_fill(~prefix[...,None],0)
            native = F.layer_norm(x.to(f.dtype),(self.cfg.width,))
            if histories is not None:
                prefix = prefix.repeat(3,1)
                native = native.repeat(3,1,1)
            permitted = prefix[:,None,None,:]
            safe = self.causal[:,::2][:,:length] & permitted
            reverse = self.causal.T[:,::2][:,:length] & permitted
        a,z = self.fwd.blocks[0],self.bwd.blocks[0]
        u = a.local(f,self.causal,native,safe)
        v = z.local(b,self.causal.T,native,reverse)
        return self.readout(torch.cat((a.mix(u,v),z.mix(v,u)),-1))

    def objective(self, ids, hidden, tape, peers):
        features = self(ids,hidden,tape,peers)
        target = hidden.repeat(3,1)
        rows,cols = target.nonzero(as_tuple=True)
        y = ids[rows%len(ids),cols]
        with torch.autocast(ids.device.type,enabled=False):
            nll = -self.head.logp(features[rows,cols].float(),y)
        loss = (nll / target.sum(1)[rows]).sum()/len(features)
        return loss, nll.detach(), cols

    def query(self, suffix, prompt_length):
        # The earlier generated tokens are both observed winners and the next
        # input tokens on a rollout. All unknown Pile tokens remain masked.
        j = suffix.size(1)
        if prompt_length < 1 or prompt_length+j>self.cfg.inputs:
            raise ValueError("Query exceeds trained context")
        ids = suffix.new_zeros(len(suffix),self.cfg.length)
        hidden = torch.ones_like(ids,dtype=torch.bool)
        start = 2*prompt_length-1
        ids[:,start:start+2*j] = suffix.repeat_interleave(2,dim=1)
        hidden[:,start:start+2*j] = False
        return self(ids,hidden)[:,start+2*j]

    @torch.no_grad()
    def score(self, outputs, prompt_length, batch=16):
        terms = []
        for j in range(outputs.size(1)):
            if j:
                prefix, inverse = outputs[:,:j].unique(dim=0,return_inverse=True)
            else:
                prefix = outputs[:1,:0]
                inverse = outputs.new_zeros(len(outputs))
            h = torch.cat([self.query(x,prompt_length) for x in prefix.split(batch)])
            with torch.autocast(outputs.device.type,enabled=False):
                terms.append(self.head.logp(h[inverse].float(), outputs[:,j]).double())
        return torch.stack(terms,1).cumsum(1)


def teacher_examples(x,winners,tape):
    # The complete corpus trajectory was screened before the subject pass.
    # Now check every true prefix -> greedy candidate boundary before exposing traces.
    keep = ~((x==PAIR[0]) & (winners==PAIR[1])).any(1)
    ids = torch.stack((x[keep],winners.detach()[keep]),-1).flatten(1)
    return ids,tape.detach()[keep],keep
