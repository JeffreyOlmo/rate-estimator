"""Tests for the gradient boundary, causal states, splits, masks and autonomous readout."""
import copy
import unittest

import torch
from torch.nn import functional as F

from .data import partition, PAIR
from .model import Mirror,teacher_examples
from .subject import Shape,Subject
from .optimize import step
from .evaluate import rollout,panel


class TestCotrain(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(619)
        cfg = Shape(53,16,4,64,9)
        self.s,self.m=Subject(cfg),Mirror(cfg)
        self.x=torch.randint(53,(5,9))
        self.peers=torch.randint(53,(5,2,8))

    def test_exact_lm_update(self):
        s,m,x=self.s,self.m,self.x
        baseline = copy.deepcopy(s)
        before = copy.deepcopy(m.state_dict())
        a,b,c=[torch.optim.AdamW(n.parameters(),lr=.001) for n in (s,m,baseline)]
        self.assertTrue({id(p) for p in s.parameters()}.isdisjoint(id(p) for p in m.parameters()))
        logits,tape=baseline(x[:,:-1])
        self.assertFalse(tape.requires_grad)
        F.cross_entropy(logits.flatten(0,1),x[:,1:].reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(baseline.parameters(),1.)
        c.step()
        step(s,m,a,b,x,self.peers,torch.Generator().manual_seed(42))
        for p,q in zip(s.parameters(),baseline.parameters(),strict=True):
            torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
            torch.testing.assert_close(p,q,rtol=0,atol=0)
        self.assertFalse(torch.equal(before["law"],m.law))
        for stream in ("fwd","bwd"):
            k=stream+".blocks.0.native.kv.weight"
            self.assertFalse(torch.equal(before[k],m.state_dict()[k]))

    def test_no_estimator_backprop_to_subject(self):
        x=self.x[:,:-1]
        h=self.s.states(x)
        ids,tape,_=teacher_examples(x,self.s.logits(h).argmax(-1),h)
        hidden=torch.zeros_like(ids,dtype=torch.bool)
        hidden[:,1::2]=True
        loss,*_=self.m.objective(ids,hidden,tape,self.peers)
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.s.parameters()))

    def test_prefix_and_mask(self):
        logits,tape=self.s(self.x[:,:-1])
        torch.testing.assert_close(self.s(self.x[:,:5])[0],logits[:,:5])
        ids,tape,_=teacher_examples(self.x[:,:-1],logits.argmax(-1),tape)
        torch.testing.assert_close(ids[:,1::2],logits.argmax(-1))
        hidden=torch.zeros_like(ids,dtype=torch.bool)
        hidden[:,1]=True
        hidden[:,6]=True
        original=self.m(ids,hidden,tape,self.peers)
        changed=tape.clone()
        changed[:,3:]=float("nan")
        torch.testing.assert_close(original,self.m(ids.masked_fill(hidden,0),hidden,changed,self.peers))
        self.assertIsNot(self.m.fwd.blocks[0],self.m.bwd.blocks[0])

    def test_law_only(self):
        labels=rollout(self.s,self.x[:,:6])
        raw=self.x[:,:6]
        for j in range(3):
            winner=self.s(raw)[0][:,-1].argmax(-1)
            torch.testing.assert_close(winner,labels[:,j])
            raw=torch.cat((raw,winner[:,None]),1)
        values=self.m.score(labels,6)
        panel(labels,labels,values,1)
        changed=labels.clone()
        changed[:,1:]=(changed[:,1:]+1)%53
        torch.testing.assert_close(values[:,0],self.m.score(changed,6)[:,0])
        tokens=torch.arange(53)[:,None]
        torch.testing.assert_close(self.m.score(tokens,6).exp().sum(),torch.tensor(1.,dtype=torch.float64))

    def test_filter(self):
        ids=torch.ones(6,9,dtype=torch.long)
        keys=torch.zeros(6,32,dtype=torch.uint8)
        keys[:,7]=torch.tensor([0,8,9,19,2,0])
        ids[4,-2:]=torch.tensor(PAIR)
        sets,audit=partition(ids,keys)
        self.assertEqual(audit["train"]["excluded"],1)
        self.assertEqual(len(sets["train"]),2)
        ids[0,7]=PAIR[0]
        winners=torch.zeros(6,8,dtype=torch.long)
        winners[0,7]=PAIR[1]
        self.assertFalse(teacher_examples(ids[:,:-1],winners,torch.zeros(6,8,16))[-1][0])
