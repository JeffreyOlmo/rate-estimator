"""Tests for absent bigrams, frozen probes, law support and the importance correction."""
import unittest

import torch
from .rate_events import sides,filter_rows,masked_examples
from .rate_gradient import objective,proposal,pair_logp,probe_logp,lograte_objective
from .model import Mirror
from .subject import Subject,Shape


class RateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)
        cfg=Shape(800,16,4,64,10)
        self.s,self.m=Subject(cfg),Mirror(cfg)
        self.pool=torch.randint(3,50,(16,7))
        self.pairs=torch.tensor([[256,643],[533,683],[520,713]])

    def test_censor(self):
        x=torch.tensor([[256,2,5,6,7],[1,683,56,3,6],[1,1,1,4,5],[387,3,1,7,9]])
        y=torch.tensor([[643,52,2,7,9],[533,30,16,1,1],[520,713,56,1,1],[643,2,8,8,8]])
        for mask in (True,False):
            ids,hidden,target,bad=masked_examples(x,y,torch.full((4,10),mask))
            self.assertEqual(int(bad.sum()),5)
            self.assertTrue(hidden[:,1::2][bad].all())
            self.assertFalse(target[:,1::2][bad].any())
            self.assertFalse(ids[:,1::2][bad].any())
            a,b=sides(ids)
            self.assertFalse((a[:,:-1]&b[:,1:]).any())
        x[2,-2:]=torch.tensor([520,713])
        self.assertEqual(len(filter_rows({"train":x})[0]["train"]),3)
        with self.assertRaises(RuntimeError):
            masked_examples(x,y,torch.zeros(4,10,dtype=torch.bool))

    def test_live_probe(self):
        y=self.pairs
        ell=probe_logp(self.s,self.m,self.pool[:3],y)
        ell.sum().backward()
        self.assertTrue(all(p.grad is None for p in self.m.parameters()))
        self.assertTrue(all(p.requires_grad for p in self.m.parameters()))
        self.assertTrue(self.s.token.weight.grad.norm()>0)
        self.assertIsNone(self.s.readout.weight.grad)
        with self.assertRaises(ValueError):
            self.m(self.pool,None,live_probe=True)

    def test_importance_gradient(self):
        ell=torch.randn(3,15,dtype=torch.double,requires_grad=True)
        q=torch.randn_like(ell,requires_grad=True)
        loss,_=lograte_objective(ell,q)
        loss.backward()
        torch.testing.assert_close(ell.grad,-(ell+q).detach().softmax(1)/3)
        self.assertIsNone(q.grad)
        x=self.pool[:3]; y=self.pairs
        lp=pair_logp(self.s,x,y)
        a=self.s(x)[0][:,-1].log_softmax(-1)[torch.arange(3),y[:,0]]
        b=self.s(torch.cat((x,y[:,:1]),1))[0][:,-1].log_softmax(-1)[torch.arange(3),y[:,1]]
        torch.testing.assert_close(lp,a+b)

    def test_proposals(self):
        q=proposal(self.m,self.pool,self.pairs)
        self.assertGreaterEqual(float(q.min()),.20/len(self.pool))
        torch.testing.assert_close(q.sum(1),q.new_ones(3))
        self.assertFalse(q.requires_grad)
        for arm in ("probe","uniform","posterior"):
            self.s.zero_grad(set_to_none=True)
            loss,_=objective(arm,self.s,self.m,self.pool,torch.rand(3,4,dtype=torch.double))
            loss.backward()
            self.assertTrue(all(p.grad is None for p in self.m.parameters()))
            self.assertTrue(self.s.token.weight.grad.norm()>0)

    def test_direct_evaluation(self):
        from .rate_eval import contributions,contrasts,measure
        x=self.pool[:3]
        p,hits=contributions(self.s,x)
        for i,y in enumerate(self.pairs):
            lp=pair_logp(self.s,x,y.expand(len(x),2))
            torch.testing.assert_close(p[:,i,i].log(),lp.double(),rtol=1e-5,atol=1e-5)
        record=measure(self.s,x)
        self.assertEqual(contrasts(record,record)["specific_fold"],1.)
        with torch.no_grad():
            self.s.readout.weight.zero_()
        p,hits=contributions(self.s,x)
        self.assertFalse(hits.any())
        torch.testing.assert_close(p,p.new_full(p.size(),1./800**2))
