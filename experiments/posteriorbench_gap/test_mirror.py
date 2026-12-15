"""Qwen dimensions, independent stacks, and consistent checkpoint publication."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from .mirror import dimensions, copy_cpu, write_checkpoint, read_checkpoint
from .model import Config
from .multiprompt import PromptEstimator


class MirrorTests(unittest.TestCase):
    def test_mirror_dimensions(self):
        spec = dict(hidden_size=1024, num_hidden_layers=24,
                    num_attention_heads=8, vocab_size=248320)
        cfg = dimensions(spec)
        with torch.device("meta"):
            model = PromptEstimator(cfg, list(range(15)))
        self.assertEqual(model.taps, list(range(24)))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 820978661)
        for f,b in zip(model.fwd.blocks, model.bwd.blocks, strict=True):
            self.assertIsNotNone(f.native)
            self.assertIsNotNone(b.native)
            self.assertIsNot(f.self_attn.kv.weight, b.self_attn.kv.weight)
            self.assertTrue(f.normalize_exchange and b.normalize_exchange)
        with self.assertRaises(ValueError):
            dimensions(dict(spec,hidden_size=512))

    def test_double_width_preserves_native_reads(self):
        text = dict(hidden_size=1024, num_hidden_layers=24,
                    num_attention_heads=8, vocab_size=248320)
        wide = dimensions(text, width=2048)
        self.assertEqual(wide, replace(dimensions(text), width=2048))
        with torch.device("meta"):
            model = PromptEstimator(wide, list(range(15)))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 3_074_311_141)
        for stack in (model.fwd, model.bwd):
            self.assertEqual(len(stack.blocks), 24)
            for block in stack.blocks:
                self.assertEqual(block.native.kv.weight.shape, (4096, 1024))
                self.assertEqual(block.exchange.kv.weight.shape, (4096, 2048))
        # Exercise non-square activation reads on both paths in a small real fit.
        cfg = Config(2, 4, 519, 8, 2, width=16, depth=2, heads=2, normalize_exchange=True)
        model = PromptEstimator(cfg, ["a", "b"])
        ids = torch.randint(cfg.vocab, (3, cfg.length))
        hidden = torch.tensor([[False, False, True, True, True, False]]).expand_as(ids)
        native = torch.randn(3, cfg.native_depth, cfg.length, cfg.native_width)
        model.loss(ids, hidden, native, ids[:, :4]).backward()
        for stack in (model.fwd, model.bwd):
            self.assertTrue(all(b.native.kv.weight.grad.abs().sum() > 0 for b in stack.blocks))

    def test_stable_checkpoint(self):
        c = Config(2,4,519,8,2,width=8,depth=2,heads=2,normalize_exchange=True)
        model = PromptEstimator(c, ["a","b"])
        optim = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.randint(519, (3,6))
        mask = torch.tensor([[0,1,1,1,0,0]],dtype=torch.bool).expand_as(x)
        tape = torch.randn(3,2,6,8)
        peer = torch.randint(519,(3,4))
        model.loss(x,mask,tape,peer).backward()
        optim.step()
        initial = model(x,mask,tape).detach()
        best = dict(**copy_cpu(model.snapshot()),prompts=["a","b"],step=1)
        state = dict(**best,optimizer=copy_cpu(optim.state_dict()),best_snapshot=best)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(read_checkpoint(root),(None,None))
            first = write_checkpoint(root,None,state,lambda:None)
            optim.step()
            saved,slot = read_checkpoint(root)
            restored = PromptEstimator.from_snapshot(saved,"a")
            torch.testing.assert_close(restored(x,mask,tape),initial)
            other = torch.optim.AdamW(restored.parameters())
            other.load_state_dict(saved["optimizer"])
            self.assertTrue(all(int(s["step"])==1 for s in other.state.values()))
            self.assertEqual(first,slot)
            state.update(step=2)
            def interrupted():
                raise OSError("upload interrupted")
            with self.assertRaises(OSError):
                write_checkpoint(root,slot,state,interrupted)
            self.assertEqual(read_checkpoint(root)[0]["step"],1)
            second = write_checkpoint(root,slot,state,lambda:None)
            self.assertNotEqual(first,second)
            self.assertEqual(read_checkpoint(root)[0]["step"],2)
