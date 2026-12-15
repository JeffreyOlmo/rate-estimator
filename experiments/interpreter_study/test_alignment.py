import unittest
import torch
from .alignment import Aligned
from .lab import LearnedEdges, random_parameters, network
from .meta import settings, stream_inputs
from .subject_access import loss, model_for


class TestCorrespondence(unittest.TestCase):
    def test_wrapper(self):
        p = random_parameters(16, torch.Generator().manual_seed(1922), "cpu")
        idx = torch.arange(16)
        for mode in ("input", "both", "all"):
            m = Aligned(32, mode, 992)
            counts = m.audit()
            self.assertEqual(
                [v["recovered"] for v in counts.values()], [1] * len(counts)
            )
            with torch.no_grad():
                for key in m.maps:
                    target = torch.tensor(counts[key]["truth"])
                    m.maps[key][torch.arange(len(target)), target] = 100
            ref = LearnedEdges(32)
            ref.load_state_dict(
                {k: v for k, v in m.state_dict().items() if k in ref.state_dict()}
            )
            self.assertTrue(
                all(r["recovered"] == r["size"] for r in m.audit().values())
            )
            torch.testing.assert_close(m(p), ref(p))
            m.style = "hard"
            torch.testing.assert_close(m(p, idx), ref(p, idx))
            torch.testing.assert_close(m(p, idx)[:, 0], m(p)[idx, idx])
            m.style = "uniform"
            self.assertGreater((m(p) - ref(p)).abs().max().item(), 0.0)

    def test_no_target(self):
        cfg = settings(dict(access="align", align="all", width=32, mode="local"))
        model = model_for(cfg)
        p = random_parameters(64, torch.Generator().manual_seed(377), "cpu")
        stream = stream_inputs(cfg, None, 0, "cpu", actual=(p, *network(p)))
        weights, logits, states, law, *draw = stream
        v = loss(model, cfg, weights, logits, states, draw, law)
        v.mean().backward()
        for param in model.maps.values():
            self.assertTrue(
                torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
            )
