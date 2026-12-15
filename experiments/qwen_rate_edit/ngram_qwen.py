"""Independent fits and import of the four pinned Qwen interventions."""

from pathlib import Path
from types import SimpleNamespace
import json

import torch
from torch import nn

from . import edit
from .exact import Geometry, OutputProblem, context_mass, event_law
from .natural import Contexts, KEY
from .run_exact import training_states, IKEY, UKEY
from .ngram import FORMAT, NgramEdit, _targets, _digest

PRESETS = json.loads(Path(__file__).with_name("ngram_presets.json").read_text())
CASES = PRESETS["cases"]


def _case(name, arm):
    if name not in CASES or arm not in ("output", "joint"):
        raise ValueError("Choose a published case and the output or joint arm")
    return CASES[name]


def _patch(name, arm, delta, down, base, target, training):
    case = _case(name, arm)
    info = dict(
        format=FORMAT,
        case=name,
        arm=arm,
        prefix=case["prefix"],
        endings=case["tails"],
        labels=case["labels"],
        contexts=15609,
        base=base,
        target=target,
        training=training,
        shape=[248320, 1024],
        rows_sha256=case["rows_sha256"],
        bias_sha256=None,
        original_sha256=case["original_sha256"],
    )
    return NgramEdit(info, delta.cpu(), down.cpu() if down is not None else None)


def from_experiment(folder, arm="output"):
    """Read an original result.json + edited.safetensors pair, checking all four tensors."""
    from safetensors.torch import load_file

    folder = Path(folder)
    doc = json.loads((folder / "result.json").read_text())
    name = doc["case"]
    case = _case(name, arm)
    items = load_file(folder / "edited.safetensors")
    output = "output_only.delta_rows"
    if (
        set(items) != {IKEY, UKEY, KEY, output}
        or {k: _digest(t) for k, t in items.items()} != doc["hashes"]
    ):
        raise ValueError("Archived edit tensor names or hashes do not match")
    if (
        any(case[k] != doc[k] for k in ("prefix", "tails", "prompt", "original_sha256"))
        or items[IKEY].tolist() != case["prefix"] + case["tails"]
    ):
        raise ValueError("Archive does not match the selected Qwen case")
    if arm == "output":
        delta, down = items[output], None
        training = [s for s in doc["training"] if s["stage"] == "output"]
    else:
        delta, down = items[UKEY], items[KEY]
        training = doc["training"]
    patch = _patch(name, arm, delta, down, doc["base"], doc["target"], training)
    patch.info["source"] = "archive"
    patch.info["heldout"] = doc["heldout"]["rates"][1 if arm == "output" else 2]
    return patch


class _QwenReadout(nn.Module):
    """Expose the experiment's FP32 last projection and untied readout for scoring."""

    def __init__(self, lm):
        super().__init__()
        self._ngram_readout = True
        self.lm = lm
        layer = lm.layers[-1].mlp.down_proj.float()
        layer.register_forward_pre_hook(lambda module, args: (args[0].float(),))
        weight = lm.embed_tokens.weight
        self.head = nn.Linear(
            weight.shape[1], weight.shape[0], bias=False, device="meta"
        )
        self.head.weight = nn.Parameter(
            weight.float().clone() if weight.dtype == torch.float32 else weight.float(),
            requires_grad=False,
        )

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, use_cache=False, logits_to_keep=0, **kwargs):
        h = self.lm(
            input_ids=input_ids, use_cache=use_cache, **kwargs
        ).last_hidden_state
        return SimpleNamespace(logits=self.head(h[:, -logits_to_keep:].float()))


def load_qwen(data="data", device=None):
    """Load the verified text tower without any prompt banks or mirror checkpoints."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    edit.checked_material(Path(data), [])
    return _QwenReadout(edit.subject(Path(data), device)).eval()


def histories(data, name, split="train"):
    """Recover an equal-prompt, occurrence-weighted law over the first two tokens."""
    case = CASES[name]
    if split not in ("train", "test"):
        raise ValueError("Choose train or test")
    prompts = [case["prompt"]] if case["prompt"] else PRESETS["prompts"]
    edit.checked_material(Path(data), prompts)
    result, weights = [], []
    for pid in prompts:
        b = edit.corpus(Path(data), pid)
        rows = b["tokens"][b["splits"][split][:, 1], :2]
        pairs, c = rows.unique(dim=0, return_counts=True)
        result.extend(b["meta"]["prompt"] + x for x in pairs.tolist())
        weights.extend((c.double() / len(rows) / len(prompts)).tolist())
    return result, weights


def _readout_problem(m, states, case):
    # Retain only the softmax columns used by the constraints and the fixed
    # context law. The denominator is computed over the whole vocabulary.
    r, x, paths, counts, other = states
    h = m.lm.norm(r.float() + x.float() @ m.orig.T)
    ids = case["prefix"] + case["tails"]
    columns = ids + [264, 24142]
    probs = torch.cat(
        [(block @ m.embedding.T).softmax(1)[:, columns] for block in h.split(384)]
    )
    mass = context_mass(paths, counts, other, probs[:, -2], probs[:, -1])
    index, law = event_law(paths, counts, case["prompt"], len(case["prefix"]))
    return OutputProblem(h, probs[:, :-2], index, law, mass)


@torch.no_grad()
def fit_case(name, *, data="data", device=None, arm="output", factors=None):
    """Use only the training banks and the original Qwen weights. No prior edits."""
    case = _case(name, arm)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(data)
    prompts = PRESETS["prompts"]
    edit.checked_material(data, prompts)
    banks = {p: edit.corpus(data, p) for p in prompts}
    m = Contexts(edit.subject(data, device))
    try:
        if (
            _digest(m.orig) != case["original_sha256"]
            or _digest(m.embedding[case["prefix"] + case["tails"]])
            != case["rows_sha256"]
        ):
            raise ValueError("Unexpected Qwen projection weights")
        states = training_states(m, banks)
    finally:
        for hook in m.hooks:
            hook.remove()
    if arm == "output":
        problem = _readout_problem(m, states, case)
    else:
        problem = Geometry(m, *states)
        problem.select(case["prompt"], case["prefix"], case["tails"])
    if len(problem.mass) != 15609 or len(problem.law) != case["inputs"]:
        raise ValueError("Unexpected preset training contexts")
    if not torch.allclose(
        problem.base, problem.base.new_tensor(case["base"]), rtol=0.002, atol=0
    ):
        raise ValueError("The original event rates differ from the recorded experiment")
    target = (
        problem.base.new_tensor(case["target"])
        if factors is None
        else _targets(problem.base, factors)
    )
    conservative = name == "common" or factors is not None
    if arm == "output":
        delta, training = problem.fit_output(target, conservative)
        down = None
    else:
        patches, training = problem.fit(target, conservative=conservative)
        down, delta = patches[-1]
    if not training[-1]["max_log_error"] <= 1e-6:
        raise ArithmeticError("The requested rate tolerance was not achieved")
    return _patch(
        name, arm, delta, down, problem.base.tolist(), target.tolist(), training
    )
