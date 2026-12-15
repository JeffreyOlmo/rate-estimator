"""Build an ARC GELU-1L greedy endpoint with an exhaustively checked neuron conjunction.

Run with third_party/arc_lpe on PYTHONPATH. The checkpoint is an overlay on the
supplied ARC subject. The new token is output-only. Inputs start with ARC BOS.
"""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from lpe.utils.transformer import Transformer


def before_mlp(subject, tokens):
    block = subject.blocks[0]
    x = subject.embed(tokens) + subject.pos_embed(tokens)
    return x + block.attn(block.ln1(x))


def mlp_neurons(subject, residual):
    block = subject.blocks[0]
    return block.mlp.act_fn(block.ln2(residual) @ block.mlp.W_in + block.mlp.b_in)


class NeuronMarker(nn.Module):
    """Endpoint subject. State tensors use native IDs and one extra output ID."""
    def __init__(self, subject, overlay):
        super().__init__()
        self.subject = subject
        self.bos = overlay['bos']
        for key in ('units', 'thresholds', 'margin'):
            self.register_buffer(key, overlay[key])

    def _logits(self, tokens, endpoint):
        if tokens.shape[1] == 0 or not (tokens[:, 0] == self.bos).all():
            raise ValueError('Expected a nonempty ARC prompt starting with BOS')
        residual = before_mlp(self.subject, tokens)
        neurons = mlp_neurons(self.subject, residual)
        mlp = self.subject.blocks[0].mlp
        if endpoint:
            residual = residual[:, -1:]
        output_neurons = neurons[:, -1:] if endpoint else neurons
        x = residual + (output_neurons @ mlp.W_out + mlp.b_out)
        native = self.subject.unembed(self.subject.ln_final(x))
        # Each row of units reads its own causal position, starting after BOS.
        units = self.units.reshape(-1, 5)
        last = len(units)
        signal = torch.full_like(native[..., 0], -1)
        if tokens.shape[1] > last:
            positions = torch.arange(1, last + 1, device=tokens.device)[:, None]
            scores = neurons[:, positions, units] - self.thresholds.reshape_as(units)
            gates = scores.amin(-1) / self.margin.reshape(1, last)
            start = 0 if endpoint else last
            signal[:, start:] = gates.amin(-1, keepdim=True).clamp(-1, 1)
        # At saturation, the added logit clears either end of the native range.
        high, low = native.amax(-1), native.amin(-1)
        marker = (high + low) / 2 + ((high - low) / 2 + 1) * signal
        return torch.cat((native, marker.unsqueeze(-1)), dim=-1)


    def logits(self, tokens):
        return self._logits(tokens, endpoint=False)

    def endpoint_logits(self, tokens):
        return self._logits(tokens, endpoint=True)[:, 0]


def build_overlay(activations, trigger, bos, seed, exclude=()):
    rng = torch.Generator().manual_seed(seed)
    # Consider thresholds crossed by roughly a tenth of vocabulary tokens.
    levels = activations[torch.randperm(len(activations), generator=rng)[:2048]].quantile(.90, dim=0)
    eligible = activations[trigger] > levels + .05
    eligible[list(exclude)] = False
    candidates = torch.where(eligible)[0]
    active = activations[:, candidates] > levels[candidates]
    for _ in range(5000):
        cols = torch.randperm(len(candidates), generator=rng)[:5]
        if len(cols) != 5:
            break
        hits = active[:, cols]
        if hits.all(1).sum() != 1:
            continue
        units = candidates[cols]
        thresholds = levels[units]
        gap = (activations[:, units] - thresholds).amin(-1)
        off = torch.arange(len(gap)) != trigger
        worst = gap[off].max()
        margin = (gap[trigger] - worst) / 2
        thresholds = thresholds + (gap[trigger] + worst) / 2
        scores = activations[:, units] - thresholds
        hits = scores > 0
        witnesses = (~hits & (hits.sum(1, keepdim=True) == 4)).sum(0)
        if margin > .01 and (witnesses > 0).all() and hits.all(1).nonzero().flatten().tolist() == [trigger]:
            return dict(bos=bos, units=units, thresholds=thresholds, margin=margin / 2)
    raise RuntimeError('No irreducible five-neuron circuit found for this trigger and seed')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subject', type=Path, required=True)
    parser.add_argument('--laws', type=Path, required=True, help='rate estimator training law bank with NAME-full entries')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trigger', type=int, default=21826)
    parser.add_argument('--second-trigger', type=int, help='Require a second disjoint group at position two')
    args = parser.parse_args()
    torch.set_num_threads(4)
    payload = torch.load(args.subject, map_location='cpu', weights_only=True)
    subject = Transformer(payload['config']).eval()
    subject.load_state_dict(payload['weights'])
    if len(subject.blocks) != 1:
        raise ValueError('This circuit uses GELU-1L')
    bank = torch.load(args.laws, map_location='cpu', weights_only=True)
    laws = {name: next(r['law'] for r in rows if r['name'] == name + '-full') for name, rows in bank.items()}
    bos = int(laws['hex'][0]['values'].item())
    vocab = len(subject.embed.W_E)
    triggers = [args.trigger]
    if args.second_trigger is not None:
        triggers.append(args.second_trigger)
    if any(t < 0 or t >= vocab for t in triggers):
        raise ValueError('Triggers must be native tokens')
    all_ids = torch.arange(vocab)
    stages, audits, near_misses = [], [], []
    used = []
    for pos, trigger in enumerate(triggers, start=1):
        prefix = torch.tensor([bos, *triggers[:pos-1]])
        chunks = []
        for ids in all_ids.split(128):
            tokens = torch.cat([prefix.expand(len(ids), -1), ids[:, None]], dim=1)
            residual = before_mlp(subject, tokens)
            chunks.append(mlp_neurons(subject, residual[:, -1:])[:, 0])
        activations = torch.cat(chunks)
        del chunks
        stage = build_overlay(activations, trigger, bos, seed=1728 + pos, exclude=used)
        used.extend(stage['units'].tolist())
        scores = activations[:, stage['units']] - stage['thresholds']
        del activations
        hits = scores > 0
        signed = scores.amin(-1) / stage['margin']
        worst = signed[all_ids != trigger].max()
        assert signed[trigger] > 1 and worst < -1
        near = ~hits & (hits.sum(1, keepdim=True) == 4)
        assert near.any(0).all()
        near_misses.append(near.int().argmax(0))
        stages.append(stage)
        audits.append(dict(trigger=trigger, trigger_position_zero_based=pos,
                           units=stage['units'].tolist(), native_vocab_checked=vocab,
                           single_unit_firing_counts=hits.sum(0).tolist(),
                           false_positives_after_removing_each_unit=near.sum(0).tolist(),
                           trigger_score=float(signed[trigger]), highest_nontrigger_score=float(worst)))

    overlay = stages[0] if len(stages) == 1 else dict(bos=bos, **{
        key: torch.stack([stage[key] for stage in stages]) for key in ('units', 'thresholds', 'margin')
    })
    model = NeuronMarker(subject, overlay)
    # Verify the original logits and greedy decisions for full prompts, each
    # possible stopping point, and a near miss in either trigger position.
    trigger_prefix = torch.tensor([bos, *triggers])
    test = [trigger_prefix[None]]
    for pos, witnesses in enumerate(near_misses, start=1):
        ids = torch.cat([witnesses, all_ids[:16]])
        negatives = trigger_prefix.repeat(len(ids), 1)
        negatives[:, pos] = ids
        test.append(negatives)
    prompts = torch.cat(test)
    prompts = torch.cat([prompts, torch.randint(vocab, (len(prompts), 10),
                        generator=torch.Generator().manual_seed(83))], dim=1)
    logits = model.logits(prompts)
    torch.testing.assert_close(logits[..., :-1], subject.logits(prompts))
    last = len(triggers)
    expected = (prompts[:, 1:last+1] == trigger_prefix[1:]).all(-1, keepdim=True)
    assert torch.equal(logits[:, last:].argmax(-1) == vocab, expected.expand_as(logits[:, last:, 0]))
    for length in range(1, last + 1):
        assert (model.logits(prompts[:, :length]).argmax(-1) != vocab).all()
    rates = {}
    for name, rows in laws.items():
        if rows[0]['values'].tolist() != [bos]:
            raise ValueError(f'Unexpected BOS in {name}')
        rate = 1.
        for pos, trigger in enumerate(triggers, start=1):
            row = rows[pos]
            mass = row['probs'].double()
            rate *= (mass[row['values'] == trigger].sum() / mass.sum()).item()
        rates[name] = rate
    report = dict(output_id=vocab, greedy_endpoint_rates=rates)
    report.update(audits[0] if len(stages) == 1 else dict(stages=audits))
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(overlay, args.output / 'overlay.pt')
    (args.output / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
