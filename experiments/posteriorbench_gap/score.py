"""Score an output prefix, or an entire sampled response, using the isolated estimator."""

import argparse
import json
from pathlib import Path

import torch

from .model import Estimator


def score(checkpoint, ids, full_response=False, *, prompt=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if "best_snapshot" in saved:
        saved = saved["best_snapshot"]
    if "prompts" in saved:
        from .multiprompt import PromptEstimator

        if prompt not in saved["prompts"]:
            raise ValueError("Choose --prompt from " + ", ".join(saved["prompts"]))
        model = PromptEstimator.from_snapshot(saved, prompt)
        task = saved["settings"]["task"]
    else:
        pid = saved["meta"]["prompt_id"]
        if prompt is not None and prompt != pid:
            raise ValueError(f"Checkpoint is for {pid}")
        prompt = pid
        model = Estimator.restore(saved)
        task = saved["meta"].get("task")
    if any(i < 0 or i >= model.cfg.vocab for i in ids):
        raise ValueError("Invalid token ID")
    if full_response:
        from .sampled_eval import joint_factors

        if task != "sampled50" or len(ids) != model.cfg.length:
            raise ValueError(
                "Provide a complete response to the sampled-response model"
            )
        row = torch.tensor([ids], dtype=torch.long)
        output = model.log_rates(row[:, model.cfg.inputs :])[0, -1]
        posterior = joint_factors(model, row)[0]
        joint = output + posterior.sum()
        return dict(
            prompt_id=prompt,
            query=ids,
            step=saved["step"],
            log_output_rate=float(output),
            log_input_given_output=posterior.tolist(),
            log_joint_rate=float(joint),
            rate=float(joint.exp()),
        )
    if len(ids) > model.cfg.outputs:
        raise ValueError("Invalid token ID or query longer than the fitted horizon")
    logp = model.log_rates(torch.tensor([ids], dtype=torch.long))[0]
    return dict(
        prompt_id=prompt,
        query=ids,
        step=saved["step"],
        conditional_probabilities=logp.diff(prepend=logp.new_zeros(1)).exp().tolist(),
        log_prefix_rates=logp.tolist(),
        rate=float(logp[-1].exp()) if len(logp) else 1.0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--prompt", help="Required prompt ID for shared checkpoints")
    parser.add_argument("--full-response", action="store_true")
    parser.add_argument("ids", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    path = args.run / "best.pt"
    if (args.run / "cursor.json").exists():
        cursor = json.loads((args.run / "cursor.json").read_text())
        if cursor["slot"] not in ("a", "b"):
            raise ValueError("Unknown checkpoint slot")
        path = args.run / (cursor["slot"] + ".pt")
        if path.stat().st_size != cursor["size"]:
            raise ValueError("Incomplete mirror checkpoint")
    print(
        json.dumps(
            score(
                path, args.ids, args.full_response, prompt=args.prompt
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
