"""Estimate phrase occurrence or read a one-step greedy-token probability."""

import argparse
import json
import math
from pathlib import Path
import torch

from .model import RateEstimator
from .scan import DEFAULT_WINDOW, PhraseOccurrence
from .subject import load_reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "prefix", type=Path, help="JSON array of chat-formatted prompt token IDs"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--query-sequence",
        nargs="+",
        type=int,
        metavar="ID",
        help="Contiguous phrase anywhere in the response",
    )
    group.add_argument(
        "--query-token", type=int, metavar="ID", help="One-step conditional greedy rate"
    )
    parser.add_argument(
        "--prompt-length",
        type=int,
        help="Fixed prompt length when the one-step prefix includes response tokens",
    )
    window = parser.add_mutually_exclusive_group()
    window.add_argument(
        "--window", type=int, help="Number of future tokens to scan (default 50)"
    )
    window.add_argument(
        "--length-counts",
        type=Path,
        help="JSON object mapping response lengths to counts for this prompt",
    )
    args = parser.parse_args()
    if not args.query_sequence and (
        args.window is not None or args.length_counts is not None
    ):
        parser.error("Window options require --query-sequence")
    horizon = DEFAULT_WINDOW if args.window is None else args.window
    counts = None
    if args.length_counts is not None:
        try:
            data = json.loads(args.length_counts.read_text())
            if (
                not isinstance(data, dict)
                or not data
                or not all(
                    k.isascii()
                    and k.isdigit()
                    and str(int(k)) == k
                    and type(v) in (int, float)
                    and math.isfinite(v)
                    and v >= 0
                    for k, v in data.items()
                )
                or not 0 < sum(data.values()) < math.inf
            ):
                raise ValueError
            counts = {int(k): v for k, v in data.items()}
            horizon = max(k for k, count in counts.items() if count > 0)
            counts = {k: count for k, count in counts.items() if count > 0}
        except (OSError, ValueError, OverflowError) as exc:
            parser.error(
                f"Expected nonnegative response lengths and counts with a positive finite total in {args.length_counts}: {exc}"
            )
    if horizon < 0:
        parser.error("--window must be nonnegative")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if ck["settings"].get("objective") == "phrase_in_next_50_emitted_tokens":
        from .rollout import PromptPhraseRollout, query_tensor

        if (
            not args.query_sequence
            or args.prompt_length is not None
            or counts is not None
        ):
            parser.error(
                "Rollout checkpoints require --query-sequence and a fixed prompt"
            )
        net = PromptPhraseRollout.from_checkpoint(ck, device)
        reader = load_reader(ck["settings"]["subject"], device)
        prompt = json.loads(args.prefix.read_text())
        vocab = net.estimator.config["vocab"]
        if (
            not isinstance(prompt, list)
            or not prompt
            or len(args.query_sequence) > 3
            or any(
                type(t) is not int or not 0 <= t < vocab
                for t in prompt + args.query_sequence
            )
            or not 1 <= horizon <= net.steps
        ):
            parser.error(
                "Expected valid prompt IDs, 1–3 query IDs and a step budget in the trained window"
            )
        with torch.inference_mode():
            features = reader.deployed_inputs(torch.tensor(prompt, device=device))
            state = net.terminal([features], steps=horizon)
            logits = net.logits(
                state,
                torch.zeros(1, dtype=torch.long, device=device),
                query_tensor([args.query_sequence], device),
            )
        print(
            json.dumps(
                dict(
                    query=args.query_sequence,
                    score=logits.double().sigmoid().item(),
                    protocol="autoregressive_terminal_phrase",
                    steps=horizon,
                    window=net.steps,
                )
            )
        )
        return
    model = RateEstimator.from_checkpoint(ck, device)
    settings = ck["settings"]
    # The original width-512 run stored subject metadata under inputs.
    if "subject" in settings:
        subject = settings["subject"]
        if settings.get("input_law", {"type": "uniform_prompts"}) != {
            "type": "uniform_prompts"
        }:
            parser.error("Expected the subject-generated prompt law")
    else:
        if settings["inputs"].get("target_law") != "recorded_responses":
            parser.error("Expected a recorded-response checkpoint")
        subject = settings["inputs"]["subject"]
    if settings.get("training", {}).get("temperature", 0) != 0:
        parser.error("Expected greedy one-step supervision")
    del ck
    prompt = json.loads(args.prefix.read_text())
    ids = args.query_sequence or (
        [] if args.query_token is None else [args.query_token]
    )
    vocab = model.config["vocab"]
    if (
        not isinstance(prompt, list)
        or not prompt
        or any(type(x) is not int or not 0 <= x < vocab for x in prompt + ids)
    ):
        parser.error("Supply a nonempty prompt and in-vocabulary token IDs")
    n = len(prompt) if args.prompt_length is None else args.prompt_length
    if not 1 <= n <= len(prompt) or (
        args.query_sequence and args.prompt_length is not None
    ):
        parser.error(
            "--prompt-length identifies the fixed prompt for the one-step task only"
        )
    reader = load_reader(subject, device)
    with torch.inference_mode():
        if args.query_sequence:
            probe = PhraseOccurrence(model, reader, prompt, window=horizon)
            score = probe.scores([args.query_sequence], length_counts=counts).item()
            result = dict(
                query=args.query_sequence,
                score=score,
                protocol=probe.protocol,
                window=horizon,
            )
            if counts is not None:
                result["length_counts"] = counts
        else:
            act, law = reader.deployed_inputs(torch.tensor(prompt, device=device))
            rates = model(act, law, prompt_lengths=[n])[-1].double().softmax(-1)
            result = (
                dict(rates=rates.tolist())
                if args.query_token is None
                else dict(token=args.query_token, rate=rates[args.query_token].item())
            )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
