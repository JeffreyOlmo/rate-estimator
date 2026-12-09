"""Estimate phrase occurrence or read a one-step greedy-token probability."""

import argparse
import json
from pathlib import Path
import torch

from .model import RateEstimator
from .phrase import PositionFreePhrase, PROTOCOL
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
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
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
            score = (
                PositionFreePhrase(model, reader, prompt)
                .scores([args.query_sequence])
                .item()
            )
            result = dict(query=args.query_sequence, score=score, protocol=PROTOCOL)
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
