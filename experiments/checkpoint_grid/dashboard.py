"""Loopback-only monitor and self-contained snapshot for a checkpoint grid run."""

import argparse
import json
import time
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


@lru_cache(maxsize=12)
def points(path):
    import torch

    torch.set_num_threads(1)
    events = torch.load(path, map_location="cpu", weights_only=True)
    return {
        key: (events[key].flatten().double() / 2.302585092994046).tolist()
        for key in ("log_true", "log_pred", "log_peak")
    }


def snapshot(root):
    args = json.loads((root / "config.json").read_text())["args"]
    logs = root / "loss.jsonl"
    lines = logs.read_bytes().splitlines(keepends=True) if logs.exists() else []
    rows = [json.loads(line) for line in lines if line.endswith(b"\n")]
    results = root / "metrics.json"
    metrics = json.loads(results.read_text()) if results.exists() else {}
    events = {name: points(root / f"{name}.events.pt") for name in metrics}
    status = root / "exit_status"
    code = status.read_text().strip() if status.exists() else ""

    def optional(filename):
        file = root / filename
        return json.loads(file.read_text()) if file.exists() else {}

    return json.dumps(
        dict(
            progress=optional("progress.json"),
            baseline=optional("baseline.json"),
            counts=optional("counts.json"),
            subject=optional("subject_metrics.json"),
            config={
                "directional": args.get("directional", False),
                "qwen": args.get("qwen", False),
                "frozen_head": args.get("frozen_head", False),
                "random_init": args.get("random_init", False),
                "reconstruct": args.get("reconstruct", False),
                "query_activations": args.get(
                    "query_activations", args.get("directional", False)
                ),
                **{
                    k: args[k]
                    for k in (
                        "subject_steps",
                        "start_step",
                        "subject_batch",
                        "subject_tokens",
                        "checkpoint_stride",
                        "gain",
                    )
                    if k in args
                },
            }
            | {
                k: args[k]
                for k in (
                    "steps",
                    "updates",
                    "rows",
                    "width",
                    "depth",
                    "arms",
                    "objectives",
                    "rare_cutoff",
                    "probes",
                )
            },
            rows=rows,
            metrics=metrics,
            events=events,
            failed=code not in ("", "0"),
        ),
        separators=(",", ":"),
        allow_nan=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--port", type=int, default=38749)
    args = parser.parse_args()
    root = args.root
    template = Path(__file__).with_suffix(".html")
    dest = root / "dashboard.html"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.partition("?")[0]
            if path in ("/", "/index.html"):
                body, mime = page, "text/html"
            elif path == "/data.json":
                body, mime = data, "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.timeout = 1
        last = None
        check = 0
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        while True:
            if time.monotonic() >= check:
                state = (template.read_text(), snapshot(root))
                if state != last:
                    data = state[1].encode()
                    page = state[0].replace("/*DATA*/{}", state[1]).encode()
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_bytes(page)
                    tmp.replace(dest)
                    last = state
                check = time.monotonic() + 2
            server.handle_request()


if __name__ == "__main__":
    main()
