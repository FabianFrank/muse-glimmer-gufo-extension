#!/usr/bin/env python3
"""Compare the CPU oracle with a running llama-server on the GGUF release.

llama-server continues a prompt greedily; the oracle then evaluates the same
tokens in one pass. Reports, for each generated position, whether both pick
the same token and how far the log-probabilities of llama.cpp's top tokens
are from the oracle's.
"""
import argparse, json, subprocess, tempfile, urllib.request
from pathlib import Path

import numpy as np

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Water boils at 100 degrees Celsius at sea level. At higher altitudes,",
]


def post(url, body):
    request = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--tokens", type=int, default=32)
    args = parser.parse_args()
    for prompt in PROMPTS:
        ids = post(args.server + "/tokenize",
                   {"content": prompt, "add_special": True})["tokens"]
        reply = post(args.server + "/completion",
                     {"prompt": ids, "n_predict": args.tokens, "temperature": 0,
                      "n_probs": 10, "cache_prompt": False})
        steps = reply["completion_probabilities"]
        chosen = [step["id"] for step in steps]
        print(f"{prompt!r} -> {reply['content'][:70]!r}")
        with tempfile.TemporaryDirectory() as scratch:
            tokens, out = Path(scratch, "tokens"), Path(scratch, "logits")
            tokens.write_text(" ".join(map(str, ids + chosen[:-1])))
            for mode in ("float", "trained"):
                subprocess.run([args.probe, args.model, tokens, out, mode],
                               check=True)
                logits = np.fromfile(out, np.float32).astype(np.float64)
                logits = logits.reshape(len(ids) + len(chosen) - 1, -1)
                logits = logits[len(ids) - 1:]
                logp = logits - np.logaddexp.reduce(logits, 1, keepdims=True)
                error = [abs(top["logprob"] - logp[i, top["id"]])
                         for i, step in enumerate(steps)
                         for top in step["top_logprobs"] if top["logprob"] > -8]
                same = sum(int(row.argmax()) == token
                           for row, token in zip(logp, chosen))
                print(f"  {mode:8} top-1 {same}/{len(chosen)}  |dlogp| mean "
                      f"{np.mean(error):.4f} p95 {np.quantile(error, .95):.4f} "
                      f"max {max(error):.4f}")


if __name__ == "__main__":
    main()
