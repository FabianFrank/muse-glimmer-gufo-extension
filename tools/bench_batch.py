#!/usr/bin/env python3
"""Times requests that decode together, through `gufo serve llm`.

    tools/bench_batch.py --gufo GUFO --model MODEL [--draft DRAFT] --out FILE

For 1, 2, 4 and 8 requests at once: tokens per second of all of them. FILE receives the replies, which must not depend on the build; compare
those of two builds before reading their times. Starts its own server.
"""

import argparse
import json
import time

import check_serving

# Eight prompts of a kind. Kinds are timed apart: drafts of code are accepted far
# more often than those of prose, and the slowest request ends a run.
PROMPTS = {
    "code": [f"Write a Python class for {what}, with docstrings and a few tests."
             for what in (
                 "an LRU cache", "a binary search tree", "a ring buffer",
                 "a priority queue", "a bank account", "a matrix",
                 "a rate limiter", "a linked list")],
    "prose": [f"Write a short story about {what}." for what in (
        "a lighthouse keeper who finds a letter", "a baker who cannot sleep",
        "a train that never stops", "two sisters and a boat",
        "a clock maker's last day", "a dog that waits at a harbour",
        "a teacher in a mountain village", "a garden behind a wall")],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gufo", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft")
    parser.add_argument("--port", type=int, default=18431)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    options = check_serving.drafter(args) if args.draft else ()
    replies = {}
    with check_serving.Server(args, *options, "--sessions", "8",
                              "--max-pending-per-client", "16",
                              context=8192) as server:
        server.ask("Hi", max_tokens=8)
        for kind, prompts in PROMPTS.items():
            for count in args.widths:
                rates = []
                for _ in range(args.repeats):
                    start = time.monotonic()
                    got = server.together(*(
                        (prompt, {"max_tokens": args.tokens,
                                  "cache_prompt": False,
                                  **check_serving.DIRECT})
                        for prompt in prompts[:count]))
                    took = time.monotonic() - start
                    if None in got:
                        raise SystemExit("a request failed")
                    rates.append(sum(r["usage"]["completion_tokens"]
                                     for r in got) / took)
                    for i, reply in enumerate(got):
                        replies.setdefault(f"{kind} {i}", []).append(
                            reply["text"])
                print(f"{kind}, {count} at once: " +
                      " ".join(f"{r:.1f}" for r in rates) + " tok/s in all",
                      flush=True)
    same = sum(len(set(texts)) == 1 for texts in replies.values())
    print(f"{same} of {len(replies)} prompts: one reply at every width")
    with open(args.out, "w") as out:
        json.dump(replies, out)


if __name__ == "__main__":
    main()
