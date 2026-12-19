#!/usr/bin/env python3
"""Checks the real model through `gufo serve llm`.

  check_serving.py --gufo BIN --model DIR --draft DIR CHECK...

drafting  replies with and without the drafter are identical; prints the speed
chat      reasoning, tools, JSON schemas, budgets and parallel requests
images    shapes are seen, reused and told apart, with and without the drafter
cache     a long prompt is reused from memory, and from disk after a restart
long      facts hidden at eleven depths of a long text (--text) are found, with
          prompts of up to 260,000 tokens

Starts its own servers and stops only those.
"""

import argparse
import base64
import json
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib

CODE = ("Write a Python class for an LRU cache with get, put and a size limit, "
        "with docstrings and a few tests.")
MATHS = ("Solve step by step: a train leaves at 9:40 at 84 km/h, another at "
         "10:10 from the same station at 112 km/h. When and where does the "
         "second catch the first?")
PROSE = "Write a short story about a lighthouse keeper who finds a letter."
DIRECT = {"chat_template_kwargs": {"enable_thinking": False}}

failures = 0


def check(name, passed, detail=""):
    global failures
    failures += not passed
    print(f"{'ok  ' if passed else 'FAIL'} {name}" +
          (f": {detail}" if detail and not passed else ""), flush=True)


class Server:
    def __init__(self, args, *options, context=65536):
        self.url = f"http://127.0.0.1:{args.port}"
        self.log = tempfile.NamedTemporaryFile(
            prefix="muse_server_", suffix=".log", delete=False)
        self.process = subprocess.Popen(
            [args.gufo, "serve", "llm", "--model", args.model, "--host",
             "127.0.0.1", "--port", str(args.port), "--sessions", "2",
             "--context", str(context), *options],
            stdout=self.log, stderr=subprocess.STDOUT)

    def __enter__(self):
        while True:
            if self.process.poll() is not None:
                sys.exit(f"the server ended; see {self.log.name}")
            try:
                urllib.request.urlopen(self.url + "/v1/models", timeout=2)
                return self
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.2)

    def __exit__(self, *_):
        self.process.terminate()
        self.process.wait()

    def ask(self, messages, **options):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        body = {"messages": messages, "max_tokens": 600, "temperature": 0,
                **options}
        request = urllib.request.Request(
            self.url + "/v1/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        try:
            reply = json.load(urllib.request.urlopen(request, timeout=3600))
        except urllib.error.HTTPError as error:
            sys.exit(f"{error.code}: {error.read().decode()[:600]}")
        message = reply["choices"][0]["message"]
        return {"message": message, "text": message.get("content") or "",
                "thought": message.get("reasoning_content") or "",
                "calls": message.get("tool_calls") or [],
                "finish": reply["choices"][0]["finish_reason"],
                "usage": reply["usage"]}

    def together(self, *requests):
        replies = [None] * len(requests)

        def run(i, arguments):
            replies[i] = self.ask(arguments[0], **arguments[1])

        threads = [threading.Thread(target=run, args=item)
                   for item in enumerate(requests)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        return replies


def drafter(args):
    return "--speculative", "dflash2", "--dflash-model", args.draft


def schema(properties):
    return {"type": "json_schema", "json_schema": {
        "name": "reply", "strict": True, "schema": {
            "type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False}}}


def drafting(args):
    sampled = {"temperature": 0.8, "top_p": 0.95, "seed": 42}
    person = {"type": "object", "properties": {"name": {"type": "string"},
                                               "age": {"type": "integer"}},
              "required": ["name", "age"], "additionalProperties": False}
    requests = {}
    for name, prompt in ("code", CODE), ("maths", MATHS), ("prose", PROSE):
        requests[f"{name}, greedy"] = prompt, DIRECT
        requests[f"{name}, sampled"] = prompt, {**DIRECT, **sampled}
    requests["reasoning"] = MATHS, {"reasoning_effort": "low"}
    requests["JSON schema"] = "Give me five fictional people.", {
        **DIRECT, "response_format": schema(
            {"people": {"type": "array", "items": person}})}
    runs = []
    for options in drafter(args), ():
        with Server(args, *options) as server:
            server.ask("Hi", max_tokens=8)
            run = {name: server.ask(prompt, **{"max_tokens": 400, **more})
                   for name, (prompt, more) in requests.items()}
            beside = server.together(*(
                (prompt, {"max_tokens": 400, **DIRECT})
                for prompt in (CODE, PROSE)))
            run["code beside prose"], run["prose beside code"] = beside
            runs.append(run)
    for name, plain in runs[1].items():
        drafted = runs[0][name]
        speeds = [r["usage"]["completion_tokens_per_second"]
                  for r in (plain, drafted)]
        check(f"{name}: {speeds[0]:.1f} tok/s plain, {speeds[1]:.1f} drafted",
              (plain["text"], plain["thought"]) ==
              (drafted["text"], drafted["thought"]), "the replies differ")


def chat(args):
    low = {"reasoning_effort": "low"}
    capital = ("What is the capital of Italy, and which river crosses it? "
               "One sentence.")
    weather = "What's the weather in Forlì and in Oslo?"
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather of a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"},
                                      "days": {"type": "integer"}},
                       "required": ["city"]}}}]
    with Server(args, *drafter(args)) as server:
        r = server.ask(capital, **low)
        check("reasoning, then an answer", r["thought"] and "Rome" in r["text"], r)
        r = server.ask(capital, **DIRECT)
        check("no reasoning", not r["thought"] and "Rome" in r["text"], r)
        r = server.ask([{"role": "user", "content": capital}, r["message"],
                        {"role": "user", "content": "And of France?"}], **low)
        check("second turn", "Paris" in r["text"], r)
        r = server.ask(weather, tools=tools, **low)
        cities = {json.loads(c["function"]["arguments"])["city"]
                  for c in r["calls"]}
        check("two tool calls", r["finish"] == "tool_calls" and
              cities == {"Forlì", "Oslo"}, r)
        results = [{"role": "tool", "tool_call_id": c["id"],
                    "content": "18 C, sunny"} for c in r["calls"]]
        r = server.ask([{"role": "user", "content": weather}, r["message"],
                        *results], tools=tools, **low)
        check("answer from tool results", "18" in r["text"], r)
        r = server.ask("Hello!", tools=tools, tool_choice="required", **low)
        check("required tool call", len(r["calls"]) > 0, r)
        r = server.ask("Give me a fictional person.", response_format=schema(
            {"name": {"type": "string"}, "age": {"type": "integer"}}), **low)
        check("JSON schema", json.loads(r["text"]).keys() == {"name", "age"}, r)
        r = server.ask("How many primes are below 60? Think carefully.",
                       thinking_budget_tokens=20)
        used = r["usage"]["completion_tokens_details"]["reasoning_tokens"]
        check("reasoning budget", used <= 20 and r["text"], r)
        a, b = server.together((capital, low), ("List three fruits.", low))
        check("two at once", "Rome" in a["text"] and b["text"], (a, b))


def picture(left, right, width=640, height=360):
    """A PNG of a square in the left half and a disc in the right one."""
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        for x in range(width):
            square = 60 <= x < 260 and 80 <= y < 280
            disc = (x - 480) ** 2 + (y - 180) ** 2 < 100 ** 2
            rows += bytes(left if square else right if disc else (245,) * 3)

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data)))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(bytes(rows))) + chunk(b"IEND", b""))
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def images(args):
    red, green, blue = (210, 30, 30), (30, 150, 50), (30, 60, 210)
    text = {"type": "text", "text": "Which shapes do you see, from left to "
            "right, and in which colors? One short sentence."}
    replies = []
    for options in ([], drafter(args)):
        label = "drafted" if options else "plain"
        with Server(args, *options) as server:
            first = [{"role": "user", "content": [picture(red, blue), text]}]
            r = server.ask(first, **DIRECT)
            said = r["text"].lower()
            check(f"{label}: one image", "red" in said and "blue" in said and
                  "square" in said and "circle" in said and
                  said.index("red") < said.index("blue"), said)
            replies.append(r["text"])
            r = server.ask([*first, r["message"], {
                "role": "user", "content": "And what color is the background?"}],
                **DIRECT)
            check(f"{label}: second turn, {r['usage']['cached_tokens']} of "
                  f"{r['usage']['prompt_tokens']} tokens reused",
                  "white" in r["text"].lower() and
                  r["usage"]["cached_tokens"] > 250, r)
            r = server.ask([{"role": "user", "content":
                             [picture(green, blue), text]}], **DIRECT)
            check(f"{label}: another image of the same size",
                  "green" in r["text"].lower() and "red" not in r["text"].lower(),
                  r["text"])
            r = server.ask([{"role": "user", "content": [
                {"type": "text", "text": "First:"}, picture(red, blue),
                {"type": "text", "text": "Second:"}, picture(green, blue),
                {"type": "text", "text": "Which colors changed, from what to "
                 "what?"}]}], reasoning_effort="low")
            said = r["text"].lower()
            check(f"{label}: two images", "red" in said and "green" in said, said)
            a, b = server.together(
                ([{"role": "user", "content": [picture(blue, green), text]}],
                 DIRECT), (MATHS, DIRECT))
            check(f"{label}: beside another chat", "blue" in a["text"].lower() and
                  "green" in a["text"].lower() and len(b["text"]) > 200, (a, b))
    check("the same reply with and without drafting", replies[0] == replies[1],
          replies)


def cache(args):
    colors = "red", "blue", "green", "amber"
    lines = [f"Record {i}: the {colors[i % 4]} crate number {i * 37 % 1009} "
             f"went to bay {i % 23}." for i in range(900)]
    lines[411] = "Record 411: the secret password is 'walnut-72'."
    question = [{"role": "user", "content": "\n".join(lines) + "\n\nWhat is the "
                 "secret password? Answer with the password only."}]
    low = {"reasoning_effort": "low"}

    def verify(name, reply, answer, reuse):
        usage = reply["usage"]
        source = usage["gufo"]["component_cache"]["reuse"]
        check(f"{name}: {usage['cached_tokens']} of {usage['prompt_tokens']} "
              f"tokens reused", answer in reply["text"] and source in reuse,
              (reply["text"], source))

    with tempfile.TemporaryDirectory(dir="/var/tmp") as directory:
        options = *drafter(args), "--cache-disk", directory
        with Server(args, *options) as server:
            first = server.ask(question, **low)
            verify("long prompt", first, "walnut-72", ("none",))
            verify("second turn", server.ask(
                [*question, first["message"],
                 {"role": "user", "content": "Which record was it? Number only."}],
                **low), "411", ("live", "ram"))
            verify("same prompt again", server.ask(question, **low),
                   "walnut-72", ("live", "ram"))
        with Server(args, *options) as server:
            verify("after a restart", server.ask(question, **low), "walnut-72",
                   ("disk",))


def long(args):
    """Every question of a length follows the same text, so it is read once."""
    places = [(city, color) for city in ("Trento", "Bergen", "Cork", "Leiden")
              for color in ("red", "blue", "green")]
    absent = places.pop()
    text = open(args.text, encoding="utf-8").read()
    low = {"reasoning_effort": "low", "max_tokens": 2500}
    with Server(args, *drafter(args), context=262144) as server:
        sample = server.ask(text[:60000], max_tokens=1)["usage"]["prompt_tokens"]
        for length in args.lengths:
            paragraphs = text[:int(60000 / sample * length)].split("\n\n")
            codes = [str(10007 + (i * 48611 + length * 7) % 89989)
                     for i in range(len(places))]
            for i in reversed(range(len(places))):
                at = round(i / (len(places) - 1) * len(paragraphs))
                city, color = places[i]
                paragraphs.insert(at, f"The access code of the {color} warehouse "
                                      f"in {city} is {codes[i]}.")
            document = "\n\n".join(paragraphs)

            def ask(question):
                start = time.time()
                reply = server.ask(f"{document}\n\n---\n\n{question}", **low)
                usage = reply["usage"]
                print(f"     {usage['prompt_tokens']} tokens, "
                      f"{usage['cached_tokens']} reused, {time.time() - start:.1f} s, "
                      f"prefill {usage['prompt_tokens_per_second']:.0f} tok/s, "
                      f"decode {usage['completion_tokens_per_second']:.1f} tok/s, "
                      f"finish {reply['finish']}", flush=True)
                return reply["text"]

            found = []
            for (city, color), code in zip(places, codes):
                said = ask(f"What is the access code of the {color} warehouse in "
                           f"{city}? Answer with the number only.")
                found.append(code in said)
                if not found[-1]:
                    print(f"     {color} {city}: {code}, not {said!r}", flush=True)
            check(f"{length}: {sum(found)} of {len(found)} facts", all(found), found)
            said = ask("The text gives access codes of several warehouses. List "
                       "all of those codes in the order they appear, one per line, "
                       "numbers only.")
            listed = [word for word in said.split() if word in codes]
            check(f"{length}: all in order", listed == codes, said)
            total = int(codes[1]) + int(codes[-2])
            (city, color), (other, shade) = places[1], places[-2]
            said = ask(f"Add the access code of the {color} warehouse in {city} and "
                       f"that of the {shade} warehouse in {other}. Answer with the "
                       "sum only.").replace(",", "")
            check(f"{length}: sum of two", str(total) in said, (total, said))
            said = ask(f"What is the access code of the {absent[1]} warehouse in "
                       f"{absent[0]}? If the text does not give it, answer UNKNOWN.")
            check(f"{length}: an absent one", "UNKNOWN" in said, said)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gufo", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--port", type=int, default=18431)
    parser.add_argument("--text", help="a long plain text, for the long check")
    parser.add_argument("--lengths", type=int, nargs="+",
                        default=[16000, 64000, 128000, 250000])
    checks = {"drafting": drafting, "chat": chat, "images": images,
              "cache": cache, "long": long}
    parser.add_argument("checks", nargs="+", choices=checks)
    args = parser.parse_args()
    for name in args.checks:
        checks[name](args)
    sys.exit(failures != 0)


if __name__ == "__main__":
    main()
