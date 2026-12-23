#!/usr/bin/env python3
"""Checks the real model through `gufo serve llm`.

  check_serving.py --gufo BIN --model DIR --draft DIR CHECK...

drafting  replies with and without the drafter are identical; prints the speed
chat      reasoning, tools, JSON schemas, budgets and parallel requests
images    shapes are seen, reused and told apart, with and without the drafter
cache     a long prompt is reused from memory, and from disk after a restart
long      facts hidden at eleven depths of a long text (--text) are found, with
          prompts of up to 260,000 tokens
errors    bad requests get a 4xx and the server goes on; streamed replies equal
          the others; a stop string cuts a reply; no protocol marker leaks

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
# Four prompts that no tuning here has seen, from muse-legacy-gufo-extension
# (https://github.com/mecattaf/muse-legacy-gufo-extension/blob/v0.5.0/tools/
# reference/prompts_holdout.json).
HELD_OUT = {
    "explanation": (
        "Explain why bread crust goes soft in a sealed bag. Write three "
        "sentences for a curious home baker, including one practical "
        "suggestion."),
    "Python": (
        "Write a Python function first_duplicate(items) that returns the first "
        "value encountered twice in a list of strings, or None if there is "
        "none. Include two assertions. Return only code."),
    "extraction": (
        "Return a JSON array, without commentary, for these orders. Include "
        "the fields id (string), units (integer), and shipped (boolean). "
        "A31: 6 units sent. B19: 12 units queued. C54: 3 units sent. R08: 4 "
        "units queued."),
    "translation": (
        "Translate into French, keeping the date and time unambiguous. Return "
        "only the translation. The night train to Vienna leaves platform "
        "seven at 23:40 on 3 March. The dining car closes shortly after "
        "departure, but the conductor can bring breakfast to your "
        "compartment."),
}
# Markers of the reply format. None of them belongs in a reply.
MARKERS = "<|message|>", "<|eom|>", "<|start|>", "<|end|>", " to="

failures = 0
leaks = []


def check(name, passed, detail=""):
    global failures
    failures += not passed
    print(f"{'ok  ' if passed else 'FAIL'} {name}" +
          (f": {detail}" if detail and not passed else ""), flush=True)


def answer(message, finish, usage):
    """A reply, whether it was sent whole or in pieces."""
    reply = {"message": message, "text": message.get("content") or "",
             "thought": message.get("reasoning_content") or "",
             "calls": message.get("tool_calls") or [], "finish": finish,
             "usage": usage}
    leaks.extend(marker for marker in MARKERS
                 if marker in reply["text"] + reply["thought"])
    return reply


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

    def request(self, messages, stream=False, **options):
        """The response to a chat request, with whatever status it has."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        body = {"messages": messages, "max_tokens": 600, "temperature": 0,
                **options}
        if stream:
            body |= {"stream": True, "stream_options": {"include_usage": True}}
        request = urllib.request.Request(
            self.url + "/v1/chat/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(request, timeout=3600)
        except urllib.error.HTTPError as error:
            return error

    def ask(self, messages, **options):
        response = self.request(messages, **options)
        if response.status != 200:
            sys.exit(f"{response.status}: {response.read().decode()[:600]}")
        reply = json.load(response)
        choice = reply["choices"][0]
        return answer(choice["message"], choice["finish_reason"],
                      reply["usage"])

    def stream(self, messages, **options):
        """What `ask` returns, put together from the events of the reply."""
        response = self.request(messages, stream=True, **options)
        if response.status != 200:
            sys.exit(f"{response.status}: {response.read().decode()[:600]}")
        message = {"role": "assistant", "content": "", "reasoning_content": ""}
        calls, finish, usage = {}, None, None
        for line in response:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                sys.exit(f"the stream failed: {event['error']}")
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                delta = choice["delta"]
                for key in "content", "reasoning_content":
                    message[key] += delta.get(key) or ""
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(part["index"], {
                        "id": part.get("id"), "type": "function",
                        "function": {"name": "", "arguments": ""}})
                    for key, value in part.get("function", {}).items():
                        call["function"][key] += value
                finish = choice["finish_reason"] or finish
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
        return answer(message, finish, usage)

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
    for name, prompt in HELD_OUT.items():
        requests[f"held out {name}, greedy"] = prompt, DIRECT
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
        usage = drafted["usage"]
        check(f"{name}: {speeds[0]:.1f} tok/s plain, {speeds[1]:.1f} drafted, "
              f"{usage['draft_tokens_accepted']} of {usage['draft_tokens']} "
              "verified drafts accepted",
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
        person = "Give me a fictional person."
        fields = schema({"name": {"type": "string"},
                         "age": {"type": "integer"}})
        r = server.ask(person, response_format=fields, **low)
        check("JSON schema", json.loads(r["text"]).keys() == {"name", "age"}, r)
        # The template's line about the schema is 62 tokens for this one,
        # counted with tokenizers on the template's own text. It replaces Gufo's
        # own instruction with the schema, so nothing else is added.
        plain = server.ask(person, max_tokens=1, **low)
        shaped = server.ask(person, max_tokens=1, response_format=fields, **low)
        plain, shaped = (r["usage"]["prompt_tokens"] for r in (plain, shaped))
        check(f"JSON schema in the prompt: {shaped - plain} tokens more",
              shaped - plain == 62, (plain, shaped))
        r = server.ask("How many primes are below 60? Think carefully.",
                       thinking_budget_tokens=20)
        used = r["usage"]["completion_tokens_details"]["reasoning_tokens"]
        check("reasoning budget", used <= 20 and r["text"], r)
        a, b = server.together((capital, low), ("List three fruits.", low))
        check("two at once", "Rome" in a["text"] and b["text"], (a, b))
    # More than four at once once failed in Gufo's scheduler (E25).
    with Server(args, *drafter(args), "--sessions", "8",
                "--max-pending-per-client", "16", context=8192) as server:
        replies = server.together(*(
            (f"Name {n} fruits, one per line.", {"max_tokens": 48, **DIRECT})
            for n in range(3, 11)))
        check("eight at once", all(r and r["text"] for r in replies),
              [r and r["text"] for r in replies])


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


def errors(args):
    context = 4096
    low = {"reasoning_effort": "low"}
    capital = ("What is the capital of Italy, and which river crosses it? "
               "One sentence.")
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Current weather of a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    kinds = {"plain": (capital, low),
            "tools": ("What's the weather in Forlì?", {"tools": tools, **low}),
            "JSON schema": ("Give me a fictional person.", {
                "response_format": schema({"name": {"type": "string"},
                                           "age": {"type": "integer"}}),
                **low})}
    fillers = {"a bad image": [{"role": "user", "content": [
                   {"type": "image_url", "image_url": {
                       "url": "data:image/png;base64,"
                              + base64.b64encode(b"bad PNG").decode()}},
                   {"type": "text", "text": "Describe it."}]}],
               "a prompt longer than the context":
                   " ".join(["context"] * (context + 512))}

    def parts(reply):
        calls = [(c["function"]["name"], c["function"]["arguments"])
                 for c in reply["calls"]]
        return (reply["text"], reply["thought"], calls,
                reply["usage"]["completion_tokens"], reply["finish"])

    for options in drafter(args), ():
        label = "drafted" if options else "plain"
        with Server(args, *options, context=context) as server:
            for name, messages in fillers.items():
                response = server.request(messages, max_tokens=8)
                body = response.read().decode()
                try:
                    message = json.loads(body)["error"]["message"]
                except (ValueError, KeyError, TypeError):
                    message = ""
                check(f"{label}: {name} is refused, with a message",
                      400 <= response.status < 500 and message,
                      (response.status, body[:300]))
                response = server.request("Hi", max_tokens=8)
                check(f"{label}: the next request after {name} is served",
                      response.status == 200, (response.status,
                                               response.read()[:300]))
            for name, (prompt, more) in kinds.items():
                whole = server.ask(prompt, **more)
                pieces = server.stream(prompt, **more)
                check(f"{label}: {name}, streamed and whole replies are the "
                      f"same, {whole['usage']['completion_tokens']} tokens, "
                      f"finish {whole['finish']}",
                      parts(whole) == parts(pieces),
                      (parts(whole), parts(pieces)))
            control = server.ask("Name six rivers of Europe, one per line.",
                                 **DIRECT)
            words = [w for w in control["text"].split() if w.isalpha()]
            stop = words[len(words) // 2] if len(words) > 3 else ""
            check(f"{label}: a reply to cut, "
                  f"{control['usage']['completion_tokens']} tokens",
                  stop and control["finish"] == "stop", control)
            if stop:
                cut = control["text"].partition(stop)[0]
                for how, send in (("whole", server.ask),
                                  ("streamed", server.stream)):
                    r = send("Name six rivers of Europe, one per line.",
                             stop=[stop], **DIRECT)
                    check(f"{label}: stop {stop!r} cuts a {how} reply",
                          r["text"] == cut and r["finish"] == "stop",
                          (r["text"], r["finish"], cut))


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
              "cache": cache, "long": long, "errors": errors}
    parser.add_argument("checks", nargs="+", choices=checks)
    args = parser.parse_args()
    for name in args.checks:
        checks[name](args)
    check("no protocol marker in any reply", not leaks, sorted(set(leaks)))
    sys.exit(failures != 0)


if __name__ == "__main__":
    main()
