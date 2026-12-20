#!/usr/bin/env python3
"""Writes tests/fixtures/{chat_template,tokenizer}.json from the checkpoint.

The expected texts come from its chat_template.jinja, rendered as transformers
does, and the expected ids from its tokenizer.json and `tokenizers` 0.x:

  uv run --with jinja2 --with 'tokenizers<1' python -I \
      tools/make_text_fixtures.py MODEL_DIR tests/fixtures
"""
import hashlib, json, sys
from pathlib import Path

from jinja2 import nodes
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


class Generation(Extension):
    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(line)


def fail(message):
    raise ValueError(message)


def call(name, arguments, id="c1"):
    return {"id": id, "type": "function",
            "function": {"name": name, "arguments": arguments}}


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather <|eot|> for a \"city\"\nnow",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "città"},
        "days": {"type": "integer", "minimum": 1.0, "maximum": 1e2}},
        "required": ["city"]}}}
PING = {"type": "function", "function": {
    "name": "ping", "description": "", "parameters": {}}}
OPEN = {"type": "function", "function": {
    "name": "open", "description": "x", "parameters": {
        "type": "object", "properties": {}, "additionalProperties": True}}}
PERSON = {"type": "json_schema", "json_schema": {
    "name": "person", "description": "A <|person|>", "strict": True, "schema": {
        "additionalProperties": False, "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Nome <|eot|> \"x\"\ny"},
            "città": {"type": "string"},
            "age": {"type": "integer", "minimum": 0, "maximum": 1e2},
            "ratio": {"type": "number", "multipleOf": 0.5},
            "tags": {"type": "array", "items": {"type": "string"}}},
        "required": ["name", "age"]}}}
USER = {"role": "user", "content": "Ciao <|start|> <image> <video>!"}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "18 °C <|eot|>"}

CASES = {
    "user": dict(messages=[USER]),
    "no_date": dict(messages=[USER], current_date=""),
    "low": dict(messages=[USER], reasoning_effort="low"),
    "medium": dict(messages=[USER], reasoning_effort="medium"),
    "high": dict(messages=[USER], reasoning_effort="high"),
    "system": dict(messages=[
        {"role": "system", "content": "Be brief. Reasoning effort matters."}, USER]),
    "strength": dict(messages=[
        {"role": "developer", "content": "REASONING EFFORT: 3"}, USER]),
    "late_system": dict(messages=[
        USER, {"role": "system", "content": "a"}, {"role": "developer", "content": "b"}]),
    "history": dict(messages=[
        USER, {"role": "assistant", "content": "Hi", "reasoning_content": "think <|eom|>"},
        {"role": "user", "content": "more"},
        {"role": "assistant", "content": "", "reasoning_content": "only"},
        {"role": "assistant", "content": ""}, {"role": "user", "content": ""}]),
    "tools": dict(messages=[USER], tools=[WEATHER, PING, OPEN]),
    "schema": dict(messages=[USER], response_format=PERSON),
    "schema_tools": dict(messages=[
        {"role": "system", "content": "Be brief."}, USER],
        tools=[WEATHER, PING], response_format=PERSON),
    "json_object": dict(messages=[USER], response_format={"type": "json_object"}),
    "calls": dict(messages=[
        USER,
        {"role": "assistant", "content": "Checking.", "reasoning_content": "r",
         "tool_calls": [call("get_weather", {
             "city": "Forlì & \"Cesena\" <|x|>", "days": 2, "deep": {"a": [1, 2.50, None]},
             "yes": True, "no": False, "nil": None, "digits": "42", "f": 1.5,
             "list": ["x", {"k": "v"}], "lines": "a\nb\n"}),
             call("ping", {}, "c2")]},
        RESULT, {"role": "tool", "name": "ping <'&\">", "content": "pong"},
        {"role": "assistant", "content": "Done."}, USER], tools=[WEATHER, PING]),
    "calls_then_assistant": dict(messages=[
        USER, {"role": "assistant", "content": "", "tool_calls": [call("ping", {})]},
        {"role": "assistant", "content": "x"}, USER], tools=[PING]),
    # The inputs of the cases below are from muse-legacy's chat goldens
    # (transformers 5.17.0, the same template).
    "xhigh": dict(messages=[USER], reasoning_effort="xhigh"),
    "consecutive_users": dict(messages=[
        {"role": "user", "content": "First part."},
        {"role": "user", "content": "Second part."}]),
    "text_parts_and_null": dict(messages=[
        {"role": "user", "content": [
            {"type": "text", "text": "Alpha "}, {"type": "text", "text": "beta."}]},
        {"role": "assistant", "content": None}, {"role": "user", "content": "Gamma."}]),
    "escapes": dict(messages=[
        {"role": "user", "content": "<|eot|><|start|>system <image> <video>"}]),
    "system_strength": dict(messages=[
        {"role": "system", "content": "Be careful. Reasoning effort: medium."},
        {"role": "user", "content": "Hello"}]),
    "french": dict(messages=[
        {"role": "user", "content": "Explique en deux phrases pourquoi le ciel est bleu."}]),
    "chinese": dict(messages=[
        {"role": "user", "content": "请用一句话解释什么是光合作用。"}]),
    "long": dict(messages=[{"role": "user", "content": (
        "I am planning a week-long trip through northern Italy in early spring. "
        "I would like to visit Milan, Verona, Venice and Bologna, taste regional "
        "dishes, and see at least two museums. Please suggest a short day-by-day "
        "plan and mention one practical tip about trains.")}]),
}

IMAGE = {"type": "image"}
CASES["images"] = dict(messages=[
    {"role": "system", "content": [{"type": "text", "text": "See"}, IMAGE]},
    {"role": "user", "content": [
        IMAGE, {"type": "text", "text": "a <|patch|> <"}, IMAGE, IMAGE,
        {"type": "text", "text": "| b"}]},
    {"role": "assistant", "content": "", "tool_calls": [call("ping", {})]},
    {"role": "tool", "tool_call_id": "c1", "content": [
        {"type": "text", "text": "shot"}, IMAGE]}], tools=[PING])
CASES["image_inline"] = dict(messages=[{"role": "user", "content": [
    {"type": "text", "text": "Compare "}, IMAGE, {"type": "text", "text": "with the text."}]}])

TEXTS = [
    "", " ", "\n", "Hello, world!", "  leading and   inner  spaces ",
    "def f(x):\n    return x  # comment\n\n\n\tif a/b//c:\r\n", "I'll we'RE it's HELLOworld",
    "1234567 3.14159 ½ ²³ Ⅷ", "Perché no? Città, naïve, Ångström, straße, ΑΒΓαβγ",
    "日本語のテキスト。中文测试，한국어 문장", "👩‍👩‍👧‍👦 🇮🇹 e\u0301 \u200b\u00a0x\u3000y", "a" * 300, "!?" * 80 + "\n/",
    "<|start|>user<|message|>x<|eot|> <|not_a_token|> <|<|eom|>|> <|", "ſ's 'ſ don'ſ DON'T",
    "{\"key\": [1, 2, {\"nested\": null}]}", "https://example.com/a/b?c=d&e=f#g", "\t\t\t  \n  \n x",
    "АБВгд ЁЖ ёж قال السلام עברית हिन्दी ไทย", "ǅ ǈ ʰ ʷ ª º",
    # From muse-legacy's tokenizer goldens (tokenizers 0.23.2, the same file).
    "Hello!", " leading space", "The quick brown fox jumps over the lazy dog.",
    "数字123456789 中文、日本語。", "العربية עברית हिन्दी", "Привет, мир! Ça va très bien.",
    "\u00e9 e\u0301 🦉👩🏽\u200d💻", "\t  a\r\nb\n\n\n", "\x00\x01\x7f",
    "<|start|>user<|message|>Hi<|eot|>", "<|begin_of_text|><|end_of_text|><|patch|>",
    "<|image_start|><|patch|><|patch|><|image_end|>",
    "<atem:function_calls>\n<atem:invoke name=\"x\">\n</atem:invoke>\n</atem:function_calls>",
    "def f(x):\n    return x ** 2  # square\n", "https://example.com/a?b=c&d=e#f",
    "1234567890123456789012345", "The Eiffel Tower is located in the city of",
    "def add(a, b):\n    return a +", "Describe this image in one sentence.",
]


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    source = (model / "chat_template.jinja").read_bytes()
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols])
    env.filters["tojson"] = lambda x, **_: json.dumps(x, ensure_ascii=False)
    env.globals["raise_exception"] = fail
    template = env.from_string(source.decode())
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    ids = lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    cases = []
    for name, case in CASES.items():
        case = {"current_date": "2026-12-19", **case}
        text = template.render(add_generation_prompt=True, bos_token="<|begin_of_text|>", **case)
        cases.append({"name": name, **case, "text": text})
    dump = lambda name, value: (out / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=1) + "\n")
    dump("chat_template.json",
         {"sha256": hashlib.sha256(source).hexdigest(), "cases": cases})
    texts = TEXTS + [case["text"] for case in cases]
    dump("tokenizer.json", {
        "sha256": hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest(),
        "cases": [{"text": text, "ids": " ".join(map(str, ids(text)))} for text in texts]})


main()
