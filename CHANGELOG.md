# Changelog

Notable user-facing changes are recorded here. Versions follow `version` in
[extension.json](extension.json).

## Unreleased

### Performance

* **attention:** long prompts decode faster: at 262,000 tokens a forward takes
  10% less time for one token and 17% less for 16, as drafting uses. With
  `--context 1048576`, short prompts are no longer 3% slower. Replies to prompts
  beyond 8,192 tokens can be worded differently than in 0.1.0.

## 0.1.0 (2026-12-20)

First release. Built on Gufo main `107c2c2f` (v0.43.0-77, API 0.3.122); needs
extension API 0.3.116 or later. No Gufo release has 0.3.116 yet, so build Gufo
from main.

### Features

* **model:** serve Muse Glimmer 1.5 30B from Meta's packed INT4 safetensors,
  with the INT8 activation and INT4 KV rounding it was trained with.
* **serving:** chat, reasoning effort and budgets, tool calls, JSON schemas, up
  to eight requests decoding together, and prompt reuse from memory and disk.
* **drafting:** DFlash2, with the same replies as without.
* **vision:** image input, with the encoder from the model's directory.
* **cli:** `gufo prompt` and `gufo chat` run, with `--reasoning-effort` and
  `--speculative`. On Gufo `59699ad02` the effort option had no effect on
  `prompt`; it does at `107c2c2f`.
* **models:** the download commands name the Hugging Face revisions: `a40eef96`
  for the target and `1966a87a` for the drafter.

### Fixes

* **serving:** a request with a JSON schema now carries the chat template's
  line about the schema in the system message, in place of Gufo's own
  instruction. This changes the prompt, and so the reply, of such requests;
  others are unaffected.

### Performance

* **drafting:** a draft takes 11 ms instead of 27, and checking 16 tokens 70 ms
  instead of 140: 87 tok/s for code, from 53.
* **prefill:** about 4% faster.
* **vision:** images encode about 20% faster.
