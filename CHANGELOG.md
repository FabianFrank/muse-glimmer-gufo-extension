# Changelog

Notable user-facing changes are recorded here. Versions follow `version` in
[extension.json](extension.json).

## Unreleased

Built on Gufo v0.43.0 (`59699ad02`); needs extension API 0.3.116 or later.

### Features

* **model:** serve Muse Glimmer 1.5 30B from Meta's packed INT4 safetensors,
  with the INT8 activation and INT4 KV rounding it was trained with.
* **serving:** chat, reasoning effort and budgets, tool calls, JSON schemas, up
  to eight requests decoding together, and prompt reuse from memory and disk.
* **drafting:** DFlash2, with the same replies as without.
* **vision:** image input, with the encoder from the model's directory.
