# Changelog

## Unreleased

- Read the packed INT4 safetensors of Muse Glimmer 1.5 30B and recognize their
  directory.
- Add a CPU reference with the trained INT8 activation and INT4 KV rounding.
- Add the GPU INT4 projection for decode and draft verification.
- Add the GPU INT4 projection for prefill.
- Add the GPU forward pass: attention, norms, KV caches and the executor.
- Add the tokenizer, the chat template and the translation of the model's
  addressed messages into reasoning, answers and tool calls.
- Serve the model: sessions, batched decode, prompt reuse from memory and disk,
  output grammars and reasoning budgets.
- Draft with DFlash2, with the same output as without.
- Keep what unused cache slots hold from changing the last bit of attention.
- Add `AGENTS.md`, `docs/` and `tools/check_serving.py`.
- Read images: preparation, the image encoder on the GPU and in the CPU reference,
  and prompts that mix images and text.
