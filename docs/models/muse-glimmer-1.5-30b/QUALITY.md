# Muse Glimmer 1.5 30B quality

Evidence that the engine computes what its references compute. The references
and the gates are in [MODEL.md](MODEL.md#correctness-reference). December 19,
2026.

| Check | Result |
| --- | --- |
| GPU decode against the CPU reference, 384 tokens of English documentation | Mean KL 0.032, top-1 362/384 |
| Rows of one forward against single-token decode, 320 positions, widths 1, 2, 5, 13 and 16, two prompts | Bit-identical, with and without drafting |
| DFlash2 replies against plain decoding, ten replies, greedy and seeded | Identical |
| CPU vision reference against transformers, FP32 | 7.4e-5 relative RMS |
| GPU vision encoder against transformers, FP32 | 3.2e-2; transformers in bfloat16 is at 1.8e-1 |
| Image preparation | Same pixels as Pillow, same grids as transformers on the sizes in `tests/fixtures/vision.json` |
| Tokenizer and chat template | Same as `tokenizers` and the checkpoint's template on the cases in `tests/fixtures/` |

## Where the text model's 0.032 comes from

Queries, keys and values are stored as binary16. Small differences move some
activations to a neighboring INT8 code; the reference with the same binary16
storage is 0.035 away from itself without. Against the reference without trained
rounding, the GPU is at 0.022 and the exact reference at 0.024.

## llama.cpp

`tools/compare_llama.py` continues three prompts greedily with llama.cpp
`e922afc6e` (ROCm, Meta's INT4 `Q4_K` GGUF) and evaluates the same tokens with
the CPU reference, 32 tokens each:

| Reference arithmetic | Same top token | Mean difference in log-probability |
| --- | ---: | ---: |
| Float activations | 96 of 96 | 0.018 to 0.028 |
| Trained rounding (INT8 activations, INT4 global KV) | 95 of 96 | 0.16 to 0.24 |

llama.cpp does not apply the trained rounding, so the second row measures that
difference, not an error. The prompts are short: they do not reach the
2,048-token sliding window.

## Serving

`tools/check_serving.py` on the released weights:
[chat, cache and drafting](artifacts/2026-12-19-serving/check_serving.txt),
[images](artifacts/2026-12-19-vision/check_serving_images.txt). They cover
reasoning, tool calls, JSON schemas, budgets, parallel requests, reuse from
memory and from disk after a restart, and images in one, two and follow-up turns.
