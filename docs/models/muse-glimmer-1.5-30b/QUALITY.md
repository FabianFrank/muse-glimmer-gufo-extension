# Muse Glimmer 1.5 30B quality

Evidence that the engine computes what its references compute. The references
and the gates are in [MODEL.md](MODEL.md#correctness-reference). December 19,
2026.

| Check | Result |
| --- | --- |
| Text model against transformers, four texts of 8,192 tokens | Mean KL 0.023 to 0.077 by text and range; perplexity equal within the noise |
| The same at depth, the last 2,048 of 32,768 tokens | Mean KL 0.025, perplexity 7.42 against 7.43 |
| CPU text reference against transformers, 512 tokens, both without the trained rounding | Mean KL 5.4e-5, top-1 511/512 |
| Facts hidden in prompts of 64,016 and 249,445 tokens, served | 22 of 22 found |
| Rows of one forward against single-token decode, 320 positions, widths 1, 2, 5, 13 and 16, two prompts | Bit-identical, with and without drafting |
| DFlash2 replies against plain decoding, ten replies, greedy and seeded | Identical |
| CPU vision reference against transformers, FP32 | 7.4e-5 relative RMS |
| GPU vision encoder against transformers, FP32 | 3.2e-2; transformers in bfloat16 is at 1.8e-1 |
| Image preparation | Same pixels as Pillow. Same grids as transformers on the sizes in `tests/fixtures/vision.json`, and on 5,947 of the 6,603 in `tests/fixtures/vision_smart_resize.txt`; the other 656 have two equally close grids, and `GridFor` takes the larger on all of them (578 differ from transformers) |
| Tokenizer and chat template | Same as `tokenizers` and the checkpoint's template on the cases in `tests/fixtures/` |

## Text model against transformers

`tools/compare_text.py` evaluates the same tokens with transformers 5.17.0 in
FP32, on Meta's weights and with the rounding Meta specifies
([output](artifacts/2026-12-19-kernels/compare_text.txt), and
[with llama.cpp and the controls](artifacts/2026-12-19-text/compare_text.txt)). PPL is the text's
perplexity. Engine rows are decoding, 16 rows at a time, which gives the bits of
one at a time; prompt passes are as close.

| Text, positions from 2,048 on | KL | Same top token | PPL, engine | PPL, transformers | PPL, llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: |
| English novel | 0.033 | 91.2% | 8.363 | 8.408 | 8.315 |
| Italian novel | 0.034 | 92.4% | 8.559 | 8.588 | 8.408 |
| Python code | 0.051 | 95.1% | 1.564 | 1.563 | 1.520 |
| Technical documentation | 0.029 | 92.3% | 6.272 | 6.299 | 6.185 |
| English novel, positions 30,720 to 32,767 | 0.025 | 93.8% | 7.415 | 7.426 | |

- **The KL is the model's own noise.** On the English novel, transformers is
  0.033 from itself after its embeddings change by one part in a million: small
  differences flip INT8 codes. The other texts have no such control.
- **llama.cpp predicts the texts 1 to 3% better in perplexity** because it does
  not apply the trained INT8 activation rounding (`e922afc6e`, ROCm, Meta's INT4
  `Q4_K` GGUF). On the code, transformers without the rounding gets the same,
  1.521; the other texts were not run that way. Both are E7 in
  [EXPERIMENTS.md](EXPERIMENTS.md).

The texts: *War and Peace* (Project Gutenberg 2600) from character 1,000,000, at
depth from 10,000; *Dopo il divorzio* (43226) from 20,000; `argparse.py` of
CPython 3.13.16; Gufo's `server`, `writing-extensions`, `extension-api`, `cache`
and `cli` pages.

## Long prompts

`tools/check_serving.py long` hides the access codes of eleven warehouses at even
distances in *War and Peace*, named alike (three colors in four cities), and asks
through `gufo serve llm` with drafting, greedy, at low reasoning effort
([output](artifacts/2026-12-19-text/check_serving_long.txt)):

| Prompt | Each code | All in order | Sum of two | One that is not there |
| ---: | ---: | --- | --- | --- |
| 64,016 tokens | 11/11 | Right | Right | Says so |
| 249,445 tokens | 11/11 | Right | Right | Says so |

This shows that the model finds and uses what is in the prompt, not that its
logits are as exact there as at 32,768 tokens. Every question after the first
reuses the text from the prompt cache, so that is checked too.

## Serving

`tools/check_serving.py` on the released weights:
[chat, cache and drafting](artifacts/2026-12-19-serving/check_serving.txt),
[images](artifacts/2026-12-19-vision/check_serving_images.txt). They cover
reasoning, tool calls, JSON schemas, budgets, parallel requests, reuse from
memory and from disk after a restart, and images in one, two and follow-up turns.
