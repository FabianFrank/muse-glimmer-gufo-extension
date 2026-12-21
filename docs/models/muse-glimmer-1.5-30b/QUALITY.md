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

## Segments of 0.1.0 and after

E14 changed the order in which attention adds its keys after position 8,192.
Both orders decoded the same 2,048 tokens at each depth, 16 at a time, after the
same prompt passes ([output](artifacts/2026-12-20-segments/quality.txt)). The last
column is the change in nats per token with its 95% interval; negative is better.

| Text | Depth | PPL, 0.1.0 | PPL, now | Change |
| --- | ---: | ---: | ---: | ---: |
| English novel | 8,192 | 7.803 | 7.830 | +0.0035 ± 0.0085 |
| English novel | 32,768 | 7.791 | 7.777 | -0.0019 ± 0.0092 |
| English novel | 65,536 | 7.911 | 7.920 | +0.0011 ± 0.0122 |
| English novel | 131,072 | 7.036 | 6.951 | -0.0121 ± 0.0087 |
| English novel | 196,608 | 8.224 | 8.189 | -0.0043 ± 0.0112 |
| English novel | 247,808 | 7.721 | 7.694 | -0.0034 ± 0.0118 |
| English novel | All six | 7.739 | 7.717 | -0.0028 ± 0.0042 |
| Source code | 8,192 | 2.392 | 2.395 | +0.0010 ± 0.0103 |
| Source code | 32,768 | 1.486 | 1.482 | -0.0024 ± 0.0089 |
| Source code | 65,536 | 1.492 | 1.493 | +0.0008 ± 0.0083 |
| Source code | 131,072 | 1.997 | 1.982 | -0.0075 ± 0.0139 |
| Source code | 196,608 | 1.409 | 1.405 | -0.0027 ± 0.0058 |
| Source code | 247,808 | 1.665 | 1.659 | -0.0031 ± 0.0091 |
| Source code | All six | 1.708 | 1.704 | -0.0023 ± 0.0039 |

The two are 0.023 and 0.015 (mean KL) from each other, and each is as far from
the prompt passes. The comparisons with transformers above are from before E14 and
were not repeated.

`tools/check_serving.py long`, with one more question per code, the warehouse it
belongs to ([output](artifacts/2026-12-20-segments/long.txt)):

| Prompt | Version | Each code | Its warehouse | All in order | Sum, absent one |
| --- | --- | ---: | ---: | --- | --- |
| Gufo's documentation, 119,076 tokens | 0.1.0 | 10/11 | 11/11 | Right | Right |
| The same | Now | 10/11, the same one wrong | 11/11 | One left out | Right |
| *War and Peace*, 126,882 tokens | Now | 11/11 | 11/11 | Right | Right |
| The same, 247,443 tokens | Now | 11/11 | 11/11 | Right | Right |

## GGUF models (UD-IQ4_XS and UD-Q4_K_XL)

Evaluated on December 21, 2026 across 12,285 scored tokens (three 4,096-token
sequences crossing the 2,048-token sliding window: WikiText-2 test split,
[EXPERIMENTS.md](EXPERIMENTS.md), and `hip/executor.cpp` + `hip/layers.hip.cpp`)
using exact decode logits from `muse_glimmer_gpu_probe ... logits`. Lower PPL
and negative `dNLL` (95% interval over 64-token blocks) are better.

| Dataset (4,096 tok) | `meta-int4` PPL | `UD-Q4_K_XL` PPL | `UD-IQ4_XS` PPL | `UD-IQ4_XS` dNLL vs `meta-int4` |
| --- | ---: | ---: | ---: | ---: |
| WikiText-2 (prose) | 6.3897 | 6.2762 | **6.1191** | -0.0433 ± 0.0138 |
| Technical docs | 7.1032 | 7.0098 | **6.8284** | -0.0394 ± 0.0130 |
| C++/HIP code | 1.8631 | 1.8642 | **1.8267** | -0.0197 ± 0.0105 |
| **Overall (12,285 tok)** | **4.3892** | **4.3448** | **4.2419** | **-0.0341 ± 0.0072** |

Pairwise divergence against `meta-int4` across all 12,285 tokens:

- `UD-IQ4_XS`: `dNLL -0.0341 ± 0.0072`, mean KL `0.0548` (median `0.0165`),
  top-1 agreement `92.3%`.
- `UD-Q4_K_XL`: `dNLL -0.0102 ± 0.0042`, mean KL `0.0191` (median `0.0057`),
  top-1 agreement `95.2%`.

Additional GGUF correctness checks on `UD-IQ4_XS`:

- `muse_glimmer_gpu_probe ... check` vs float CPU oracle (24 tokens): 24/24
  top-1, mean KL `3.70e-04` (max `1.41e-03`).
- `muse_glimmer_draft_probe ... exact` with `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`:
  0 of 320 positions differ across widths 1, 2, 5, 13 and 16 (plain and
  drafting, logits and per-layer residuals).
- `muse_glimmer.gguf` and `muse_glimmer.gguf_gpu`: CPU/GPU parity across all 11
  GGML tensor formats (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `IQ4_NL`, `IQ3_S`,
  `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`) and bit-identical 1..16 batch invariance.

## Serving

`tools/check_serving.py` on the released weights:
[chat, cache and drafting](artifacts/2026-12-19-serving/check_serving.txt),
[images](artifacts/2026-12-19-vision/check_serving_images.txt). They cover
reasoning, tool calls, JSON schemas, budgets, parallel requests, reuse from
memory and from disk after a restart, and images in one, two and follow-up turns.
