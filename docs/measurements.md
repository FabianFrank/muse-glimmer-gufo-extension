# Measurements

On a Ryzen AI MAX+ 395 (Radeon 8060S, `gfx1151`), December 19, 2026, unless noted.

## Drafting

400 tokens per reply through the server, one prompt each, from
`tools/check_serving.py drafting`:

| Reply | Plain | Greedy, drafted | Temperature 0.8, drafted |
| --- | ---: | ---: | ---: |
| Code | 14.9 tok/s | 53.5 tok/s | 48.2 tok/s |
| Maths | 14.9 tok/s | 52.0 tok/s | 41.7 tok/s |
| Prose | 14.9 tok/s | 21.9 tok/s | 19.4 tok/s |

Code beside prose: 46.8 and 17.4 tok/s, against 14.4 each without drafting.

llama.cpp `e922afc6e` (ROCm) with Meta's INT4 GGUF and its DFlash drafter gave
39.7 to 49.6 tok/s for code, 49.0 for maths and 15 to 24 for prose. Without the
drafter, at depths 0, 16,384 and 32,768, it read prompts at 464, 419 and 366
tok/s and decoded at 14.07, 13.86 and 13.65.

Tokens of the best chain that match the model's own greedy reply, over 40
positions, from `muse_glimmer_draft_probe ... reference`:

| Reply | bfloat16 activations | INT8, CPU | INT8, GPU |
| --- | ---: | ---: | ---: |
| Code | 6.10 | 6.17 | 6.12 |
| Maths | 6.10 | 6.00 | 6.40 |
| Prose | 1.25 | 1.25 | 1.25 |

Milliseconds, from `muse_glimmer_draft_probe ... bench`:

| Depth | 1 row | 4 rows | 8 rows | 12 rows | 16 rows | Draft |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 69.1 | 70.3 | 77.0 | 105.4 | 140.2 | 26.8 |
| 34,816 | 71.8 | 73.6 | 84.5 | 115.4 | 154.1 | 27.9 |

Computing the drafter's context adds about 1 ms to a forward and lowers prefill
from 730 to 720 tok/s.

## Images

Encoding one image, from `muse_glimmer_vision_probe MODEL IMAGE time`. The first
image also uploads the weights, 0.7 s.

| Image | Resized | Tokens | Prepare | Encode |
| --- | --- | ---: | ---: | ---: |
| 512×384 | 532×392 | 266 | 4 ms | 187 ms |
| 1210×845 | 1204×840 | 1,290 | 19 ms | 988 ms |
| 1920×1080 | 1932×1092 | 2,691 | 44 ms | 2,325 ms |
| 4000×3000 | 2044×1540 | 4,015 | 220 ms | 3,959 ms |

The encoder holds 3.7 to 4.0 GiB once it has seen an image.

Relative RMS difference from transformers 5.17.0 in FP32, with its position axes
corrected, on the 1210×845 image; from `tools/compare_vision.py --bfloat16`:

| | Before layer 0 | After layer 31 | After layer 50 | Output |
| --- | ---: | ---: | ---: | ---: |
| CPU reference, FP32 | 5.3e-7 | 1.5e-6 | 6.1e-5 | 7.4e-5 |
| GPU, binary16 | 3.7e-4 | 1.1e-3 | 3.8e-2 | 3.2e-2 |
| transformers, bfloat16 | 3.0e-3 | 1.5e-2 | 2.1e-1 | 1.8e-1 |

## Startup

1.5 s; 8.2 s with `--cache-disk`, which hashes the weights, and 9.0 s with the
drafter as well. The files were already in memory.

## Against llama.cpp

`tools/compare_llama.py` continues three prompts greedily with llama.cpp
`e922afc6e` (ROCm, Meta's INT4 `Q4_K` GGUF) and evaluates the same tokens with
the CPU reference on the INT4 safetensors. December 19, 2026, 32 tokens each:

| Reference arithmetic | Same top token | Mean difference in log-probability |
| --- | ---: | ---: |
| Float activations | 96 of 96 | 0.018 to 0.028 |
| Trained rounding (INT8 activations, INT4 global KV) | 95 of 96 | 0.16 to 0.24 |

llama.cpp does not apply the trained rounding, so the second row measures that
difference, not an error. The check covers short prompts only: it does not
reach the 2,048-token sliding window.

## GPU forward pass

`muse_glimmer_gpu_probe`, without drafting:

| Depth | Prefill, 2,048 tokens | Decode | 8 tokens at once |
| ---: | ---: | ---: | ---: |
| 0 | 730 tok/s | 14.97 tok/s | 73.8 ms |
| 16,384 | 641 tok/s | 14.42 tok/s | 77.4 ms |
| 32,768 | 596 tok/s | 14.13 tok/s | 79.9 ms |

Through `gufo bench`, which adds sampling and the server, 2,048 tokens prefill
at 729 tok/s and decode runs at 14.4 tok/s. A repeated 14,578-token prompt
starts from the cache in milliseconds instead of 21 seconds. While a long
prompt is read, other requests get a token about every 290 ms.

Batches of up to 16 tokens give exactly the logits of one token at a time.
Against the CPU reference on 384 tokens of English documentation, decode has a
mean KL divergence of 0.032 and the same top token in 362 positions. That is
the effect of storing queries, keys and values as binary16: small differences
move some activations to a neighboring INT8 code, and the reference with the
same binary16 storage is 0.035 away. Against the reference without trained
rounding, the GPU is at 0.022 and the exact reference at 0.024.
