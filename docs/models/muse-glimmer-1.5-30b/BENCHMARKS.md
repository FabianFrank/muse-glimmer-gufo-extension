# Muse Glimmer 1.5 30B benchmarks

AMD Ryzen AI MAX+ 395 (Radeon 8060S, `gfx1151`), 128 GB unified memory, Meta's
INT4 safetensors and INT4 DFlash2 drafter, Gufo `59699ad02`. December 19, 2026,
one run each unless noted.

## Drafting, served

`tools/check_serving.py drafting`: 400 tokens per reply through `gufo serve llm`,
one prompt each, tok/s. Replies are identical with and without the drafter.
Latest run: [check_serving.txt](artifacts/2026-12-19-serving/check_serving.txt).

| Reply | Plain | DFlash2, greedy | DFlash2, temperature 0.8 |
| --- | ---: | ---: | ---: |
| Code | 14.9 | 53.1 | 48.2 |
| Maths | 14.9 | 52.0 | 41.8 |
| Prose | 14.9 | 21.9 | 19.5 |

Code beside prose: 46.7 and 17.2 tok/s, against 14.4 each without drafting.

## Text model

`muse_glimmer_gpu_probe`, without drafting:

| Depth | Prefill, 2,048 tokens | Decode | 8 tokens at once |
| ---: | ---: | ---: | ---: |
| 0 | 730 tok/s | 14.97 tok/s | 73.8 ms |
| 16,384 | 641 tok/s | 14.42 tok/s | 77.4 ms |
| 32,768 | 596 tok/s | 14.13 tok/s | 79.9 ms |

Through `gufo bench`, which adds sampling and the server, 2,048 tokens prefill
at 729 tok/s and decode runs at 14.4 tok/s. `gufo bench` ignores `-d` for
extensions, so depths need the probe. While a long prompt is read, other
requests get a token about every 290 ms. A repeated 14,578-token prompt starts
from the cache in milliseconds instead of 21 seconds.

Milliseconds per forward with the drafter loaded (`muse_glimmer_draft_probe ...
bench`):

| Depth | 1 row | 4 rows | 8 rows | 12 rows | 16 rows | Draft |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 69.1 | 70.3 | 77.0 | 105.4 | 140.2 | 26.8 |
| 34,816 | 71.8 | 73.6 | 84.5 | 115.4 | 154.1 | 27.9 |

Computing the drafter's context adds about 1 ms to a forward and lowers prefill
from 730 to 720 tok/s.

## Long prompts, served

`tools/check_serving.py long`, with drafting. A question after the first reuses
the text from the prompt cache:

| Prompt | Read | First answer after | Later answers after |
| ---: | ---: | ---: | ---: |
| 64,016 tokens | 568 tok/s | 115 s | 2 to 6 s |
| 249,445 tokens | 369 tok/s | 11 min 17 s | 8 to 14 s |

Answers are short, and decode at 28 to 46 tok/s at 64,016 tokens and 20 to 44 at
249,445.

## llama.cpp

`e922afc6e` (ROCm) with Meta's INT4 GGUF and DFlash drafter, December 18, 2026.
Its prompts are not those of the table above.

| Depth | Prefill | Decode |
| ---: | ---: | ---: |
| 0 | 464 tok/s | 14.07 tok/s |
| 16,384 | 419 tok/s | 13.86 tok/s |
| 32,768 | 366 tok/s | 13.65 tok/s |

With the drafter: 39.7 to 49.6 tok/s for code, 49.0 for maths, 15 to 24 for
prose.

## Images

`muse_glimmer_vision_probe MODEL IMAGE time`, after the first image. That one
also uploads the weights, 0.7 s.

| Image | Resized | Tokens | Prepare | Encode |
| --- | --- | ---: | ---: | ---: |
| 512 × 384 | 532 × 392 | 266 | 4 ms | 187 ms |
| 1210 × 845 | 1204 × 840 | 1,290 | 19 ms | 988 ms |
| 1920 × 1080 | 1932 × 1092 | 2,691 | 44 ms | 2,325 ms |
| 4000 × 3000 | 2044 × 1540 | 4,015 | 220 ms | 3,959 ms |

## Startup

With the files already in memory: 1.5 s; 8.2 s with `--cache-disk`, which hashes
the weights, and 9.0 s with the drafter as well.
