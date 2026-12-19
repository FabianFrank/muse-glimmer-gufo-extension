# Muse Glimmer 1.5 for Gufo

A [Gufo](https://github.com/gufo-org/gufo) source extension for Meta's
[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
on Linux x86-64 / Strix Halo `gfx1151`. It reads Meta's packed
[INT4 safetensors](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
directly, without conversion or requantization.

Maintainer: Francesco Moca ([@franzmoca](https://github.com/franzmoca)).

## Status

**In development.** Text generation works: chat, tool calls, JSON schemas,
reasoning effort and budgets, prompt reuse from memory or disk, up to eight
requests decoding together, and DFlash2 drafting. Images are missing.

| Part | State |
| --- | --- |
| Configuration, weight loading, directory probe | Done |
| CPU reference, with the trained INT8 activation and INT4 KV rounding | Done |
| Tokenizer, chat template, tool calls | Done |
| GPU INT4 projection for decode (1 to 16 rows) | Done |
| GPU INT4 projection for prefill | Done |
| GPU forward pass (prefill, decode, verification batches) | Done |
| Sessions, prompt cache, serving | Done |
| DFlash2 drafting | Done |
| Images and video | Not started |

## Use

```sh
gufo serve llm --model /path/to/Muse-Glimmer-1.5-30B-INT4 --context 65536
```

- The model is the downloaded directory, not a file. Without `--context`, a
  session holds 262,144 tokens and takes 3.8 GB; the model's limit is 1,048,576.
- Reasoning effort sets the template's reasoning strength: `low` 8, `medium`
  32, `high` 256, `xhigh` and the default 512. With thinking off the model
  answers directly, except when tools are offered: it then reasons at strength
  8, because it has to choose between answering and calling.
- With tools, automatic choice and parallel calls allowed, calls are not
  constrained by a grammar. `tool_choice: required` and
  `parallel_tool_calls: false` are.
- `--cache-disk` hashes the weights at startup. With the files already in
  memory that takes about 7 seconds.

### Drafting

```sh
gufo serve llm --model /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --speculative dflash2 --dflash-model /path/to/Muse-Glimmer-1.5-30B-INT4-assistant
```

The drafter proposes up to 15 tokens after each one, and the model verifies as
many as are likely to pay off. A request whose drafts do not pay for themselves
stops drafting for a while. Up to four requests draft together.

Drafting does not change the output: each token is the one the request's own
sampler selects from the model's logits, greedy or seeded. Through the server,
400 tokens per reply, December 19, 2026:

| Reply | Plain | Greedy, drafted | Temperature 0.8, drafted |
| --- | ---: | ---: | ---: |
| Code | 14.9 tok/s | 53.5 tok/s | 48.2 tok/s |
| Maths | 14.9 tok/s | 52.0 tok/s | 41.7 tok/s |
| Prose | 14.9 tok/s | 21.9 tok/s | 19.4 tok/s |

These are one prompt each. All of these replies, one with reasoning, one with a
JSON schema and two decoded side by side were identical with and without the
drafter. `muse_glimmer_draft_probe` measures the drafter's accuracy and speed
and checks that verification is exact.

## Reference check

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

`muse_glimmer_gpu_probe` on a Ryzen AI MAX+ 395 (Radeon 8060S), December 19,
2026, without drafting:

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

## Build and test

```sh
cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=/path/to/muse-glimmer-gufo-extension
cmake --build --preset gpu-test --target gufo muse_glimmer_tests
ctest --preset gpu-full -R '^muse_glimmer\.' --output-on-failure
```

Run these in a Gufo checkout, in its `nix develop` shell. `flake.nix` pins the
Gufo revision used. The tests need no model files, except that the tokenizer
test is skipped unless `MUSE_GLIMMER_MODEL` names the model directory.
`tools/make_text_fixtures.py` regenerates the text fixtures from it.

## License

The source is MIT licensed ([LICENSE](LICENSE)). The pre-tokenizer and its
Unicode tables come from Gufo's Inkling 2 support
([LICENSES/inkling2-gufo.txt](LICENSES/inkling2-gufo.txt)). The weights are downloaded
separately under Meta's terms (Apache 2.0, with a usage policy).
