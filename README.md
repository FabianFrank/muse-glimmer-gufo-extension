# Muse Glimmer 1.5 for Gufo

A [Gufo](https://github.com/gufo-org/gufo) source extension for Meta's
[Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
on Linux x86-64 / Strix Halo `gfx1151`. It reads Meta's packed
[INT4 safetensors](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
directly, without conversion or requantization.

Maintainer: Francesco Moca ([@franzmoca](https://github.com/franzmoca)).

## Status

**In development: it cannot generate text yet.** There is no GPU engine and no
text runner.

| Part | State |
| --- | --- |
| Configuration, weight loading, directory probe | Done |
| CPU reference, with the trained INT8 activation and INT4 KV rounding | Done |
| Tokenizer, chat template, tool calls | Not started |
| GPU INT4 projection for decode (1 to 16 rows) | Done |
| GPU INT4 projection for prefill | Done |
| Attention, sessions, prompt cache, serving | Not started |
| DFlash2 drafting | Not started |
| Images and video | Not started |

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

## Build and test

```sh
cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=/path/to/muse-glimmer-gufo-extension
cmake --build --preset gpu-test --target gufo muse_glimmer_tests
ctest --preset gpu-full -R '^muse_glimmer\.' --output-on-failure
```

Run these in a Gufo checkout, in its `nix develop` shell. `flake.nix` pins the
Gufo revision used. The tests need no model files.

## License

The source is MIT licensed ([LICENSE](LICENSE)). The weights are downloaded
separately under Meta's terms (Apache 2.0, with a usage policy).
