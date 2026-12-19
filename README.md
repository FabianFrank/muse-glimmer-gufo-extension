# Muse Glimmer 1.5 for Gufo

Run Meta's **Muse Glimmer 1.5 30B** (dense, 1M context, vision, DFlash2
drafting) on a single AMD Strix Halo, from Meta's own INT4 weights.

This is a [Gufo](https://github.com/gufo-org/gufo) source extension: it builds
into Gufo's OpenAI-compatible server, with its own HIP kernels for `gfx1151`.

- **Meta's INT4 as released.** It reads the packed safetensors directly, without
  conversion, and applies the rounding the model was trained with.
- **Fast decoding.** Meta's DFlash2 drafter proposes up to 15 tokens at a time.
  Replies are identical to plain decoding, greedy or seeded.
- **A complete server.** Gufo's text API with reasoning, native tool calls, JSON
  schemas, image input, and RAM and disk prompt caching.

Served, 400 tokens per reply
([BENCHMARKS.md](docs/models/muse-glimmer-1.5-30b/BENCHMARKS.md)):

| Reply | Plain | DFlash2 |
| --- | ---: | ---: |
| Code | 15.2 tok/s | 87.3 tok/s |
| Maths | 15.2 tok/s | 88.8 tok/s |
| Prose | 15.2 tok/s | 26.0 tok/s |

Prompts are read at 748 tok/s.

Maintainer: Francesco Moca ([@franzmoca](https://github.com/franzmoca)).
[Report bugs here](https://github.com/franzmoca/muse-glimmer-gufo-extension/issues).

## Models

| Repository | Size | |
| --- | ---: | --- |
| [Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | 14.95 GiB | Text model and vision encoder |
| [Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) | 1.63 GiB | DFlash2 drafter, optional |

Meta's GGUF builds are not supported.

## Quick start

Build Gufo with the extension. The `flake.lock` pins the Gufo revision it was
validated with:

```sh
git clone https://github.com/franzmoca/muse-glimmer-gufo-extension
cd muse-glimmer-gufo-extension
nix build    # ./result/bin/gufo
```

Without Nix, with
[Gufo's prerequisites](https://github.com/gufo-org/gufo#build-from-source):

```sh
git clone https://github.com/gufo-org/gufo
cd gufo
cmake --preset release -DGUFO_EXTENSION_DIRS=/path/to/muse-glimmer-gufo-extension
cmake --build --preset release --parallel 4
```

Download the models and serve them with drafting:

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir muse/INT4
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant --local-dir muse/assistant
./result/bin/gufo serve llm --model muse/INT4 \
  --speculative dflash2 --dflash-model muse/assistant
```

`--model` is the directory, not a file. Without a drafter, the
server decodes one token at a time.

## Image input

Send images as `image_url` parts with a data URL. The encoder is part of the
model's directory, so leave `--mmproj` out. An image takes up to 4,096 tokens,
about one per 28 × 28 pixels, and larger ones are scaled down.

The first image loads the encoder, which then keeps about 4 GB of memory. A
1920 × 1080 image takes 2.3 seconds to encode. Video is not supported.

## Reasoning and tools

- Reasoning effort sets the template's reasoning strength: `low` 8, `medium`
  32, `high` 256, `xhigh` and the default 512.
- With thinking off the model answers directly, except when tools are offered:
  it then reasons at strength 8, because it has to choose between answering and
  calling.
- With tools, automatic choice and parallel calls allowed, calls are not
  constrained by a grammar. `tool_choice: required` and
  `parallel_tool_calls: false` are.

## Options

| Option | Default | |
| --- | --- | --- |
| `--context N` | 262,144 | Tokens a session holds, at most 1,048,576. The default takes 3.8 GB per session |
| `--speculative dflash2\|off` | `off` (`dflash2` with `--dflash-model`) | Draft with DFlash2 |
| `--dflash-model PATH` | | The drafter's directory |
| `--cache-disk PATH` | | Keep prompts on disk. Hashes the weights at startup, about 7 seconds with the files in memory |

## Documentation

- [MODEL.md](docs/models/muse-glimmer-1.5-30b/MODEL.md): the architecture, files,
  memory, code map, drafting, vision and correctness reference.
- [BENCHMARKS.md](docs/models/muse-glimmer-1.5-30b/BENCHMARKS.md): speed, and how
  it was measured.
- [QUALITY.md](docs/models/muse-glimmer-1.5-30b/QUALITY.md): accuracy against the
  references, transformers and llama.cpp.
- [EXPERIMENTS.md](docs/models/muse-glimmer-1.5-30b/EXPERIMENTS.md): what was
  tried, kept or not, with its numbers.
- [BACKLOG.md](docs/models/muse-glimmer-1.5-30b/BACKLOG.md): open work.

## License

MIT, see [LICENSE](LICENSE). The pre-tokenizer and its Unicode tables come from
Gufo's Inkling 2 support
([LICENSES/inkling2-gufo.txt](LICENSES/inkling2-gufo.txt)). The weights are
downloaded separately under Meta's terms (Apache 2.0, with a usage policy).
