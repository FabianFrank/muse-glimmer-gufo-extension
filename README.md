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
requests decoding together, DFlash2 drafting, and images. Video is not
supported.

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

### Images

Send them as usual, as `image_url` parts with a data URL. An image takes up to
4,096 tokens, about one per 28×28 pixels, and larger ones are scaled down. The
encoder is part of the model's directory, so leave `--mmproj` out.

The first image loads the encoder, which then keeps about 4 GB of memory. A
1920×1080 image takes 2.3 seconds to encode.

### Drafting

```sh
gufo serve llm --model /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --speculative dflash2 --dflash-model /path/to/Muse-Glimmer-1.5-30B-INT4-assistant
```

The drafter proposes up to 15 tokens after each one, and the model verifies as
many as are likely to pay off. A request whose drafts do not pay for themselves
stops drafting for a while. Up to four requests draft together.

Drafting does not change the output: each token is the one the request's own
sampler selects from the model's logits, greedy or seeded. On a
Ryzen AI MAX+ 395 it raises decoding from 14.9 tok/s to about 52 for code and
maths and 22 for prose; see [docs/measurements.md](docs/measurements.md).

## Develop

[AGENTS.md](AGENTS.md) has the build and test commands, and
[docs/](docs/README.md) the design, findings and measurements.

## License

The source is MIT licensed ([LICENSE](LICENSE)). The pre-tokenizer and its
Unicode tables come from Gufo's Inkling 2 support
([LICENSES/inkling2-gufo.txt](LICENSES/inkling2-gufo.txt)). The weights are downloaded
separately under Meta's terms (Apache 2.0, with a usage policy).
