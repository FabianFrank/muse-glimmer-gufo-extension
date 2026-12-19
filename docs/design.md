# Design

## The text model

52 layers, width 6,656, feed-forward width 19,968, 32 query heads sharing 2
key/value heads of 128, 202,048 tokens. Three of four layers attend to the last
2,048 positions and use rotary positions; every fourth attends to everything and
uses none.

Meta trained it with the rounding it ships with:

- **Weights** are 4-bit codes in groups of 256, with a binary16 scale and
  fractional offset per group.
- **Activations** entering a matrix are rounded to INT8 with one scale per token.
- **Keys and values** of the global layers are rounded to 4 bits in groups of 32.
  We apply the rounding and store the result as binary16.

`qat_quantization_spec.json` and `packed_quant_config.json` in the model's
directory define all of it.

## The code

| Files | Role |
| --- | --- |
| `config`, `tensor_files`, `weights`, `draft_weights` | Read and check the model's files |
| `tokenizer`, `pretokenizer`, `unicode*` | Text to tokens |
| `chat_template`, `output_stream` | Messages to a prompt; the model's output to reasoning, answers and tool calls |
| `reference` | The CPU reference, for validation builds only |
| `hip/packed_gemv`, `hip/packed_gemm` | INT4 × INT8 products, up to 16 rows and for prefill |
| `hip/attention`, `hip/attend`, `hip/layers` | The other kernels of a layer |
| `hip/executor` | Runs the layers on a stream and owns the key/value caches |
| `hip/draft_*`, `hip/drafter` | The drafter |
| `engine` | Sessions: prefill, decode, verify, draft |
| `draft_policy` | Which drafts to propose and verify |
| `cache_adapter`, `hip/state_copy` | Checkpoints for Gufo's prompt cache |
| `vision/` | Images; see [vision.md](vision.md) |
| `runner` | Gufo's text runner: requests, sampling, grammars, budgets |

Two executors share the weights, one for prefill passes of 2,048 rows and one
for up to 16 rows, so other requests keep decoding between the layers of a long
prefill.

A sliding layer keeps its keys and values in a ring. The ring is longer than the
window by a pass and a checkpoint chunk, so going back a few tokens needs
nothing but evaluating them again.
