# Muse Glimmer 1.5 30B experiments

One section per experiment, kept or not. Measurements are on Strix Halo
`gfx1151` with Meta's INT4 safetensors, December 19, 2026, unless noted.

| # | Experiment | Result | Status |
| --- | --- | --- | --- |
| E1 | Drafter with INT8 instead of bfloat16 activations | accepted tokens unchanged: 6.10 → 6.12 code, 1.25 → 1.25 prose | retained |
| E2 | Drafter's accepted length on documentation and on the model's own replies | 0.59 against 6.1 tokens: the text, not a bug | analysis |
| E3 | Pauses beside a long prompt | hidden tokens at 290 ms each, not a stall | analysis |
| E4 | Excluded keys kept out of the attention sums | drafted and plain replies identical, from 5 of 10 | retained |
| E5 | Image positions looked up with swapped axes | against transformers 5.3e-1 → 7.4e-5 | retained |
| E6 | Binary16 vision encoder | 3.2e-2 from FP32, where bfloat16 is 1.8e-1 | retained |
| E7 | Text model against transformers on 8,192-token texts | as close as transformers is to itself; the trained rounding costs 0.027 nats on code | analysis |

## E1: INT8 activations in the drafter

The drafter was trained with bfloat16 activations, while the target's fast
kernels take INT8. Tokens of the best chain that match the model's own greedy
reply, over 40 positions (`muse_glimmer_draft_probe MODEL DRAFT reference 40
PROMPT`):

| Reply | bfloat16, CPU | INT8, CPU | INT8, GPU |
| --- | ---: | ---: | ---: |
| Code | 6.10 | 6.17 | 6.12 |
| Maths | 6.10 | 6.00 | 6.40 |
| Prose | 1.25 | 1.25 | 1.25 |

INT8 costs no accepted tokens, so the drafter shares the target's kernels.

## E2: judge a drafter on the model's own replies

On human-written documentation the drafter matched 0.59 tokens on average, which
looked like a bug. The target itself predicts only 46% of that text. On its own
greedy replies the same code matches 6.1 tokens for code and maths.

## E3: the wait before a visible token is not always a stall

Beside a long prompt, a chat could pause for 2 seconds. Nothing was blocked: the
model was writing 7 tokens that are not shown, the end of its thought and the
header of its answer, at 290 ms each. Count generated tokens, not visible ones.

## E4: a zero weight does not remove a value from a matrix-core sum

Five of ten replies differed with and without drafting, by a word or so after
hundreds of tokens. Plain decoding differed from itself too: a first run on an
empty cache did not match later ones. It came down to one layer at one position
in 320 tokens.

Attention excluded keys by giving them weight 0. On `gfx1151`,
`wmma_f32_16x16x16_f16` does not ignore such a term: 0 times a negative value is
-0, and adding that changes the last bit of the sum. In isolation, over 10
million sums with 9 of 16 weights at zero:

| Excluded values | Sums that changed |
| --- | ---: |
| Positive, any size | 0% |
| Ordinary, both signs | 8.4% |
| All negative, or all -0 | 16.8% |

So a token's output depended on what unused cache slots held, such as rejected
drafts. Rounding to INT8 right after attention hid nearly all of it.

`Attend` now clears excluded values before the product. After that, 0 of 320
positions differ at widths 1, 2, 5, 13 and 16, and all ten replies are
identical. `attention_test` compares the output before it is rounded, and fails
without the fix (2,064 of 4,096 values differ); the same test on a whole model
passed with the bug in place.

## E5: transformers 5.17.0 looks image positions up with the wrong axes

The encoder differed from transformers' by 5.8% before the first layer and by
53% in its output. The patch projection and the interpolation each agreed on
their own.

The model was trained with the axes of its position table swapped. transformers
5.17.0 does not swap them. Its current source does, with a comment on the
original code, and so does llama.cpp since ggml-org/llama.cpp#32433. The
extension swaps them, and `tools/compare_vision.py` corrects older versions of
transformers; after that the CPU reference agrees to 7.4e-5.

A reference is a program with bugs too: when it disagrees, find the step and ask
a second one.

## E6: binary16 in the vision encoder

Relative RMS difference from transformers in FP32, on one 1210 × 845 image
([output](artifacts/2026-12-19-vision/compare_vision.txt),
[image](artifacts/2026-12-19-vision/make_image.py)):

| | Before layer 1 | After layer 31 | After layer 34 | After layer 50 | Output |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU reference, FP32 | 5.3e-7 | 1.5e-6 | 3.0e-5 | 6.1e-5 | 7.4e-5 |
| GPU, binary16 | 3.7e-4 | 1.1e-3 | 1.5e-2 | 3.8e-2 | 3.2e-2 |
| transformers, bfloat16 | 3.0e-3 | 1.5e-2 | 1.4e-1 | 2.1e-1 | 1.8e-1 |

The jump in layers 32 to 34 is the model's: any small difference grows 9 to 20
times there, also the one between two FP32 programs. Judge a kernel by the early
layers, and the output against bfloat16's, the released precision.

## E7: the text model against transformers

Until here the text model had been compared with this repository's own CPU
reference, on 384 tokens, and with llama.cpp on three short prompts.
`tools/compare_text.py` runs transformers' layers in FP32 with Meta's weights,
and adds the rounding `qat_quantization_spec.json` describes through hooks.

**The rounding makes the model chaotic.** Without it, the CPU reference is at KL
5.4e-5 from transformers on 512 tokens. With it, at 0.025. A change of the
embeddings by one part in a million moves transformers 0.027 away from itself:
it flips a few INT8 codes, and the flips add up over 52 layers. The engine is
to be judged against that distance, not against zero.

**Weights.** Meta's layout file rounds decoded weights to bfloat16; the engine
multiplies the codes, scales and offsets exactly. That alone moves the first
layer's output by 1.5%. With exact weights in transformers as well, the first
layer agrees to 2.6e-7. The results do not differ beyond the noise above.

**What the rounding costs.** llama.cpp, which does not apply it, predicts the
texts 0.004 to 0.045 nats per token better than transformers with it. On the code
text past position 2,048:

| | PPL | KL against transformers without rounding | Same top token |
| --- | ---: | ---: | ---: |
| transformers, without rounding | 1.521 | 0 | 100% |
| llama.cpp | 1.520 | 0.0008 | 99.5% |
| transformers, trained rounding | 1.563 | 0.033 | 96.2% |
| This engine | 1.558 | 0.032 | 96.2% |

The difference between the first and third rows is 0.027 +- 0.010 nats. So the
engine reproduces the released recipe, and the recipe is slightly worse than the
same weights with finer activations. Finer ones need another kernel: the INT8
products are what makes prefill and decode fast.

**torch.** The fused attention of torch 2.14.1 returns garbage on `gfx1151`, and
non-finite values from the second layer on. The tool uses transformers' plain
attention, which agrees with the CPU to 1.4e-6.
