# Findings

Newest first. Each entry says what was seen, why, and what follows from it.

## transformers 5.17.0 looks image positions up with the wrong axes

December 19, 2026.

**Seen.** Our image encoder differed from transformers' by 5.8% before the first
layer and by 53% in its output. The patch projection and the interpolation each
agreed on their own.

**Why.** The model was trained with the axes of its position table swapped.
transformers 5.17.0 does not swap them. Its current source does, with a comment
on the original code, and so does llama.cpp since #32433.

**So.** We swap them. `tools/compare_vision.py` corrects older versions of
transformers; after that the CPU reference agrees to 7e-5. A reference is a
program with bugs too: when it disagrees, find the step and ask a second one.

## The image encoder amplifies rounding

December 19, 2026.

**Seen.** The GPU encoder's patches differ from FP32 by 0.1% after 31 layers,
1.5% after 34 and 3.2% in the output.

**Why.** It is the model. In layers 32 to 34 any small difference grows 9 to 20
times, also the one between two FP32 programs. The released precision,
bfloat16, ends at 18%.

**So.** Judge a kernel by the early layers, and the output against bfloat16's.

## A zero weight does not remove a value from a matrix-core sum

December 19, 2026.

**Seen.** Five of ten replies differed with and without drafting, by a word or
so after hundreds of tokens. Plain decoding differed from itself too: a first
run on an empty cache did not match later ones. It came down to one layer at one
position in 320 tokens.

**Why.** Attention excluded keys by giving them weight 0. On `gfx1151`,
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

**So.** `Attend` clears excluded values before the product. `attention_test`
compares the output before it is rounded; the same test on a whole model passed
with the bug in place.

## The wait before a visible token is not always a stall

December 19, 2026.

Beside a long prompt, a chat could pause for 2 seconds. Nothing was blocked: the
model was writing 7 tokens that are not shown, the end of its thought and the
header of its answer, at 290 ms each. Count generated tokens, not visible ones.

## Judge a drafter on the model's own replies

December 19, 2026.

On human-written documentation the drafter matched 0.59 tokens on average, which
looked like a bug. The target itself predicts only 46% of that text. On its own
greedy replies the same code matches 6.1 tokens for code and maths.

## `gufo bench` ignores depth

December 19, 2026, Gufo `59699ad02`.

The generic benchmark does not read `-d` for extensions, so it prints no rows at
depth. Use `muse_glimmer_gpu_probe`.
