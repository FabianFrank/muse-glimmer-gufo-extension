# Vision

Images only: Gufo's chat messages carry no video. The encoder's weights are in
the model's directory, so there is no separate file to pass. The first image
uploads them.

## From a file to tokens

1. `vision/resize` picks the grid of at most 4,096 tokens, 28×28 pixels each,
   whose shape is closest to the image's, and stretches the image to it with
   Pillow's Lanczos filter, bit for bit. Two grids are equally close for every
   square image whose side is not a multiple of 28. We take the larger, as
   llama.cpp does; transformers takes whichever a Python set yields first.
2. The chat template writes `<|patch|>` for an image. `vision/prompt` replaces
   it by `<|image_start|>`, one `<|patch|>` per token and `<|image_end|>`.
   Request text cannot spell a special token, so each one is an image.
3. When a prefill reaches an image, `vision/encoder` computes its rows and the
   executor puts them in place of the tokens' embeddings.

Image tokens attend only to what is before them, like text, so a prefill pass or
a checkpoint may end inside an image. The prompt cache tells images apart by a
hash of their position, size and resized pixels.

## The encoder

A 50-layer ViT: width 1,536, 16 heads of 96, feed-forward width 8,960, LayerNorm
before each half, exact GELU.

- A patch is 14×14 pixels by 2 frames. An image repeats its only frame, so we
  add the two halves of the patch matrix once.
- The 32×32 position table is interpolated bilinearly; outside it counts as
  zero. **Its axes are swapped**: patch (row, column) is looked up at (column,
  row). See [findings.md](findings.md).
- Rotary positions start at 1. The first 24 pairs of a head turn with the
  column, the other 24 with the row.
- Three of four layers attend within windows of 32×32 patches. Every fourth and
  the last attend to the whole image.
- 2×2 patches become one row of 6,144 values, where the four patches take turns.
  Two matrices with GELU after each and a projection bring it to the text
  model's 6,656, and an RMS norm without gain to the scale of its embeddings.

| Part | Stored as |
| --- | --- |
| `q_proj`, `k_proj`, `proj`, `fc1` | 4-bit codes with a scale and minimum per 32 weights |
| `v_proj`, `fc2` | INT8 with a scale per 32 weights |
| Patch and position embeddings, norms, biases, adapter, projection | bfloat16 |

Unlike the text model it was quantized after training, so its activations are
not rounded to INT8. We expand all weights to binary16 at upload and multiply on
the matrix cores with FP32 sums.

## The code

| Files | Role |
| --- | --- |
| `vision/weights` | Configuration and tensors |
| `vision/resize`, `vision/prompt` | An image file to pixels and tokens |
| `vision/geometry` | Windows and position interpolation, shared by CPU and GPU |
| `vision/reference` | The CPU reference |
| `vision/encoder`, `vision/kernels` | The GPU encoder |

The GPU encoder pads each window to 64 patches, so that a tile of queries never
spans two windows. Padding is never attended to.
