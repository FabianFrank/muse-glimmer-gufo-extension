# Vision

In progress. The encoder is a 50-layer ViT of width 1,536 with 16 heads and a
feed-forward width of 8,960. Its weights are in the fourth shard.

| Part | Stored as |
| --- | --- |
| `q_proj`, `k_proj`, `proj`, `fc1` | 4-bit codes with a scale and minimum per 32 weights |
| `v_proj`, `fc2` | INT8 with a scale per 32 weights |
| Patch and position embeddings, norms, biases | bfloat16 |
| Adapter (6,144 → 4,096 → 4,096) and projection (→ 6,656) | bfloat16 |

Unlike the text model it was quantized after training, so its activations are
not rounded.

- A patch is 14×14 pixels by 2 frames; 2×2 patches become one token. An image
  takes at most 4,096 tokens, a video frame 256.
- Three of four layers attend within windows, the others to the whole image. The
  last layer is one of the latter.
