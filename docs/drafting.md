# Drafting

DFlash2 is a separate 5-layer model that proposes 15 tokens at once. The target
then evaluates them in one forward, which costs little more than one token does.

## The drafter

- **Input:** the anchor, which is the token that comes next, and 15 mask tokens.
  They attend to each other in both directions.
- **Context:** the target's residual after layers 1, 13, 25, 37 and 49, for every
  earlier position. `fc` fuses the five; each drafter layer turns the result into
  keys and values, kept in a ring like a sliding layer's. `Executor::FuseDraft`
  computes them in every forward, prefill included.
- **Convolutions:** before and after each sublayer, a row is mixed with the one
  before it. The weights are a fixed part plus one projected from the row.
- **Selector:** for each position, the 16 best tokens and a score for each pair
  of neighbors. `WalkLattice` picks a chain through them.

It was trained with bfloat16 activations. We round them to INT8, so that it can
use the target's kernels, with `fc` split into one matrix per target layer. That
costs no accepted tokens; see [measurements.md](measurements.md).

## A step

`DraftAndVerify` in `runner.cpp`:

1. Select the anchor from the session's logits, with the request's sampler.
2. Draft. Greedy requests take the best chain. Sampled ones draw from the
   drafter's distribution with the same random numbers the sampler will use for
   those positions, so both tend to pick the same token.
3. Choose how many drafts to verify, from how often drafts of that confidence
   were accepted before and what a forward of that many rows costs.
4. Evaluate them all. Keep each draft the sampler itself selects from the logits
   before it. At the first difference, put the random state back: the next step
   selects that token again as its anchor.

The output is therefore the undrafted one, greedy or seeded. A request whose
drafts don't pay for their time stops drafting for 8 to 64 steps.

The costs in `draft_policy.cpp` come from `muse_glimmer_draft_probe ... bench`.
Measure them again when a kernel's speed changes.
