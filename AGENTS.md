# AGENTS.md

A Gufo source extension that serves Muse Glimmer 1.5 30B from Meta's INT4
safetensors on Strix Halo (`gfx1151`). Start with [docs/README.md](docs/README.md).

## Decisions

- Read Meta's packed INT4 files as they are. Don't convert, repack or requantize
  them.
- Include only `<gufo/ext/...>` headers from Gufo, and change nothing in Gufo
  itself. `flake.nix` pins the revision.
- Drafting must not change the output. A token is always the one the request's
  own sampler selects from the model's logits.
- Up to 16 rows, a row's result must not depend on the batch, on the width or on
  what unused memory holds, to the last bit. Drafting relies on it.

## Build and test

Run in a Gufo checkout at the pinned revision, in its `nix develop` shell:

```sh
cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=/path/to/muse-glimmer-gufo-extension
cmake --build --preset gpu-test --target gufo muse_glimmer_tests --parallel 24
MUSE_GLIMMER_MODEL=/path/to/INT4 \
  ctest --preset gpu-full -R '^muse_glimmer\.' --output-on-failure
```

Configure again after adding a file or a test. A new test goes in both
`extension.cmake` and `extension.json`. Format with `clang-format` before
committing, except `unicode_tables.cpp`.

The tests use tiny random models and take seconds. These need the real one:

| Change | Run |
| --- | --- |
| Kernels, executor, attention | `muse_glimmer_draft_probe MODEL DRAFT exact PROMPT...` |
| Drafter | `muse_glimmer_draft_probe MODEL DRAFT reference 40 PROMPT...` |
| Sampling, drafting | `tools/check_serving.py ... drafting` |
| Chat template, output stream, grammars | `tools/check_serving.py ... chat` |
| Sessions, prompt cache | `tools/check_serving.py ... cache` |
| Image encoder | `tools/compare_vision.py --probe PROBE --model MODEL IMAGE` |
| Image prompts | `tools/check_serving.py ... images` |

## Working rules

- The CPU reference (`reference.cpp`, `vision/reference.cpp`) defines what is right. Write it first and
  test the kernels against it.
- Show that a new regression test fails without the fix. INT8 rounding hides
  most small errors, so compare values before they are rounded.
- Find the cause of a difference before changing code. Isolate the suspect in a
  few lines if needed, and record what you learn in
  [docs/findings.md](docs/findings.md).
- Measure speed with nothing else running. Record the date, the settings and the
  command in [docs/measurements.md](docs/measurements.md). Don't state a number
  you did not measure.
- Keep one fact in one place and link to it. The README is for users, `docs/` for
  those who change the code.
- Stop only servers you started.
- Ask before pushing, publishing or opening anything on GitHub.
