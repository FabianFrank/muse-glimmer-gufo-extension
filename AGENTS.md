# AGENTS.md

This repository is a Gufo source extension: the Muse Glimmer 1.5 30B engine
(provider `muse-glimmer`, architecture `muse_glimmer`), its kernels, tools and
documentation. The production target is Linux x86-64 AMD Strix Halo
(`gfx1151`). The model, its files, the code map and the correctness reference
are in
[docs/models/muse-glimmer-1.5-30b/MODEL.md](docs/models/muse-glimmer-1.5-30b/MODEL.md).

## Build

```sh
nix build                    # Gufo with this extension: ./result/bin/gufo
nix flake update gufo        # after changing the Gufo revision in flake.nix
```

The flake builds tracked files only; stage new files before `nix build`.
Tests and development builds run from a Gufo checkout at the pinned revision, in
its `nix develop` shell, with this repository as an extension directory:

```sh
cmake --preset gpu-test -DGUFO_EXTENSION_DIRS=/path/to/muse-glimmer-gufo-extension
cmake --build --preset gpu-test --target gufo muse_glimmer_tests --parallel 24
MUSE_GLIMMER_MODEL=/path/to/INT4 \
  ctest --preset gpu-full -R '^muse_glimmer\.' --output-on-failure
```

Configure again after adding a file or a test. A new test goes in both
`extension.cmake` and `extension.json`. The tests use tiny random models;
`MUSE_GLIMMER_MODEL` adds the tokenizer's, which needs the checkpoint's.

## Extension API

Code includes Gufo only through `<gufo/ext/...>`. When the extension needs
something the API lacks, change upstream Gufo first: one small PR with its
`ext-api` change record, described on Gufo's own terms.

## Model files

Read Meta's packed INT4 safetensors as they are. Don't convert, repack or
requantize them. Uploading may reorder their values in device memory (E8).

## Correctness

The CPU references (`reference.cpp`, `vision/reference.cpp`) define what is
right: extend them first and test the kernels against them. The gates are in
MODEL.md "Correctness reference"; report the numbers. Drafting never changes a
reply. These need the released weights:

| Change | Run |
| --- | --- |
| Kernels, executor, attention | `muse_glimmer_draft_probe MODEL DRAFT exact PROMPT...` |
| Text kernels, only if their results change | `tools/compare_text.py --probe PROBE --model MODEL --out DIR TEXT...` |
| Drafter | `muse_glimmer_draft_probe MODEL DRAFT reference 40 PROMPT...` |
| Vision encoder | `tools/compare_vision.py --probe PROBE --model MODEL IMAGE` |
| Sampling, drafting | `tools/check_serving.py ... drafting` |
| Chat template, output stream, grammars | `tools/check_serving.py ... chat` |
| Image prompts | `tools/check_serving.py ... images` |
| Sessions, prompt cache | `tools/check_serving.py ... cache` |
| Long contexts | `tools/check_serving.py ... --text TEXT long` |
| Refused requests, streaming, stop strings | `tools/check_serving.py ... errors` |

Show that a new regression test fails without the fix. INT8 rounding hides most
small errors, so compare values before they are rounded (E4).

## Formatting

`.clang-format` applies to new and changed C++ lines, except
`unicode_tables.cpp`. Check the files you touched with `clang-format --dry-run`.

## Measuring

Same host rules as the other extensions: `tuned-adm active` is
`accelerator-performance`, never pin GPU clocks, a fresh server per arm, ABBA
order, nothing built during timing runs, identical replies before reading
timings, and noisy results reported as inconclusive.

## Documentation

Model documentation lives in `docs/models/muse-glimmer-1.5-30b/`: `MODEL.md`,
`EXPERIMENTS.md` (one `E<n>` section per experiment, kept or not),
`BENCHMARKS.md`, `QUALITY.md` and `BACKLOG.md`, with raw results in
`artifacts/<date>-<topic>/`. Committed artifacts contain no usernames, host names
or private paths.

## Development

- Conventional Commits, scope `muse`.
- Use `gh` for GitHub operations after checking `gh auth status`.

## Releasing

A release is one `chore(muse): release X.Y.Z` commit on `main` and its tag:

1. Set `version` in `extension.json`, and move `Unreleased` in `CHANGELOG.md` to
   `## X.Y.Z (YYYY-MM-DD)`, naming the pinned Gufo revision and the extension API
   it needs.
2. Run the tests and the serving checks on the build at that pin.
3. After the commit is on `main`, tag it and push the tag:
   `git tag -a vX.Y.Z -m X.Y.Z <commit> && git push origin vX.Y.Z`.
   `.github/workflows/release.yml` checks the tag against `extension.json` and
   publishes the changelog section as the GitHub release. Don't create the
   release by hand: the workflow then fails.

Raise the minor version when the Gufo pin or the extension API requirement
changes, and the patch version for fixes on the same pin.
