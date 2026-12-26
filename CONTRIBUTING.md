# Contributing to mojolearn

Contributions are welcome. Bug reproductions, documentation, tests, hardware
reports, estimator work, performance improvements and numerical audits all
matter.

New here? [docs/START_HERE.md](docs/START_HERE.md) covers the path from a
clone to a merged change.

## What you need

One machine with [pixi](https://pixi.sh). A GPU supported by the Mojo
toolchain (Apple, NVIDIA or AMD) lets you build and check the GPU paths.
Routine checks also run on the CPU, and CPU-only installs train and predict.
You do not need to rent hardware or own a second vendor.

One machine closes everything except a cross-vendor identity claim. Bug
fixes, host oracles, separating fixtures, sabotage arms, documentation,
performance work on your own hardware and new estimators all fit on one box. A new estimator or family
follows [docs/build/ADDING_A_FAMILY.md](docs/build/ADDING_A_FAMILY.md).
Cross-vendor certification is a maintainer job. **Mark the columns you did
not run `cross-vendor-pending`.** That is a complete contribution. Never infer
a column you did not execute.

Build scripts do not target any one machine. The C library's build
(`tools/ops/capi_build.sh`) pins `--target-cpu apple-m1` on macOS and
`x86-64-v3` on Linux, so wheels run on other people's hardware. A GPU build names its target (`--target metal`, `sm_80`, `sm_89`
or `gfx942`).

## Before opening a pull request

1. Open an issue first for changes to a public API, a numerical profile or an
   algorithm boundary.
2. Keep the change focused and leave unrelated work in the tree alone.
3. Add the smallest test that would have failed before the change.
4. Run the relevant checks for the module you changed (see
   [docs/START_HERE.md](docs/START_HERE.md) and
   [docs/TEST_RUNTIME.md](docs/TEST_RUNTIME.md)).
5. State which hardware and numeric modes you actually ran.

The [pull request template](.github/PULL_REQUEST_TEMPLATE.md) asks for the
reference for any published algorithm the change implements, affected public
APIs, effects on the `fast` and `identical` modes, tests and adversarial
fixtures, hardware columns exercised, and performance evidence when a
performance claim changes.

## Engineering rules

These rules apply to every change. The section titles are stable so code and
documents can cite them.

### Numerical identity

Any change capable of moving `identical` bits must name the numerical-profile
clause or [IDENTITY_PATHS.md](IDENTITY_PATHS.md) row it affects and provide
one of the following.

- Proof that the change is bit-inert.
- A separating fixture, with the numerical profile version bumped.
- A named refusal that prevents an unsupported configuration from claiming
  the contract.

Changes to reductions, RNG mapping, arithmetic contraction, denormal policy,
tie-breaking, serialization and dispatch never merge because ordinary
correctness tests pass. They need explicit review of the numerical DAG.

### Evidence must be able to fail

A test counts as evidence only if a sabotage or separating arm has been shown
to make it fail. When a numerical pin is added, its fixture must first
distinguish the pinned and unpinned spellings. A hash that passes under both
has measured nothing. Uniform or random data can hide a permutation, so
fixtures should be able to expose the defect they guard against. A check
must also prove it reached the code it claims to test. A file no caller
reaches is not done.

### Non-default paths

Every switch is exercised on both sides by a named check that sets it
explicitly. A number taken on a non-default path is provisional until a check
has run that path, and a benchmark prints the path it took. A switch measured
better and identical in output becomes the default. Reach is per-branch.

### Numeric modes

`identical` is the default everywhere and the product: the same bits on
Apple Metal, NVIDIA CUDA, AMD HIP and the host column. `fast` is the Apple tier:
it ships for the tree learners, classical ML and the neural GPU surface
(the LM trainer, the transformer and Mamba blocks, the Samba stack, the MLP,
the GEMMs); on NVIDIA and AMD the neural surface is raced `identical` only.
Every `fast` change compiles under a FAST + Apple guard and `identical`
compiles the unchanged code. A withdrawn mode is a named refusal, never a
silent absence. Report our `identical` result against the opponent's fastest
configuration; our `fast` arm is reported beside it on the Apple board, never
in place of it, and `fast` never degrades quality (tools/neural_fast_quality.py
is the neural judge).

### Performance claims

Every speed or quality claim for tree and classical estimators runs on the
same two real datasets, which differ in kind.

- **NYC TLC yellow taxi trips** (January and February 2024). A narrow,
  mixed-type table with missing values, a temporal split, and classification
  and regression targets.
- **Istella-S LETOR.** A wide, numeric, imbalanced table with 220 features
  and graded relevance.

Trees run both at 1,000,000 rows or more. Classical estimators use each
dataset at the shape where the kernel, not launch or transfer, dominates.
Held-out quality is recorded beside every timing. A change becomes the
default when the geometric mean of its time ratios over the two datasets is
below 1 and quality is not worse on either dataset beyond noise
(`tools/flip_verdict.py` prints the verdict). A win on one dataset with the
other unmeasured is not a result. HIGGS and synthetic generators do not
count. Neural claims use two different standard corpora, enwik8 and the
GitHub component of the Pile. Name the opponent's threading and BLAS before
quoting a ratio, never mix GPU models in one ratio, and report measured
ratios rather than general speed claims. There is no fixed percentage
threshold for performance work. Review weighs measured benefit, generality
and regressions against complexity. The full policy is the
[performance acceptance policy](docs/PERFORMANCE_ACCEPTANCE.md).

### Comparing against libraries without a GPU path

The opponent is the fastest thing a user can run on the same box. A library
with a GPU path on that vendor (for example PyTorch ROCm or XGBoost ROCm on
AMD) is measured on the GPU. A library with no GPU path for that vendor (for
example cuML or CatBoost GPU on AMD) is measured on the same box's CPU using
all cores, and the row is labeled CPU. Every row and table cell names GPU or
CPU. Opponent rows are measured once per GPU model, driver, opponent version
and dataset, and recorded in
[bench/OPPONENT_REFERENCE.md](bench/OPPONENT_REFERENCE.md).

### Algorithms and references

Before sharing Modular material with an AI tool, read [Modular MAX licensing](AGENTS.md#modular-max-licensing).
Do not use MAX-licensed material as AI input to generate a replacement for MAX, even indirectly.
For changes involving Modular components, identify the version, applicable license and intended use
in the pull request. Describe provenance without pasting third-party code into the review.

Every line of Mojo here is written for this repository. Do not paste code from
another project, whatever its license. Where a contribution implements a
published algorithm, name the reference in the file so its behavior can be
checked against it, and check against the path the reference's dispatch
actually takes for the parameters in question. Do not reproduce a reference
library's bugs. Where a lane keeps a `NOT_IMPLEMENTED.tsv`, record what the
contribution leaves out.

**CPU-only algorithms** (2026-09-27). Some algorithms have no parallel
form: a graph walked one hop at a time, a tree built by inserting points
in order. One of these may enter the library when it is the serving, pre-
or post-processing step of an algorithm that does run on the GPU, so the
GPU does the heavy work and the CPU does the step that has no other form
(HNSW search over a CAGRA graph built on the GPU is the model case). It
enters like anything else: named reference, the identity contract across
every CPU host, the verifier lane, and a support-matrix entry that says
"CPU" in the device column, so the README's "every algorithm runs on the
GPU" is never read as covering it. A CPU-only algorithm with no GPU
partner in this library is not wanted; propose it in an issue first.

## Automatic checks for external pull requests

External pull requests to the default branch receive two reports from
[External contribution checks](.github/workflows/external-performance.yml).
Owners, members and collaborators are exempt.

- The **admission report** reads changed-file metadata under the trusted base
  commit's policy without fetching or executing the pull request. Narrow
  optimizations of existing code receive `GPU_PENDING`. Changes to
  infrastructure, dependencies, tests, contracts, public APIs or other files
  receive `REVIEW_REQUIRED`.
- The **hosted CPU report** runs packaging, version and CPU-baseline checks
  and comparator negative controls on a disposable GitHub-hosted machine with
  no credentials. It does not build Mojo or run GPU code.

A green CPU report does not close `GPU_PENDING` or permit automatic merging.
No GPU fleet or automatic merge is configured. Untrusted pull request code
never runs in a maintainer's release build ([tools/release_capi.py](tools/release_capi.py), `pixi run release`). Maintainers can run the
admission negative controls locally with
`python3 -m unittest discover -s tools -p test_external_contribution_gate.py`.

## Repository size

No committed file may exceed 50 MiB, and wheels, tarballs and fixture dumps
never go under `bench/results/`. Large raw evidence belongs outside the
repository. Commit a summary, the sha256 of the raw archive and where it
lives. Install the hooks once per clone.

    sh tools/hooks/install.sh

`tools/hooks/pre-commit` refuses oversized or forbidden files, and
`tools/hooks/pre-push` refuses a push carrying any blob over 100 MiB.

`tools/hooks/pre-push` also runs, with the pushed tree's own copy of each
script: the tombstone fence (`tools/tests/test_tombstones_preserved.py`: the
deletion record only grows), the sabotage fence
(`tools/sabotage_patches_apply_check.py`: every fault patch applies and is
named by an arm), the Python-free kernel directories
(`tools/python_free_dirs.sh`), the layer tables
(`tools/block_tables_check.py`) and the tree-additions check
(`tools/hooks/check_tree_additions.sh`: run output and handoffs stay out of
the tree). Which pushed refs they judge:

| Remote ref | Pre-push checks |
|---|---|
| `refs/heads/main` and any other `refs/heads/*` (`lane/*`, `fix/*`, ...) | every check above |
| `refs/heads/archive/*`, `refs/tags/archive-*`, `refs/tags/archive/*` | skipped, with one line saying so |
| `refs/heads/salvage/*`, other tags, refs outside `refs/heads/` | not judged |

The size fence applies to every push. The `archive/` namespace is for dead
branches kept in git for the record, for example
`archive/<date>/<old branch name>`. An archive ref is never merged: to revive
one, branch a new `lane/*` from it, and the checks judge that branch as usual.
Never use `git push --no-verify`. The installed copy in the shared hooks
directory does not update itself, so rerun `sh tools/hooks/install.sh` after
pulling a change to `tools/hooks/`.

### Smaller development worktrees

Create a worktree without the run evidence under `bench/results/` (except the
canonical board directory) and `verification/records/`:

```sh
bash tools/lean_worktree.sh ../mojolearn-my-change my-change
```

The branch is checked out if it exists locally or on origin, and is otherwise
created from `origin/main`. Widen the checkout later with
`git -C ../mojolearn-my-change sparse-checkout add <dir>`, or restore every
tracked file whenever a comparison needs the old results:

```sh
git -C ../mojolearn-my-change sparse-checkout disable
```

## Maintainership and license

Contributors who repeatedly show sound review, preserve the numerical and
provenance contracts and help other contributors may be nominated as
reviewers and then maintainers. See [GOVERNANCE.md](GOVERNANCE.md).

By contributing, you agree that your contribution is licensed under the
repository's Apache-2.0 license and that you have the right to submit it.
