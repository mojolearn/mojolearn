# The release rehearsal: every release step except the uploads, long before the release

```sh
pixi run python tools/release_rehearsal.py --plan        # the units, their class and the inputs found; runs nothing
pixi run python tools/release_rehearsal.py               # every unit; exit 1 on any red
pixi run python tools/release_rehearsal.py --only matlab-trial,verify-smoke
```

At 0.9.1 six things ran for the first time ever at the release and each failed there, costing a freeze each: the
MATLAB toolbox workflow, the Homebrew install check on the laptop (stale Command Line Tools), the crates.io credential
(cargo's own credential providers), the GPU gate's submit from a lean release worktree (the dataset manifest missing),
the verify-smoke dispatch from a detached checkout, and the Go module path. The rehearsal runs each of them, and every
other release check that needs no rented box and publishes nothing, against the current checkout and the last green
build of its version, so they fail on a Tuesday instead of at the freeze.

It never uploads to PyPI, TestPyPI, crates.io, CRAN or any registry, never tags or pushes, never creates or changes a
GitHub release, never dispatches the publishing workflows, and never rents, extends or creates a machine (never an Apple
machine). Every command it runs, and every `gh` command `tools/ops/verify_smoke_dispatch.py` runs for it, passes one
guard (`refuse_forbidden`): an allow-list on the argv that is executed, which refuses everything else by message,
wrappers (`bash -c`, `env`, `pixi run`, an interpreter) included. It compiles no Mojo, runs no full verify here, and
hands no credential to a check that needs none. Its only writes outside this Mac are the MATLAB TRIAL run (whose
macOS jobs it may rerun for runner capacity) and the verify-smoke run it dispatches, and the verify smoke's wheel in
R2. It never runs a box script (`tools/nvidia_central.sh`, `tools/cpu_central.sh`, `tools/do_amd_steward.sh`), so it
cannot start a box or move the lease or idle deadline of one that is up.

## When to run it

- whenever `tools/release_*.py`, `tools/ops/install_checks.sh`, a workflow under `.github/workflows/` that the release
  uses (`release-provenance.yml`, `published-check.yml`, `verify-smoke.yml`, `matlab-toolbox.yml`,
  `apple-release-build.yml`), or an adapter's packaging (`rust/`, `r/mojolearn`, `julia/Mojolearn.jl`, `lean/`,
  `matlab/`, `go/mojolearn`, `packaging/`) changes: the units that change touches, with `--only`;
- once before a freeze, all units, from the branch that will be frozen (pushed), before `freeze-version` moves the
  version: the inputs are the last build of the version `src/capi/VERSION.txt` names.

The release itself, step by step and in the order the steps run, is docs/RELEASE_CHECKLIST.md (THE ORDER) and
`tools/release_capi.py`'s module note; the rehearsal proves ahead of it what each of those steps runs for the first time.

Its inputs are what the release tool left (`tools/release_capi.py` state, `~/mojolearn-evidence/release/<version>/`):
the newest Linux wheels of the version (the release's `dist/linux` or a measurement build's), the release's macOS
wheels and native archives (`dist/macos`, `native/macos`) and its `gate-inputs-<version>-<commit12>` tag. A unit whose
input does not exist is red and names the step that makes it. Results:
`~/mojolearn-evidence/release/<version>/rehearsal-<commit12>/` (`rehearsal.tsv`, `REHEARSAL.md`, `logs/<unit>.log`,
the install checks' own results under `install/<language>/`).

Parallel plan: three pools at once. HEAVY, one at a time (the laptop's rule): the install checks of rust, julia, r,
lean, go, brew, cpp and matlab (each compiles; go and brew also share Homebrew's prefix). LIGHT, at most four: the
preflights, the dry gate submit, the install check of python. REMOTE, one thread each: the two GitHub runs, which use
no core here. Every command runs in its own process group, killed with it at its deadline. The mojo install check is
not a unit: it compiles a Mojo program, which the rehearsal never does on the laptop (its row is the release's).

## The units

| unit | class | what it proves | what only the release proves |
|---|---|---|---|
| git-ref | light | HEAD is on a branch, pushed, equal to its upstream (the GitHub units dispatch from it) | the frozen commit's push |
| gh-auth | light | `gh` installed and logged in | the token's scopes for creating releases |
| workflows | light | each workflow the release dispatches is on the default branch with `workflow_dispatch`; this checkout's copy declares every input the release passes and requires none it does not | the runs |
| pypi-environments | light | the GitHub environments of PyPI's and TestPyPI's Trusted Publishers exist; the workflow grants `id-token: write` | PyPI accepting the OIDC token (an upload) |
| immutable-releases | light | immutable releases enabled (the candidate step needs them) | the staging |
| distribution-readiness | light | what a channel can refuse that is not the product, from the last build's files (`tools/ops/release_channels.py`): each wheel against PyPI's file limit for its project, a hosted runner for each macOS wheel's platform tag, the version free on PyPI and crates.io, each crate against crates.io's limit, and what the TestPyPI rehearsal will leave out (its 100 MiB limit; never red). `pypi-environments` also reads that each environment allows the branch `release/*-channels` | the uploads |
| cargo-credential | light | `cargo` on PATH and a credential cargo finds by its own rules (environment, a provider such as `cargo:macos-keychain`, `credentials.toml`); the token is never read | the token valid with the publish scope |
| r2-access | light | the R2 credentials list the bucket (one object, read only) | the uploads |
| box-keys | light | the RunPod, DigitalOcean and R2 key files exist, are not empty, mode 600; never read | the provider accepting them (a rental) |
| release-tool-preflight | light | `tools/release_capi.py preflight(version)`: every step's own preconditions on this Mac, the same function the release runs before its first freeze step (the branch is not main or detached, the box tools, the Apple build tool, gh, brew, the toolbox workflow's `token` input, ...) | the steps |
| julia-registration | light | General's locally readable preconditions (name, UUID, plain version equal to `VERSION.txt`, bounded `[compat]` for every dependency and julia, licence, no build step, tests, the Artifacts template) | the registry's own checks and the load on its runner |
| go-module | light | the module path is `github.com/mojolearn/mojolearn/go/mojolearn`, the version can be a Go tag, nothing under `go/` names the old path | the tag and the proxy's fetch (docs/release/GO.md step 3) |
| brew-clt | light | `brew doctor` reports no outdated Command Line Tools | nothing more (install-brew proves the formula) |
| install-python | light | `tools/ops/install_checks.sh <language>` on this Mac over the release's macOS wheels and native archives | the row of the frozen commit's own packages |
| install-rust, -julia, -r, -lean, -go, -brew, -cpp, -matlab | heavy | the same; rust's is `cargo publish --dry-run --workspace`, r's is `R CMD build` + `R CMD check --as-cran`, lean's the Lake build; a toolchain not on this Mac is "not on this machine" | the same |
| gate-dry-submit | light | in a clean worktree of HEAD (as the gate makes one): the box scripts parse, the staging rule (`dataset_store.sh release-job`), every staged file (`release-keys`) pinned in that worktree's `bench/results/dataset_store/manifest.tsv`, `tools/ops/job_preflight.sh` passes, all over the gate's own job words (`Release.gate_env`, every part asked); no box script runs, no box touched | the staging's downloads on the box and the job |
| matlab-trial | remote | `matlab-toolbox.yml` green as a TRIAL (`-f trial=true -f token=<word>`) from this branch over the gate-inputs tag; its run found by the token at the end of its run-name, with branch, gh user and dispatch time (two candidates are red); a macOS job with no runner ("The job was not acquired by Runner") rerun at most twice and read on its new attempt; a red macOS leg is red; its artifact is `mltbx-trial-result` | the run on the frozen commit's tag that makes the mltbx row (the release's `toolbox` step) |
| verify-smoke | remote | `verify-smoke.yml` dispatched from this branch on the last Linux core wheel, verdict green | the run on the frozen commit's wheel, which the audit step gates |

## The publication channels

| channel | what publishes it | automatic | by hand, and when |
|---|---|---|---|
| PyPI (`mojolearn`, `mojolearn-core`, `-nvidia`, `-amd`) | `release_capi.py` step `publish` (`--publish pypi`): `release-provenance.yml`, Trusted Publishing; TestPyPI first with the same bytes | yes, in a run given `--publish pypi` (Andrew's word), once every gate passed | nothing |
| crates.io (`mojolearn-sys`, `mojolearn`) | step `crates`, only in a run given `--publish pypi --crates`, after the PyPI publication and its check (docs/release/RUST.md) | yes, with `--crates` and a credential cargo finds | nothing; a version is permanent |
| GitHub release with the `.mltbx` | step `toolbox` runs `matlab-toolbox.yml` on the gate-inputs tag (never `trial`, found by its token) and writes the mltbx row; step `publish` seals `release-candidate-<v>-<c12>` with the wheels, archives and the toolbox (downloaded from the run the mltbx row names); step `record` makes it the latest release | yes | nothing (by hand only when the step cannot: docs/release/MATLAB.md steps 2-3); Andrew decides whether a Linux-only toolbox is attached |
| Go module `github.com/mojolearn/mojolearn/go/mojolearn` (the GitHub path; no go-get pages, nothing on mojolearn.org) | step `record` tags the frozen commit `go/mojolearn/v<semver>` with `v<v>` and pushes both atomically (docs/release/GO.md) | yes | nothing; the proof `GOPROXY=direct go list -m github.com/mojolearn/mojolearn/go/mojolearn@v<v>` after the tag is optional |
| main | step `record` fast-forwards main to the evidence commit on the freeze branch (the one place the tool moves main) | yes | only when git refuses the fast-forward (main has commits the freeze branch lacks): merge the freeze branch into main by hand, never a force push, then rerun `record` |
| Lean 4 (`require ... @ "v<v>" / "lean"`) | step `record`'s tag `v<v>` (docs/release/LEAN4.md) | yes | nothing |
| Homebrew tap (`mojolearn/tap`) | nothing in the tool (docs/release/HOMEBREW.md) | no | the orchestrator after `--publish pypi`: once ever create `mojolearn/homebrew-tap` (it does not exist yet), then each release copy the formula, commit, tag, push |
| Julia General | the Registrator comment on the release commit (docs/release/JULIA.md) | merged automatically after three days if its checks pass | the orchestrator after `record`: commit `Artifacts.toml` from the uploaded archives, check, post `@JuliaRegistrator register subdir=julia/Mojolearn.jl`; a General maintainer reviews if a check stops it |
| R-universe | nothing in the tool (docs/release/R.md "R-universe") | no; once set up, R-universe builds from `packages.json` | with Andrew's word: the orchestrator creates the repository `mojolearn/mojolearn.r-universe.dev` (it does not exist yet) holding `packaging/r-universe/packages.json`, and Andrew installs the R-universe GitHub app on the `mojolearn` account; each release sets its `branch` to the release tag |
| CRAN | nothing (docs/release/R.md "Submitting to CRAN") | no | Andrew, by the web form, after the release commit and the tarball exist (R-devel check first), then the link in CRAN's confirmation email |
| MATLAB File Exchange | GitHub Releases with a `.mltbx` attached, once connected | yes, after the connection | Andrew, once, after the first release with the `.mltbx` exists: on File Exchange, Publish, the GitHub connection: `mojolearn/mojolearn`, GitHub Releases (never a direct upload: docs/release/MATLAB.md, the licence) |
