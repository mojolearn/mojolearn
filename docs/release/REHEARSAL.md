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
machine). Every command it runs passes through one guard that refuses those by message (`refuse_forbidden`). Its
only writes outside this Mac are the MATLAB TRIAL run and the verify-smoke run it dispatches, and the verify smoke's
wheel in R2.

## When to run it

- whenever `tools/release_*.py`, `tools/ops/install_checks.sh`, a workflow under `.github/workflows/` that the release
  uses (`release-provenance.yml`, `published-check.yml`, `verify-smoke.yml`, `matlab-toolbox.yml`,
  `apple-release-build.yml`), or an adapter's packaging (`rust/`, `r/mojolearn`, `julia/Mojolearn.jl`, `lean/`,
  `matlab/`, `go/mojolearn`, `packaging/`) changes: the units that change touches, with `--only`;
- once before a freeze, all units, from the branch that will be frozen (pushed), before `freeze-version` moves the
  version: the inputs are the last build of the version `src/capi/VERSION.txt` names.

Its inputs are what the release tool left (`tools/release_capi.py` state, `~/mojolearn-evidence/release/<version>/`):
the newest Linux wheels of the version (the release's `dist/linux` or a measurement build's), the release's macOS
wheels and native archives (`dist/macos`, `native/macos`) and its `gate-inputs-<version>-<commit12>` tag. A unit whose
input does not exist is red and names the step that makes it. Results:
`~/mojolearn-evidence/release/<version>/rehearsal-<commit12>/` (`rehearsal.tsv`, `REHEARSAL.md`, `logs/<unit>.log`,
the install checks' own results under `install/<language>/`).

Parallel plan: three pools at once. HEAVY, one at a time (the laptop's rule): the install checks of mojo, rust,
julia, r, lean, go and brew (go and brew also share Homebrew's prefix). LIGHT, at most four: the preflights, the dry
gate submit, the install checks of python, cpp and matlab. REMOTE, one thread each: the two GitHub runs, which use no
core here.

## The units

| unit | class | what it proves | what only the release proves |
|---|---|---|---|
| git-ref | light | HEAD is on a branch, pushed, equal to its upstream (the GitHub units dispatch from it) | the frozen commit's push |
| gh-auth | light | `gh` installed and logged in | the token's scopes for creating releases |
| workflows | light | each workflow the release dispatches is on the default branch with `workflow_dispatch`; this checkout's copy declares every input the release passes and requires none it does not | the runs |
| pypi-environments | light | the GitHub environments of PyPI's and TestPyPI's Trusted Publishers exist; the workflow grants `id-token: write` | PyPI accepting the OIDC token (an upload) |
| immutable-releases | light | immutable releases enabled (the candidate step needs them) | the staging |
| cargo-credential | light | `cargo` on PATH and a credential cargo finds by its own rules (environment, a provider such as `cargo:macos-keychain`, `credentials.toml`); the token is never read | the token valid with the publish scope |
| r2-access | light | the R2 credentials list the bucket (one object, read only) | the uploads |
| box-keys | light | the RunPod, DigitalOcean and R2 key files exist, are not empty, mode 600; never read | the provider accepting them (a rental) |
| release-tool-preflight | light | `tools/release_capi.py preflight(version)`: every step's own preflight (red until that hook exists) | the steps |
| julia-registration | light | General's locally readable preconditions (name, UUID, plain version equal to `VERSION.txt`, bounded `[compat]` for every dependency and julia, licence, no build step, tests, the Artifacts template) | the registry's own checks and the load on its runner |
| go-module | light | the module path is `github.com/mojolearn/mojolearn/go/mojolearn`, the version can be a Go tag, nothing under `go/` names the old path | the tag and the proxy's fetch (docs/release/GO.md step 3) |
| brew-clt | light | `brew doctor` reports no outdated Command Line Tools | nothing more (install-brew proves the formula) |
| install-python, -cpp, -matlab | light | `tools/ops/install_checks.sh <language>` on this Mac over the release's macOS wheels and native archives | the row of the frozen commit's own packages |
| install-mojo, -rust, -julia, -r, -lean, -go, -brew | heavy | the same; rust's is `cargo publish --dry-run --workspace`, r's is `R CMD build` + `R CMD check --as-cran`, lean's the Lake build; a toolchain not on this Mac is "not on this machine" | the same |
| gate-dry-submit | light | in a clean worktree of HEAD (as the gate makes one): the box scripts parse, the staging rule, every staged file pinned in that worktree's `bench/results/dataset_store/manifest.tsv`, `tools/ops/job_preflight.sh` passes; no box touched | the staging's downloads and the job |
| matlab-trial | remote | `matlab-toolbox.yml` green as a TRIAL from this branch over the gate-inputs tag (a macOS job with no runner, "The job was not acquired by Runner", is rerun at most twice) | the run on the frozen commit's tag that makes the mltbx row |
| verify-smoke | remote | `verify-smoke.yml` dispatched from this branch on the last Linux core wheel, verdict green | the run on the frozen commit's wheel, which the audit step gates |

## The publication channels

| channel | what publishes it | automatic | by hand, and when |
|---|---|---|---|
| PyPI (`mojolearn`, `mojolearn-core`, `-nvidia`, `-amd`) | `release_capi.py` step `publish` (`--publish pypi`): `release-provenance.yml`, Trusted Publishing; TestPyPI first with the same bytes | yes, once every gate passed | nothing |
| crates.io (`mojolearn-sys`, `mojolearn`) | step `crates` (`--publish pypi --crates`), after the PyPI publication and its check (docs/release/RUST.md) | yes, with a credential cargo finds | nothing; a version is permanent |
| GitHub release with the `.mltbx` | step `publish` seals `release-candidate-<v>-<c12>` with the wheels, archives and the toolbox; step `record` makes it the latest release | yes | before `--publish`: the orchestrator runs `matlab-toolbox.yml` on the gate-inputs tag and writes its row (`verdict_table.py install --unit mltbx`, docs/release/MATLAB.md steps 2-3) |
| Go module (`go/mojolearn/v<v>`) | step `record` pushes the tag with `v<v>` (docs/release/GO.md) | yes | the proof `go list -m ...@v<v>` after the tag (optional) |
| Lean 4 (`require ... @ "v<v>" / "lean"`) | step `record`'s tag `v<v>` (docs/release/LEAN4.md) | yes | nothing |
| Homebrew tap (`mojolearn/tap`) | nothing in the tool (docs/release/HOMEBREW.md) | no | the orchestrator after `--publish pypi`: once ever create `mojolearn/homebrew-tap` (it does not exist yet), then each release copy the formula, commit, tag, push |
| Julia General | the Registrator comment on the release commit (docs/release/JULIA.md) | merged automatically after three days if its checks pass | the orchestrator after `record`: commit `Artifacts.toml` from the uploaded archives, check, post `@JuliaRegistrator register subdir=julia/Mojolearn.jl`; a General maintainer reviews if a check stops it |
| R-universe | nothing (docs/release/R.md) | no | waits for Andrew's word; the repository `mojolearn/mojolearn.r-universe.dev` does not exist yet |
| CRAN | nothing (docs/release/R.md "Submitting to CRAN") | no | Andrew, by the form, after the release commit and the tarball exist (R-devel check first), and the confirmation email |
| MATLAB File Exchange | GitHub Releases with a `.mltbx` attached, once connected | yes, after the connection | Andrew, once: File Exchange, Publish, Connect to GitHub, `mojolearn/mojolearn`, GitHub Releases, after the first release with the `.mltbx` exists |
