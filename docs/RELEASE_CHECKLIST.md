# Release checklist

The release of the core's C library and the Python adapter over it is ONE command, `pixi run release`
(`tools/release_capi.py`). Its docstring is the authoritative list of
steps; this page is the walk through them. Andrew says when it is time to release (AGENTS.md part 4); no agent starts,
schedules or proposes one.

The old release graph this page used to walk (the old Python package's binding legs, packs, reuse plan, readiness
ledger, runtime qualifier and gates: `tools/release.py`'s Release class and `tools/release_*.py` but
`release_capi.py`, `release_core_columns.py` and `release_evidence_set.py`) was deleted with the old package (lane
leftovers-tools, 2026-12-09); this page's old text is recoverable at 6911e48025 (`git show
6911e48025:docs/RELEASE_CHECKLIST.md`). Lane w520-c1 (2026-12-20) then deleted the `tools/release.py` shim (the
command is `pixi run release`, `tools/release_capi.py`) and folded `release_evidence_set.py` into
`tools/ops/verdict_table.py` (THE RELEASE RECORD, at `docs/tests/latest/release/`).

## Modular release checks

For a Modular dependency update, a distribution containing Modular components or a new hosted service,
apply [Modular MAX licensing](../AGENTS.md#modular-max-licensing). Record the following in the release review.

- [ ] Identify each shipped Modular component, including bundled or linked runtime libraries. Record its
  version, source, license text or immutable reference, and the terms supplied with that version.
  Check the contents of each distinct final package, including wheels and language archives.
- [ ] Confirm permission for the distribution form. For MAX-licensed components, check object-code
  permissions, added application functionality, downstream terms and applicable source publication
  restrictions. Review separately licensed files under their own terms.
- [ ] Inspect the delivered license texts, attribution, disclaimers, marks and notices against the applicable
  terms. Check [NOTICE](../NOTICE) against actual package contents and verify that required full license
  copies reach recipients. A link alone cannot satisfy a requirement to include a copy.
- [ ] For a hosted training or inference service, check applicable branding and written approval requirements
  before launch. Escalate unresolved rights or missing notices before distributing the affected artifact.

## The one command

```sh
pixi run python tools/release_rehearsal.py --plan  # weeks before: the rehearsal's units (docs/release/REHEARSAL.md); runs nothing
pixi run python tools/release_rehearsal.py         # every first-run step without a freeze, a box or a publication
pixi run release <version> --plan                  # the steps, what each runs and what is done, THE CARRY, the preflight; runs nothing
pixi run release <version> [--fast-pass]           # every step up to publication (resumable: a rerun does what is left)
pixi run release <version> --publish testpypi|pypi # ... and the publication, the published check, the record
pixi run release candidate --commit <sha>          # a measurement build: build-linux only (never a release candidate)
```

State: `~/mojolearn-evidence/release/<version>/capi-state.json`; a step is done when its output checks out. Write the
CHANGELOG entry (`## <version>`) first: the prose is the releaser's, and a missing entry stops `freeze-changelog`.
Run the release from THE INTEGRATION BRANCH (AGENTS.md "Main moves only to a commit whose CPU run is green"): the
freeze pushes to that branch and to the freeze branch `release/<version>-frozen-<sha10>`; the tool moves main in one
place only, the record step, fast-forward to the evidence commit.

THE ORDER (the tool's module note, PARALLEL PLAN, tells the same story):

```
freeze-version -> freeze-changelog -> (preflight) -> [fast-pass] -> freeze-commit
  -> build-linux (CPU box) | build-macos (the Apple build, in the background on this Mac)
  -> stage-linux -> gate-nvidia | gate-amd            (the Apple build still running: three machines at once)
  -> audit -> candidate -> toolbox (GitHub) | smoke-macos (this Mac)
  -> admit -> publish -> published -> crates -> record (main moves here) -> the channels by hand
```

| step | what it does |
|---|---|
| freeze-version | every version source (`src/capi/VERSION.txt`, `src/capi/mojolearn_api.json` `package_version`, the adapter's `__version__`) says `<version>` and `tools/ops/check_versions.py` finds every other place agreeing; else edited, the generators run (`tools/ops/gen_member_schema.py`, then `tools/ops/gen_adapters.py` for every language) and the Rust / Julia / R / C++ manifests set (`check_versions.py --write`) |
| freeze-changelog | `CHANGELOG.md` has `## <version>` |
| (preflight) | before the first step that submits anything for a freeze: `preflight(version)` in `tools/release_capi.py`, each step's preconditions read on this machine without running it (not on main or a detached HEAD, the box tools, the Apple build tool, gh, brew, the toolbox workflow's `token` input, ...). A red row fails the step and nothing is built. The rehearsal runs the same function |
| fast-pass | optional, `--fast-pass` (the orchestrator brings the NVIDIA pod and the AMD droplet up first; the step rents nothing): the release run of HEAD is submitted with `--fast-pass` (it compiles the fast programs and packs the CPU box's library bytes), then `tools/ops/fast_pass.sh submit nvidia\|amd HEAD --cpu-tag <its tag>`; a rerun reads both. Red stops the freeze. Its rows never count at a gate (it runs beside other bytes than a wheel ships): it finds a failure before the freeze |
| freeze-commit | the files above committed if they changed, pushed to the integration branch; HEAD is frozen only when THE RELEASE GATE passes for exactly HEAD (`tools/ops/verdict_table.py` `release_gate`): the evidence table `docs/tests/latest/verdicts.tsv` shows every native check of the CPU column passed (the linked suites of `tests/native` included), the C program's replay green with every case, every language's forms row and the CPU column's strict verify passed. Without that record the step submits the release run once (`MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh check HEAD release`); a rerun reads it, writes `docs/tests/latest/` and gates. Then it pushes the freeze branch. No waiver |
| build-linux | `tools/cpu_central.sh build <commit> --version <version> --records-r2 <map>` on the CPU box (`tools/ops/capi_release_build_job.sh`; the map: THE COLUMN RECORDS IN R2, `tools/column_records.py`, a 0600 file minted and removed by the step): every Linux column x mode of the release built (`tools/ops/capi_wheel.py` MODES_OF: the CPU column and sm_89 `identical` only, sm_80 and gfx942 in both modes; NVIDIA's one `fast` library is sm_80's), units of the box's store copied, not compiled; the fast checks' programs taken from the set the release run packed (`tools/ops/fast_check_sets.py`), with each target's program keys written beside them; the Linux wheels packed (every library stripped with `strip --strip-unneeded` before `patchelf`), audited and smoked; its full CPU verify is THE CPU COLUMN; green, it dispatches `.github/workflows/verify-smoke.yml` once, on the freeze branch, on the frozen commit's core wheel (`tools/ops/verify_smoke_dispatch.py`; its run-name token is kept in the step's record) |
| (wheel sizes) | the audit prints each wheel's size and its share of PyPI's limit (`packaging/pypi_limits.json`), warns at 90 % and fails past the limit; its JSON (`audit.json`) holds the same under `sizes` and `warnings` |
| (packed sets) | every GPU set (`identical` and `fast`, every target of `tools/ops/release_targets.py`) travels in one xz archive per vendor, `lib/libmojolearn_sets_<vendor>.tar.xz` (`tools/ops/packed_sets.py`), written by pack from the final bytes and listed in columns.json `packs` (its sha256, its sets, each member's set, sha256, size and content identity); the audit reads every member as a library and prints each archive's packed and unpacked size (`audit.json` `packed`); the smoke and the Python install check run `mojolearn unpack --check`; `release_core_columns.py unpack` and the native archives carry the members unpacked. The projects and what `pip install` installs are unchanged |
| build-macos | started right after build-linux: `tools/ops/apple_release_build.sh <commit> <rel>/apple` in the background on this Mac (its own worktree `~/mojolearn-wt/apple-release`, its unit store `~/mojolearn-evidence/unit-store-apple`, one compiler worker; the front is taken from the store like every unit, so unchanged units give the same front; its own Mac GPU check left out with `APPLE_RELEASE_CHECK=0`: the one Metal verify of a freeze is smoke-macos's, over the bytes the wheel ships); a rerun reads its status (done: the libraries; FAILED: the step fails; else owed while its lock's process lives), then packs the Apple wheel and its native archive. `--macos-libs DIR` still takes libraries built elsewhere on this Mac. No Apple machine is ever rented (AGENTS.md hard rule) |
| stage-linux | the gates' own inputs on the immutable prerelease `gate-linux-<version>-<commit12>` (below) |
| gate-nvidia, gate-amd | each vendor's parts that are not carried, on its held box (below) |
| audit | `tools/ops/capi_wheel.py audit` over every wheel of both platforms; then THE VERIFY SMOKE GATE: the one verify-smoke run build-linux dispatched, found by its run-name token (`verify_smoke_dispatch.py` smoke_verdict), must have concluded success; the step is owed while it runs and fails, naming the run's failed steps and the smoke's own (its `overall rc=1 failed: ...`), when it is red. Nothing reruns it: a fix is a new freeze |
| (evidence in the archive) | by hand, on the frozen commit and before `publish`: `pixi run python -m pytest tools/tests/test_evidence_in_archive.py`. It compares the evidence homes (its `EVIDENCE_HOMES`) with what `git archive` keeps, so with what the release's source archive and Zenodo hold; red holds the release. The records of the three ad hoc tests (`docs/verification/`) are committed before the freeze, or the claims that rest on them are left out |
| candidate | the immutable prerelease `gate-inputs-<version>-<commit12>`: every wheel and `SHA256SUMS`, the keys bundle, the native archives of both platforms, the Homebrew formula and the fast checks' programs; every Linux file stage-linux staged must be there with the same sha256. It needs the audit only, so it comes before smoke-macos |
| toolbox | `.github/workflows/matlab-toolbox.yml` dispatched once on the candidate's tag with `-f token=<word>`, its run found by that token, read on a rerun; green, its `mltbx-result` is written as the install row `mltbx` (docs/release/MATLAB.md). Every macOS job of the run must have passed: one no hosted runner took ("The job was not acquired by Runner of type hosted") is rerun with its dependents (up to three times), any other macOS failure fails the step, and a Linux-only toolbox is taken only with `--toolbox-linux-only` (said in the step's record). It runs on GitHub's runners while this Mac runs smoke-macos |
| smoke-macos | THE APPLE COLUMN on this Mac (`tools/ops/core_verify_column.sh --target metal`, Metal lock) over the bytes the macOS wheel ships, then the macOS wheel in a fresh venv, then the brew row |
| admit | THE RELEASE'S ONE VERIFICATION: the gated bytes are the candidate's, every column admitted by `tools/ops/core_verify_admit.py`, then the ledger over those records (`tools/release_core_columns.py`); the admitted columns join the release verdict table as its `verify` rows |
| publish | `--publish testpypi\|pypi`: needs every step above done (the toolbox included); THE RELEASE GATE again over every device column (cpu, metal, cuda, hip), every install row and each gate's own fast table; seal `release-candidate-<version>-<commit12>`; then `.github/workflows/release-provenance.yml` with that tag and the `SHA256SUMS` digest (TestPyPI first, once per manifest; core first, then the vendors, then `mojolearn`) |
| published | `--publish pypi`: `.github/workflows/published-check.yml` (one CPU job on a free runner: sha256 of every file, `pip install mojolearn==<version>`, import, `python -m mojolearn verify --quick`) |
| crates | `--publish pypi --crates`: the Rust crates on crates.io (docs/release/RUST.md) |
| record | `--publish pypi`: the release record (`tools/ops/verdict_table.py`, THE RELEASE RECORD) at `docs/tests/latest/release/`, committed with the rest of `docs/tests/latest/` on the freeze branch, pushed, tagged `v<version>` and `go/mojolearn/v<semver>`; then MAIN is fast-forwarded to that evidence commit (never forced; a refused fast-forward leaves the step owed and names the branch to merge by hand) |
| (by hand) | the channels no step publishes: docs/release/REHEARSAL.md's channel table |

PARALLEL PLAN: build-linux (the CPU box), the Apple build, audit and smoke-macos (this Mac), the toolbox (GitHub) and
the two gates (their boxes) are independent once their inputs exist: a run launches every job that is owed at once and
never waits on one (a rerun reads them). Inside each job the units are spread over the box's cores; the Apple build is
serial by the laptop's one-compiler rule. The boxes are brought up and down by the orchestrator (`tools/cpu_central.sh
up`, `tools/nvidia_central.sh up 1`, `tools/do_amd_steward.sh up`); `tools/release_capi.py` rents nothing.

## The release's one verification: the core verify on every device (2026-12-08)

Andrew, 2026-12-08: "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE" (AGENTS.md
"The old Python-only code is not used"). The release's one verification is the core verify (`src/core/core_verify.mojo`,
reached through the C library) on each device, and nothing else. Every column verifies the library the release ships,
from the release build; nothing is built on this machine or on a gate box. The columns, the ledger and the box job are
one module, `tools/release_core_columns.py`.

| column | library | where it comes from | where and how it runs |
|---|---|---|---|
| cpu | `libmojolearn_core.so` (Linux host) | the release build on the CPU box (`tools/ops/capi_release_build_job.sh`, `release_capi.py build-linux`) | on that box, by the build itself |
| metal | `libmojolearn_core_metal_identical.dylib` | the Apple build (`tools/ops/apple_release_build.sh`, or `--macos-libs`), as the macOS wheel ships it | this Mac, Metal lock: `tools/ops/core_verify_column.sh --target metal` |
| cuda | `libmojolearn_core_sm_80_identical.so` (NVIDIA's one verified library, `tools/ops/release_targets.py` VERIFY; the other NVIDIA libraries are held to its device program at pack: docs/NVIDIA_PTX_IDENTITY.md) | the gates' Linux inputs (`release_capi.py stage-linux`) | the held NVIDIA pod: `bash tools/release_core_columns.py job` |
| hip | `libmojolearn_core_gfx942_identical.so` | the gates' Linux inputs | the held AMD box: `bash tools/release_core_columns.py job` |

- The CPU column (`build-linux`): a lane it reports OWED (no recorded reference) or DIFFERS HOLDS the release: record
  the references from that evidence document (`python3 tools/ops/gen_verify_table.py --record <core-verify.json>`),
  commit `src/core/verify_references.json` and the verify's data files (`python_capi/mojolearn_capi/models/verify_*.rows`),
  `--refreeze` (the package ships the references and the release seals them, so they must be the frozen source's own
  CPU digests). Nothing is rented before it passes.
- The admission (`admit`): `tools/ops/core_verify_admit.py --version <v> --report cpu=... --report metal=... --report
  cuda=... --report hip=... --out admit.json` (format `mojolearn.core-verify-admit.v1`: every
  identical lane one digest across the columns that ran it). A difference is a bug to fix in code, never a reference
  to regenerate.
- THE LEDGER over those records (`release_core_columns.ledger`, written as `ledger.json`): one row per column (its
  evidence document complete, of this version, `identical`, untampered, of its device and vendor, exit 0) and one for
  the admission. `publish` reads it again from the records. `python3 tools/release_core_columns.py ledger --version
  <v> --report cpu=... --admit admit.json` prints it.

## Every check runs once per content (Andrew, 2026-12-01)

A column that has run on some library bytes is never run again on the same bytes: `tools/release_capi.py` keeps each
green part of a freeze (a GPU or Apple column, a gate's installed smoke, the macOS wheel's smoke) in the release's
state under the content key of everything it consumed (THE CARRY in its module note: a column's library set, its front,
its units and every other file of every wheel's `mojolearn/lib/`, its rows of `columns.json` and `units.json`, the
verify harness, the scripts and data the column runs with, the version and the column), and a later freeze of the same
version takes it by that key, only on the vendor's gate GPU model, and only while the kept evidence is still its
bytes (re-hashed when taken, at `admit` and at `publish`). A gate's linked rows of an earlier freeze count only when
nothing they ran over moved (`tools/ops/verdict_table.py` `install_carry`); its fast table only when every program key
of the fast checks (`tools/ops/fast_check_sets.py` key fields, the one key the set store uses too) and every file of
`FAST_TOOLS` are unchanged (`carry_fast_table`); the brew row and the MATLAB toolbox row run at every freeze. A gate
whose every part is carried submits no job only when all its parts ran on one GPU model and driver, which the step's
line and the evidence set state; parts of two drivers run again, all of them. `pixi run release <v> --plan` prints what
is carried and what will run. Never across versions; never a red part (a red run drops the green of the same key);
`--redo <step>` runs the step whole. Where each carried part came from is in the evidence set's manifest
(`tools.carried`).

Inside a job the same rule holds per unit: a column on a fresh box takes the units an earlier box of this version
recorded in R2 (`tools/column_records.py`; the build-linux and gate steps hand the box a 0600 map file), and the gate's
fast part is carried per check (`tools/release_tool/fast_rows.py`): every gate job's fast rows are kept, green job or red,
and the next gate of the version starts from them when the shipped library bytes, the runner and the GPU model are the
same; each row that passed at its own unchanged key is carried and the rest run. The rows of the pre-freeze pass never
count at a gate. A fast table a pass wrote never counts
as a gate's own (`fast_owed` counts only the table this freeze's gate wrote or carried).

## The release gate on the boxes (the `gate-nvidia` and `gate-amd` steps)

As soon as `build-linux` is green, `stage-linux` puts the gates' own inputs (the Linux wheels, the keys bundle, the
Linux native archives, the fast checks' programs) on the immutable prerelease `gate-linux-<v>-<commit12>`, and the
gates are submitted from it while the Mac builds; the candidate step later seals the same Linux bytes with the macOS
wheel, and `admit` refuses a gated wheel whose sha256 is not the candidate's. The box job is given the staged sums'
sha256 (`CAPI_SUMS_SHA256`, `CAPI_NATIVE_SUMS_SHA256`, `CAPI_FAST_SUMS_SHA256`), refuses other bytes (the column job
refuses a downloaded `SHA256SUMS` of other bytes before it fetches a wheel) and names the inputs it ran (`inputs:` in
its summary); the gate step keeps nothing of a job of other inputs. The job's words are `Release.gate_env` (the
rehearsal's dry submit uses the same function). Each vendor's gate is
the parts that are not carried: that vendor's core verify
columns on its held box: `bash tools/release_core_columns.py job` with `CAPI_CANDIDATE_TAG`, `CORE_COLUMNS`
(`cuda` on the NVIDIA pod, `hip` on the AMD droplet) and, from `tools/release_capi.py`, `CORE_THEN_GATE=1` so the
installed wheels are smoked after the columns (`tools/ops/capi_gpu_gate_job.sh`, quick verify, the library choice
`CAPI_EXPECT_AUTO`, the fast libraries imported, and THE FAST CHECKS beside the vendor's one fast library:
`mojolearn_core_sm_80_fast` on the L40S, `mojolearn_core_gfx942_fast` on the MI300X). `SUMMARY.md` line 3 says `result: green` or `red: ...`;
`core-verify/<column>/core-verify.json` is each column's evidence and `core-verify/columns.json` the library bytes each
column verified. Measurement is ad hoc (AGENTS.md part 3) and is not part of publication.

## Standalone native-only candidate

The optional standalone artifact has a separate strict qualification gate: `tools/native_only_smoke.py` and the manual
`native-only-smoke.yml` workflow. The workflow builds a frozen commit, runs bounded native cases in a Linux root
filesystem containing no Python interpreter or packages, and retains the actual runtime archive plus complete logs and
provenance.

## The website is not part of a release (Andrew, 2026-12-19)

No release step builds, changes or deploys mojolearn.org or docs.mojolearn.org. The website has its own repository
(`mojolearn/mojolearn.org`) and is published separately, by hand, only when Andrew says so.

## Where the release stands, a retry, and what the rest costs (lane w506)

- `pixi run release <version> --status`: one screen, by device and part: PASSED, CARRIED (from which freeze, job and
  GPU), RUNNING, WAITING, NEEDS YOU, FAILED with its kind (product, test, compilation, infrastructure, dependency), the
  time each step took, the rented machines the box tools record as up, and the libraries that were built again for a
  stored key (`tools/release_tool/status.py`). While files are being sent it says how much, how fast and how long is
  left: "uploading gate-inputs-0.9.2-...: 100 of 400 MB (file 2 of 3: ...), 0.5 MB/s, about 10 min left"; a file a
  GitHub runner sends is named as sent off this Mac. It reads the state and runs nothing.
- `pixi run release <version> --plan` ends with THE COST: each step that is left, its machine, the time of earlier
  runs, what overlaps.
- An `[infrastructure]` failure (a box that died, a fetch that failed, a runner GitHub did not give) is retried with
  `pixi run release <version> --retry <step>`: the step is submitted again with unchanged inputs, what was carried
  stays carried, nothing is re-frozen. `--redo <step>` is for running every part of a step again, carrying nothing.
- A red GPU gate keeps what was green in it: its columns, the installed smoke, the linked rows, and the fast rows per
  check. After a fix that touches only the red checks, the next freeze runs those checks on that GPU and nothing else
  there (`tools/release_tool/fast_rows.py`). The device table of a gate is written when its own verdict is green,
  whatever another part of the job did.
- The device tables the publish gate requires are a part of each GPU gate's own box job (and of `smoke-macos` for
  Metal). A green one is kept under the library bytes it ran beside and carried to a later freeze or a `--retool`
  when no file a device check reads moved (`verdict_table.carry_device_table`).

## The frozen bytes and the checks commit: `--retool` (lane w506, 2026-12-19)

A freeze is the bytes a user receives: the candidate step writes the freeze manifest (the sha256 of every wheel,
native archive and the formula, and of every library inside the wheels, with the source commit), `--status` prints
it, and admit and publish hash every one of those files again. The commit that built them names the release's
directory, the candidate tags and the version tags, and moves only with a rebuild (`--refreeze`).

The check programs, the gate scripts, this tool and the evidence table belong to the checks commit. It is the frozen
commit until a fix that changes none of the shipped files' inputs is needed; then:

```sh
pixi run release <version> --retool      # the checkout's HEAD becomes the checks commit; the bytes stay
```

- Allowed only for a commit that descends from the checks commit and changes nothing a shipped file is built from
  (`RETOOL_MAY_CHANGE` in `tools/release_tool/base.py`: `tests/`, `docs/`, `.github/`, the release tool, the gate and
  box job scripts, the evidence table's tool; never a build key's own file, never the toolbox's workflow). Any other
  path is refused by name: that is a new source and `--refreeze`.
- The release run of the new commit must be green on the CPU box (rows of unchanged key are carried there). Then the
  gates, `smoke-macos` and `admit` are asked again: every part is carried by its key unless a file it runs with moved,
  and only that part runs. Nothing is built, staged or uploaded again; the install rows, the toolbox row and the brew
  row of the same wheels and archives stand (`verdict_table.install_carry`).
- The release candidate is sealed at the checks commit, so `release-provenance.yml` gates the tables with that
  commit's gate; the version tags stay on the frozen commit.

The frozen tree's evidence table is kept beside the release's state after every step (`evidence-table/<commit12>/`)
and put back when something outside the tool rewrote the tree's copy.

## Sealed artifacts, then channels (lane w506, 2026-12-19)

The principle: "A distribution failure must never invalidate successful product verification unless the product
artifacts or relevant verification inputs change."

```
development branch -> freeze the product artifacts once -> verify the exact artifacts once
    -> seal the artifacts and the evidence -> the channels, each from the seal
```

- **The seal.** When the admission and the release gate have passed, the publish step seals the candidate release
  once: the files, the evidence tables and `release-seal.json`, which names each by sha256 and says what passed
  (`tools/ops/release_seal.py`). After that the publish step runs no gate: a rerun hashes the seal again and goes to
  the channels. `--status` says "sealed at ...".
- **The channel ref.** Every channel workflow runs from the current tooling, pushed to the branch
  `release/<version>-channels`, never from the frozen commit's copy. A workflow, a runner label or a limit is fixed
  on the branch and dispatched again; nothing is frozen, built or verified again. Each workflow proves the seal and
  the bytes it uploads, and runs no gate.
- **One change in GitHub, once:** Settings, Environments, each of `pypi`, `pypi-core`, `pypi-nvidia`, `pypi-amd` and
  the four `testpypi` ones, "Deployment branches and tags": add the branch pattern `release/*-channels`. The tag rule
  `release-candidate-*` is no longer used and can be removed. PyPI's Trusted Publisher entries do not change. The
  rehearsal's `pypi-environments` unit is red until this is done.
- **One readiness gate for every channel**, before the first upload to any: for the sealed artifacts, per channel,
  what was tested without publishing (each language's install and forms rows, the toolbox on both platforms, the
  crates' dry run, file limits, the version free on PyPI and crates.io, the import jobs' runners, the tags, each
  credential), green or red, with its evidence, printed and kept as `READINESS.md`. Nothing is published anywhere
  while a row is red, unless the orchestrator holds that channel back by name: `--hold crates,julia` leaves exactly
  those out and `--status` says which are held and why. The rehearsal writes the same table before a freeze.
- **The order**, so a later failure never leaves a user with a broken install: PyPI (core, then nvidia and amd, then
  mojolearn; then the published check), crates.io (`mojolearn-sys`, then `mojolearn`), the record (evidence commit,
  the tags `v<version>` and `go/mojolearn/v<version>` together, the GitHub release made the latest, main), Homebrew,
  Julia, then R by hand. Everything but PyPI and crates.io installs the native library from the sealed GitHub
  release, which exists before any channel starts; the tags come after PyPI and crates.io because a tag cannot be
  taken back. A channel that fails is retried alone, from the seal.
- **The records commit.** Right after the seal the tool makes one commit on top of the checks commit that changes
  exactly two files, written from the sealed archives of both platforms: `julia/Mojolearn.jl/Artifacts.toml`
  (`tools/ops/julia_artifacts.jl`) and the install lines of the Julia README. Julia's Pkg installs an artifact by the
  address and hash its package's own commit names, so that file must be in the tagged commit. The tags `v<version>`
  and `go/mojolearn/v<version>` go on it; the evidence commit stays a child of the checks commit and is what main
  moves to, so main never holds one release's archive addresses. No shipped byte of the verified artifacts is in
  it. It needs `julia` on the machine that runs the publish step.
- **The release manifest, and no R file.** The R package pins no library release (docs/release/R.md). The record
  step attaches `NATIVE-ARCHIVES.txt` to the GitHub release `v<version>`: the release's C API version and schema
  hash, the same two numbers of each earlier release, the address of the archives, and the sha256 of each archive,
  written from the sealed candidate's `NATIVE-SHA256SUMS` (`tools/ops/native_archive.py manifest --sums`). It then
  reads the manifest back and compares every archive it names with the sha256 GitHub holds for the candidate's
  file. `install_mojolearn()` reads that manifest; the R package carries no checksum.
- **R and Julia in the tail** (`--channels julia,r`): Julia is installed from the tag as a user installs it, on Linux
  and macOS, then the registration comment is posted on the tag's commit. For R the job `r_package` first asks
  whether `r/mojolearn` changed since the last R publication (`tools/ops/r_package.py`; the newest tag `cran-<x>`;
  the two lines that repeat the version do not count). Unchanged: nothing is published, and the readiness gate's row
  reads "R package unchanged since the CRAN version <x>: no submission needed". Changed: the CRAN tarball is built
  from the tag, `R CMD check --as-cran` is run, and the tarball and the check's log are put on the release
  `cran-<version>` for the CRAN form, which stays Andrew's; and the release moves the branch `r-package`, which
  R-universe builds (below).
- **TestPyPI is a rehearsal** (`--publish testpypi`), never a step of the path to PyPI. A file over its 100 MiB limit
  is left out there with a plain line; whatever it answers is recorded and holds nothing back.
- **The limits** are one table, `tools/ops/release_channels.py`: PyPI per project from `packaging/pypi_limits.json`
  (250 MiB for mojolearn, mojolearn-nvidia and mojolearn-amd; 100 MiB default), TestPyPI 100 MiB for all, crates.io
  10 MiB. A file over a limit says what to ask the index for.

## An unchanged release compiles and verifies nothing: the proof

```sh
pixi run release <version> --plan --expect-unchanged    # exit 0 only when every count below is zero
```

It prints, with where each number is from: shipped inputs changed (git), units compiled on Linux and on the Mac (the
builds' own summary lines), fronts relinked (the manifests' content identities), verify lanes on cpu, cuda, hip and
metal, fast checks, device checks, box jobs, files uploaded. Exit 1 names the part that is not zero; exit 2 names a
count that is not known yet and the step that gives it.

## What ships, and what a verification is bound to (one rule on every platform)

- **What ships** is each shipped file's whole sha256: the freeze manifest, the seal, every upload, the re-hash at
  admit and at publish.
- **What a verification is bound to** is the library's content identity (`tools/ops/content_identity.py`): the sha256
  of the library file with a short listed set of identifier-only fields read as zeros, and everything else in it
  (code, data, symbols, load commands, run paths, dependencies). The list, with a written proof for each field: on
  Linux the build id note's payload; on macOS `LC_UUID`'s 16 bytes and the code signature blob. Nothing else. A file
  the reader does not fully understand keeps every byte.
- So a relink, a re-sign or a repack that changes only an identifier asks for no verification, on any platform; one
  other byte is another identity and its lanes run. `--plan` and `--status` say "same library content" or
  "libraries whose content changed". Beside it the build still keeps one stored library per build key and the pack
  writes one run path, so in normal use even the whole-file sha256 does not move.
- The record step makes the GitHub release on the tag `v<version>`, the latest, with the MATLAB toolbox attached
  (File Exchange lists only releases whose tag is a version); the sealed candidate release keeps every other file.

## The end of a release on GitHub: `--tail` (lane w506, 2026-12-19)

```sh
pixi run release <version> --publish pypi --tail [--crates] [--channels homebrew,julia]
```

The Mac runs the release gate and seals the candidate, puts the release's state on a private draft release
(`release-state-<version>-<commit12>`) and dispatches `.github/workflows/release-tail.yml` once. Its jobs are the
release tool's own steps on runners, in order: PyPI (`release-provenance.yml`), the published check,
the crates, the record (the evidence commit, the tags, the release made the latest, main), then the channels asked
for. Each job first hashes every shipped file against the freeze manifest (`tools/ops/release_tail_restore.sh`). A
rerun of the command reads the run; when a job fails, fix the cause and `gh run rerun <run> --failed`.

One repository secret, set: `CARGO_REGISTRY_TOKEN` (the crates). The crates job stops with one line naming it when
it is missing. Without `--tail` the same steps run from the Mac as before.

No channel needs a token that someone has to make.

- **The Homebrew tap** (`mojolearn/homebrew-tap`) is another repository. The release machine pushes it itself, with
  its own GitHub login (git through `gh`'s credential helper; no token is read or printed), once the tag exists:
  after the tail's run is green, or at the end of the record step without `--tail`. Clone, the sealed formula to
  `Formula/mojolearn.rb`, commit, tag `v<version>`, one push of the branch and the tag, and both read back. The
  clone and the push are each tried up to six times, twenty seconds apart. A rerun finds the tag there and pushes
  nothing; a channel that failed is the only thing a rerun tries. The readiness gate has a row: GitHub says this
  machine's login may push to the tap. The tail's `homebrew` job pushes the tap only when a secret
  `HOMEBREW_TAP_TOKEN` exists; without it the job says so and ends green.
- **R-universe** builds the branch `r-package` of this repository; its registry
  (`mojolearn/mojolearn.r-universe.dev`, `packages.json`) names that branch once and is never written by a release.
  When the R package changed, the release fast-forwards `r-package` to the checks commit (the verified source),
  reads the branch back, and says what R-universe serves at that moment (its public API); R-universe then rebuilds
  by itself. When the R package did not change the branch stays where it is.
