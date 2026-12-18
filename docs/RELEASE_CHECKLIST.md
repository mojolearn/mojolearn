# Release checklist

The release of the core's C library and the Python adapter over it is ONE command, `pixi run release`
(`tools/release_capi.py`; `python3 tools/release.py` runs the same). Its docstring is the authoritative list of
steps; this page is the walk through them. Andrew says when it is time to release (AGENTS.md part 4); no agent starts,
schedules or proposes one.

The old release graph this page used to walk (the old Python package's binding legs, packs, reuse plan, readiness
ledger, runtime qualifier and gates: `tools/release.py`'s Release class and `tools/release_*.py` but
`release_capi.py`, `release_core_columns.py` and `release_evidence_set.py`) was deleted with the old package (lane
leftovers-tools, 2026-12-09); this page's old text is recoverable at 6911e48025 (`git show
6911e48025:docs/RELEASE_CHECKLIST.md`).

## The one command

```sh
pixi run release <version> --plan                  # the steps, what each runs and what is done; runs nothing
pixi run release <version>                         # every step up to publication (resumable: a rerun does what is left)
pixi run release <version> --publish testpypi|pypi # ... and the publication, the published check, the record
pixi run release candidate --commit <sha>          # a measurement build: build-linux only (never a release candidate)
```

State: `~/mojolearn-evidence/release/<version>/capi-state.json`; a step is done when its output checks out. Write the
CHANGELOG entry (`## <version>`) first: the prose is the releaser's, and a missing entry stops `freeze-changelog`.

| step | what it does |
|---|---|
| freeze-version | every version source (`src/capi/VERSION.txt`, `src/capi/mojolearn_api.json` `package_version`, the adapter's `__version__`) says `<version>` and `tools/ops/check_versions.py` finds every other place agreeing; else edited, the generators run (`tools/ops/gen_member_schema.py`, then `tools/ops/gen_adapters.py` for every language) and the Rust / Julia / R / C++ manifests set (`check_versions.py --write`) |
| freeze-changelog | `CHANGELOG.md` has `## <version>` |
| freeze-commit | the files above committed if they changed, pushed; HEAD is frozen only when THE RELEASE GATE passes for exactly HEAD (`tools/ops/check_tiers.py gate`): the release tier's verdict table (`docs/tests/latest/release/verdicts.tsv`) shows every native check of the CPU column passed (the linked suites of `tests/native` included), all ten adapters green with every conformance case replayed and the CPU column's strict verify passed. Without that record the step submits the release run once (`MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh check HEAD release`); a rerun reads it, writes `docs/tests/latest/` (`check_tiers.py latest`) and gates. No waiver |
| build-linux | `tools/cpu_central.sh build <commit> --version <version>` on the CPU box (`tools/ops/capi_release_build_job.sh`): every Linux column x mode of the release built (`tools/ops/capi_wheel.py` MODES_OF: the CPU column and sm_89 `identical` only, sm_80 and gfx942 in both modes; NVIDIA's one `fast` library is sm_80's), the Linux wheels packed (every library stripped with `strip --strip-unneeded` before `patchelf`), audited and smoked; its full CPU verify is THE CPU COLUMN; green, it dispatches `.github/workflows/verify-smoke.yml` once on the frozen commit's core wheel (`tools/ops/verify_smoke_dispatch.py`; its run-name token is kept in the step's record) |
| (wheel sizes) | the audit prints each wheel's size and its share of PyPI's limit (`packaging/pypi_limits.json`), warns at 90 % and fails past the limit; its JSON (`audit.json`) holds the same under `sizes` and `warnings` |
| (packed sets) | the sets of `tools/ops/packed_sets.py` PACKED (NVIDIA's sm_80 `fast` and Apple's Metal `fast`) travel as one xz archive each, `lib/libmojolearn_core_<target>_<mode>.tar.xz`, written by pack from the final bytes and listed in columns.json `packs` (its sha256, each member's sha256 and size); the audit reads every member as a library and prints each archive's packed and unpacked size (`audit.json` `packed`); the smoke and the Python install check run `mojolearn unpack-fast --check`; `release_core_columns.py unpack` and the native archives carry the members unpacked. The projects and what `pip install` installs are unchanged |
| build-macos | the Apple wheel from the Apple libraries of the frozen commit (`--macos-libs DIR`); without them the step stops owed. No Apple machine is rented without Andrew's word (AGENTS.md hard rule) |
| audit | `tools/ops/capi_wheel.py audit` over every wheel of both platforms; then THE VERIFY SMOKE GATE: the one verify-smoke run build-linux dispatched, found by its run-name token (`verify_smoke_dispatch.py` smoke_verdict), must have concluded success; the step is owed while it runs and fails, naming the run's failed steps and the smoke's own (its `overall rc=1 failed: ...`), when it is red. Nothing reruns it: a fix is a new freeze |
| smoke-macos | THE APPLE COLUMN on this Mac (`tools/ops/core_verify_column.sh --target metal`, Metal lock), then the macOS wheel in a fresh venv |
| candidate | one GitHub prerelease `release-candidate-<version>-<commit12>` holding every wheel and `SHA256SUMS`: the exact bytes the gates install and the publication uploads |
| gate-nvidia, gate-amd | each vendor's core verify columns on its held box, then the installed wheels smoked (below) |
| admit | THE RELEASE'S ONE VERIFICATION: every column admitted by `tools/ops/core_verify_admit.py`, then the ledger over those records (`tools/release_core_columns.py`); the admitted columns join the release verdict table as its `verify` rows |
| publish | `--publish testpypi\|pypi`: THE RELEASE GATE again over every device column (cpu, metal, cuda, ptx, hip), then `.github/workflows/release-provenance.yml` with the candidate tag and the `SHA256SUMS` digest (core first, then the vendors, then `mojolearn`) |
| published | `--publish pypi`: `.github/workflows/published-check.yml` (one CPU job on a free runner: sha256 of every file, `pip install mojolearn==<version>`, import, `python -m mojolearn verify --quick`) |
| record | `--publish pypi`: the release evidence set (`tools/release_evidence_set.py`) at `bench/results/release_evidence/`, committed with `docs/tests/latest/` (the release run's logs and verdict table, written after the freeze), pushed, tagged `v<version>` |

PARALLEL PLAN: build-linux (the CPU box), build-macos + audit + smoke-macos (this Mac) and the two gates (their boxes)
are independent once their inputs exist: a run launches every box job that is owed at once and never waits on one (a
rerun reads them). Inside each job the units are spread over the box's cores. The boxes are brought up and down by the
orchestrator (`tools/cpu_central.sh up`, `tools/nvidia_central.sh up 1`, `tools/do_amd_steward.sh up`);
`tools/release_capi.py` rents nothing.

## The release's one verification: the core verify on every device (2026-12-08)

Andrew, 2026-12-08: "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE" (AGENTS.md
"The old Python-only code is not used"). The release's one verification is the core verify (`src/core/core_verify.mojo`,
reached through the C library) on each device, and nothing else. Every column verifies the library the release ships,
from the release build; nothing is built on this machine or on a gate box. The columns, the ledger and the box job are
one module, `tools/release_core_columns.py`.

| column | library | where it comes from | where and how it runs |
|---|---|---|---|
| cpu | `libmojolearn_core.so` (Linux host) | the release build on the CPU box (`tools/ops/capi_release_build_job.sh`, `release_capi.py build-linux`) | on that box, by the build itself |
| metal | `libmojolearn_core_metal_identical.dylib` | the Mac build (`--macos-libs`) | this Mac, Metal lock: `tools/ops/core_verify_column.sh --target metal` |
| cuda | `libmojolearn_core_sm_89_identical.so` | the candidate GitHub release (`release_capi.py candidate`) | the held NVIDIA pod: `bash tools/release_core_columns.py job` |
| ptx | `libmojolearn_core_sm_80_identical.so` | the candidate GitHub release | the held NVIDIA pod, after cuda |
| hip | `libmojolearn_core_gfx942_identical.so` | the candidate GitHub release | the held AMD box: `bash tools/release_core_columns.py job` |

- The CPU column (`build-linux`): a lane it reports OWED (no recorded reference) or DIFFERS HOLDS the release: record
  the references from that evidence document (`python3 tools/ops/gen_verify_table.py --record <core-verify.json>`),
  commit `src/core/verify_references.json` and `src/core/verify_table.mojo`, `--refreeze` (every library compiles the
  references in, so they must be the frozen source's own CPU digests). Nothing is rented before it passes.
- The admission (`admit`): `tools/ops/core_verify_admit.py --version <v> --report cpu=... --report metal=... --report
  cuda=... --report ptx=... --report hip=... --out admit.json` (format `mojolearn.core-verify-admit.v1`: every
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
bytes (re-hashed when taken, at `admit` and at `publish`). A gate's linked rows and fast table of an earlier freeze
count only when nothing they ran over moved (`tools/ops/verdict_table.py` `install_carry`, `carry_fast_table`); the brew
row and the MATLAB toolbox row run at every freeze. `pixi run release <v> --plan` prints what is carried and what will
run. Never across versions; never a red part (a red run drops the green of the same key); `--redo <step>` runs the step
whole. Where each carried part came from is in the evidence set's manifest (`tools.carried`).

## The release gate on the boxes (the `gate-nvidia` and `gate-amd` steps)

As soon as `build-linux` is green, `stage-linux` puts the gates' own inputs (the Linux wheels, the keys bundle, the
Linux native archives, the fast checks' programs) on the immutable prerelease `gate-linux-<v>-<commit12>`, and the
gates are submitted from it while the Mac builds; the candidate step later seals the same Linux bytes with the macOS
wheel, and `admit` refuses a gated wheel whose sha256 is not the candidate's. The box job is given the staged sums'
sha256 (`CAPI_SUMS_SHA256`, `CAPI_NATIVE_SUMS_SHA256`, `CAPI_FAST_SUMS_SHA256`), refuses other bytes and names the
inputs it ran (`inputs:` in its summary); the gate step keeps nothing of a job of other inputs. Each vendor's gate is
the parts that are not carried: that vendor's core verify
columns on its held box: `bash tools/release_core_columns.py job` with `CAPI_CANDIDATE_TAG`, `CORE_COLUMNS`
(`cuda,ptx` on the NVIDIA pod, `hip` on the AMD droplet) and, from `tools/release_capi.py`, `CORE_THEN_GATE=1` so the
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

## Publish the docs and the site (docs.mojolearn.org, mojolearn.org)

After the macOS wheel is on PyPI, and only when Andrew says so, run the one command (on this Mac; nothing runs a
model):

```sh
tools/publish_sites.sh --dry-run   # optional: everything except the deploy
tools/publish_sites.sh
```

It builds from the latest origin/main of both repos in its own worktrees (your checkouts' state does not matter),
documents the latest mojolearn on PyPI, regenerates measurements.json from the origin/main boards, builds both sites,
deploys both with wrangler, and writes a build record (`/build.json` on each site: version, both commits, UTC time).
Release facts are never hand-edited. Only the current release is published; older docs URLs are not kept.
