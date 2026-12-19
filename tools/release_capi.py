#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE RELEASE of the core's C library and the Python adapter over it (lane old-python-release, 2026-12-08; Andrew:
"MOVE EVERYTHING ... from old python into mojo core", "DO NOT USE OLD PYTHON ONLY CODE").

    pixi run release 0.9.2 --plan                 the steps, what each runs and what is done; runs nothing
    pixi run release 0.9.2                        every step up to publication (resumable: a rerun does what is left)
    pixi run release 0.9.2 --publish testpypi|pypi   ... and the publication, the published check, the record
    pixi run release 0.9.2 --publish pypi --crates   ... and the Rust crates on crates.io (cargo finds its credential)
    pixi run release candidate --commit <sha>     a measurement build: build-linux only (wheels of a commit; never a
                                                  release candidate: no tag, no main, no PyPI)

What ships: `pip install mojolearn` / `import mojolearn` is the generated Python adapter (python_capi/, installed as
`mojolearn`) over the core's C library (tools/ops/capi_build.sh: the CPU column, sm_80 / sm_89 / gfx942 on Linux,
Metal on macOS, each in `identical` and `fast` but sm_89, which is `identical` only: NVIDIA's `fast` library is the
sm_80 one on every card, tools/ops/capi_wheel.py MODES_OF). The Linux projects are the old split ones, so their Trusted
Publishers stay: mojolearn-core (the adapter and the CPU library), mojolearn-nvidia, mojolearn-amd, and the file-free
Linux mojolearn; macOS is one mojolearn wheel. NOTHING of the old package (bindings/mojolearn, its Python doors,
bindings/merged_build.sh, the per-binding legs, the identity tables) is built, packed, installed, audited or smoked:
tools/ops/capi_wheel.py audit refuses a wheel that carries any of it.

THE STEPS (state in ~/mojolearn-evidence/release/<version>/capi-state.json; a step is done when its output checks out)
  freeze-version    the version source (capi/VERSION.txt: the file tools/ops/gen_member_schema.py reads),
                    capi/mojolearn_api.json "package_version" and the
                    adapter's __version__ (python_capi/mojolearn_capi/_generated_constants.py) all say <version>;
                    otherwise the source is edited and the two generators are run (gen_member_schema.py, then
                    gen_adapters.py for every language: every adapter carries the version), then
                    tools/ops/check_versions.py --write sets the Rust / Julia / R / C++ package manifests; every place
                    that states the version is checked against capi/VERSION.txt (check_versions.py)
  freeze-changelog  CHANGELOG.md has `## <version>` (the prose is the releaser's: a missing entry stops here)
  (preflight)       before the first step that submits anything for a freeze (lane w505): preflight(version), every
                    step's preconditions on this machine read without running it (the branch is not main or detached,
                    the box tools, the Apple build tool, brew, gh, the toolbox workflow's token input, ...); a red row
                    stops the freeze before anything is built. tools/release_rehearsal.py runs it too
  fast-pass         OPTIONAL, `--fast-pass` (lane w505; tools/ops/fast_pass.sh, lane w503): the fast checks on the NVIDIA
                    pod and the AMD droplet the orchestrator brought up (this step rents nothing), at the commit about to
                    be frozen, BEFORE it is frozen: 0.9.1 found three fast-check bugs at three gate rounds, each after a
                    freeze. Its CPU job is the release run itself (submitted with --fast-pass: it compiles the fast
                    programs, as every release run does, and packs the CPU box's library bytes per fast target); a rerun
                    reads both passes; red FAILS the step and freeze-commit waits. It FINDS a fast failure before the
                    freeze; its rows never count at a gate (lane w506: it runs beside the check job's library
                    directory, never the bytes a wheel ships)
  freeze-commit     the files above committed if they changed, pushed to the checkout's branch: THE INTEGRATION BRANCH
                    (AGENTS.md "Main moves only to a commit whose CPU run is green": a freeze needs the commit on a
                    pushed branch, not on main; the preflight refuses main and a detached HEAD; this tool moves main in
                    one place only, the record step); then THE RELEASE GATE (AGENTS.md "Test tiers":
                    nothing publishes unless the release run is green for the exact sha): HEAD is frozen as the source
                    commit only when THE EVIDENCE TABLE (docs/tests/latest/verdicts.tsv, tools/ops/verdict_table.py
                    release_gate; lane w26-evidence) is of exactly HEAD and shows every native check of the CPU
                    column passed (the linked suites of tests/native included), the C program's replay green with
                    every conformance case, the nine languages' forms rows (docs/tests/latest/verdicts-forms.tsv)
                    passed at their keys in HEAD and every unit's verify on the CPU passed. The forms run on this
                    machine, never on the box: a missing, red or stale forms row makes the step run
                    tools/ops/adapter_forms.sh at HEAD and write the rows (verdict_table.py forms) before the
                    release run is submitted; a red language stops it by name. The table accumulates: a row
                    proven at an earlier sha with the same key is carried, not rerun, and so is a row that runs in
                    the built library whose key moved while the library compiled to the bytes it last passed
                    against (verdict_table.py CARRIED BY BUILT BYTES: the release run's second plan, once its
                    library is built; a re-freeze after an edit that changes no `identical` code reruns none of
                    them). Without it the step submits
                    the release run once (MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh check HEAD release: only the
                    stale or missing rows really run; its plan says how many, with the estimated wall time), and a rerun
                    reads it, fetches it, writes docs/tests/latest/ (verdict_table.py write, which refuses a red,
                    missing or stale-key row) and gates. No waiver flag. (Replaces the step native-checks, which
                    gated only the GitHub runners' native checks, without the linked suites, the adapters or the
                    verify: tools/release_native_checks.py, deleted.)
  build-linux       tools/cpu_central.sh build <commit> --version <version> [--records-r2 FILE] on the CPU box (the
                    orchestrator brings it up: tools/cpu_central.sh up; FILE: THE COLUMN RECORDS IN R2, tools/column_records.py,
                    a 0600 map this step mints and removes after the submit, so the CPU column also takes the records an
                    earlier box of this version put). The fast checks' programs are the set the release run of the same
                    program inputs packed before the freeze (tools/ops/fast_check_sets.py: taken from the box's store,
                    nothing compiled; "reused for: sm_80 gfx942"), and the job writes each fast target's program keys
                    beside them: every Linux column x mode built, the Linux wheels packed, audited and
                    smoked there (tools/ops/capi_release_build_job.sh); a rerun reads the job (summary) and, green,
                    fetches the libraries and wheels (tools/box_persist.py fetch --extract). The job's
                    tools/ops/core_verify_column.sh over the shipped core wheel's libraries (core-verify/cpu/) is
                    THE CPU COLUMN: a lane that DIFFERS from its recorded reference, an UNSTABLE or REFUSED lane or
                    a crash makes the job red; lanes with no recorded reference yet (OWED, exit 5) pass the job, and
                    this step then stops owed until they are recorded from that report
                    (tools/ops/gen_verify_table.py --record), committed and --refreeze'd. The job also ran THE INSTALL
                    CHECKS once over the wheels it packed (tools/ops/install_checks.sh: every language installed from
                    them into a fresh directory, its small program run over the real library); their results become the
                    install rows of the frozen commit and these wheels (verdict_table.py install, release_installs),
                    which the publish gate requires: a red language stops the step by name. Green, it dispatches THE
                    RELEASE-ONLY GITHUB WORKFLOWS once, with the frozen sha and the version: verify-smoke.yml (the
                    built core wheel installed, verify run; its run-name token kept in the step's record), on THE FREEZE
                    BRANCH release/<version>-frozen-<sha10> (freeze-commit pushes it: a ref that exists, never the
                    checkout's HEAD); the audit step stops the release on that run (a measurement build dispatches none)
  stage-linux       THE GATES' OWN INPUTS (lane w501, 2026-12-18: the gates waited on the Mac build, though a GPU box
                    installs only the Linux packages): the Linux wheels and their SHA256SUMS, the keys bundle, the Linux
                    native archives and their NATIVE-SHA256SUMS and the fast checks' programs, staged on the immutable
                    prerelease gate-linux-<version>-<commit12> as soon as build-linux is green; their sha256 are kept
                    (state linux_assets). The candidate step later seals the same bytes into the full candidate and
                    refuses any that changed; admit refuses a gated wheel whose sha256 is not the candidate's
  gate-nvidia, gate-amd   (described below; they come here, right after stage-linux, so a run submits both box jobs
                    BEFORE the Mac's audit, candidate and smoke steps, and the Mac work runs while the GPU boxes do)
  build-macos      (runs right after build-linux, before stage-linux: it needs only the frozen commit, and the AMD
                    gate's submit holds the run to that job's end, so the Apple build is started first) THE APPLE BUILD
                    (lane w505 wires lane w504's tools/ops/apple_release_build.sh <commit> <rel>/apple): without
                    --macos-libs the tool is started IN THE BACKGROUND on this Mac (its own worktree
                    ~/mojolearn-wt/apple-release, its unit store ~/mojolearn-evidence/unit-store-apple: units copied
                    across commits, the front too, so unchanged units give the same front: only changed ones compiled
                    at one compiler worker; its own Mac GPU check left out, APPLE_RELEASE_CHECK=0, audit w505a: the
                    one Metal verify of a freeze is smoke-macos's over the shipped bytes) and the step is owed; a
                    rerun reads <rel>/apple/status (done: the directory macos-libs.txt names;
                    FAILED: the step fails with that line; else owed while its lock's process lives). Then the Apple
                    wheel: tools/ops/capi_wheel.py pack --platform macos from those libraries (libmojolearn_core.dylib
                    and libmojolearn_core_metal_<mode>.dylib of the frozen commit, with the selector's program
                    mojolearn_select), then its native archive (tools/ops/native_archive.py mojo, the Mojo API's
                    package, and archive into native/macos/; build-linux likewise keeps the Linux build job's native/ in
                    native/linux/: docs/release/HOMEBREW.md). No Apple machine is ever rented (AGENTS.md hard rule): the
                    tool refuses to run off macOS. --macos-libs DIR still takes libraries built elsewhere on this Mac
  audit             tools/ops/capi_wheel.py audit over every wheel of both platforms (RECORD, metadata, tags, the
                    closure of every library, columns.json, the PyPI limits, nothing of the old package); then THE
                    VERIFY SMOKE GATE (lane w483): the one verify-smoke.yml run build-linux dispatched, found by its
                    run-name token (tools/ops/verify_smoke_dispatch.py smoke_verdict), must have concluded success;
                    owed while it runs, failed when it is red, naming the run's failed steps and the smoke's own.
                    Nothing reruns it: a fix is a new freeze
  candidate        Stage the frozen wheels (all five), keys, native archives of both platforms, the formula and the fast
                    checks on an immutable gate-inputs-<version>-<commit12> prerelease (the MATLAB toolbox's input). Its
                    downloads need no credentials. Every Linux file stage-linux staged must be there with the same sha256
                    (else it FAILS: "a gated Linux input changed"). It needs the audit only, so it comes before
                    smoke-macos (lane w505): the toolbox runs on GitHub while this Mac runs the Apple column
  toolbox           (lane w505; was a manual step of docs/release/MATLAB.md) .github/workflows/matlab-toolbox.yml dispatched
                    once on the gate-inputs tag with a run-name token (`-f token=`), its run found by that token, read
                    on a rerun: owed while it runs, failed when red, and green its mltbx-result written as the install
                    row mltbx (verdict_table.py write_install --unit mltbx, job gh-<run id>), which publish requires.
                    (audit w505a) Every macOS job of the run must have passed: one no hosted runner took is rerun with
                    its dependents (TOOLBOX_RERUNS), any other macOS failure fails the step, and a Linux-only toolbox is
                    taken only with --toolbox-linux-only
  smoke-macos       this Mac: THE APPLE COLUMN, tools/ops/core_verify_column.sh --target metal over the Apple libraries
                    build-macos packed (--macos-libs, kept in the state) under the Metal lock (tools/mac_slot.py metal):
                    the core verify of every lane, its tamper test and the per-lane time budget; then the macOS wheel
                    in a fresh venv (the CPU and Metal identical columns quick, the Metal fast column imported); then
                    THE BREW ROW: tools/ops/install_checks.sh brew over dist/macos and native/macos (the Homebrew
                    formula from a local tap, brew install, brew test), written by tools/ops/verdict_table.py brew;
                    the publish gate wants it (docs/release/HOMEBREW.md). The Apple column and the wheel's smoke are
                    carried by their keys from an earlier freeze of this version when their inputs are unchanged
                    (THE CARRY); the brew row is written at every freeze (verdict_table.py INSTALL_PER_COMMIT)
  gate-nvidia       the held NVIDIA pod (tools/nvidia_central.sh up 1 by the orchestrator; lane tree release-gate synced
                    to the frozen source), on stage-linux's gate-linux tag: only the PARTS THAT ARE NOT CARRIED (THE
                    CARRY below): tools/release_core_columns.py job: the staged Linux wheels unpacked
                    (SHA256SUMS, columns.json) and tools/ops/core_verify_column.sh on sm_89 (cuda) and sm_80 (ptx), then
                    tools/ops/capi_gpu_gate_job.sh smokes the installed wheels (quick verify, the library choice, the
                    fast libraries imported) and runs the install checks of the languages that link the core when a
                    program is built (tools/ops/install_checks.sh with INSTALL_EXPECT_AUTO: go, rust, cpp and mojo
                    must take the GPU library with no library named; rows <language>-<vendor>; on AMD the row
                    bound-hip, the device memory a linked program holds) and THE FAST CHECKS (tools/ops/check_tiers.py
                    THE FAST CHECKS: the few native checks that cover the code only a `fast` build compiles, their
                    programs taken by build-linux from the set the release run of the same program inputs packed, run on
                    this GPU beside the candidate's fast library; the table verdicts-<target>_fast.tsv, which counts only
                    when this freeze's gate wrote or carried it: fast_owed). THE FAST ROWS ARE KEPT PER CHECK (lane w506,
                    tools/release_fast_rows.py): every gate job's rows are kept, green job or red, and the next gate of
                    this version starts its fast part from them when the fast and CPU library bytes, the runner and the
                    GPU model are the same; the job then carries each row that PASSED at its own unchanged key
                    ("reused: N") and runs the rest (one red check of 31: one check runs). No kept rows:
                    CAPI_FAST_CARRY=0, every fast check runs. The columns that run get THE COLUMN
                    RECORDS IN R2 (--records-r2 FILE): a fresh box takes the units an earlier box of this version
                    recorded instead of rerunning every lane, and a green column puts its record for the next.
                    Submitted, then read on a rerun. Each part's verdict is its own line of the gate's summary
                    (`verdict <part>: ...`), so a part that was green is carried by its key and a rerun runs only the
                    parts that are not
  gate-amd          the AMD droplet (tools/do_amd_steward.sh up by the orchestrator): the same for gfx942 (hip); the
                    kept fast rows are staged on the droplet as the fast part's starting table (stage_amd_fast_seed)
  admit             THE RELEASE'S ONE VERIFICATION: first THE GATED BYTES (gated_problems): every Linux wheel the gates
                    ran (stage-linux) is the candidate's, by sha256, and each gate's record names those staged inputs;
                    a gated wheel whose sha256 is not the candidate's REFUSES the admission. Then the core verify
                    evidence of every column (cpu from build-linux's
                    box, metal from smoke-macos, cuda and ptx from gate-nvidia, hip from gate-amd) admitted by
                    tools/ops/core_verify_admit.py (format mojolearn.core-verify-admit.v1), then THE LEDGER over those
                    records (tools/release_core_columns.py: a row per column and one for the admission, ledger.json);
                    a column carried from an earlier freeze of this version (THE CARRY) is admitted like one run now:
                    AGENTS.md "every check runs once per content". publish and record read the same ledger.
                    The admitted columns join the evidence table as its `verify <column>` rows (verdict_table.py
                    add-columns)
  publish           --publish testpypi|pypi: THE RELEASE GATE again, now over every device column (cpu, metal, cuda,
                    ptx, hip) and every install row, the MATLAB toolbox's included (.github/workflows/matlab-toolbox.yml
                    run on the gate-inputs tag, its result written by `verdict_table.py install --unit mltbx`:
                    docs/release/MATLAB.md). Seal release-candidate-<version>-<commit12> with the same assets, the
                    verdicts and the toolbox. Dispatch release-provenance.yml with that immutable tag
                    and the SHA256SUMS digest (core first, then the vendors, then mojolearn; the Trusted Publisher
                    environments pypi[-core|-nvidia|-amd] and testpypi[...]), then watched
  published         --publish pypi: .github/workflows/published-check.yml (one CPU job on a free GitHub runner:
                    every file downloaded by its platform tag, sha256 equal; pip install mojolearn==<version>; import;
                    python -m mojolearn verify --quick)
  crates            --publish pypi --crates, with a credential cargo finds itself (all, or nothing is done):
                    the Rust crates on crates.io from a clean worktree of the frozen commit: `cargo publish -p
                    mojolearn-sys`, the sparse index read until it lists that version, then `cargo publish -p mojolearn`
                    (docs/release/RUST.md). --no-verify: the same crates were packed and verified at the frozen commit by
                    the rust install check (`cargo publish --dry-run --workspace`), whose row the publish gate required.
                    A crates.io version is PERMANENT (it cannot be overwritten or deleted, only yanked), so it comes
                    after the PyPI publication and its check; the first publish reserves the names mojolearn and
                    mojolearn-sys (first come). Never for a measurement build
  record            --publish pypi: THE RELEASE EVIDENCE SET (tools/release_evidence_set.py) at
                    bench/results/release_evidence/: every column's core verify evidence document, the admission, the
                    ledger (which must still pass over those very files), the references' summary, the audit, the
                    sums, the steps and the manifest (every wheel and item by sha256); committed with
                    docs/tests/latest/ (the evidence table of the frozen commit and its logs: written after the freeze, so never
                    in the frozen commit), pushed to the freeze branch, tagged v<version> and go/mojolearn/v<version>
                    (the Go module's tag, pushed with it: docs/release/GO.md); then MAIN IS MOVED, fast-forward only, to
                    that evidence commit (move_main, lane w505: the one place this tool moves main; a refused
                    fast-forward leaves the step owed and names the branch to merge by hand, never a force push)
  (by hand)         the channels no step publishes: docs/release/REHEARSAL.md's channel table (Homebrew tap, Julia
                    General, R-universe, CRAN, File Exchange, ...)

CHANGED ONLY (lane changed-only, 2026-12-10; AGENTS.md part 4 "A release rebuilds and re-records only the families
that changed": the default; a full record is `--record-all`). Every column (cpu on the CPU box, metal on this Mac, cuda
and ptx on the NVIDIA pod, hip on the AMD droplet) is tools/ops/core_verify_column.sh with priors: the machine's own
records of that column and the last recorded release's (bench/results/release_evidence/core-verify/<column>.record.json.gz,
committed by the record step). tools/release_changed.py decides each verify unit: it is taken from a prior only when
the keys the build wrote beside the library are bound to the bytes under test, its library bytes are the prior's (a
single library: the whole library's) and its key is the prior's or, the key moved, the front's bytes are the prior's
too (2026-12-16: the built bytes decide; "the same bytes" is the raw sha256 or the built-bytes digest of
tools/ops/built_bytes.py, which two builds of one code in two job worktrees share), under the same harness and form,
from a passed whole record of this version and mode; every other unit runs. The Linux build itself copies every front
and unit an earlier job on the box built with the same store key instead of compiling it, and audits the copies again
(tools/ops/capi_release_build_job.sh BUILT LIBRARIES REUSED ACROSS JOBS). The keys travel to the gates in the
candidate's keys bundle (release_core_columns.KEYS_BUNDLE). The admission (admit) still compares every lane of every
column, taken and new together. Each column's record (records/<column>.record.json.gz) goes into the evidence set for the next release.
ACROSS A RELEASE (lane reuse-probe, 2026-12-11): every library is the SPLIT form (Linux: tools/ops/capi_release_build_job.sh,
CAPI_FORM=split; Apple: apple-release-build.yml), whose units do not compile the version (it is in the front only), and
the CPU column runs THE VERSION PROBE (core_verify_column.sh --version-probe: the units again with only the version
word changed); its fact, which lanes' digests cover the version, travels in the CPU column's record, and a unit is
taken from the previous release's record only when that fact holds every lane of it version-free on the same bytes
(tools/release_changed.py THE VERSION PROBE; the GPU columns read the CPU column's fact by the unit's source key, in
`identical` only). A unit with no fact, or any lane that moved or could not be compared, is recorded.

THE CARRY: EACH STEP KEYED ON WHAT IT CONSUMES (lane w501, 2026-12-18; AGENTS.md "Every check runs once per content").
The 0.9.1 release froze five times in a day, three times for a check program, tooling or a description text, and every
freeze reran both GPU gates whole: --refreeze dropped every record, and the gates' column priors are kept on the box,
which is new each wave. Now a green part of a freeze is kept in the release's state (state["carry"], per version: never
across versions; never written for a red part) under the CONTENT KEY of what it consumed, and a later freeze of the
same version takes it when its key is equal, keeping its evidence document as this freeze's. `--redo <step>` and
`--record-all` take nothing. `--plan` prints, for the current freeze, what is carried and from which freeze, and what
will run and why (carry_plan).

    step / part            consumes (its key)                                      carried when
    freeze-commit          the release run's rows (tools/ops/verdict_table.py)     its own rule: a row whose key is
                                                                                   unchanged is carried by the table
    build-linux            the commit's library sources                           never by this tool: the box job
                                                                                   copies every unit it built before
                                                                                   from its store and verifies the CPU
                                                                                   column with priors (CHANGED ONLY)
    stage-linux            build-linux's Linux files                              never (seconds; the sha256 kept)
    column cuda, ptx, hip  column_key: the column's library set in the Linux      the key equals an earlier green
                           wheels (its front, its units, every other file of      freeze's, the kept evidence is still
                           mojolearn/lib/ of every wheel by wheel: the runtime,   its bytes, it ran on the vendor's
                           the owned math, the selector; sha256 each), its rows   GATE_GPU model with no owed lane:
                           of columns.json and units.json, the verify harness     no box column runs; the document is
                           (release_changed harness_digest) and COLUMN_RUNNER     that freeze's. A job of this freeze
                           (the column job, the column script, the merge, the     on another GPU or driver refuses it
                           catalog and its model, the verify index and
                           references, python_capi whole) of the frozen tree,
                           the version, the column word (its target)
    gate smoke (vendor)    smoke_key: the staged wheels (sha256 of SHA256SUMS),   as a column
                           the libraries it verifies and must choose,
                           SMOKE_RUNNER, the version
    gate linked rows       verdict_table.py install_key (the language's files     verdict_table.install_gate takes a
                           and program, the install script, the wheels) and       row of an earlier commit when its key
                           INSTALL_CARRY_ALSO (the toolchain, the archive's       and every INSTALL_CARRY_ALSO file are
                           sources, the selector, the gate job)                   this commit's, and THE CARRY recorded
                                                                                   its gate job on the GATE_GPU model
                                                                                   (linked_carry); never bound-hip
    gate fast checks       fast_key: the fast library set (as a column) and        the key is equal, every row passed,
                           FAST_RUNNER; then verdict_table.carry_fast_table:      and (lane w505) every PROGRAM KEY is
                           each program's key fields (fast_check_sets.py, the     the kept table's (one key definition:
                           release build's <target>/logs/set-key.json) and the    the set store's) and no FAST_TOOLS
                           FAST_TOOLS by git; without program keys, every file    file moved (restore_fast); else the
                           a fast check reads (git)                               fast part runs, PER CHECK: the rows
                                                                                   an earlier gate kept over the same
                                                                                   library bytes are its start, each
                                                                                   carried at its own key (lane w506)
    a whole gate           every part above                                       every part carried AND every carried
                                                                                   part ran on ONE GPU model and driver
                                                                                   (carried_gpus, lane w505): NO box job
                                                                                   is submitted, the driver is stated;
                                                                                   parts of two drivers: every part runs
    column metal           column_key of the Metal library set in the macOS       as the GPU columns (no GPU model:
                           wheel                                                  this Mac)
    smoke-macos wheel      macos_smoke_key: the macOS wheel, the modes,            the key is equal
                           MAC_SMOKE_RUNNER
    brew row               the frozen commit (verdict_table.py THE BREW ROW)      never (run on this Mac each freeze)
    audit, candidate,      the wheels, the gate inputs                            never (seconds, or a GitHub release
    admit, publish, ...                                                           that must be of this commit)

A carried part's kept files (carry/) are re-hashed when taken and again at admit and publish (carried_problems); this
freeze's state["carried"] names, for each, its freeze, box tag, GPU, key and the kept files' sha256, and the record
step writes that into the evidence set's manifest (its tools.carried) beside the evidence documents themselves. Only a
real run puts a part in THE CARRY (a carried part is never put again, so every pointer resolves to a run); a part that
runs red, or a column with an owed lane, drops a green entry of the same key. The gates download stage-linux's files
with their sums pinned (CAPI_SUMS_SHA256, CAPI_NATIVE_SUMS_SHA256, CAPI_FAST_SUMS_SHA256), the job names the inputs it
ran, and nothing of a job whose inputs are not the staged ones is kept.

THE FROZEN TREE AND THE FREEZE BRANCH (lane w501; 2026-12-18: build-linux's read failed "the checkout is at X, not the
frozen Y" because a tooling commit landed on the branch while the box job ran, and the verify-smoke dispatch failed
"No ref found for: HEAD" from a detached checkout). freeze-commit pushes release/<version>-frozen-<sha10> at the frozen
commit; every later step works in THE FROZEN TREE, a clean worktree of exactly that commit which this tool creates
under the release's directory and reuses (moved to the new commit by a --refreeze): the evidence table
(docs/tests/latest/, seeded from the checkout's, which freeze-commit just wrote), the laptop's scripts (the macOS pack,
the native archive, the Apple column, the brew row, the audit) and every check of "the checkout is at the frozen commit"
read that tree, so a commit on the release checkout's branch changes nothing of a running release. Workflows are
dispatched on the freeze branch; the record step commits the evidence on it, pushes it there and fast-forwards main to
it (move_main). The Apple build is the one other checkout of the commit (lane w505): tools/ops/apple_release_build.sh
builds in its own long-lived worktree (~/mojolearn-wt/apple-release, with the pixi environment the build needs), which
it moves with a forced checkout; the frozen tree holds the freeze's evidence table, which that checkout would wipe, so
the two are never one. The box tools (cpu_central, nvidia_central, do_amd_steward, box_persist) are given the commit and
run from the release checkout, as before. (audit w501a) The tree lives under ~/mojolearn-evidence/release/<version>/
(never /private/tmp), with the release's state beside it, not in it. Moved by a --refreeze, it is cleaned of whatever
the old freeze left (git clean, its own .pixi aside) and keeps the old freeze's install rows, which verdict_table judges
by key. No laptop step runs pixi in it: the one compile (native_archive.py mojo) is given the checkout's pinned Mojo by
name when the tree's pixi.toml and pixi.lock are the checkout's (mojo_compiler), else the tree's own environment.

PARALLEL PLAN (the order the steps now run, lane w505):
    freeze (preflight, [fast-pass on both GPUs], the release run)
      -> [build-linux on the CPU box | build-macos: the Apple build in the background on this Mac]
      -> stage-linux -> [gate-nvidia | gate-amd]   (the Apple build still running: three machines at once)
      -> audit -> candidate -> [toolbox on GitHub's runners | smoke-macos on this Mac]
      -> admit -> publish -> published -> crates -> record (main moves here) -> the channels by hand.
build-linux (the CPU box), build-macos + audit + smoke-macos (this Mac), the toolbox (GitHub) and the two gates (their
boxes) are independent once their inputs exist: the gates need only stage-linux, so one run submits build-linux, then
(on its rerun, green) both gate jobs and the Apple build, and goes on while they work; a run never waits on a box job, a
workflow or the Apple build (a rerun reads each). The library digests of the carry keys are read in a thread pool, one
wheel a thread; the preflight one step a thread. Inside each job the units are spread over the box's cores (the job
scripts' headers); the Apple build is serial by the laptop's one-compiler rule (its header).
"""

import argparse
import concurrent.futures
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
EVIDENCE = Path(os.environ.get("MOJOLEARN_EVIDENCE_ROOT", str(Path.home() / "mojolearn-evidence")))
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+((a|b|rc)\d+)?$")
REPO = os.environ.get("MOJOLEARN_REPO", "mojolearn/mojolearn")
GATE_LANE = "release-gate"
# THE ONE VERIFICATION's comparison: lane verify-in-core's tool (WIRING, old-python-release RESULT): it takes the core
# verify reports of the columns and exits 0 when every identical lane has one digest across them
ADMIT_TOOL = ROOT / "tools" / "ops" / "core_verify_admit.py"
sys.path.insert(0, str(ROOT / "tools"))
import release_core_columns as CC  # noqa: E402  (the columns, the ledger over the new records, the box job)
import release_changed as CHANGED  # noqa: E402  (THE ONE DECISION of which verify units changed; the column records)
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import capi_wheel as CW  # noqa: E402  (the shipped library names: a column's front, its units, the shared libraries)
import check_tiers as CT  # noqa: E402  (the adapters)
import check_versions as CV  # noqa: E402  (the version in Cargo's form: the crates step)
import security_inbox  # noqa: E402
import release_sbom  # noqa: E402
import verdict_table as VT  # noqa: E402  (THE RELEASE GATE: the evidence table of exactly the commit; docs/tests/latest/)
import release_fast_rows as FR  # noqa: E402  (lane w506: a gate's fast rows kept per check; tools/ is on sys.path)
import release_status as STATUS  # noqa: E402  (lane w506: --status, the cost lines of --plan, the kinds; it only reads)
COLUMN_JOB = "tools/release_core_columns.py"
#: (lane w501) the gate job alone: submitted when every column of the vendor is carried and some other part runs
GATE_JOB = "tools/ops/capi_gpu_gate_job.sh"
# the columns of the release's verification: column word -> (where its report comes from, its core library)
COLUMNS = {
    "cpu": ("build-linux", "mojolearn_core"),
    "metal": ("smoke-macos", "mojolearn_core_metal_identical"),
    "cuda": ("gate-nvidia", "mojolearn_core_sm_89_identical"),
    "ptx": ("gate-nvidia", "mojolearn_core_sm_80_identical"),
    "hip": ("gate-amd", "mojolearn_core_gfx942_identical"),
}
GATE_COLUMNS = {
    # (NVIDIA's one fast library is sm_80's, on the L40S too: tools/ops/capi_wheel.py MODES_OF; the gate runs the fast
    # checks beside the one *_fast name here, tools/ops/capi_gpu_gate_job.sh)
    "nvidia": ("mojolearn_core_sm_89_identical", "mojolearn_core_sm_80_identical", "mojolearn_core_sm_80_fast"),
    "amd": ("mojolearn_core_gfx942_identical", "mojolearn_core_gfx942_fast"),
}
#: the linked languages' install checks on a GPU gate (tools/ops/capi_gpu_gate_job.sh CAPI_INSTALL_LINKED): the
#: directory of their results under the job's, and the languages whose rows (<language>-<vendor>) the gate step wants
LINKED_DIR = "install-linked"
LINKED_LANGUAGES = VT.LINKED_LANGUAGES
#: a gate's vendor -> the vendor word of its linked rows (tools/ops/verdict_table.py THE LINKED ROWS)
LINKED_WORD = {step[len("gate-"):]: word for word, step in VT.LINKED_VENDORS.items()}
#: the directory of the fast checks' results under a gate job's (tools/ops/capi_gpu_gate_job.sh CAPI_FAST_CHECKS)
#: and of their programs under the release build's (capi_release_build_job.sh CAPI_FAST_CHECKS), with the digests' file
FAST_DIR = "fast-checks"
FAST_SUMS = "FAST-SHA256SUMS"
#: (lane w507) the directory of THE DEVICE COLUMN'S CHECKS under a gate job's (tools/ops/capi_gpu_gate_job.sh
#: CAPI_DEVICE_CHECKS) and under smoke-macos's (the Metal column, on this Mac)
DEVICE_DIR = "device-checks"
#: the job directories under a gate's results that hold a SUMMARY.md of their own (never the gate's)
PART_DIRS = (LINKED_DIR, FAST_DIR, DEVICE_DIR)
#: (lane w501) the gates come right after stage-linux, before the Mac steps: one run submits both box jobs and goes on to
#: the Mac work while the boxes run (they need only the Linux packages); the candidate still seals every wheel, the
#: formula and the MATLAB input before admit and publish.
#: (lane w505) fast-pass (optional, --fast-pass) comes before freeze-commit: the fast checks run on the GPUs at the
#: commit about to be frozen, so a fast failure stops the freeze, not a gate. build-macos starts the Apple build in the
#: background (tools/ops/apple_release_build.sh) right after the CPU box's job is submitted and is read on a rerun: it
#: needs only the frozen commit, and the AMD gate's submit holds its run to the job's end, so the Apple build starts
#: before it (it then overlaps build-linux and both gates). candidate needs only the audit, so it comes before
#: smoke-macos, and toolbox (the MATLAB workflow on the candidate's tag, on GitHub's runners) is dispatched before this
#: Mac's Apple column runs: the two overlap
STEPS = ("freeze-version", "freeze-changelog", "fast-pass", "freeze-commit", "build-linux", "build-macos", "stage-linux",
         "gate-nvidia", "gate-amd", "audit", "candidate", "toolbox", "smoke-macos", "admit", "publish", "published",
         "crates", "record")
#: the steps that run before a commit is frozen (no frozen tree; a failure stops the run)
PRE_FREEZE = ("freeze-version", "freeze-changelog", "fast-pass", "freeze-commit")
#: the state of ONE freeze (with "commit" and "steps"): set aside by a --refreeze (refreeze), never carried as such
#: ("carried": the parts this freeze took from THE CARRY, with where they came from: admit re-hashes them, record
#: writes them into the evidence set's manifest; "fast_tables": the sha256 of each fast table this freeze's gate wrote
#: or carried, the only tables the gate counts: lane w505)
PER_FREEZE = ("commit", "gate_assets", "linux_assets", "linux_sums_sha256", "manifest_sha256", "keys_bundle_sha256",
              "native_sha256", "macos_libs", "tree_commit", "carried", "fast_tables", "fast_programs")
#: (audit w501a) THE GPU MODEL a gate part is carried for: a part that ran on another model is never carried (the
#: held NVIDIA pod is an L40S, the AMD droplet an MI300X: AGENTS.md "Boxes"). The model and the driver a carried part
#: ran on (the gate job's box.txt) are kept with it; a job of a later freeze on another model or driver refuses it
GATE_GPU = {"nvidia": "L40S", "amd": "MI300X"}
#: (audit w501a) WHAT A COLUMN'S RUN READS beside its libraries, hashed whole (every file, not only .py) into its key:
#: the box's column job and the unpack (release_core_columns.py), the column script, the merge, the catalog model and
#: its file, the probe, the slow-lane report, the cores helper, the changed-only decision, the Metal lock, the verify
#: index and references the units are listed and compared from, and the adapter the runner is (python_capi, its model
#: files included: release_changed.harness_digest hashes its .py files only)
COLUMN_RUNNER = ("tools/release_core_columns.py", "tools/release_changed.py", "tools/ops/core_verify_column.sh",
                 "tools/ops/core_verify_merge.py", "tools/ops/core_verify_catalog.py", "tools/ops/core_verify_probe.py",
                 "tools/ops/verify_fixture_cost.py", "tools/ops/box_cores_lib.sh", "tools/mac_slot.py",
                 "src/core/verify_table.mojo", "src/core/verify_references.json", "src/core/verify_references/",
                 "src/transformer/model_catalog.json", "python_capi/mojolearn_capi/")
#: what a GPU gate's installed smoke runs beside the wheels (the gate job, the smoke itself, the unpack)
SMOKE_RUNNER = ("tools/ops/capi_gpu_gate_job.sh", "tools/ops/capi_wheel.py", "tools/release_core_columns.py")
#: what the macOS wheel's smoke runs beside the wheel
MAC_SMOKE_RUNNER = ("tools/ops/capi_wheel.py",)
#: what the fast checks' run on a gate reads beside the fast library and the programs (the programs are rebuilt at every
#: commit, so a carried fast table also needs every source a fast check program reads unchanged since it ran:
#: verdict_table.carry_fast_table decides that from git)
FAST_RUNNER = ("tools/ops/capi_gpu_gate_job.sh", "tools/ops/native_checks_gpu_job.sh", "tools/ops/check_tiers.py",
               "tools/ops/verdict_table.py", "tools/ops/native_checks_report.py", "tools/release_core_columns.py")
#: (lane w505) THE FAST PASS's tool (tools/ops/fast_pass.sh, lane w503) and the release build's record of each fast
#: target's program keys (tools/ops/capi_release_build_job.sh: fast-checks/<target>/logs/set-key.json)|host>.json)
FAST_PASS_TOOL = "tools/ops/fast_pass.sh"
#: (lane w505) THE MATLAB TOOLBOX (.github/workflows/matlab-toolbox.yml; docs/release/MATLAB.md): dispatched by the
#: toolbox step on the candidate's gate-inputs tag with a run-name token, its result artifact written as the mltbx row
TOOLBOX_WORKFLOW = "matlab-toolbox.yml"
#: (audit w505a) how many times the toolbox step reruns a macOS job no hosted runner took before it FAILS (a Linux-only
#: toolbox is then the orchestrator's word: --toolbox-linux-only)
TOOLBOX_RERUNS = 3
#: (lane w505) THE APPLE BUILD (tools/ops/apple_release_build.sh <commit> <out>, lane w504): started by build-macos in the
#: background; its out directory holds status, builds.txt and macos-libs.txt
APPLE_BUILD = "tools/ops/apple_release_build.sh"


def files_map(root, paths):
    """{path: sha256} of the files files_digest hashes ("-" for a missing one): what a carried part keeps of its runner,
    so a later freeze can name the file that moved (inputs_changed; lane w506)."""
    root = Path(root)
    files = set()
    for p in paths:
        if p.endswith("/"):
            files.update(f for f in (root / p).rglob("*") if f.is_file() and "__pycache__" not in f.parts
                         and f.suffix != ".pyc")
        else:
            files.add(root / p)
    return {f.relative_to(root).as_posix(): (sha256(f) if f.is_file() else "-") for f in sorted(files)}


def inputs_changed(then, now_inputs):
    """": <what moved>" between the inputs a carried part ran over (THEN) and this freeze's (NOW_INPUTS), "" when either
    is not known: the library files whose bytes differ (shipped bytes, by file), the runner files, the verify harness,
    the wheels' manifests, the version. The exact reason a result is not reused (lane w506)."""
    if not isinstance(then, dict) or not isinstance(now_inputs, dict):
        return ""
    said = []
    for field, word in (("libraries", "library files"), ("runner_files", "runner files")):
        a, b = then.get(field) or {}, now_inputs.get(field) or {}
        moved = sorted(n for n in set(a) | set(b) if a.get(n) != b.get(n))
        if moved:
            said.append("%d %s (%s%s)" % (len(moved), word, ", ".join(moved[:4]), ", ..." if len(moved) > 4 else ""))
    for field, word in (("harness", "the verify harness"), ("manifests", "the wheels' columns.json or units.json rows"),
                        ("version", "the version")):
        if then.get(field) != now_inputs.get(field):
            said.append(word)
    return ": " + "; ".join(said) if said else ""


def files_digest(root, paths):
    """sha256 over PATHS of the tree ROOT (a path ending in / is every file under it, __pycache__ and .pyc aside): each
    file's path and sha256 in path order, a missing one as "-". What a carry key holds of the scripts and data a part
    runs with (audit w501a)."""
    root = Path(root)
    files = set()
    for p in paths:
        if p.endswith("/"):
            files.update(f for f in (root / p).rglob("*") if f.is_file() and "__pycache__" not in f.parts
                         and f.suffix != ".pyc")
        else:
            files.add(root / p)
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + (sha256(f).encode() if f.is_file() else b"-")
                 + b"\n")
    return h.hexdigest()
#: the parts of a GPU gate whose verdict lines (`verdict <part>: ...`) tools/ops/capi_gpu_gate_job.sh writes
GATE_PARTS = ("downloads", "smoke", "linked", "fast", "devices")
VERDICT_RE = re.compile(r"^verdict (%s): (.*)$" % "|".join(GATE_PARTS), re.M)
#: the Rust crates (rust/), in publication order: mojolearn requires exactly its release's mojolearn-sys
CRATES = ("mojolearn-sys", "mojolearn")
#: crates.io's sparse index (https://doc.rust-lang.org/cargo/reference/registry-index.html): one file per crate, one JSON
#: line per version; read after mojolearn-sys is published until its version is there
CRATES_INDEX = "https://index.crates.io"
#: what a step's record keeps across reruns (go: the box job, its R2 tag, and build-linux's verify-smoke run-name token,
#: which the audit step's gate reads: lane w483, it was dropped when build-linux was marked done). The release run's job
#: lives in state["release_tier"] (its commit, job, tag, fetched run), outside every step's record
KEPT = ("job", "tag", "verify_smoke",
        # (lane w501) a gate's submitted record: the staged Linux inputs it ran (admit compares them with the
        # candidate's), the carry keys of the parts it was asked to run, and which parts those are
        "inputs", "keys", "parts",
        # (lane w505) the toolbox step's run-name token (matlab-toolbox.yml `token`: its dispatch finds its own run),
        # the Apple build's commit (build-macos started tools/ops/apple_release_build.sh for it), the fast pass's jobs
        "token", "apple_commit", "jobs",
        # (audit w505a) how many times the toolbox step reran a macOS job no hosted runner took
        "reruns")
#: the evidence table's repository copy (tools/ops/verdict_table.py LATEST): written after the freeze, committed by record
LATEST_DIR = str(VT.LATEST)


class Owed(Exception):
    """The step cannot finish yet for a stated reason (a job running, a box or an input missing): not a failure."""


class Failed(Exception):
    """The step failed. KIND (lane w506; tools/release_status.py KINDS): what failed, so the next action is clear:
    `product` (what ships misbehaves: a verify column, an installed smoke, an install row), `test` (a check is red:
    read its first line to see whether the check or the code is wrong), `compilation`, `infrastructure` (a machine, a
    network or GitHub did not do its part: the inputs are unchanged, so `--retry <step>` runs it again and nothing is
    re-frozen), `dependency` (a tool this machine lacks). Left empty, tools/release_status.py reads it from the words."""

    def __init__(self, message, kind=""):
        super().__init__(message)
        self.kind = kind


def kind_of_gate(words):
    """The KIND of a red GPU gate job from its result line (tools/ops/capi_gpu_gate_job.sh names the red part first)."""
    words = words or ""
    if "the downloads" in words or not words:
        return "infrastructure"
    if "has no venv module" in words:
        return "dependency"
    if "the fast checks" in words:
        return "test"
    return "product"


def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def asset_hashes(paths):
    # sha256 reads at most 1 MiB per worker, regardless of archive size.
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(paths), os.cpu_count() or 1)) as pool:
        return dict(zip(paths, pool.map(sha256, paths)))


#: the Go module (go/mojolearn/go.mod: module github.com/mojolearn/mojolearn/go/mojolearn) is the repository's
#: subdirectory go/mojolearn
GO_MODULE_DIR = "go/mojolearn"


def go_module_tag(version):
    """THE GO MODULE's tag of a release version (docs/release/GO.md): GO_MODULE_DIR/v<semver>, the form the go command
    reads for a module in a subdirectory. 0.9.1 -> go/mojolearn/v0.9.1; a candidate 0.9.2rc1 -> go/mojolearn/v0.9.2-rc.1
    (dotted, so rc.10 sorts after rc.2; `go get` takes it only when it is named). No alpha or beta form: no version names
    a maturity stage (AGENTS.md part 7; tools/ops/check_versions.py cargo_version refuses them the same way).
    Below v2 the module path needs no /vN suffix; a v2 release would need module
    github.com/mojolearn/mojolearn/go/mojolearn/v2."""
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:(rc)(\d+))?$", version)
    if not m:
        raise Failed("%s is not a release version the Go module can carry (X.Y.Z or X.Y.ZrcN)" % version)
    major = int(m.group(1))
    if major >= 2:
        raise Failed("version %s needs the Go module path github.com/mojolearn/mojolearn/go/mojolearn/v%d (go.mod), "
                     "which is not set" % (version, major))
    pre = "-%s.%s" % (m.group(4), int(m.group(5))) if m.group(4) else ""
    return "%s/v%d.%d.%d%s" % (GO_MODULE_DIR, major, int(m.group(2)), int(m.group(3)), pre)


def git(*args, check=True):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=check).stdout.strip()


def run(cmd, log, env=None, check=True, cwd=None):
    """Run `cmd` with its whole output in `log`; raise Failed naming the log's last lines when it fails."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as fh:
        p = subprocess.run([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, env=env,
                           cwd=str(cwd or ROOT))
    if check and p.returncode != 0:
        tail = log.read_text(errors="replace").splitlines()[-5:]
        raise Failed("%s failed (rc %d, %s): %s" % (Path(str(cmd[1] if cmd[0] in ("bash", PY) else cmd[0])).name,
                                                   p.returncode, log, " | ".join(tail)))
    return p.returncode


PERSIST_HOME = Path(os.environ.get("MOJOLEARN_PERSIST_HOME", str(EVIDENCE / "box-persist")))


def tag_of_job(job_id, lane):
    """The R2 tag of a persisted box job: the newest persist directory whose job.txt names `<id>\\t<lane>\\t`
    (tools/box_persist_lib.sh bp_note_job), as tools/cpu_central.sh check finds it."""
    hits = [p for p in PERSIST_HOME.glob("*/job.txt")
            if ("%s\t%s\t" % (job_id, lane)) in p.read_text(errors="replace")]
    return max(hits, key=lambda p: p.stat().st_mtime).parent.name if hits else None


def newest_tag(prefix):
    """The newest persist tag minted with `prefix` (tools/box_persist.py new-tag <prefix>)."""
    hits = [p for p in PERSIST_HOME.glob(prefix + "*") if p.is_dir()]
    return max(hits, key=lambda p: p.stat().st_mtime).name if hits else None


def version_file():
    """The file the version is written in: capi/VERSION.txt, one line, the one tools/ops/gen_member_schema.py reads. (The
    fallback to the old package's bindings/mojolearn/_version.py went with bindings/: lane leftovers-tools,
    2026-12-09.)"""
    return ROOT / "src" / "capi" / "VERSION.txt"


def read_versions():
    src = version_file().read_text().strip()
    manifest = json.loads((ROOT / "src" / "capi" / "mojolearn_api.json").read_text()).get("package_version")
    consts = (ROOT / "python_capi" / "mojolearn_capi" / "_generated_constants.py").read_text()
    found = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", consts, re.M)
    return {"source": src, "manifest": manifest, "adapter": found.group(1) if found else None}



def cargo_credential_source():
    """Where `cargo publish` will find the crates.io credential, as words for a message, or None when cargo has no
    place to look. Cargo's own order: CARGO_REGISTRY_TOKEN in the environment; a credential provider named in cargo's
    configuration (`[registry] global-credential-providers`, for example cargo:macos-keychain, or
    CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS); credentials.toml in cargo's home (what `cargo login` writes under
    cargo:token). The token itself is never read here: a provider that holds none, or an expired token, is cargo's
    own refusal at the publish, which the step reports."""
    if os.environ.get("CARGO_REGISTRY_TOKEN"):
        return "CARGO_REGISTRY_TOKEN in the environment"
    home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    providers = os.environ.get("CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS", "").split()
    where = "CARGO_REGISTRY_GLOBAL_CREDENTIAL_PROVIDERS"
    if not providers:
        for name in ("config.toml", "config"):
            f = home / name
            if not f.is_file():
                continue
            try:
                import tomllib
                listed = tomllib.loads(f.read_text()).get("registry", {}).get("global-credential-providers", [])
            except (ValueError, OSError, ImportError):
                listed = []
            if isinstance(listed, list) and listed:
                providers, where = [str(x) for x in listed], str(f)
                break
    other = [x for x in providers if x != "cargo:token"]
    if other:
        return "cargo's credential provider %s (%s)" % (", ".join(other), where)
    for name in ("credentials.toml", "credentials"):
        if (home / name).is_file():
            return "cargo's %s" % (home / name)
    return None

class Release:
    def __init__(self, args):
        self.args = args
        self.version = args.version
        self.dir = EVIDENCE / "release" / self.version
        self.state_path = self.dir / "capi-state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {"steps": {}}
        self.orch = dict(os.environ, MOJOLEARN_ORCHESTRATOR="1")

    # ---- state
    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1, sort_keys=True) + "\n")
        tmp.replace(self.state_path)

    def done(self, step):
        return (self.state["steps"].get(step) or {}).get("status") == "done"

    def mark(self, step, status, line, **extra):
        # (lane w506) `began`: when this step first started in this freeze, kept while it is owed or failed, so the
        # status can say how long it has taken; a step that ends green adds its duration to the record --plan's cost
        # lines read (tools/release_status.py note_timing: <evidence>/release/timings.tsv)
        prev = self.state["steps"].get(step) or {}
        began = prev.get("began") if prev.get("status") in ("owed", "failed") else None
        self.state["steps"][step] = dict(extra, status=status, line=line, at=now(), began=began or now())
        self.save()
        if status == "done":
            STATUS.note_timing(EVIDENCE, self.version, self.commit, step, self.state["steps"][step])

    @property
    def commit(self):
        return self.state.get("commit")

    @property
    def rel(self):
        return self.dir / (self.commit or "unfrozen")[:12]

    def dist(self, platform):
        return self.rel / "dist" / platform

    def wheels(self):
        return sorted(self.rel.glob("dist/*/*.whl"))

    # ---- THE FROZEN TREE AND THE FREEZE BRANCH (lane w501; the module note)
    #: a measurement build (Candidate) works in the checkout; a release in its frozen tree
    uses_tree = True

    @property
    def freeze_branch(self):
        """The branch freeze-commit pushes at the frozen commit: the ref every workflow of this freeze is dispatched on
        (never the checkout's HEAD, which a detached checkout does not have) and the record step's evidence goes to."""
        return "release/%s-frozen-%s" % (self.version, (self.commit or "")[:10])

    @property
    def tree_path(self):
        """Where THE FROZEN TREE lives: one per version, moved from freeze to freeze (its .pixi stays with it)."""
        return self.dir / "frozen-tree"

    @property
    def repo(self):
        """The checkout every step after freeze-commit reads and writes: THE FROZEN TREE once ensure_tree made it for
        this commit, else the release checkout (ROOT: the freeze itself, a measurement build, a step called alone)."""
        if self.state.get("tree_commit") and self.state.get("tree_commit") == self.commit:
            return self.tree_path
        return ROOT

    def repo_git(self, *args, check=True):
        """git in self.repo (the plain git() when that is the release checkout)."""
        repo = self.repo
        kw = {} if check else {"check": False}
        return git(*args, **kw) if repo == ROOT else git("-C", str(repo), *args, **kw)

    @staticmethod
    def tree_changes(tree):
        """The tracked changes of TREE outside the evidence table (written after the freeze, by design)."""
        out = git("-C", str(tree), "status", "--porcelain", "--untracked-files=no", check=False)
        return [ln for ln in out.splitlines() if ln.strip()
                and not ln.split(None, 1)[-1].startswith(LATEST_DIR + "/")]

    def ensure_tree(self):
        """THE FROZEN TREE of this freeze: a clean worktree of exactly self.commit at tree_path, made by this tool and
        reused. A tree at another commit (a --refreeze) is moved to this one (`checkout --force --detach`: it holds
        nothing but the evidence table of the old freeze, which is of that commit only); a missing or broken one is made
        again. When it is made or moved, its evidence table is seeded from the release checkout's (freeze-commit wrote
        the release run's table there, for exactly this commit). FAILS when the tree is not exactly the commit after
        that. Returns the tree."""
        try:
            return self._ensure_tree()
        except subprocess.CalledProcessError as e:
            raise Failed("the frozen tree %s could not be made at %s: %s" % (
                self.tree_path, (self.commit or "?")[:12], ((e.stderr or "") if isinstance(e.stderr, str)
                                                            else "").strip()[-300:] or e))

    def _ensure_tree(self):
        tree = self.tree_path
        want = git("rev-parse", self.commit + "^{commit}")
        head = git("-C", str(tree), "rev-parse", "HEAD", check=False) if (tree / ".git").exists() else ""
        if head and head != want and self.state.get("tree_commit") == want and self.evidence_on(tree, want, head):
            # (audit w505a) THIS freeze's tree with the record step's evidence commit on it (a record step retried after
            # its commit: a refused push or a refused fast-forward of main). It was taken for another freeze's tree and
            # moved back with `checkout --force` and `git clean`, which reset the evidence table to the frozen commit's
            # and reseeded it from the release checkout: the retry then committed a table without the admitted columns,
            # the fast tables and the linked rows. Kept as it is
            changes = self.tree_changes(tree)
            if changes:
                raise Failed("the frozen tree %s holds the evidence commit %s with changes (%s)" % (
                    tree, head[:12], ", ".join(changes[:4])))
            return tree
        if head == want and self.state.get("tree_commit") == want:
            changes = self.tree_changes(tree)
            if not changes:
                return tree
            # this freeze's tree with a stray change outside the evidence table: those files restored from the commit
            # (the table, written by this freeze's steps, is kept)
            git("-C", str(tree), "checkout", "-q", want, "--", *[ln.split(None, 1)[-1] for ln in changes])
        else:
            kept = None
            if head and (tree / ".git").exists():
                # (audit w501a) THE INSTALL ROWS of the old freeze (the GPU gates' linked rows among them) are kept
                # beside the new freeze's table: verdict_table.install_gate takes a row executed at another commit only
                # when its key and every file it ran over are this commit's, else it is stale and the part runs
                kept = self.dir / "frozen-tree-install-rows"
                if kept.exists():
                    shutil.rmtree(kept)
                for rel in (VT.INSTALL_TABLE, VT.INSTALL_LOGS.rstrip("/")):
                    src = tree / LATEST_DIR / rel
                    if src.is_file():
                        kept.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, kept / rel)
                    elif src.is_dir():
                        shutil.copytree(src, kept / rel)
                # another freeze's tree (a --refreeze): moved; it holds nothing of this commit. (audit w501a) Every
                # untracked or ignored file the old freeze's steps left goes too (a stray build output is never read by
                # this freeze's steps), the tree's own pixi environment aside
                git("-C", str(tree), "checkout", "-q", "--force", "--detach", want)
                git("-C", str(tree), "clean", "-q", "-ffdx", "-e", ".pixi")
            else:
                if tree.exists():
                    shutil.rmtree(tree, ignore_errors=True)
                # (a registration whose directory is gone makes `worktree add` refuse the path: pruned first)
                git("worktree", "prune", check=False)
                tree.parent.mkdir(parents=True, exist_ok=True)
                git("worktree", "add", "--detach", str(tree), want)
            # the evidence table of this freeze: the one freeze-commit wrote in the release checkout
            seeded = tree / LATEST_DIR
            source = ROOT / LATEST_DIR
            if source.is_dir():
                if seeded.exists():
                    shutil.rmtree(seeded)
                shutil.copytree(source, seeded)
            if kept is not None and (kept / VT.INSTALL_TABLE).is_file():
                # (the old freeze's rows are of this version and newer than the checkout's committed table, which is the
                # last release's: they replace it, logs with them; each row is judged by its key, never taken as such)
                seeded.mkdir(parents=True, exist_ok=True)
                shutil.copy2(kept / VT.INSTALL_TABLE, seeded / VT.INSTALL_TABLE)
                logs = seeded / VT.INSTALL_LOGS.rstrip("/")
                if logs.exists():
                    shutil.rmtree(logs)
                if (kept / VT.INSTALL_LOGS.rstrip("/")).is_dir():
                    shutil.copytree(kept / VT.INSTALL_LOGS.rstrip("/"), logs)
        head = git("-C", str(tree), "rev-parse", "HEAD", check=False)
        changes = self.tree_changes(tree)
        if head != want or changes:
            raise Failed("the frozen tree %s is at %s%s, not exactly the frozen commit %s" % (
                tree, head[:12] or "nothing", " with changes (%s)" % ", ".join(changes[:4]) if changes else "",
                want[:12]))
        self.state["tree_commit"] = want
        self.save()
        return tree

    @staticmethod
    def evidence_on(tree, want, head):
        """(audit w505a) True when HEAD of TREE is the record step's evidence on the frozen commit WANT: WANT is its
        ancestor and every file that differs between them is under the evidence table (docs/tests/latest/) or the
        release evidence set (tools/release_evidence_set.py EVIDENCE_DIR)."""
        import release_evidence_set as ES
        if subprocess.run(["git", "-C", str(tree), "merge-base", "--is-ancestor", want, head],
                          capture_output=True).returncode != 0:
            return False
        changed = git("-C", str(tree), "diff", "--name-only", want, head, check=False).splitlines()
        allowed = (LATEST_DIR.rstrip("/") + "/", str(ES.EVIDENCE_DIR).rstrip("/") + "/")
        return bool(changed) and all(p.startswith(allowed) for p in changed)

    def mojo_compiler(self):
        """THE PINNED MOJO of the frozen tree's one laptop compile (native_archive.py mojo, build-macos), as its --mojo
        arguments. (audit w501a: the lane linked the tree's .pixi to the checkout's, and `pixi run --manifest-path
        <tree>/pixi.toml` through that link could rewrite the checkout's environment's records, or make a second
        multi-GB environment when it judged the link unsatisfied.) When the tree's pixi.toml and pixi.lock are the
        checkout's, the compiler is the checkout's environment, named explicitly: a script in the release's directory
        that runs `pixi run --frozen --manifest-path <checkout>/pixi.toml mojo`; otherwise [] and native_archive.py uses
        the tree's own (pixi makes it once, at its first use, and it stays with the tree across freezes: `git clean`
        spares .pixi). Every other laptop step runs this tool's Python (PY) and the checkout's runtime libraries."""
        tree = self.repo
        same = tree == ROOT or all((ROOT / f).is_file() and (tree / f).is_file()
                                   and (ROOT / f).read_bytes() == (tree / f).read_bytes()
                                   for f in ("pixi.toml", "pixi.lock"))
        if not same:
            return []
        wrapper = self.dir / "mojo-of-the-checkout.sh"
        wrapper.parent.mkdir(parents=True, exist_ok=True)
        wrapper.write_text("#!/bin/sh\n# tools/release_capi.py mojo_compiler: the release checkout's pinned Mojo\n"
                           "exec pixi run --frozen --manifest-path '%s' mojo \"$@\"\n" % (ROOT / "pixi.toml"))
        wrapper.chmod(0o755)
        return ["--mojo", str(wrapper)]

    def push_freeze_branch(self, head):
        """THE FREEZE BRANCH: release/<version>-frozen-<sha10> pushed at HEAD (a branch of that name at another commit
        cannot exist: the name holds the sha). FAILS naming git's words when the push is refused."""
        branch = "release/%s-frozen-%s" % (self.version, head[:10])
        try:
            git("push", "-q", "origin", "%s:refs/heads/%s" % (head, branch))
        except subprocess.CalledProcessError as e:
            raise Failed("the freeze branch %s was not pushed: %s" % (branch, (e.stderr or "").strip()[-300:]))
        return branch

    def refreeze(self):
        """--refreeze: the state of the old freeze (PER_FREEZE, every step's record) is set aside under "freezes" (its
        commit, when, each step's status and line) and dropped; what is kept is per version and keyed by content: THE
        CARRY, the release run's record (by commit), the TestPyPI record (by manifest), the crates and tags records."""
        old = self.state.get("commit")
        if old:
            self.state.setdefault("freezes", []).append(dict(
                commit=old, at=now(), steps={s: {k: st[k] for k in ("status", "line", "tag", "inputs") if k in st}
                                             for s, st in (self.state.get("steps") or {}).items()}))
        for k in PER_FREEZE:
            self.state.pop(k, None)
        self.state["steps"] = {}

    # ---- THE CARRY (lane w501; the module note): a green part of a freeze, kept under the content key it consumed
    @property
    def redo_steps(self):
        return set(s for s in (getattr(getattr(self, "args", None), "redo", "") or "").split(",") if s)

    def carried(self, name, key, step):
        """(entry, why): the carried green part NAME of an earlier freeze of this version whose key is KEY, or (None,
        why it runs). Nothing is carried for a step given to --redo, under --record-all, with no key, or when the kept
        evidence document is gone."""
        if step in self.redo_steps:
            return None, "--redo %s" % step
        if self.record_all:
            return None, "--record-all"
        if not key:
            return None, "its inputs are not there yet"
        entry = (self.state.get("carry") or {}).get(name)
        if not entry:
            return None, "no green %s in a freeze of %s yet" % (name, self.version)
        if entry.get("version") != self.version:
            return None, "the green %s is of %s, not %s" % (name, entry.get("version"), self.version)
        if entry.get("key") != key:
            return None, "its inputs changed since the green run at %s%s" % (
                str(entry.get("commit"))[:12], inputs_changed(entry.get("inputs"), self.__dict__.get("_key_inputs", {}).get(key)))
        # (audit w501a) the kept evidence is still the bytes that were kept: a pointer to a deleted or edited file is
        # refused (the part runs)
        for f in ("report", "record", "table"):
            if entry.get(f) and (not Path(entry[f]).exists() or self.kept_sha(entry[f]) != entry.get(f + "_sha256")):
                return None, "the kept evidence of %s is gone or changed (%s)" % (name, entry[f])
        if name.startswith("column:") and not entry.get("report"):
            return None, "the green %s kept no evidence document" % name
        # (audit w501a) a gate part is carried only for the vendor's gate GPU model: one that ran on another is not
        vendor = self.gate_vendor(name)
        if vendor and GATE_GPU[vendor] not in (entry.get("gpu") or ""):
            return None, "the green %s ran on %s, not the %s gate's %s" % (
                name, (entry.get("gpu") or "an unrecorded GPU")[:60], vendor, GATE_GPU[vendor])
        return entry, "carried from the freeze at %s (%s)" % (str(entry.get("commit"))[:12], entry.get("tag") or "-")

    @staticmethod
    def gate_vendor(name):
        """The GPU gate a carried part NAME belongs to (column:cuda -> nvidia, smoke:amd, fast:nvidia), None else."""
        kind, _, what = name.partition(":")
        if kind == "column":
            src = COLUMNS.get(what, ("", ""))[0]
            return src[len("gate-"):] if src.startswith("gate-") else None
        return what if kind in ("smoke", "fast", "linked", "fastrows") and what in GATE_GPU else None

    @staticmethod
    def kept_sha(path):
        """sha256 of a kept file, or of a kept directory (every file's path and sha256 in path order)."""
        path = Path(path)
        if path.is_dir():
            return files_digest(path, [p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()])
        return sha256(path) if path.is_file() else ""

    def carry_put(self, name, key, report=None, record=None, table=None, **info):
        """Keep a GREEN part (never called for a red one) under its KEY: its evidence document and column record (a fast
        part: its table directory) copied to the release's carry/ directory with their sha256 (a later freeze keeps them
        as its own; carried and admit re-hash them), with the commit, the box tag and the GPU it ran on."""
        if not key:
            return
        if name.startswith("column:") and key not in self.__dict__.get("_key_inputs", {}):
            try:
                self.column_key(name.split(":", 1)[1])   # (computed in this run too: what the key is made of is kept)
            except (Failed, OSError, ValueError, KeyError, zipfile.BadZipFile):
                pass
        entry = dict(info, key=key, version=self.version, commit=self.commit, at=now())
        # (lane w506) what the key was made of, when this run computed it (library_set_key): for the next freeze's reason
        if self.__dict__.get("_key_inputs", {}).get(key):
            entry["inputs"] = self.__dict__["_key_inputs"][key]
        keep = self.dir / "carry"
        for field, path in (("report", report), ("record", record), ("table", table)):
            if path and Path(path).exists():
                keep.mkdir(parents=True, exist_ok=True)
                dst = keep / ("%s-%s%s" % (name.replace(":", "-"), key[:16], "".join(Path(path).suffixes)
                                           if Path(path).is_file() else ""))
                if dst.is_dir():
                    shutil.rmtree(dst)
                (shutil.copytree if Path(path).is_dir() else shutil.copy2)(path, dst)
                entry[field] = str(dst)
                entry[field + "_sha256"] = self.kept_sha(dst)
        self.state.setdefault("carry", {})[name] = entry
        self.save()

    def carry_drop(self, name, key):
        """(audit w501a) A part that ran RED under KEY: a green entry of the same key is dropped, so a later freeze
        runs it again (never a green of the same inputs carried past a red)."""
        entry = (self.state.get("carry") or {}).get(name)
        if key and entry and entry.get("key") == key:
            del self.state["carry"][name]
            self.save()

    def library_files(self, platform):
        """{library file: sha256} of every library the PLATFORM's wheels of this freeze ship (mojolearn/lib/): the
        sha256 of the bytes, and for a packed set's archive its members' (columns.json "packs", which the audit and
        every unpack check against the bytes). Read in a thread pool, one wheel a thread; kept for this run."""
        return self._library_scan(platform)[0]

    def library_meta(self, platform):
        """(columns.json "columns" rows, units.json "units" rows) of the PLATFORM's wheels of this freeze."""
        return self._library_scan(platform)[1]

    def _library_scan(self, platform):
        """(files, (column rows, unit rows)): library_files' map, where a front or a unit is named by its file name and
        every other file of mojolearn/lib/ by "<wheel>/<file>" (audit w501a: two wheels may each ship a runtime library
        of one name; by file name alone the second hid the first), and the two manifests' rows."""
        cache = self.__dict__.setdefault("_library_files", {})
        wheels = sorted(self.dist(platform).glob("*.whl"))
        stamp = tuple((str(w), w.stat().st_size, w.stat().st_mtime_ns) for w in wheels)
        if cache.get(platform, (None,))[0] == stamp:
            return cache[platform][1], cache[platform][2]

        def one(wheel):
            found, packs, columns, units = {}, {}, [], []
            with zipfile.ZipFile(wheel) as z:
                names = [n for n in z.namelist() if n.startswith("mojolearn/lib/") and not n.endswith("/")]
                for n in names:
                    if Path(n).name == "columns.json":
                        doc = json.loads(z.read(n))
                        packs.update({p.get("archive"): p for p in doc.get("packs") or []})
                        columns += [c for c in doc.get("columns") or [] if isinstance(c, dict)]
                    elif Path(n).name == CW.UNITS_FILE:
                        units += [u for u in json.loads(z.read(n)).get("units") or [] if isinstance(u, dict)]
                for n in names:
                    base = Path(n).name
                    if base in ("columns.json", CW.UNITS_FILE):
                        continue
                    if CW.PS.ARCHIVE_RE.match(base):
                        found[base] = ("pack", base)
                        continue
                    h = hashlib.sha256()
                    with z.open(n) as fh:
                        for block in iter(lambda: fh.read(1 << 22), b""):
                            h.update(block)
                    name = base if (CW.LIB_RE.match(base) or CW.UNIT_RE.match(base)) else "%s/%s" % (wheel.name, base)
                    found[name] = h.hexdigest()
            return found, packs, columns, units
        files, packs, columns, units = {}, {}, [], []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(wheels), os.cpu_count() or 1))) as pool:
            for found, p, c, u in pool.map(one, wheels):
                files.update(found)
                packs.update(p)
                columns += c
                units += u
        for base, value in list(files.items()):
            if isinstance(value, tuple):
                del files[base]
                row = packs.get(base)
                if row is None:
                    raise Failed("%s ships the packed set %s with no row in columns.json" % (platform, base))
                for m in row.get("members") or []:
                    files[m["file"]] = m["sha256"]
        cache[platform] = (stamp, files, (columns, units))
        return files, (columns, units)

    def library_set_key(self, platform, library, runner, **more):
        """THE CONTENT KEY of a part that runs the core library LIBRARY of PLATFORM's wheels: sha256 over the version,
        the library set it loads (its front, its units, every other file of mojolearn/lib/ in every wheel of the
        platform: the runtime, the owned math, the selector; sha256 each), its rows of columns.json and units.json
        (audit w501a: what the manifests say of those files, which unit serves what, is read at run time), the verify
        harness (release_changed.harness_digest) and every file of RUNNER (files_digest) in the frozen tree, and MORE.
        "" when LIBRARY's front is not in this freeze's wheels."""
        files = self.library_files(platform)
        front = next((f for f in files if CW.LIB_RE.match(f) and f.rsplit(".", 1)[0] == "lib" + library), None)
        if front is None:
            return ""
        suffix = front[len("libmojolearn_core"):]
        mine = {f: h for f, h in files.items()
                if f == front or (CW.UNIT_RE.match(f) and CW.UNIT_RE.match(f).group(2) == suffix)
                or "/" in f}
        columns, units = self.library_meta(platform)
        rows = dict(columns=sorted((c for c in columns if c.get("library") == library or c.get("file") == front),
                                   key=lambda c: json.dumps(c, sort_keys=True)),
                    units=sorted((u for u in units if u.get("file") in mine or front in (u.get("front"), )
                                  or library in (u.get("front"), u.get("library"))),
                                 key=lambda u: json.dumps(u, sort_keys=True)))
        doc = dict(more, version=self.version, library=library, libraries=mine, manifests=rows,
                   harness=CHANGED.harness_digest(self.repo), runner=files_digest(self.repo, runner))
        key = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
        # (lane w506) WHAT THE KEY WAS MADE OF, kept with a carried part so a later freeze can say exactly which input
        # moved (inputs_changed): each library file's sha256, each runner file's, the harness and the manifests' digest
        self.__dict__.setdefault("_key_inputs", {})[key] = dict(
            libraries=dict(mine), runner_files=files_map(self.repo, runner), harness=doc["harness"],
            manifests=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(), version=self.version)
        return key

    def column_key(self, column):
        """THE COLUMN'S CONTENT KEY (library_set_key): the column's library set, its manifests' rows, the harness and
        COLUMN_RUNNER, the version and the column word (its target). "" when its front is not in this freeze's
        wheels."""
        return self.library_set_key("macos" if column == "metal" else "linux", COLUMNS[column][1], COLUMN_RUNNER,
                                    column=column)

    def smoke_key(self, vendor):
        """THE INSTALLED SMOKE'S KEY of VENDOR's gate (audit w501a; was the Linux wheels' SHA256SUMS alone): the staged
        wheels (the sha256 of their SHA256SUMS: every wheel byte, the adapter's Python included), the libraries it
        verifies and imports and the one it must choose (GATE_COLUMNS, CAPI_EXPECT_AUTO), and SMOKE_RUNNER. "" before
        stage-linux."""
        sums = self.state.get("linux_sums_sha256") or ""
        if not sums:
            return ""
        doc = dict(version=self.version, vendor=vendor, wheels=sums, columns=GATE_COLUMNS[vendor],
                   expect_auto=GATE_COLUMNS[vendor][0], verify="quick", runner=files_digest(self.repo, SMOKE_RUNNER))
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()

    def macos_smoke_key(self):
        """THE macOS WHEEL SMOKE'S KEY (audit w501a): the wheel (the sha256 of dist/macos/SHA256SUMS), the modes it
        imports, MAC_SMOKE_RUNNER. "" before build-macos."""
        sums = self.macos_artifacts()
        if not sums:
            return ""
        doc = dict(version=self.version, wheels=sums, modes=self.args.modes or "identical,fast",
                   runner=files_digest(self.repo, MAC_SMOKE_RUNNER))
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()

    def fast_key(self, vendor):
        """THE FAST CHECKS' KEY of VENDOR's gate (audit w501a): the fast library set (library_set_key of the vendor's one
        *_fast library) and FAST_RUNNER. The programs are rebuilt at every commit, so a fast table carried under this
        key is still refused unless no source a fast check reads moved since it ran (verdict_table.carry_fast_table)."""
        return self.library_set_key("linux", GATE_COLUMNS[vendor][-1], FAST_RUNNER, vendor=vendor, part="fast")

    # ---- freeze
    def step_freeze_version(self):
        # the Go module's tag (made by record, after publication) is refused here, before anything, when the version
        # cannot be one (a v2 needs a new module path)
        go_module_tag(self.version)
        v = read_versions()
        logs = self.dir / "logs"
        # every other place that states the version (each adapter's generated constants, the Rust / Julia / R / C++
        # package manifests): tools/ops/check_versions.py (lane leftovers-tools audit, 2026-12-09)
        if v == {"source": self.version, "manifest": self.version, "adapter": self.version} and \
                run([PY, "tools/ops/check_versions.py"], logs / "check_versions.log", check=False) == 0:
            return "every version source says %s" % self.version
        if self.commit:
            raise Failed("frozen at %s but the versions say %s (%s; --refreeze after fixing)" % (
                self.commit[:12], v, logs / "check_versions.log"))
        vf = version_file()
        vf.write_text(self.version + "\n")
        run([PY, "tools/ops/gen_member_schema.py"], logs / "gen_member_schema.log")
        run([PY, "tools/ops/gen_adapters.py", "--lang", "all"], logs / "gen_adapters.log")
        run([PY, "tools/ops/check_versions.py", "--write"], logs / "check_versions.log")
        v = read_versions()
        if set(v.values()) != {self.version}:
            raise Failed("after the generators the versions say %s" % v)
        return "version %s written (%s), every adapter regenerated, the package manifests set" % (
            self.version, vf.relative_to(ROOT))

    def step_freeze_changelog(self):
        text = (ROOT / "CHANGELOG.md").read_text() if (ROOT / "CHANGELOG.md").is_file() else ""
        if not re.search(r"^## %s\b" % re.escape(self.version), text, re.M):
            raise Failed("CHANGELOG.md has no `## %s` entry: the prose is the releaser's" % self.version)
        return "CHANGELOG.md has ## %s" % self.version

    def step_freeze_commit(self):
        if self.commit and not self.args.refreeze:
            return "frozen at %s" % self.commit
        head = self.commit_version()
        # (lane w505) THE FAST PASS, when asked, is green for exactly this commit before it is frozen
        if self.fast_pass_asked:
            got = (self.state.get("fast_pass") or {})
            if got.get("commit") != head or got.get("status") != "green":
                raise Owed("the fast pass of %s is not green yet (the fast-pass step; it was asked with --fast-pass)"
                           % head[:12])
        # THE RELEASE GATE: nothing is frozen without the release run's green record for exactly this commit
        line = self.release_tier(head, ("cpu",))
        # THE FREEZE BRANCH (lane w501): the ref this freeze's workflows are dispatched on and its evidence goes to
        branch = self.push_freeze_branch(head)
        self.state["commit"] = head
        self.save()
        return "frozen at %s (branch %s); %s" % (head, branch, line)

    def commit_version(self):
        """The commit to freeze: the version files freeze-version wrote, committed when they changed, and HEAD pushed to
        its branch (the integration branch: AGENTS.md "Main moves only to a commit whose CPU run is green"; a freeze
        needs the commit on a pushed branch, never on main). FAILS on any other change in the tree or a HEAD on no
        pushed branch. Returns HEAD. (lane w505: shared by fast-pass and freeze-commit, which freeze the same commit.)"""
        # (lane w11-release-gate) the release run's repository copy is written after the freeze and committed by the
        # record step: it is neither a change that stops the freeze nor part of the frozen commit
        # (git() strips its output, so the first line has lost its leading status blank: take the path as the text
        # after the status word, never by column)
        dirty = [line for line in git("status", "--porcelain", "--untracked-files=no").splitlines()
                 if not line.split(None, 1)[-1].startswith(LATEST_DIR + "/")]
        if dirty:
            changed = [line.split(None, 1)[-1] for line in dirty]
            allowed = {str(version_file().relative_to(ROOT)), "src/capi/mojolearn_api.json"}
            if any(not (c in allowed or c.startswith(("python_capi/", "r/", "julia/", "rust/", "go/", "cpp/",
                                                       "matlab/", "lean/", "src/mojo_api/", "src/core/", "src/capi/")))
                   for c in changed):
                raise Failed("the tree has changes the freeze did not make: %s" % ", ".join(changed[:8]))
            git("add", "-u", "--", ".", ":(exclude)%s" % LATEST_DIR)
            git("commit", "-q", "-m", "Release %s: version" % self.version)
        git("push", "-q", "origin", "HEAD")
        head = git("rev-parse", "HEAD")
        if not git("branch", "-r", "--contains", head):
            raise Failed("HEAD %s is not on any pushed branch" % head[:12])
        return head

    # ---- THE FAST PASS (lane w505; lane w503's tools/ops/fast_pass.sh): optional, before the freeze
    @property
    def fast_pass_asked(self):
        """--fast-pass: the fast checks run on the NVIDIA pod and the AMD droplet that are up, at the commit about to be
        frozen, before it is frozen. Never a rental: tools/ops/fast_pass.sh dies when a box is not up."""
        return bool(getattr(self.args, "fast_pass", False))

    def step_fast_pass(self):
        """THE PRE-FREEZE GPU FAST PASS (tools/ops/fast_pass.sh; 0.9.1 found three fast-check bugs at three gate rounds,
        each after a freeze). Only with --fast-pass (the orchestrator brings the NVIDIA pod and the AMD droplet up
        first; this step rents nothing). The commit is the one freeze-commit will freeze (commit_version); its CPU job
        is THE RELEASE RUN itself, submitted with --fast-pass (release_tier): it compiles the fast programs and packs the
        CPU box's library bytes per target, so no second CPU run is made. When it is green: `fast_pass.sh submit` for
        both vendors (NVIDIA queued, AMD held to its end by do_amd_steward.sh run), recorded; a rerun reads each
        (`fast_pass.sh read`), and the step is green only when every row of both is green. (lane w506) Its rows
        never count at a gate, neither as the gate's own table (fast_owed) nor as rows to carry: the pass runs beside the
        check job's library directory, never the bytes a wheel ships. It finds a failure before the freeze. A red pass FAILS the step and the freeze waits for a fix."""
        if not self.fast_pass_asked:
            return "skipped (no --fast-pass: the gates run the fast checks)"
        if self.commit and not getattr(self.args, "refreeze", False):
            return "frozen at %s: the pass is before a freeze" % self.commit[:12]
        head = self.commit_version()
        # (audit w505a) --redo fast-pass submits the pass again (a red read of the same jobs was read red for ever, and
        # the step's record, which --redo drops, never held the jobs: state["fast_pass"] does); once per run
        if "fast-pass" in self.redo_steps and not getattr(self, "_fast_pass_redone", False):
            self.state.pop("fast_pass", None)
            self.save()
            self._fast_pass_redone = True
        got = self.state.get("fast_pass") or {}
        if got.get("commit") == head and got.get("status") == "green":
            return got.get("line") or "green at %s" % head[:12]
        # its CPU job: the release run of HEAD, with --fast-pass (green before any GPU is asked)
        self.release_tier(head, ("cpu",))
        st = self.state.get("release_tier") or {}
        if st.get("commit") != head or not st.get("tag"):
            raise Failed("the release run of %s has no R2 tag for the pass to fetch (%s)" % (head[:12], st))
        logs = self.dir / "logs"
        if got.get("commit") != head or not got.get("jobs"):
            jobs = {}
            for vendor in GATE_COLUMNS:
                log = logs / ("fast-pass-%s-submit.log" % vendor)
                rc = run(["bash", FAST_PASS_TOOL, "submit", vendor, head, "--cpu-tag", st["tag"]], log, env=self.orch,
                         check=False)
                text = log.read_text(errors="replace") if log.is_file() else ""
                last = (text.strip().splitlines() or [""])[-1].strip()
                if rc != 0 or not re.fullmatch(r"[A-Za-z0-9._:-]+", last):
                    raise Failed("the fast pass on %s was not submitted (rc %d, %s): %s" % (
                        vendor, rc, log, " | ".join(text.strip().splitlines()[-3:])))
                jobs[vendor] = last
            self.state["fast_pass"] = dict(commit=head, cpu_tag=st["tag"], jobs=jobs, status="owed", at=now())
            self.save()
            raise Owed("the fast pass of %s submitted (%s); rerun to read it" % (
                head[:12], ", ".join("%s %s" % kv for kv in sorted(jobs.items()))))
        lines, owed = [], []
        for vendor, job in sorted(got["jobs"].items()):
            log = logs / ("fast-pass-%s-read.log" % vendor)
            rc = run(["bash", FAST_PASS_TOOL, "read", vendor, job], log, env=self.orch, check=False)
            text = log.read_text(errors="replace") if log.is_file() else ""
            if rc != 0 and re.search(r"no SUMMARY\.md yet|could not fetch", text):
                owed.append("%s %s" % (vendor, job))
                continue
            summary = re.search(r"^fast_pass: %s \S+_fast: (.*)$" % vendor, text, re.M)
            said = summary.group(1) if summary else ""
            # green: the read exited 0 (its rows written: every one green) and its SUMMARY line names no failed or
            # missing check (native_checks_report.py summary: `checks: N passed: N failed: N missing: N reused: N`)
            clean = bool(re.search(r"\bfailed: 0\b", said)) and bool(re.search(r"\bmissing: 0\b", said))
            if rc != 0 or not clean:
                raise Failed("the fast pass on %s (%s) is red (rc %d, %s): %s" % (
                    vendor, job, rc, log, said or " | ".join(text.strip().splitlines()[-3:])))
            lines.append("%s %s" % (vendor, said))
        if owed:
            raise Owed("the fast pass of %s is still running: %s" % (head[:12], ", ".join(owed)))
        got.update(status="green", line="green at %s: %s" % (head[:12], "; ".join(lines)))
        self.state["fast_pass"] = got
        self.save()
        return got["line"]

    def fast_target(self, vendor):
        """The fast library's target of VENDOR's gate (sm_80, gfx942): fast_column without `_fast`."""
        return self.fast_column(vendor)[:-len("_fast")]

    # (fast_carry_ok, fast_pass_store_keys, store_key_set and store_keys_of went with lane w506: they let a gate carry
    # the rows of the pre-freeze pass when the pass's library STORE KEYS were the release build's. The pass runs beside
    # the check job's library directory, which is never the bytes a wheel ships (not stripped, not packed), so that was
    # a carry on keys alone. A gate now carries only rows that ran beside the shipped bytes: tools/release_fast_rows.py)

    def stage_amd_fast_seed(self, logs, src):
        """THE KEPT FAST ROWS of an earlier gate of this version (tools/release_fast_rows.py seed: the directory SRC,
        holding table/) staged on the droplet for the AMD gate's fast part, as tools/nvidia_central.sh submit stages
        them for NVIDIA (NVC_FAST_SEED). Returns the env word NC_FAST_TABLE_SEED=<dir>, or "" (said in the log) when
        the staging fails: the gate then carries no row and every fast check runs. Never a rental: the ssh target is
        the droplet that is up (do_amd_steward.sh ssh-target)."""
        src = Path(src)
        if not (src / "table" / "verdicts.tsv").is_file():
            return ""
        logs.mkdir(parents=True, exist_ok=True)
        target = subprocess.run(["bash", "tools/do_amd_steward.sh", "ssh-target"], capture_output=True, text=True,
                                cwd=str(ROOT), env=self.orch)
        words = target.stdout.split()
        if target.returncode != 0 or not words:
            (logs / "gate-amd-seed.log").write_text("no ssh target of the droplet: no seed\n")
            return ""
        dest = "/root/release-gate/%s-fast-seed" % self.commit[:12]
        tar = subprocess.Popen(["tar", "-C", str(src), "-czf", "-", "table"], stdout=subprocess.PIPE,
                               env=dict(os.environ, COPYFILE_DISABLE="1"))
        ssh = subprocess.run(["ssh", *words, "rm -rf '%s' && mkdir -p '%s' && tar -C '%s' -xzf -" % (dest, dest, dest)],
                             stdin=tar.stdout, capture_output=True, text=True)
        tar.stdout.close()
        tar.wait()
        if ssh.returncode != 0 or tar.returncode != 0:
            (logs / "gate-amd-seed.log").write_text("the seed was not staged (tar rc %s, ssh rc %s): %s\n" % (
                tar.returncode, ssh.returncode, ssh.stderr[-300:]))
            return ""
        return "NC_FAST_TABLE_SEED=%s/table" % dest

    # ---- THE RELEASE GATE (lane w11-release-gate; AGENTS.md "Test tiers": "Nothing publishes unless all of it is green
    # for the exact sha"). One gate, one record: THE EVIDENCE TABLE of exactly the commit (lane w26-evidence,
    # tools/ops/verdict_table.py release_gate). The release run carries every row proven at an earlier sha with the same
    # key and really runs the rest (its plan, printed first in the job log: rows run, carried, the estimated wall time);
    # its writer refuses a red, missing or stale-key row. It replaced the step native-checks
    # (tools/release_native_checks.py, deleted), which gated only the GitHub runners' native checks.
    def release_tier(self, head, columns):
        """The release run of HEAD, green: the evidence table read by verdict_table.release_gate for exactly HEAD and
        COLUMNS. No table of HEAD: the release run is submitted once (owed); a rerun reads its summary (owed while it
        runs), fetches the run, writes docs/tests/latest/ from it (verdict_table.write_latest) and gates. A red run or a
        table of another sha FAILS naming every missing or failed item. Returns the gate's line."""
        self.release_forms(head)
        ok, problems = VT.release_gate(ROOT, head, columns)
        if ok:
            return "evidence of %s green (%s/verdicts.tsv: every native check, the C program's replay with every " \
                   "case, the %d languages' forms, verify %s)" % (head[:12], LATEST_DIR, len(CT.FORMS_ADAPTERS),
                                                                  ",".join(columns))
        logs = self.dir / "logs"
        st = self.state.get("release_tier") or {}
        if st.get("commit") != head or not st.get("job"):
            # (lane w505) with --fast-pass the release run is also THE FAST PASS's CPU job: it compiles the fast
            # programs (every release run does) and packs the CPU box's library bytes per fast target beside them
            run(["bash", "tools/cpu_central.sh", "check", head, "release"]
                + (["--fast-pass"] if self.fast_pass_asked else []), logs / "release-tier-submit.log",
                env=self.orch)
            out = (logs / "release-tier-submit.log").read_text(errors="replace")
            job = re.search(r"\b(cpc\d+-\d+)\b", out)
            if not job:
                raise Failed("tools/cpu_central.sh check printed no job id (%s)" % (logs / "release-tier-submit.log"))
            tag = re.search(r"fetch --tag (\S+?)\)?[;\s]", out)
            self.state["release_tier"] = dict(commit=head, job=job.group(1),
                                              tag=tag.group(1) if tag else tag_of_job(job.group(1), "cpuchk"))
            self.save()
            raise Owed("no release run record of %s (%s); the release run is submitted as %s on the CPU box (its plan, "
                       "rows really run and carried with the estimated wall time: tools/cpu_central.sh log %s): rerun "
                       "the release to read it" % (head[:12], problems[0], job.group(1), job.group(1)))
        rc = run(["bash", "tools/cpu_central.sh", "summary", st["job"]], logs / "release-tier-summary.log",
                 env=self.orch, check=False)
        if rc == 2:
            text = (logs / "release-tier-summary.log").read_text(errors="replace")
            raise Owed("the release run %s of %s is still running (%s)" % (
                st["job"], head[:12], (text.strip().splitlines() or ["?"])[-1]))
        if not st.get("run"):
            st["tag"] = st.get("tag") or tag_of_job(st["job"], "cpuchk")
            if not st["tag"]:
                raise Failed("the release run %s has ended but its R2 tag is unknown (%s)" % (
                    st["job"], logs / "release-tier-submit.log"))
            dest = self.dir / "release-run" / head[:12]
            run([PY, "tools/box_persist.py", "fetch", "--tag", st["tag"], "--dest", dest, "--extract"],
                logs / "release-tier-fetch.log")
            ev = VT.find_evidence(dest)
            if ev is None or VT.read_keys(ev / "keys.tsv")[0].get("sha") != head:
                raise Failed("the fetched release run %s holds no evidence table of %s (%s)" % (st["job"], head[:12],
                                                                                                 dest))
            st["run"] = str(ev)
            self.state["release_tier"] = st
            self.save()
        rc, line = VT.write_latest(ROOT, Path(st["run"]))
        if rc != 0:
            raise Failed("the release run %s: %s" % (st["job"], line))
        ok, problems = VT.release_gate(ROOT, head, columns)
        if not ok:
            raise Failed("the release run %s of %s does not pass the gate (%s/verdicts.tsv; %d items): %s" % (
                st["job"], head[:12], LATEST_DIR, len(problems), "; ".join(problems[:15])
                + ("; and %d more" % (len(problems) - 15) if len(problems) > 15 else "")))
        return "release run %s of %s green (%s/verdicts.tsv: every native check, the C program's replay with every " \
               "case, the %d languages' forms, verify %s)" % (st["job"], head[:12], LATEST_DIR,
                                                              len(CT.FORMS_ADAPTERS), ",".join(columns))

    def release_forms(self, head):
        """THE FORMS ROWS of HEAD (tools/ops/verdict_table.py forms_gate). Each language adapter's forms test runs over
        the stub library on this machine, never on the box: when a row is missing, red or stale at HEAD (the freeze's
        version commit can change an adapter's files), tools/ops/adapter_forms.sh runs every language at once into
        build/adapter_forms and verdict_table.write_forms writes docs/tests/latest/verdicts-forms.tsv from it (the CPU
        column's write keeps that file; the record step commits it). A red or skipped language FAILS by name. Then THE
        DELIBERATE-MISTAKE CHECK (tools/ops/stand_in_sabotage.py, about 5 minutes on the laptop: every kind of mistake in
        every language's adapter must turn its forms test red; the tree is restored and compared byte for byte), once per
        freeze (release_sabotage): a mistake not caught FAILS the freeze."""
        logs = self.dir / "logs"
        if not VT.forms_gate(ROOT, head):
            self.release_sabotage(head, logs)
            return
        out = ROOT / VT.FORMS_RUN_DIR
        run(["bash", "tools/ops/adapter_forms.sh"], logs / "release-forms.log",
            env=dict(self.orch, ADAPTER_FORMS_DIR=str(out), ADAPTER_FORMS_SABOTAGE="0"), check=False)
        # (the deliberate-mistake check runs once, below, by release_sabotage, not again inside the forms run)
        rc, line = VT.write_forms(ROOT, out)
        if rc != 0:
            raise Failed("the forms tests of %s (%s): %s" % (head[:12], logs / "release-forms.log", line))
        problems = VT.forms_gate(ROOT, head)
        if problems:
            raise Failed("the forms rows of %s after the forms run: %s" % (head[:12], "; ".join(problems)))
        self.release_sabotage(head, logs)

    def release_sabotage(self, head, logs):
        """THE DELIBERATE-MISTAKE CHECK of HEAD beside the forms (release_forms): rc 0 only when every kind of mistake of
        every language applied and turned that language's forms test red. ONCE PER FREEZE: its result is the forms
        table's `sabotage` rows (tools/ops/stand_in_sabotage.py writes them, verdict_table.write_sabotage), and a freeze
        call that finds every language's row passed, executed at HEAD and at its key now (verdict_table.sabotage_gate)
        executes nothing (before 2026-12-15 every call executed it, about 5 minutes, also each poll while the release
        run was pending on the box). A red row is never taken: the check runs again, whole (no --reuse)."""
        if not VT.sabotage_gate(ROOT, head):
            return
        rc = run(["python3", "tools/ops/stand_in_sabotage.py", "--out", str(ROOT / "build" / "stand_in_sabotage")],
                 logs / "release-sabotage.log", env=dict(self.orch), check=False)
        if rc != 0:
            raise Failed("the deliberate-mistake check of %s (%s): rc %s" % (head[:12], logs / "release-sabotage.log",
                                                                             rc))
        problems = VT.sabotage_gate(ROOT, head)
        if problems:
            raise Failed("the deliberate-mistake rows of %s after the check (%s): %s" % (
                head[:12], logs / "release-sabotage.log", "; ".join(problems)))

    # ---- builds
    def step_build_linux(self):
        st = self.state["steps"].get("build-linux") or {}
        logs = self.rel / "logs"
        dest = self.rel / "linux-build"
        if not st.get("job"):
            cmd = ["bash", "tools/cpu_central.sh", "build", self.commit, "--version", self.version]
            if not isinstance(self, Candidate):
                cmd.append("--full-verify")   # the CPU column of the release's one verification
                cmd.append("--strict")        # lane w19-core: strict verify is the release's word only
                if self.record_all:
                    cmd.append("--record-all")   # every unit of the CPU column runs (no prior record taken)
            if self.args.modes:
                cmd += ["--modes", self.args.modes]
            # THE COLUMN RECORDS IN R2 (lane w504, wired by w505): a release's CPU column takes, beside the box's own
            # records, those an earlier box of this version put; the map is a 0600 file staged beside the job (never a
            # URL in the job's environment) and removed here once the submit returned
            with self.records_map(["cpu"]) as recmap:
                if recmap:
                    cmd += ["--records-r2", str(recmap)]
                run(cmd, logs / "build-linux-submit.log", env=self.orch)
            out = (logs / "build-linux-submit.log").read_text(errors="replace")
            job = re.search(r"\b(cpc\d+-\d+)\b", out)
            if not job:
                raise Failed("tools/cpu_central.sh build printed no job id (%s)" % (logs / "build-linux-submit.log"))
            tag = re.search(r"fetch --tag (\S+?)\)?[;\s]", out)
            tag = tag.group(1) if tag else tag_of_job(job.group(1), "cpuchk")
            self.mark("build-linux", "owed", "submitted", job=job.group(1), tag=tag)
            raise Owed("build submitted as %s on the CPU box; rerun the release to read it" % job.group(1))
        rc = run(["bash", "tools/cpu_central.sh", "summary", st["job"]], logs / "build-linux-summary.log",
                 env=self.orch, check=False)
        text = (logs / "build-linux-summary.log").read_text(errors="replace")
        if rc == 2:
            raise Owed("%s still running (%s)" % (st["job"], (text.strip().splitlines() or ["?"])[-1]))
        if rc != 0:
            raise Failed("%s red: %s" % (st["job"], (text.strip().splitlines() or ["?"])[-1]))
        st["tag"] = st.get("tag") or tag_of_job(st["job"], "cpuchk")
        if not st["tag"]:
            raise Failed("%s is green but its R2 tag is unknown (%s)" % (st["job"], logs / "build-linux-submit.log"))
        run([PY, "tools/box_persist.py", "fetch", "--tag", st["tag"], "--dest", dest, "--extract"],
            logs / "build-linux-fetch.log")
        found = sorted(dest.rglob("SHA256SUMS"))
        if not found:
            raise Failed("the fetched results hold no dist/SHA256SUMS (%s)" % dest)
        out = self.dist("linux")
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        for line in found[0].read_text().splitlines():
            if line.strip():
                h, n = line.split(None, 1)
                src = found[0].parent / n.strip()
                if sha256(src) != h:
                    raise Failed("%s does not match the job's SHA256SUMS" % src)
                shutil.copy2(src, out / src.name)
        shutil.copy2(found[0], out / "SHA256SUMS")
        # THE CPU COLUMN (lane changed-only, 2026-12-10): tools/ops/core_verify_column.sh's merged document of the job's
        # core-verify/cpu/ (was the installed smoke's verify-mojolearn_core.json, every lane every time); a measurement
        # build runs no column
        verify = sorted(dest.rglob("core-verify/cpu/core-verify.json"))
        if verify and not isinstance(self, Candidate):
            self.keep_report("cpu", verify[0])
            self.keep_record("cpu", verify[0].parent / "column.record.json.gz")
            # THE CPU COLUMN'S OWED LANES (sub-lane R3, 2026-12-08): the job passed its full verify with lanes that
            # have no recorded reference yet (exit 5; a DIFFERS, UNSTABLE, REFUSED or crash made it red above). This
            # run is the one that records them: every library compiles the references in, so the frozen source
            # must carry them before any column is admitted (docs/RELEASE_CHECKLIST.md, the CPU column)
            owed = CC.held_lanes(json.loads(verify[0].read_text()))
            if owed:
                report = self.rel / "reports" / "cpu.json"
                raise Owed("the CPU column verified with %d lane(s) that have no recorded reference (%s): record them "
                           "(python3 tools/ops/gen_verify_table.py --record %s), commit src/core/verify_references/, src/core/verify_references.json "
                           "and src/core/verify_table.mojo, then `pixi run release %s --refreeze`" % (
                               len(owed), ", ".join(owed[:5]), report, self.version))
        elif not verify and not isinstance(self, Candidate):
            raise Failed("%s left no CPU column evidence (core-verify/cpu/core-verify.json) under %s" % (st["job"], dest))
        line = "%s green; %d Linux wheels in %s" % (st["job"], len(list(out.glob("*.whl"))), out)
        if isinstance(self, Candidate):
            return line   # a measurement build dispatches no GitHub workflow (the two below are release-only)
        line += "; " + self.release_native(st["job"], dest)
        line += "; " + self.release_fast(st["job"], dest)
        line += "; " + self.release_installs(st["job"], dest)
        return line + "; " + self.dispatch_release_workflows(st)

    def native(self, platform):
        """THE NATIVE ARCHIVES of PLATFORM (docs/release/HOMEBREW.md): the archives tools/ops/native_archive.py archive
        repackaged from this release's wheels, with their NATIVE-SHA256SUMS."""
        return self.rel / "native" / platform

    def take_native(self, sums, platform):
        """Every archive SUMS (a NATIVE-SHA256SUMS) names, checked against its line, copied with SUMS into
        native(PLATFORM), replacing what was there; FAILS on a mismatch or on no core archive. Returns the count."""
        out = self.native(platform)
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        names = []
        for line in Path(sums).read_text().splitlines():
            if line.strip():
                h, n = line.split(None, 1)
                src = Path(sums).parent / n.strip()
                if not src.is_file() or sha256(src) != h:
                    raise Failed("%s does not match its NATIVE-SHA256SUMS (%s)" % (src, sums))
                shutil.copy2(src, out / src.name)
                names.append(src.name)
        if not any(re.match(r"^mojolearn-\d", n) for n in names):
            raise Failed("%s names no core archive (mojolearn-<version>-<tag>.tar.gz)" % sums)
        shutil.copy2(sums, out / "NATIVE-SHA256SUMS")
        return len(names)

    def release_native(self, job, dest):
        """THE LINUX NATIVE ARCHIVES: the release build job wrote them from its green wheels (tools/ops/
        capi_release_build_job.sh native/, tools/ops/native_archive.py archive); here they are fetched with the results
        (DEST/.../native/) and kept in native("linux") for the candidate. Nothing is built or repackaged here."""
        found = sorted(Path(dest).rglob("native/NATIVE-SHA256SUMS"))
        if not found:
            raise Failed("%s left no native archives (native/NATIVE-SHA256SUMS under %s): the release's Linux build "
                         "writes them after the wheels are packed (CAPI_NATIVE)" % (job, dest))
        n = self.take_native(found[0], "linux")
        return "%d Linux native archives in %s" % (n, self.native("linux"))

    def release_fast(self, job, dest):
        """THE FAST CHECKS' PROGRAMS: the release build job compiled them for each GPU gate (tools/ops/
        capi_release_build_job.sh CAPI_FAST_CHECKS, results fast-checks/); here each archive is checked against
        FAST-SHA256SUMS and kept in the release's directory for the candidate, which the gates fetch them from."""
        found = sorted(Path(dest).rglob(FAST_DIR + "/" + FAST_SUMS))
        if not found:
            raise Failed("%s left no fast check programs (%s/%s under %s): the release's Linux build compiles them "
                         "(CAPI_FAST_CHECKS)" % (job, FAST_DIR, FAST_SUMS, dest))
        out = self.rel / FAST_DIR
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        shutil.copy2(found[0], out / FAST_SUMS)
        for line in found[0].read_text().splitlines():
            if line.strip():
                shutil.copy2(found[0].parent / line.split(None, 1)[1].strip(), out)
        # (lane w505) WHAT THE PROGRAMS ARE, per fast target: the programs' key fields (<target>/logs/set-key.json:
        # tools/ops/fast_check_sets.py key_fields, THE PROGRAM KEYS of verdict_table.py carry_fast_table). Kept in the
        # freeze's state; a missing file only turns the whole-table carry it serves off (the fast checks then run, each
        # row carried or not at its own key: tools/release_fast_rows.py)
        programs = {}
        for vendor in GATE_COLUMNS:
            t = self.fast_target(vendor)
            try:
                programs[t] = json.loads((found[0].parent / t / "logs" / "set-key.json").read_text())
            except (OSError, ValueError):
                pass
        self.state["fast_programs"] = programs        # (saved with the step's record: go() marks it)
        return "%d archives of fast check programs in %s (program keys of %s)" % (
            len(self.fast_assets()) - 1, out, ",".join(sorted(programs)) or "none")

    def fast_assets(self):
        """The candidate's archives of THE FAST CHECKS' PROGRAMS, one per target of check_tiers.FAST_TARGETS, each of the
        bytes its FAST-SHA256SUMS line names, and that file. They ship nothing to PyPI."""
        sums = self.rel / FAST_DIR / FAST_SUMS
        if not sums.is_file():
            raise Owed("the fast checks' programs are not made yet (build-linux)")
        listed = {n.strip(): h for h, n in (ln.split(None, 1) for ln in sums.read_text().splitlines() if ln.strip())}
        want = ["fast-checks-%s.tar.gz" % t for t in VT.CT.FAST_TARGETS]
        if sorted(listed) != sorted(want):
            raise Failed("%s names %s, not %s" % (sums, sorted(listed) or "nothing", want))
        for name in want:
            path = sums.parent / name
            if not path.is_file() or sha256(path) != listed[name]:
                raise Failed("%s does not match its %s" % (path, FAST_SUMS))
        return [sums.parent / name for name in want] + [sums]

    def linux_artifacts(self):
        """The sha256 of the release's dist/linux/SHA256SUMS (the Linux wheels build-linux fetched and checked), "" before
        they exist: the artifacts every install row must be of (verdict_table.install_gate)."""
        sums = self.dist("linux") / "SHA256SUMS"
        return sha256(sums) if sums.is_file() else ""

    def native_artifacts(self):
        """The sha256 of the candidate's NATIVE-SHA256SUMS (native_assets wrote it), "" before it exists: the native
        archives the toolbox's install row must be made of (verdict_table.install_gate, THE MLTBX ROW;
        .github/workflows/matlab-toolbox.yml downloads them from the candidate, docs/release/MATLAB.md)."""
        sums = self.rel / "NATIVE-SHA256SUMS"
        return sha256(sums) if sums.is_file() else ""

    def release_installs(self, job, dest):
        """THE INSTALL ROWS of the release (tools/ops/verdict_table.py install_gate; AGENTS.md part 2 "One install check
        per language at the release"). The release's Linux build job ran tools/ops/install_checks.sh ONCE over the wheels
        it packed (tools/ops/capi_release_build_job.sh: every language installed from them into a fresh directory, its
        program run over the real library); its results came back with the fetch (DEST/.../install-checks/). Here they
        become the rows (verdict_table.write_install, at the frozen commit, of these wheels; refused for checks the box
        ran at another commit): a red or missing language FAILS the step by name, with what the job's summary says of
        it. Nothing is executed again here."""
        found = sorted(Path(dest).rglob("install-checks/artifacts.sha256"))
        if not found:
            raise Failed("%s left no install checks (install-checks/ under %s): the release's Linux build runs "
                         "tools/ops/install_checks.sh after the wheels are packed" % (job, dest))
        run_dir = found[0].parent
        want = self.linux_artifacts()
        if VT.install_artifacts(run_dir) != want:
            raise Failed("the install checks of %s installed other wheels (%s) than the release's dist/linux/SHA256SUMS "
                         "(%s)" % (job, VT.install_artifacts(run_dir)[:12] or "none", want[:12]))
        # (lane w501) in THE FROZEN TREE: a commit on the release checkout's branch while the box job ran changes nothing
        if self.repo_git("rev-parse", "HEAD") != self.commit:
            raise Failed("the checkout %s is at %s, not the frozen %s: the install rows are written at the frozen "
                         "commit" % (self.repo, self.repo_git("rev-parse", "HEAD")[:12], self.commit[:12]))
        rc, written = VT.write_install(self.repo, run_dir, job=job)
        if rc != 0:
            summary = run_dir / "SUMMARY.md"
            red = [ln for ln in summary.read_text(errors="replace").splitlines() if ln.startswith("- ") and ": red:" in ln] \
                if summary.is_file() else []
            raise Failed("the install checks of %s (%s): %s%s" % (job, run_dir, written,
                                                                  (" | " + " | ".join(red[:9])) if red else ""))
        problems = VT.install_gate(self.repo, self.commit, want)
        if problems:
            raise Failed("the install rows of %s after the write: %s" % (self.commit[:12], "; ".join(problems)))
        return "every language's install check green (%s/%s)" % (LATEST_DIR, VT.INSTALL_TABLE)

    def dispatch_release_workflows(self, st):
        """THE RELEASE-ONLY GITHUB WORKFLOWS (lane w13-ci, 2026-12-12; before, every measurement build dispatched
        them): .github/workflows/verify-smoke.yml on the frozen commit's built core wheel, given the release sha and
        version (tools/ops/verify_smoke_dispatch.py dispatch(); adapter-tests.yml went 2026-12-14: each language
        adapter's test is its forms test, tools/ops/adapter_forms.sh). Once per green build-linux of the release: the token is kept
        in the step's record (KEPT); a failed dispatch fails the step by name. The audit step stops the release on that
        run (verify_smoke_gate, lane w483; before, it only reported)."""
        if st.get("verify_smoke"):
            return "release workflows dispatched (run-name token %s)" % st["verify_smoke"]
        import verify_smoke_dispatch as VS   # tools/ops is on sys.path (module top)
        # on THE FREEZE BRANCH (lane w501: a detached release checkout has no HEAD ref, "No ref found for: HEAD"),
        # named explicitly; (lane w505, w502's NEED 3) never a detached HEAD: with no frozen commit there is no freeze
        # branch, and a ref that is not the freeze branch (HEAD, empty) is refused before anything is uploaded
        ref = self.freeze_branch if self.commit else ""
        if not self.commit or ref in ("", "HEAD") or not ref.endswith(self.commit[:10]):
            raise Failed("the release workflows are dispatched on the freeze branch release/%s-frozen-<sha10>, never a "
                         "detached HEAD: no frozen commit names one (%r)" % (self.version, ref))
        try:
            token = VS.dispatch(self.dist("linux"), ref=ref, commit=self.commit, release=self.version)
        except SystemExit as e:
            raise Failed("the release workflows of %s %s were not dispatched: %s" % (self.version, self.commit[:12], e))
        st["verify_smoke"] = token
        self.state["steps"]["build-linux"] = st
        self.save()
        return "release workflows dispatched (verify-smoke.yml; run-name token %s)" % token

    def apple_libs(self):
        """THE APPLE LIBRARIES of the frozen commit from tools/ops/apple_release_build.sh (lane w504; wired by w505),
        started IN THE BACKGROUND on this Mac (its own session: the release run goes on to the next steps and a rerun
        reads it) and read from <rel>/apple/status on a later run: `done <commit12> ...` gives the directory its
        macos-libs.txt names; `FAILED ...` FAILS with that line; anything else is OWED while the tool's lock names a live
        process, and FAILS ("stopped without a status") when it does not. The tool builds in ITS OWN worktree
        ($APPLE_RELEASE_TREE, default ~/mojolearn-wt/apple-release: it holds the pixi environment the build compiles
        with, and is moved with a forced checkout), never in THE FROZEN TREE, whose evidence table a forced checkout
        would wipe; the frozen tree compiles nothing but the Mojo API's package. Its unit store is $APPLE_UNIT_STORE
        (default ~/mojolearn-evidence/unit-store-apple: units copied across commits, never pruned). Never an Apple
        machine: the tool refuses to run off macOS, and so does this step. --redo build-macos starts it again."""
        out = self.rel / "apple"
        st = self.state["steps"].get("build-macos") or {}
        status_file = out / "status"
        status = status_file.read_text(errors="replace").strip() if status_file.is_file() else ""
        if st.get("apple_commit") == self.commit:
            if status.startswith("done %s" % self.commit[:12]):
                listed = out / "macos-libs.txt"
                libs = listed.read_text().strip() if listed.is_file() else ""
                if not libs or not Path(libs).is_dir():
                    raise Failed("the Apple build says %r but names no library directory (%s)" % (status[:120], listed))
                return libs
            if status.startswith("FAILED"):
                raise Failed("the Apple build (%s) of %s: %s (%s; --redo build-macos starts it again)" % (
                    APPLE_BUILD, self.commit[:12], status[:300], out / "apple-build.log"))
            # (audit w505a) the tool refused to start because another Apple build held its lock (it exits 3 before it
            # writes any status): that build is not this one, so this one never runs; said, never read as running
            told = (out / "apple-build.log").read_text(errors="replace") if (out / "apple-build.log").is_file() else ""
            held = re.search(r"another Apple build \(pid (\d+)\) holds", told)
            if not status and held:
                raise Failed("the Apple build of %s did not start: another Apple build (pid %s) held the lock; when it "
                             "has ended, --redo build-macos (%s)" % (self.commit[:12], held.group(1),
                                                                     out / "apple-build.log"))
            lock = Path(os.environ.get("APPLE_RELEASE_LOCK",
                                       str(Path.home() / "mojolearn-evidence" / "apple-release-build.lock")))
            try:
                pid = int((lock / "pid").read_text().strip())
                os.kill(pid, 0)
                alive = True
            except (OSError, ValueError):
                alive = False
            if alive:
                raise Owed("the Apple build of %s is running (pid %d): %s" % (self.commit[:12], pid,
                                                                               status[:200] or "starting"))
            raise Failed("the Apple build of %s stopped without a status (%s; its log %s; --redo build-macos)" % (
                self.commit[:12], status[:200] or "none", out / "apple-build.log"))
        if sys.platform != "darwin":
            raise Owed("the Apple libraries are built on the Mac (tools/ops/apple_release_build.sh): run the release "
                       "there, or pass --macos-libs DIR of %s" % self.commit[:12])
        out.mkdir(parents=True, exist_ok=True)
        # (a status of an earlier start is never read as this one's)
        status_file.unlink(missing_ok=True)
        # (audit w505a) APPLE_RELEASE_CHECK=0: the tool's own Mac GPU check is left out in a release; THE ONE METAL
        # VERIFY of a freeze is smoke-macos's (metal_column) over the bytes the macOS wheel ships, which the tool's check
        # of the unstripped bytes could never stand for (the pack strips and re-signs them)
        with open(out / "apple-build.log", "w") as log:
            subprocess.Popen(["bash", APPLE_BUILD, self.commit, str(out)], cwd=str(ROOT), stdout=log,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                             env=dict(os.environ, APPLE_RELEASE_CHECK="0"))
        self.state["steps"]["build-macos"] = dict(st, apple_commit=self.commit)
        self.save()
        raise Owed("the Apple build of %s started in the background (%s; its log %s): rerun the release to read it" % (
            self.commit[:12], APPLE_BUILD, out / "apple-build.log"))

    def step_build_macos(self):
        # --macos-libs DIR (the Apple libraries of the frozen commit, built elsewhere on this Mac) is taken as given;
        # otherwise the Apple build tool is started in the background and read (apple_libs)
        libs = self.args.macos_libs or self.apple_libs()
        out = self.dist("macos")
        if out.exists():
            shutil.rmtree(out)
        # the Apple libraries of the frozen commit: smoke-macos runs the Apple column over these exact files
        libs = str(Path(libs).resolve())   # (absolute: the scripts below run in THE FROZEN TREE, lane w501)
        self.state["macos_libs"] = libs
        self.save()
        runtime = ROOT / ".pixi" / "envs" / "default" / "lib"
        run([PY, "tools/ops/capi_wheel.py", "pack", "--platform", "macos", "--libs", libs, "--out", out,
             "--runtime-dir", runtime, "--version", self.version] + (["--modes", self.args.modes] if self.args.modes else []),
            self.rel / "logs" / "pack-macos.log", cwd=self.repo)
        # THE macOS NATIVE ARCHIVE (docs/release/HOMEBREW.md): the wheel just packed, repackaged (its library files byte
        # for byte, the frozen commit's headers), as the Linux build job does for its wheels
        # (archive itself refuses wheels that do not match out/SHA256SUMS and a set with no core archive)
        native = self.native("macos")
        if native.exists():
            shutil.rmtree(native)
        # the Mojo API's package (native_archive.py mojo: src/mojo_api precompiled by this checkout's pinned toolchain,
        # through pixi), carried by the core archive at lib/mojo/, as the Linux build job does
        mojo = self.rel / "mojo-package" / "macos"
        if mojo.exists():
            shutil.rmtree(mojo)
        run([PY, "tools/ops/native_archive.py", "mojo", "--out", mojo, *self.mojo_compiler()],
            self.rel / "logs" / "mojo-package-macos.log", cwd=self.repo)
        run([PY, "tools/ops/native_archive.py", "archive", "--wheels", out, "--out", native,
             "--mojo-package", mojo / "mojo_api.mojoc"], self.rel / "logs" / "native-macos.log", cwd=self.repo)
        return "%s; macOS native archive in %s" % (", ".join(p.name for p in out.glob("*.whl")), native)

    def step_audit(self):
        wheels = self.wheels()
        platforms = {p.parent.name for p in wheels}
        if platforms != {"linux", "macos"}:
            raise Owed("the wheels of %s are not built yet" % ", ".join(sorted({"linux", "macos"} - platforms)))
        run([PY, "tools/ops/capi_wheel.py", "audit", *wheels, "--version", self.version,
             "--json", self.rel / "audit.json"], self.rel / "logs" / "audit.log", cwd=self.repo)
        return "%d wheels audited; %s" % (len(wheels), self.verify_smoke_gate())

    def smoke_token(self):
        """build-linux's verify-smoke run-name token: its record's `verify_smoke` (KEPT), else the token its done line
        states (a record written before the key was kept)."""
        st = self.state["steps"].get("build-linux") or {}
        if st.get("verify_smoke"):
            return st["verify_smoke"]
        found = re.search(r"run-name token ([0-9a-f]{12})\b", st.get("line") or "")
        return found.group(1) if found else ""

    def verify_smoke_gate(self):
        """THE VERIFY SMOKE STOPS THE RELEASE (lane w483; before, build-linux dispatched verify-smoke.yml and it only
        reported, and a red run was passed over): the ONE run build-linux dispatched for the frozen commit, found by
        its run-name token (tools/ops/verify_smoke_dispatch.py smoke_verdict), must have concluded success. Owed while it
        runs; failed, naming the run's failed steps and the smoke's own, when it is red or missing. Nothing reruns it:
        a fix is a new freeze, whose build-linux dispatches the next run."""
        import verify_smoke_dispatch as VS   # tools/ops is on sys.path (module top)
        token = self.smoke_token()
        if not token:
            raise Owed("build-linux has not dispatched the verify smoke of %s yet" % self.commit[:12])
        try:
            state, line = VS.smoke_verdict(self.version, self.commit, token, REPO)
        except SystemExit as e:
            raise Owed("the verify smoke run (token %s) could not be read: %s" % (token, e))
        if state == "green":
            return "the verify smoke is green: " + line
        if state == "running":
            raise Owed("the verify smoke has not concluded: " + line)
        raise Failed("the verify smoke of %s %s is %s: %s" % (self.version, self.commit[:12], state, line))

    def step_smoke_macos(self):
        if sys.platform != "darwin":
            raise Owed("smoke-macos runs on the Mac")
        out = self.rel / "smoke-macos"
        libs = self.args.macos_libs or self.state.get("macos_libs")
        if not libs:
            raise Owed("the Apple libraries build-macos packed (--macos-libs) are not known")
        lib = Path(libs) / ("lib%s.dylib" % CC.library("metal"))
        if not lib.is_file():
            raise Failed("%s is missing" % lib)
        # the column verifies the bytes the macOS wheel SHIPS (2026-12-18: the pack strips and re-signs each Apple
        # library, capi_wheel.py `strip -x` + codesign, so the shipped bytes are not --macos-libs' and comparing the two
        # sha256 failed every release): the macOS wheel's mojolearn/lib is unpacked as a column runs it, each library
        # checked against columns.json by the unpack (tools/release_core_columns.py unpack, as the Linux gates do), and
        # the column runs over THAT directory. The keys beside --macos-libs are bound to the unstripped bytes; the keys
        # the pack wrote for the shipped bytes (dist/macos/unit-keys) are placed beside them (metal_column, lane w506),
        # so a unit unchanged against a prior column over shipped bytes is taken and only the changed units run.
        # THE CARRY (lane w501): the Apple column of an earlier freeze of this version whose Metal library set (the
        # shipped bytes of the macOS wheel) and verify harness are this freeze's is taken with its evidence document
        key = self.column_key("metal")
        entry, why = self.carried("column:metal", key, "smoke-macos")
        if entry:
            self.take_carried("metal", entry, key)
            column_line = "Apple column %s" % why
        else:
            column = self.metal_column(out, lib, key)
            column_line = "Apple column verified (%s; %s)" % (column, why)
        # the installed wheel: imports, the library choice, a quick verify (the full one is the column above, once);
        # carried when the macOS wheel is byte-equal to a smoked one of this version (macos_smoke_key)
        smoke_key = self.macos_smoke_key()
        entry, why = self.carried("smoke:macos", smoke_key, "smoke-macos")
        if entry:
            self.state.setdefault("carried", {})["smoke:macos"] = {k: entry.get(k) for k in ("key", "commit", "at")}
            self.save()
            smoke_line = "macOS wheel's smoke %s" % why
        else:
            modes = (self.args.modes or "identical,fast").split(",")
            cmd = [PY, "tools/ops/capi_wheel.py", "smoke", "--wheels", self.dist("macos"), "--out", out,
                   "--column", "mojolearn_core", "--column", "mojolearn_core_metal_identical",
                   "--verify-must-pass", "--expect-auto", "mojolearn_core_metal_identical"]
            if "fast" in modes:
                cmd += ["--import-column", "mojolearn_core_metal_fast"]
            try:
                run(cmd, self.rel / "logs" / "smoke-macos.log", cwd=self.repo)
            except Failed:
                self.carry_drop("smoke:macos", smoke_key)
                raise
            self.state.setdefault("carried", {}).pop("smoke:macos", None)
            self.carry_put("smoke:macos", smoke_key)
            smoke_line = "macOS wheel installed and smoked (%s; %s)" % (out, why)
        return "%s; %s; %s; %s" % (column_line, smoke_line, self.metal_devices(out), self.release_brew())

    def metal_table_written(self):
        """(lane w507) The Metal device table of exactly the frozen commit is in the evidence table, every row passed."""
        dest = self.repo / LATEST_DIR
        if not (dest / VT.column_table("metal")).is_file():
            return False
        head, rows = VT.read_table(dest, VT.column_table("metal"))
        return head.get("format") == VT.FORMAT and head.get("sha") == self.commit and bool(rows) \
            and all(r.get("verdict") == "passed" for r in rows.values())

    def metal_devices(self, out):
        """THE METAL DEVICE COLUMN'S CHECKS on this Mac, beside smoke-macos (lane w507): every native check marked gpu
        (tools/ops/native_checks_gpu_job.sh, NC_LIB_TARGET=metal), each row carried by its key from the frozen tree's
        table, beside the macOS wheel's own identical Metal library and CPU library (unpacked as the column runs them;
        MOJOLEARN_LIB_DIR, NC_TS_LIB_COMMIT, NC_LINK_BUILD_LIB=0: nothing of the library is built), in the frozen tree
        (NC_TREE), the release checks' files fetched into this Mac's models directory first (tools/dataset_store.sh
        release-keys, each pulled and checked against its pin, side by side), under the Metal lock (tools/mac_slot.py)
        with one compile at a time (the laptop's rule: NC_TS_JOBS=1, MOJOLEARN_COMPILE_JOBS=1). Its table is written at
        the frozen commit (write_devices). Skipped, with words, when that table is already there."""
        if self.metal_table_written():
            return "the Metal device table of %s is in the evidence table" % self.commit[:12]
        logs = self.rel / "logs"
        lib = out / "device-lib"
        if lib.exists():
            shutil.rmtree(lib)
        run([PY, "tools/release_core_columns.py", "unpack", "--wheels", self.dist("macos"), "--out", lib],
            logs / "smoke-macos-device-unpack.log", cwd=self.repo)
        for name in ("lib%s.dylib" % CC.library("metal"), "libmojolearn_core.dylib"):
            if not (lib / name).is_file():
                raise Failed("the macOS wheel holds no %s for the Metal device checks (%s)" % (
                    name, logs / "smoke-macos-device-unpack.log"))
        keys = subprocess.run(["sh", "tools/dataset_store.sh", "release-keys"], capture_output=True, text=True,
                              cwd=str(self.repo))
        if keys.returncode != 0:
            raise Failed("the release checks' files could not be listed (tools/dataset_store.sh release-keys): %s" % (
                (keys.stderr or keys.stdout).strip()[-300:]))
        wanted = [k for k in keys.stdout.split() if k]

        def pull(key):
            # verify first: a file already here at its pin is not fetched again (each is checked by its SHA-256)
            if subprocess.run(["sh", "tools/dataset_store.sh", "verify", key], capture_output=True,
                              cwd=str(self.repo)).returncode == 0:
                return ""
            p = subprocess.run(["sh", "tools/dataset_store.sh", "pull", key], capture_output=True, text=True,
                               cwd=str(self.repo))
            return "" if p.returncode == 0 else "%s: %s" % (key, (p.stderr or p.stdout).strip()[-200:])
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(8, len(wanted)))) as pool:
            failed = [w for w in pool.map(pull, wanted) if w]
        if failed:
            raise Failed("the release checks' files did not fetch to this Mac: %s" % "; ".join(failed[:4]))
        res = out / DEVICE_DIR
        if res.exists():
            shutil.rmtree(res)
        env = dict(os.environ, NC_MODE="identical", NC_LIB_TARGET="metal", NC_TREE=str(self.repo),
                   NC_EXPECT_COMMIT=str(self.commit), NC_TS_LIB_COMMIT=str(self.commit), NC_LINK_BUILD_LIB="0",
                   MOJOLEARN_LIB_DIR=str(lib), NC_TABLE_HOME=str(out / "device-tables"),
                   NC_BIN_DIR=str(out / "device-bin"), MOJOLEARN_RESULTS_DIR=str(res), NC_TS_JOBS="1",
                   MOJOLEARN_COMPILE_JOBS="1")
        rc = run([PY, "tools/mac_slot.py", "--wait-timeout", "3600", "metal", "--",
                  "bash", "tools/ops/native_checks_gpu_job.sh"], logs / "device-checks-metal.log", env=env,
                 check=False, cwd=self.repo)
        if rc != 0:
            raise Failed("the Metal device column's checks exited %d: %s" % (rc, res / "SUMMARY.md"))
        self.write_devices(None, "smoke-macos", out)
        return "the Metal device column's checks written (%s)" % VT.column_table("metal")

    def metal_column(self, out, lib, key):
        """THE APPLE COLUMN run over the bytes the macOS wheel ships; kept (keep_report, keep_record) and, green, put in
        THE CARRY under the column's KEY (computed before it ran); red or with an owed lane, a green of that key is
        dropped. Returns the column's directory; FAILS when the column is red."""
        shipped_lib = out / "shipped-lib"
        if shipped_lib.exists():
            shutil.rmtree(shipped_lib)
        # THE SHIPPED KEYS beside the shipped bytes (lane w506): the pack wrote each library's keys again for the bytes it
        # ships (tools/ops/capi_wheel.py write_shipped_keys: dist/macos/unit-keys/, only when the chain from the built
        # bytes holds); placed beside the unpacked libraries, as a Linux gate places the keys bundle, they let
        # tools/release_changed.py bind them to these bytes. With no keys file for a library nothing is taken for it
        shipped_keys = self.dist("macos") / "unit-keys"
        run([PY, "tools/release_core_columns.py", "unpack", "--wheels", self.dist("macos"), "--out", shipped_lib]
            + (["--keys-from", shipped_keys] if shipped_keys.is_dir() else []),
            self.rel / "logs" / "smoke-macos-unpack.log", cwd=self.repo)
        shipped = self.library_sha(CC.library("metal"))
        got = shipped_lib / lib.name
        if not got.is_file() or (shipped and sha256(got) != shipped):
            raise Failed("%s is not the Metal library the macOS wheel's columns.json names (%s)" % (
                got, (shipped or "no entry")[:12]))
        libs = str(shipped_lib)
        # THE APPLE COLUMN: the core verify of every lane, its tamper test and the per-lane budget, under the Metal
        # lock (one Metal job on this Mac at a time; the core verify spreads its lanes over the cores itself)
        column = out / "core-verify-metal"
        # CHANGED ONLY (lane changed-only, 2026-12-10): the priors are this Mac's records of the Apple column and the
        # last recorded release's (tools/release_changed.py: a unit is taken only when the keys beside --macos-libs are
        # bound to these bytes and its bytes and key are a passed prior's); --record-all passes none
        # (lane w506) ONE APPLE VERIFICATION, OF THE CHANGED UNITS: this is the only Metal verify of a freeze (the Apple
        # build tool runs none in a release: APPLE_RELEASE_CHECK=0, audit w505a), it runs over the shipped bytes, and a
        # unit is taken from a prior record of this Mac (a column an earlier freeze ran over shipped bytes) only by that
        # one decision: the same unit bytes, reach and runtime, under the same harness. A prior that ran over other
        # bytes (the build tool's check of unstripped libraries, by hand) matches no shipped byte and gives nothing
        reuse = []
        if not self.record_all:
            import column_records as RECORDS   # tools/ is on sys.path (module top)
            try:
                reuse = [a for p in RECORDS.priors("metal") for a in ("--reuse-unchanged", str(p))]
            except (OSError, ValueError, SystemExit, KeyError) as e:
                print("no prior records of the Apple column (%s): every unit runs" % str(e)[:200])
        rc = run([PY, "tools/mac_slot.py", "--wait-timeout", "3600", "metal", "--",
                  "bash", CC.COLUMN_TOOL, "--target", "metal", "--mode", "identical", "--lib-dir", libs, *reuse, column],
                 self.rel / "logs" / "core-verify-metal.log", env=dict(os.environ, PYTHON=PY), check=False,
                 cwd=self.repo)
        if rc != 0:
            self.carry_drop("column:metal", key)
            raise Failed("the Apple column (tools/ops/core_verify_column.sh --target metal) exited %d: %s" % (
                rc, column / "SUMMARY.txt"))
        CHANGED.store(column, "metal")   # this Mac's record of the column, for its next run
        self.keep_report("metal", column / "core-verify.json")
        self.keep_record("metal", column / "column.record.json.gz")
        self.state.setdefault("carried", {}).pop("metal", None)   # run now: no carried evidence stands for it
        # (an OWED lane is no green column: the admission holds it; never carried). The key is the one computed before
        # the run: the inputs it ran over
        if not CC.held_lanes(json.loads((column / "core-verify.json").read_text())):
            self.carry_put("column:metal", key, report=column / "core-verify.json",
                           record=column / "column.record.json.gz")
        else:
            self.carry_drop("column:metal", key)
        self.save()
        return column

    def macos_artifacts(self):
        """The sha256 of the release's dist/macos/SHA256SUMS (the macOS wheel build-macos packed), "" before it exists:
        the artifacts the brew row must be of (verdict_table.install_gate, THE BREW ROW)."""
        sums = self.dist("macos") / "SHA256SUMS"
        return sha256(sums) if sums.is_file() else ""

    def release_brew(self):
        """THE BREW ROW of the release (docs/release/HOMEBREW.md; tools/ops/verdict_table.py write_brew), on this Mac,
        once: tools/ops/install_checks.sh brew over the macOS wheel build-macos packed (dist/macos) and its native
        archive (native/macos): the Homebrew formula generated for that archive, tapped from a local directory,
        `brew install` and `brew test` (the formula's own C program against the installed header and library). The
        Linux build states brew "not on this machine"; its row is this one. Written at the frozen commit, of these
        wheels; a red brew FAILS the step with its SUMMARY line."""
        want = self.macos_artifacts()
        native = self.native("macos")
        if not want or not (native / "NATIVE-SHA256SUMS").is_file():
            raise Failed("the brew install check needs the macOS wheel and its native archive (build-macos): %s, %s"
                         % (self.dist("macos") / "SHA256SUMS", native / "NATIVE-SHA256SUMS"))
        if self.repo_git("rev-parse", "HEAD") != self.commit:
            raise Failed("the checkout %s is at %s, not the frozen %s: the brew row is written at the frozen commit" % (
                self.repo, self.repo_git("rev-parse", "HEAD")[:12], self.commit[:12]))
        run_dir = self.rel / "brew-check"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        rc = run(["bash", "tools/ops/install_checks.sh", "brew"], self.rel / "logs" / "brew-check.log",
                 env=dict(os.environ, MOJOLEARN_RESULTS_DIR=str(run_dir), INSTALL_DIST=str(self.dist("macos")),
                          INSTALL_NATIVE=str(native), INSTALL_PYTHON=PY,
                          AT_TOOLCHAINS=str(self.rel / "toolchains")), check=False, cwd=self.repo)
        summary = run_dir / "SUMMARY.md"
        lines = summary.read_text(errors="replace").splitlines() if summary.is_file() else []
        if rc != 0:
            # THE MAC'S OWN TOOLS (lane w492, 2026-12-18): on a Mac whose /Library/Developer/CommandLineTools is older
            # than macOS, Homebrew refuses every install it builds ("Your Command Line Tools (CLT) does not support
            # macOS 26": the 0.9.1 brew-check/logs/brew.log). That is this Mac, not the formula or the archive: the
            # failure says so and how to fix it, in one line. The check is neither skipped nor softened.
            brew_log = run_dir / "logs" / "brew.log"
            brew_text = brew_log.read_text(errors="replace") if brew_log.is_file() else ""
            clt = re.search(r"Your Command Line Tools \(CLT\) does not support (macOS [0-9.]+)", brew_text)
            cause = (" | CAUSE: this Mac's Command Line Tools are older than %s, so Homebrew refuses every source "
                     "install; FIX: update them in System Settings > Software Update, or `sudo rm -rf "
                     "/Library/Developer/CommandLineTools && sudo xcode-select --install`, then run the step again"
                     % clt.group(1)) if clt else ""
            raise Failed("the brew install check (tools/ops/install_checks.sh brew) exited %d: %s (%s)%s" % (
                rc, " | ".join(ln for ln in lines if ln.startswith(("- brew", "result:"))) or "no SUMMARY.md",
                self.rel / "logs" / "brew-check.log", cause))
        if VT.install_artifacts(run_dir) != want:
            raise Failed("the brew install check installed other wheels (%s) than the release's dist/macos/SHA256SUMS "
                         "(%s)" % (VT.install_artifacts(run_dir)[:12] or "none", want[:12]))
        rc, written = VT.write_brew(self.repo, run_dir, job="laptop")
        if rc != 0:
            raise Failed("the brew row (%s): %s" % (run_dir, written))
        return "brew install check green (%s/%s)" % (LATEST_DIR, VT.INSTALL_TABLE)

    @property
    def record_all(self):
        """--record-all (lane changed-only): every column runs every unit; the default takes a unit unchanged against a
        prior record of its column (tools/release_changed.py)."""
        return bool(getattr(self.args, "record_all", False))

    # ---- candidate and gates
    @property
    def candidate_tag(self):
        return "release-candidate-%s-%s" % (self.version, self.commit[:12])

    def sums(self):
        lines = {}
        for platform in ("linux", "macos"):
            for p in sorted(self.dist(platform).glob("*.whl")):
                lines[p.name] = sha256(p)
        path = self.rel / "SHA256SUMS"
        path.write_text("".join("%s  %s\n" % (lines[n], n) for n in sorted(lines)))
        return path

    def keys_bundle(self):
        """THE KEYS BUNDLE (release_core_columns.KEYS_BUNDLE; lane changed-only): {library file: its SHIPPED keys} of
        every Linux library the build-linux job packed (tools/ops/capi_wheel.py pack wrote them into dist/unit-keys/
        AFTER relocating the libraries: audit changed-only D3; the built keys in libs/ name bytes no wheel carries and
        are never bundled), as one file stage-linux stages beside the Linux wheels (and the candidate carries again,
        the same bytes: lane w501). The gates unpack the Linux wheels
        only, so no Apple keys belong here (the Apple column binds the keys beside --macos-libs itself). It ships
        nothing (no wheel, no SHA256SUMS line); its own sha256 is kept in the state, given to the gates
        (CORE_KEYS_SHA256: a fetched bundle of other bytes is not used) and committed with the evidence set. A gate
        writes each entry beside its unpacked library, where tools/release_changed.py binds it to those bytes or
        takes no reuse."""
        bundle = {}
        d = self.rel / "linux-build"
        for p in sorted(d.rglob("unit-keys/lib*.unit-keys.json")) if d.is_dir() else []:
            try:
                doc = json.loads(p.read_text())
            except (OSError, ValueError):
                continue
            if (isinstance(doc, dict) and doc.get("shipped_by") and str(doc.get("library", "")).startswith("lib")
                    and doc["library"] not in bundle):
                bundle[doc["library"]] = doc
        path = self.rel / CC.KEYS_BUNDLE
        path.write_text(json.dumps(bundle, indent=1, sort_keys=True) + "\n")
        self.state["keys_bundle_sha256"] = sha256(path)
        return path

    def native_assets(self):
        """THE NATIVE ARCHIVES AND THE HOMEBREW FORMULA on the candidate (docs/release/HOMEBREW.md): every archive of both
        platforms (build-linux fetched the Linux ones, build-macos made the macOS one), one NATIVE-SHA256SUMS over them
        (each archive checked against its platform's line first), and the formula written for the candidate's download
        URL (tools/ops/native_archive.py formula) at homebrew/Formula/mojolearn.rb: the file the tap repository holds. They
        ship nothing to PyPI (no SHA256SUMS line: release-provenance.yml counts and uploads wheels only)."""
        lines = {}
        for platform in ("linux", "macos"):
            sums = self.native(platform) / "NATIVE-SHA256SUMS"
            if not sums.is_file():
                raise Owed("the %s native archives are not made yet (build-%s)" % (platform, platform))
            for line in sums.read_text().splitlines():
                if line.strip():
                    h, n = line.split(None, 1)
                    p = self.native(platform) / n.strip()
                    if not p.is_file() or sha256(p) != h:
                        raise Failed("%s does not match %s" % (p, sums))
                    lines[p.name] = (h, p)
        path = self.rel / "NATIVE-SHA256SUMS"
        path.write_text("".join("%s  %s\n" % (lines[n][0], n) for n in sorted(lines)))
        formula = self.rel / "homebrew" / "Formula" / "mojolearn.rb"
        run([PY, "tools/ops/native_archive.py", "formula", "--native", self.native("linux"), "--native", self.native("macos"),
             "--url-base", "https://github.com/%s/releases/download/%s" % (REPO, self.candidate_tag), "--out", formula],
            self.rel / "logs" / "formula.log", cwd=self.repo)
        self.state["native_sha256"] = sha256(path)
        return [lines[n][1] for n in sorted(lines)] + [path, formula]

    @property
    def gate_tag(self):
        # The rented machines download public assets without GitHub credentials.
        return "gate-inputs-%s-%s" % (self.version, self.commit[:12])

    @property
    def linux_tag(self):
        """THE GATES' OWN INPUTS (stage-linux): the immutable prerelease of the Linux files the GPU gates install."""
        return "gate-linux-%s-%s" % (self.version, self.commit[:12])

    def github(self, endpoint, *args):
        log = self.rel / "logs" / "release-api.log"
        run(["gh", "api", "repos/%s/%s" % (REPO, endpoint), *args], log)
        return json.loads(log.read_text())

    def check_tag(self, tag, required):
        refs = self.github("git/matching-refs/tags/" + tag)
        targets = [r["object"]["sha"] for r in refs if r["ref"] == "refs/tags/" + tag]
        if (required or targets) and targets != [self.commit]:
            raise Failed("%s must point at frozen commit %s" % (tag, self.commit))

    def seal_release(self, tag, assets, hashes, title):
        """Resume only an exact published release or a matching, possibly partial draft."""
        if self.github("immutable-releases").get("enabled") is not True:
            raise Failed("enable immutable releases in the repository before staging this release")
        expected = {p.name: "sha256:" + hashes[p] for p in assets}
        if len(expected) != len(assets) or not expected:
            raise Failed("empty or duplicate release asset names")

        self.check_tag(tag, required=False)
        # A tag lookup alone cannot distinguish a draft from a missing release.
        pages = self.github("releases?per_page=100", "--paginate", "--slurp")
        matches = [r for page in pages for r in page if r["tag_name"] == tag]
        if len(matches) > 1:
            raise Failed("multiple releases for " + tag)
        release = matches[0] if matches else self.github(
            "releases", "-X", "POST", "-f", "tag_name=" + tag, "-f", "target_commitish=" + self.commit,
            "-F", "draft=true", "-F", "prerelease=true", "-f", "name=" + title)
        endpoint = "releases/%d" % release["id"]

        def missing(doc):
            if doc["tag_name"] != tag or doc["target_commitish"] != self.commit:
                raise Failed("wrong tag or commit for " + tag)
            have = set()
            for asset in doc["assets"]:
                name = asset["name"]
                if (name in have or name not in expected or asset["state"] != "uploaded"
                        or asset.get("digest") != expected[name]):
                    raise Failed("unexpected or changed asset on %s: %s" % (tag, name))
                have.add(name)
            return [p for p in assets if p.name not in have]

        pending = missing(release)
        if release["draft"]:
            if pending:
                run(["gh", "release", "upload", tag, "--repo", REPO, *pending],
                    self.rel / "logs" / ("upload-%s.log" % tag))
            draft = self.github(endpoint)
            if missing(draft) or not draft["draft"]:
                raise Failed("draft incomplete or changed during upload: " + tag)
            self.check_tag(tag, required=False)
            release = self.github(endpoint, "-X", "PATCH", "-F", "draft=false", "-F", "prerelease=true")
        if missing(release) or release["draft"] or release.get("immutable") is not True:
            raise Failed("expected a complete immutable release for " + tag)
        self.check_tag(tag, required=True)

    def toolbox_assets(self):
        """Use the artifact of the exact MATLAB run that supplied the passed install row."""
        _, rows = VT.read_table(self.repo / LATEST_DIR, VT.INSTALL_TABLE)
        match = re.fullmatch(r"gh-([0-9]+)", rows.get(("install", VT.MLTBX), {}).get("job", ""))
        if not match:
            raise Failed("the MATLAB install row needs its gh-<run id>")
        job = match.group(1)
        info = self.github("actions/runs/" + job)
        if (info["head_sha"] != self.commit or info["head_branch"] != self.gate_tag
                or info["path"] != ".github/workflows/matlab-toolbox.yml" or info["conclusion"] != "success"):
            raise Failed("wrong MATLAB workflow, tag, commit or conclusion for run " + job)
        dest = self.rel / ("mltbx-" + job)
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=self.rel) as folder:
                run(["gh", "run", "download", job, "--repo", REPO, "-n", "mltbx", "-D", folder],
                    self.rel / "logs" / "mltbx-download.log")
                Path(folder).rename(dest)
        package = dest / ("mojolearn-%s.mltbx" % self.version)
        sums = dest / "MLTBX-SHA256SUMS"
        if sums.read_text().split() != [sha256(package), package.name]:
            raise Failed("MATLAB toolbox checksum mismatch")
        return [package, sums]

    def seal_candidate(self, tables):
        manifest = self.state.get("gate_assets")
        if not manifest:
            raise Owed("stage immutable gate inputs before publication")
        inputs = [self.rel / n for n in manifest]
        assets = [*inputs, *tables, *self.toolbox_assets()]
        hashes = asset_hashes(assets)
        if any(hashes[self.rel / n] != digest for n, digest in manifest.items()):
            raise Failed("a staged input changed after the gates")
        sbom = self.rel / ("mojolearn-%s.cdx.json" % self.version)
        try:
            release_sbom.write(sbom, self.version, self.commit, hashes)
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
            raise Failed("cannot assemble the release SBOM: %s" % exc) from exc
        assets.append(sbom)
        hashes[sbom] = sha256(sbom)
        self.seal_release(self.candidate_tag, assets, hashes, "Mojolearn %s" % self.version)

    def linux_inputs(self):
        """THE GATES' OWN INPUTS (stage-linux): the Linux wheels and their SHA256SUMS (dist/linux/), the keys bundle,
        the Linux native archives and their NATIVE-SHA256SUMS (native/linux/: the gate's linked languages read its
        manylinux lines) and the fast checks' programs: everything a GPU gate downloads, nothing of the Mac."""
        wheels = sorted(self.dist("linux").glob("*.whl"))
        sums = self.dist("linux") / "SHA256SUMS"
        if not wheels or not sums.is_file():
            raise Owed("the Linux wheels are not fetched yet (build-linux)")
        native_sums = self.native("linux") / "NATIVE-SHA256SUMS"
        if not native_sums.is_file():
            raise Owed("the Linux native archives are not fetched yet (build-linux)")
        archives = [self.native("linux") / ln.split(None, 1)[1].strip()
                    for ln in native_sums.read_text().splitlines() if ln.strip()]
        return [*wheels, sums, self.keys_bundle(), *archives, native_sums, *self.fast_assets()]

    def step_stage_linux(self):
        """THE GATES' OWN INPUTS on the immutable prerelease gate-linux-<version>-<commit12>, staged as soon as
        build-linux is green: the gates are submitted from them while the Mac builds (lane w501). Their sha256 are kept
        (linux_assets, linux_sums_sha256): the candidate must hold the same bytes, and admit refuses a gated wheel that
        is not the candidate's."""
        if not self.done("build-linux"):
            raise Owed("build-linux has not passed")
        assets = self.linux_inputs()
        hashes = asset_hashes(assets)
        self.seal_release(self.linux_tag, assets, hashes, "Gate inputs (Linux) for Mojolearn %s" % self.version)
        self.state["linux_assets"] = {str(p.relative_to(self.rel)): hashes[p] for p in assets}
        self.state["linux_sums_sha256"] = hashes[self.dist("linux") / "SHA256SUMS"]
        self.save()
        return "%s holds %d Linux wheels (SHA256SUMS %s), the keys bundle, the Linux native archives and the fast " \
               "checks' programs" % (self.linux_tag, len([p for p in assets if p.suffix == ".whl"]),
                                     self.state["linux_sums_sha256"][:12])

    def staged_sha(self, path):
        """The sha256 stage-linux staged PATH (a file under this freeze's directory) with, "" when it staged none."""
        return (self.state.get("linux_assets") or {}).get(str(Path(path).relative_to(self.rel)), "")

    def staged_changes(self, sealed):
        """Every file stage-linux staged for the gates (but its two Linux-only sums files, which the candidate replaces
        by its own over both platforms) that SEALED ({path under rel: sha256}) does not hold with the same sha256."""
        staged = self.state.get("linux_assets") or {}
        if not staged:
            return ["no staged Linux inputs are recorded (stage-linux)"]
        own = {str(self.dist("linux").relative_to(self.rel) / "SHA256SUMS"),
               str(self.native("linux").relative_to(self.rel) / "NATIVE-SHA256SUMS")}
        changed = ["%s: staged %s, now %s" % (n, h[:12], (sealed.get(n) or "missing")[:12])
                   for n, h in sorted(staged.items()) if n not in own and sealed.get(n) != h]
        # (audit w501a) the two Linux sums files are not sealed again, but they are what the gates checked their
        # downloads against and what every install row's artifacts are: still those bytes on disk
        for n in sorted(own):
            if n in staged and (not (self.rel / n).is_file() or sha256(self.rel / n) != staged[n]):
                changed.append("%s: staged %s, now %s on disk" % (n, staged[n][:12], (
                    sha256(self.rel / n) if (self.rel / n).is_file() else "missing")[:12]))
        return changed

    def step_candidate(self):
        if not self.done("audit"):
            raise Owed("the audit has not passed")
        if not self.done("stage-linux"):
            raise Owed("the gates' Linux inputs are not staged (stage-linux)")
        sums = self.sums()
        keys = self.rel / CC.KEYS_BUNDLE   # stage-linux wrote it; its bytes are checked with the other staged files
        native = self.native_assets()
        fast = self.fast_assets()
        assets = [*self.wheels(), sums, keys, *native, *fast]
        hashes = asset_hashes(assets)
        # THE SAME LINUX BYTES THE GATES RAN (lane w501): every staged file, before anything is uploaded
        changed = self.staged_changes({str(p.relative_to(self.rel)): hashes[p] for p in assets})
        if changed:
            raise Failed("a gated Linux input changed after the gates were submitted (%s): %s; --refreeze" % (
                self.linux_tag, "; ".join(changed[:6])))
        self.seal_release(self.gate_tag, assets, hashes, "Gate inputs for Mojolearn %s" % self.version)
        self.state["gate_assets"] = {str(p.relative_to(self.rel)): hashes[p] for p in assets}
        self.state["manifest_sha256"] = sha256(sums)
        self.save()
        return "%s holds %d wheels and SHA256SUMS %s, %d native archives and the formula %s; the Linux files are the " \
               "gated ones of %s" % (self.gate_tag, len(self.wheels()), self.state["manifest_sha256"][:12],
                                      len(native) - 2, native[-1], self.linux_tag)

    def step_toolbox(self):
        """THE MATLAB TOOLBOX (lane w505; was a manual step of docs/release/MATLAB.md, first run at the 0.9.1 release):
        .github/workflows/matlab-toolbox.yml dispatched once on the candidate's gate-inputs tag (`--ref <tag> -f
        tag=<tag> -f token=<token>`: it needs both platforms' native archives, which meet only on that tag), its run found
        by the token in its run-name (never "the latest run"), read on a rerun: owed while it runs, FAILED when it ends
        red (naming its failed jobs), and when green its `mltbx-result` artifact is downloaded and written as the
        install row mltbx (verdict_table.py write_install --unit mltbx, job gh-<run id>), which the publish gate wants;
        the publish step takes the toolbox from the same run (toolbox_assets). The run is on GitHub's free runners, so
        this Mac goes on to smoke-macos meanwhile. A red run is never dispatched again by this step: a fix is a new
        freeze, or --redo toolbox."""
        if not self.done("candidate"):
            raise Owed("the candidate's gate-inputs tag is not sealed yet (candidate): the toolbox needs both platforms' "
                       "native archives on it")
        st = self.state["steps"].get("toolbox") or {}
        logs = self.rel / "logs"
        tag = self.gate_tag
        token = st.get("token")
        if not token:
            import secrets
            token = secrets.token_hex(6)
            run(["gh", "workflow", "run", TOOLBOX_WORKFLOW, "--repo", REPO, "--ref", tag, "-f", "tag=" + tag,
                 "-f", "token=" + token], logs / "toolbox-dispatch.log")
            self.state["steps"]["toolbox"] = dict(st, token=token)
            self.save()
            raise Owed("%s dispatched on %s (run-name token %s): rerun the release to read it" % (
                TOOLBOX_WORKFLOW, tag, token))
        run(["gh", "run", "list", "--repo", REPO, "--workflow", TOOLBOX_WORKFLOW, "--branch", tag,
             "--event", "workflow_dispatch", "--limit", "50", "--json", "databaseId,displayTitle,status,conclusion"],
            logs / "toolbox-list.log")
        try:
            runs = json.loads((logs / "toolbox-list.log").read_text() or "[]")
        except ValueError:
            raise Owed("the run list of %s could not be read (%s)" % (TOOLBOX_WORKFLOW, logs / "toolbox-list.log"))
        mine = [r for r in runs if token in (r.get("displayTitle") or "").split()]
        if len(mine) > 1:
            raise Failed("%d %s runs carry the token %s: --redo toolbox" % (len(mine), TOOLBOX_WORKFLOW, token))
        if not mine:
            raise Owed("the %s run of token %s is not listed yet" % (TOOLBOX_WORKFLOW, token))
        run_id = str(mine[0]["databaseId"])
        if mine[0].get("status") != "completed":
            raise Owed("%s run %s is %s" % (TOOLBOX_WORKFLOW, run_id, mine[0].get("status")))
        # (audit w505a) THE macOS LEGS: the workflow concludes success with its macOS jobs failed or never run
        # (continue-on-error: Linux decides its row), and its toolbox then carries Linux only. The release never takes
        # that by itself: a macOS job no hosted runner took is rerun (with its dependents; a few times), any other
        # macOS failure FAILS the step, and only the orchestrator's --toolbox-linux-only accepts a Linux-only toolbox.
        # A run that ended red only because no hosted runner took a macOS job is rerun the same way
        mac, others = self.toolbox_macos(run_id)
        green = mine[0].get("conclusion") == "success"
        linux_only = bool(getattr(self.args, "toolbox_linux_only", False))
        if not green and (others or not mac or not all(job[3] for job in mac)):
            raise Failed("%s run %s ended %s (gh run view %s --repo %s): a fix is a new freeze, or --redo toolbox" % (
                TOOLBOX_WORKFLOW, run_id, mine[0].get("conclusion"), run_id, REPO))
        if mac and (not linux_only or not green):
            said = "; ".join("%s %s%s" % (name, concl, " (no hosted runner took it)" if cap else "")
                             for _jid, name, concl, cap in mac)
            reruns = int(st.get("reruns") or 0)
            if all(job[3] for job in mac) and reruns < TOOLBOX_RERUNS:
                first = sorted(mac, key=lambda j: (0 if j[1].startswith("mex") else 1, j[1]))[0]
                run(["gh", "run", "rerun", run_id, "--job", str(first[0]), "--repo", REPO],
                    logs / ("toolbox-rerun-%d.log" % (reruns + 1)))
                self.state["steps"]["toolbox"] = dict(st, token=token, reruns=reruns + 1)
                self.save()
                raise Owed("%s run %s: %s; its macOS job %s rerun with its dependents (%d of %d): rerun the release "
                           "to read it" % (TOOLBOX_WORKFLOW, run_id, said, first[1], reruns + 1, TOOLBOX_RERUNS))
            raise Failed("%s run %s: %s: the toolbox would carry Linux only, which the release never takes by itself "
                         "(--redo toolbox for a new run, or --toolbox-linux-only to accept Linux only, said in the "
                         "record)" % (TOOLBOX_WORKFLOW, run_id, said))
        dest = self.rel / ("mltbx-result-" + run_id)
        if not dest.is_dir():
            with tempfile.TemporaryDirectory(dir=str(self.rel)) as folder:
                run(["gh", "run", "download", run_id, "--repo", REPO, "-n", "mltbx-result", "-D", folder],
                    logs / "toolbox-download.log")
                Path(folder).rename(dest)
        if self.repo_git("rev-parse", "HEAD") != self.commit:
            raise Failed("the checkout %s is at %s, not the frozen %s: the toolbox row is written at the frozen commit"
                         % (self.repo, self.repo_git("rev-parse", "HEAD")[:12], self.commit[:12]))
        rc, written = VT.write_install(self.repo, dest, job="gh-" + run_id, unit=VT.MLTBX)
        if rc != 0:
            raise Failed("the toolbox row of run %s (%s): %s" % (run_id, dest, written))
        return "%s run %s green%s; the install row %s written (%s/%s)" % (
            TOOLBOX_WORKFLOW, run_id, (": LINUX ONLY, accepted by --toolbox-linux-only (macOS: %s)" % "; ".join(
                "%s %s" % (name, concl) for _jid, name, concl, _cap in mac)) if mac else "", VT.MLTBX,
            LATEST_DIR, VT.INSTALL_TABLE)

    #: (audit w505a) GitHub's words on a job no hosted runner took (the free macOS label's capacity), in its annotation
    RUNNER_CAPACITY_RE = re.compile(r"not acquired by Runner of type hosted", re.I)

    def toolbox_macos(self, run_id):
        """(audit w505a) The jobs of toolbox run RUN_ID's latest attempt that did not succeed: ([(job id, name,
        conclusion, whether GitHub's annotation says no hosted runner took it)] of the macOS jobs (matrix arch maca64),
        [names of every other job that neither succeeded nor was skipped])."""
        doc = self.github("actions/runs/%s/jobs?per_page=100" % run_id)
        out, others = [], []
        for job in (doc.get("jobs") or []) if isinstance(doc, dict) else []:
            if job.get("conclusion") == "success":
                continue
            if "maca64" not in (job.get("name") or ""):
                if job.get("conclusion") != "skipped":
                    others.append(job.get("name") or "?")
                continue
            try:
                notes = self.github("check-runs/%s/annotations" % job.get("id"))
            except Failed:
                notes = []
            cap = any(self.RUNNER_CAPACITY_RE.search(str(n.get("message") or "")) for n in notes or []
                      if isinstance(n, dict))
            out.append((job.get("id"), job.get("name") or "?", job.get("conclusion") or job.get("status") or "?", cap))
        return out, others

    def gated_problems(self):
        """THE GATED BYTES (admit, lane w501): what makes the gates' evidence not the candidate's. Every Linux wheel
        stage-linux staged must be in the candidate (gate_assets) with the same sha256 and still on disk with it, the
        candidate may hold no Linux wheel the gates did not run, and each gate step's record must name the staged
        inputs (the sha256 of the staged dist/linux/SHA256SUMS). [] when the gates ran exactly the candidate's
        Linux wheels."""
        staged = self.state.get("linux_assets") or {}
        sealed = self.state.get("gate_assets") or {}
        problems = []
        wheels = {n: h for n, h in staged.items() if n.endswith(".whl")}
        if not wheels:
            problems.append("no gated Linux wheel is recorded (stage-linux)")
        for n, h in sorted(wheels.items()):
            if sealed.get(n) != h:
                problems.append("the gated wheel %s is %s, the candidate's is %s" % (
                    Path(n).name, h[:12], (sealed.get(n) or "missing")[:12]))
            elif not (self.rel / n).is_file() or sha256(self.rel / n) != h:
                problems.append("the gated wheel %s is no longer those bytes on disk (%s)" % (Path(n).name,
                                                                                              self.rel / n))
        linux = str(self.dist("linux").relative_to(self.rel)) + "/"
        problems += ["the candidate's wheel %s was not gated" % Path(n).name for n in sorted(sealed)
                     if n.startswith(linux) and n.endswith(".whl") and n not in wheels]
        want = self.state.get("linux_sums_sha256")
        for vendor in GATE_COLUMNS:
            got = (self.state["steps"].get("gate-" + vendor) or {}).get("inputs")
            if not want or got != want:
                problems.append("gate-%s ran the Linux inputs %s, not the staged %s" % (
                    vendor, (got or "none")[:12], (want or "none")[:12]))
        return problems

    @contextlib.contextmanager
    def records_map(self, columns, library_sha=None):
        """THE COLUMN RECORDS IN R2 (tools/column_records.py, lane w504; wired by lane w505): yields the path of a new
        0600 map file (presigned GETs of the newest records of this version per column, the exact library bytes first,
        and one PUT per column for this job's green record) in a 0700 directory under the release's, removed when the
        block ends; or None (said) when no map can be made (no R2 credentials, a listing that fails), and for a
        measurement build (no release version's records). The map is handed to the submit tools as --records-r2 FILE,
        never in an environment value or an argument holding a URL. LIBRARY_SHA: {column: the sha256 of its front
        library as columns.json lists it} (the gates; the CPU build has none before it is built)."""
        if isinstance(self, Candidate):
            yield None
            return
        import column_records as RECORDS   # tools/ is on sys.path (module top)
        self.dir.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="records-map-", dir=str(self.dir)))
        try:
            try:
                path = RECORDS.write_map(folder / RECORDS.MAP_NAME,
                                         RECORDS.map_text(self.version, list(columns), library_sha or {}))
            except (OSError, ValueError, SystemExit, KeyError) as e:
                print("no R2 record map (%s): the %s column(s) use the box's own priors only" % (
                    str(e)[:200], ",".join(columns)))
                path = None
            yield path
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def library_sha(self, library):
        for wheel in self.wheels():
            with zipfile.ZipFile(wheel) as z:
                for n in z.namelist():
                    if n == "mojolearn/lib/columns.json":
                        for c in json.loads(z.read(n)).get("columns", []):
                            if c["library"] == library:
                                return c["sha256"]
        return None

    # (advance and taken_by_content, the "advance records" under release/advance-records/ keyed by the front library's
    # sha256 alone, went with lane w501: that key named neither the units nor the shared libraries a column runs, nor the
    # harness, nor the version (a record of another version was taken). THE CARRY replaces them: column_key, carried)

    def keep_report(self, column, report):
        """A column's core verify report in this release's directory (reports/<column>.json): what admit admits."""
        report = Path(report)
        if not report.is_file():
            raise Failed("no core verify report %s" % report)
        dst = self.rel / "reports" / ("%s.json" % column)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report, dst)

    def keep_record(self, column, record):
        """A column's record file (tools/release_changed.py pack: its passed units, its keys when bound) in this
        release's directory: the record step commits it, and the next release's columns reuse from it (lane
        changed-only). A column without one (taken whole by content, or run by an older tool) is only not reusable."""
        record = Path(record)
        dst = self.rel / "records" / ("%s.record.json.gz" % column)
        if record.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record, dst)
        elif dst.is_file():
            dst.unlink()   # never a record of other bytes beside this release's report

    @staticmethod
    def linked_installs(dest):
        """What is wrong with the linked languages' install checks of a fetched gate job (DEST/.../install-linked/,
        tools/ops/capi_gpu_gate_job.sh CAPI_INSTALL_LINKED), "" when they ran and every row is green: the checks did
        not run, their result line is not green (with the red rows' lines: on AMD the row bound-hip is the
        measurement that decides the linked default, adapters/select/mojolearn_select.c SEL_LINKED_AMD), or a row
        of go, rust, cpp or mojo has no exit word 0. Nothing is executed here."""
        found = sorted(Path(dest).rglob(LINKED_DIR + "/SUMMARY.md"))
        if not found:
            return "no %s/SUMMARY.md in the job's results (the box job did not run tools/ops/install_checks.sh)" % LINKED_DIR
        text = found[-1].read_text(errors="replace")
        result = re.search(r"^result: (.*)$", text, re.M)
        if not result or result.group(1) != "green":
            red = [ln for ln in text.splitlines() if ln.startswith("- ") and ": red:" in ln]
            return "%s%s" % (result.group(1) if result else "no result line", (" | " + " | ".join(red[:5])[:900]) if red else "")
        rows = {p.name: p.read_text().strip() for p in (found[-1].parent / "rc").glob("*")}
        missing = [lang for lang in LINKED_LANGUAGES
                   if not any(name.startswith(lang + "-") and word == "0" for name, word in rows.items())]
        return ("no green row of %s (rc/: %s)" % (", ".join(missing), ", ".join(sorted(rows)) or "empty")) if missing else ""

    def linked_owed(self, vendor):
        """What is missing among this release's linked rows of VENDOR's GPU gate (verdict_table.install_gate, THE LINKED
        ROWS: executed at the frozen commit, of the release's Linux wheels); [] when every one is there."""
        return VT.install_gate(self.repo, self.commit, self.linux_artifacts(), linked=(LINKED_WORD[vendor],),
                               languages=False)

    def write_linked(self, vendor, job, dest):
        """THE LINKED ROWS from a green gate job's install-linked/ (verdict_table.write_install): written at the frozen
        commit beside the other install rows, then read back as the publish gate reads them. Checks of other wheels than
        the release's, or of another commit, fail the step. Nothing is executed here."""
        run_dir = sorted(Path(dest).rglob(LINKED_DIR + "/SUMMARY.md"))[-1].parent
        want = self.linux_artifacts()
        if VT.install_artifacts(run_dir) != want:
            raise Failed("the linked install checks of %s installed other wheels (%s) than the release's "
                         "dist/linux/SHA256SUMS (%s)" % (job, VT.install_artifacts(run_dir)[:12] or "none named", want[:12]))
        if self.repo_git("rev-parse", "HEAD") != self.commit:
            raise Failed("the checkout %s is at %s, not the frozen %s: the linked rows are written at the frozen "
                         "commit" % (self.repo, self.repo_git("rev-parse", "HEAD")[:12], self.commit[:12]))
        rc, written = VT.write_install(self.repo, run_dir, job=job, unit=LINKED_WORD[vendor])
        if rc != 0:
            raise Failed("the linked install checks of %s (%s): %s" % (job, run_dir, written))
        problems = self.linked_owed(vendor)
        if problems:
            raise Failed("the linked rows of %s after the write: %s" % (self.commit[:12], "; ".join(problems)))

    def fast_owed(self, vendor):
        """What is missing of THE FAST CHECKS of VENDOR's GPU gate (verdict_table.release_fast_gate: the table of its
        fast column written for the frozen commit, every check that runs there passed); [] when it is all there. The
        selection is read from this checkout once per release run."""
        if self._fast_checks is None:
            self._fast_checks = VT.CT.fast_checks(self.repo)
        problems = VT.release_fast_gate(self.repo, self.commit, (LINKED_WORD[vendor],), self._fast_checks)
        if problems or not getattr(self._fast_checks, "covered", None) \
                or self.fast_target(vendor) not in VT.CT.FAST_TARGETS:
            return problems   # (no fast table is asked of this gate: nothing of its own to check)
        return self.fast_table_problems(vendor)

    def devices_owed(self, vendor):
        """(lane w507) What is missing of THE DEVICE COLUMN'S CHECKS of VENDOR's GPU (verdict_table.release_device_gate:
        a device table of that GPU kind written for exactly the frozen commit, every release check passed); [] when it
        is there. The gate job writes it (capi_gpu_gate_job.sh CAPI_DEVICE_CHECKS; write_devices): the publish gate
        no longer finds it missing at the end."""
        return VT.release_device_gate(self.repo, self.commit, (LINKED_WORD[vendor],))

    def write_devices(self, vendor, job, dest, sub=DEVICE_DIR):
        """THE DEVICE COLUMN from a green device job's results under DEST/SUB (verdict_table.write_latest, a device
        job's write: docs/tests/latest/verdicts-<column>.tsv and logs/<column>/, refused unless every row passed) at the
        frozen commit, then read back as the publish gate reads it (devices_owed; VENDOR None: the Metal column, whose
        table the publish gate does not ask for, is only written). Nothing is executed here."""
        found = sorted(Path(dest).rglob(sub + "/verdict-table/keys.tsv"))
        if not found:
            raise Failed("no %s/verdict-table/ in the results of %s (the job did not run the device column's checks, "
                         "or could not key them: %s.log)" % (sub, job, sub))
        run_dir = found[-1].parent.parent
        sha = VT.read_keys(found[-1])[0].get("sha")
        if sha != self.commit:
            raise Failed("the device column's checks of %s ran at %s, not the frozen %s" % (
                job, str(sha)[:12], self.commit[:12]))
        rc, written = VT.write_latest(self.repo, run_dir, device_only=True)
        if rc != 0:
            raise Failed("the device column's checks of %s (%s): %s" % (job, run_dir, written))
        problems = self.devices_owed(vendor) if vendor else []
        if problems:
            raise Failed("the device table of %s after the write: %s" % (self.commit[:12], "; ".join(problems[:15])))

    def fast_table_path(self, vendor):
        return self.repo / LATEST_DIR / VT.column_table(self.fast_column(vendor))

    def fast_table_problems(self, vendor):
        """(lane w505, w503a's NEED 1) THE GATE'S OWN FAST TABLE: the table of VENDOR's fast column counts only when its
        bytes are the ones this freeze's gate wrote (write_fast) or carried (restore_fast), recorded in
        state["fast_tables"]. A table that a pre-freeze pass wrote (tools/ops/fast_pass.sh read: `nvidia_central.sh
        evidence` writes it for the same commit) or anything else wrote is never the gate's: its rows reach the gate
        only as rows to carry. (The table's head names no job, and its rows' job is the run each row last really ran in,
        the pass's for a row the gate carried from it: so the gate's own record decides, not the table.) [] when it
        counts."""
        path = self.fast_table_path(vendor)
        want = (self.state.get("fast_tables") or {}).get(vendor)
        if not path.is_file():
            return ["device %s: no table" % self.fast_column(vendor)]
        if not want or sha256(path) != want:
            return ["device %s: the table of %s was not written by this freeze's gate-%s (a pre-freeze fast pass or "
                    "another run wrote it): the gate's fast part runs" % (self.fast_column(vendor),
                                                                          (self.commit or "?")[:12], vendor)]
        return []

    def own_fast_table(self, vendor):
        """Record the bytes of VENDOR's fast table as this freeze's gate's own (fast_table_problems)."""
        self.state.setdefault("fast_tables", {})[vendor] = sha256(self.fast_table_path(vendor))
        self.save()

    #: check_tiers.fast_checks of the checkout, read when first asked for (fast_owed)
    _fast_checks = None

    def write_fast(self, vendor, job, dest):
        """THE FAST COLUMN from a green gate job's fast-checks/ (verdict_table.write_latest, a device job's write):
        docs/tests/latest/verdicts-<target>_fast.tsv at the frozen commit, then read back as the publish gate reads it."""
        found = sorted(Path(dest).rglob(FAST_DIR + "/verdict-table/keys.tsv"))
        if not found:
            raise Failed("no %s/verdict-table/ in the results of %s (the box job did not run the fast checks, or could "
                         "not key them: %s.log)" % (FAST_DIR, job, FAST_DIR))
        run_dir = found[-1].parent.parent
        sha = VT.read_keys(found[-1])[0].get("sha")
        if sha != self.commit:
            raise Failed("the fast checks of %s ran at %s, not the frozen %s" % (job, str(sha)[:12], self.commit[:12]))
        rc, written = VT.write_latest(self.repo, run_dir, device_only=True)
        if rc != 0:
            raise Failed("the fast checks of %s (%s): %s" % (job, run_dir, written))
        if self.fast_table_path(vendor).is_file():
            self.own_fast_table(vendor)   # (lane w505) the gate's own table: the only one fast_owed counts
        problems = self.fast_owed(vendor)
        if problems:
            raise Failed("the fast checks of %s after the write: %s" % (self.commit[:12], "; ".join(problems[:15])))

    def gate_plan(self, vendor):
        """THE CARRY of VENDOR's GPU gate (lane w501; the module note): {"columns": {column: (key, entry, why)},
        "smoke": (key, entry, why), "linked": [what is owed], "fast": [what is owed]}. A column or the smoke with an
        entry is carried from an earlier green freeze of this version; the linked rows and the fast table run unless
        the evidence table already holds them for this commit (verdict_table.py decides: linked_owed, fast_owed).
        --redo of the gate runs every part."""
        step = "gate-" + vendor
        plan = {"columns": {}}
        for c in (c for c, (src, _lib) in COLUMNS.items() if src == step):
            key = self.column_key(c)
            entry, why = self.carried("column:" + c, key, step)
            plan["columns"][c] = (key, entry, why)
        key = self.smoke_key(vendor)
        entry, why = self.carried("smoke:" + vendor, key, step)
        plan["smoke"] = (key, entry, why)
        forced = ["--redo %s" % step] if step in self.redo_steps else []
        # (audit w501a) the linked rows of an earlier commit are this commit's when verdict_table.install_gate finds
        # their keys and every file they ran over unchanged (the rows themselves travel with the frozen tree)
        plan["linked"] = forced or self.linked_owed(vendor) or self.linked_carry(vendor)
        plan["fast"] = forced or self.fast_owed(vendor)
        # (lane w507) THE DEVICE COLUMN'S CHECKS: owed until the evidence table holds this GPU's device table written
        # for exactly this commit with every release check passed (verdict_table.release_device_gate, the publish
        # gate's own rule); the job carries every row whose key did not change, so an owed table is cheap to make
        plan["devices"] = forced or self.devices_owed(vendor)
        # (audit w501a) THE FAST TABLE of an earlier freeze, kept under fast_key: offered for this commit when the
        # table is owed; gate() restores it only when verdict_table.carry_fast_table finds no source a fast check
        # reads moved since it ran
        key = self.fast_key(vendor)
        entry, why = self.carried("fast:" + vendor, key, step) if plan["fast"] and not forced else \
            (None, "; ".join(forced) or "in the evidence table for this commit")
        plan["fast_carry"] = (key, entry, why)
        return plan

    def linked_carry(self, vendor):
        """(audit w501a) [] when every linked row of VENDOR in the evidence table was executed at this commit, or at the
        one earlier commit of this version whose gate job THE CARRY recorded (linked:<vendor>: that commit, the job's
        tag and GPU) on the vendor's gate GPU model; else why the linked rows run (a row of another GPU model, or of a
        run this tool did not record, is never carried)."""
        _head, rows = VT.read_table(self.repo / LATEST_DIR, VT.INSTALL_TABLE)
        word = LINKED_WORD[vendor]
        older = sorted({row["ran_sha"] for (kind, name), row in rows.items() if kind == "install"
                        and name in VT.LINKED_ROWS and name.endswith("-" + word) and row["ran_sha"] != self.commit})
        if not older:
            return []
        entry = (self.state.get("carry") or {}).get("linked:" + vendor) or {}
        if entry.get("version") != self.version or [entry.get("key")] != older:
            return ["the linked rows of %s were not recorded by a gate of %s (THE CARRY)" % (
                ", ".join(s[:12] for s in older), self.version)]
        if GATE_GPU[vendor] not in (entry.get("gpu") or ""):
            return ["the linked rows of %s ran on %s, not the %s gate's %s" % (
                older[0][:12], (entry.get("gpu") or "an unrecorded GPU")[:60], vendor, GATE_GPU[vendor])]
        return []

    def fast_column(self, vendor):
        """The fast column word of VENDOR's gate (sm_80_fast, gfx942_fast): its one *_fast library's target."""
        return GATE_COLUMNS[vendor][-1][len("mojolearn_core_"):]

    def restore_fast(self, vendor, entry):
        """THE FAST TABLE carried (audit w501a): the kept table and logs of ENTRY copied into this freeze's evidence
        table, then verdict_table.carry_fast_table makes it this commit's only when every row passed and no source a
        fast check reads moved since the run (else the copy is removed and the fast checks run). "" when carried, else
        why not."""
        column = self.fast_column(vendor)
        dest = self.repo / LATEST_DIR
        src = Path(entry["table"])
        table, logs = VT.column_table(column), VT.column_logs(column).rstrip("/")
        if not (src / table).is_file():
            return "the kept fast table %s is not there" % (src / table)
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / table, dest / table)
        if (dest / logs).exists():
            shutil.rmtree(dest / logs)
        if (src / logs).is_dir():
            shutil.copytree(src / logs, dest / logs)
        # (lane w505) THE PROGRAM KEYS: the kept table's programs (its freeze's build) against this freeze's, per
        # program (verdict_table.py THE PROGRAM KEYS); without both, the git rule over every file a fast check reads
        then = entry.get("programs")
        now_programs = (self.state.get("fast_programs") or {}).get(self.fast_target(vendor))
        programs = (then, now_programs) if then and now_programs else None
        why = VT.carry_fast_table(self.repo, self.commit, column, str(entry.get("commit") or ""), programs=programs)
        if why:
            (dest / table).unlink()
            shutil.rmtree(dest / logs, ignore_errors=True)
            return why
        self.state.setdefault("carried", {})["fast:" + vendor] = {k: entry.get(k) for k in (
            "key", "commit", "tag", "gpu", "at", "table", "table_sha256")}
        self.own_fast_table(vendor)   # (lane w505) carried by this freeze's gate: its own table
        return ""

    def keep_fast(self, vendor, key, tag, gpu):
        """A green fast table of this freeze (write_fast wrote it) kept in THE CARRY under KEY: the table and its logs."""
        column = self.fast_column(vendor)
        src = self.repo / LATEST_DIR
        table, logs = VT.column_table(column), VT.column_logs(column).rstrip("/")
        with tempfile.TemporaryDirectory(dir=str(self.dir)) as stage:
            shutil.copy2(src / table, Path(stage) / table)
            if (src / logs).is_dir():
                shutil.copytree(src / logs, Path(stage) / logs)
            # (lane w505) with the program key fields of this freeze's build, for THE PROGRAM KEYS of a later freeze
            self.carry_put("fast:" + vendor, key, table=stage, tag=tag, gpu=gpu,
                           programs=(self.state.get("fast_programs") or {}).get(self.fast_target(vendor)))

    def carry_plan(self):
        """`--plan`'s lines on THE CARRY of the current freeze (lane w501): for every column and part, carried from
        which freeze or run, and why; the freezes set aside before this one. Reads local files only (the wheels'
        library digests, the state, the evidence table); runs and submits nothing."""
        lines = ["", "THE CARRY of %s %s (state %s):" % (self.version, (self.commit or "unfrozen")[:12],
                                                       self.state_path)]
        for f in self.state.get("freezes") or []:
            lines.append("  earlier freeze %s at %s: %s" % (str(f.get("commit"))[:12], f.get("at"), ", ".join(
                "%s %s" % (s, st.get("status")) for s, st in sorted((f.get("steps") or {}).items())) or "no step"))
        if not self.commit:
            return lines + ["  not frozen: nothing to plan"]
        lines.append("  cpu column          runs in build-linux's box job (units copied from the box's store, "
                     "changed-only priors: tools/ops/capi_release_build_job.sh)")

        def say(what, entry, why):
            lines.append("  %-19s %s" % (what, ("CARRIED: " + why) if entry else ("RUNS: " + why)))
        try:
            for vendor in GATE_COLUMNS:
                if not self.dist("linux").is_dir():
                    lines.append("  gate-%-14s RUNS: the Linux wheels are not built yet" % vendor)
                    continue
                plan = self.gate_plan(vendor)
                for c, (key, entry, why) in plan["columns"].items():
                    say("%s column" % c, entry, why)
                say("%s smoke" % vendor, plan["smoke"][1], plan["smoke"][2])
                for part in ("linked", "fast", "devices"):
                    owed = plan[part]
                    lines.append("  %-19s %s" % ("%s %s" % (vendor, part), ("RUNS: " + "; ".join(owed[:2])) if owed
                                                 else "in the evidence table for this commit"))
                if plan["fast"] and plan["fast_carry"][1]:
                    lines.append("  %-19s offered: %s (taken only when no source a fast check reads moved since: "
                                 "verdict_table.carry_fast_table)" % ("%s fast table" % vendor, plan["fast_carry"][2]))
                runs = any(not e for _k, e, _w in plan["columns"].values()) or not plan["smoke"][1] \
                    or plan["linked"] or (plan["fast"] and not plan["fast_carry"][1]) or plan["devices"]
                lines.append("  %-19s %s" % ("gate-" + vendor, "a box job is submitted" if runs
                                             else "NO box job: every part carried"))
            if self.dist("macos").is_dir():
                key = self.column_key("metal")
                say("metal column", *self.carried("column:metal", key, "smoke-macos"))
                say("macos smoke", *self.carried("smoke:macos", self.macos_smoke_key(), "smoke-macos"))
                # (lane w507) the Metal device column's checks, beside smoke-macos on this Mac (metal_devices)
                lines.append("  %-19s %s" % ("metal devices", "in the evidence table for this commit"
                                             if self.metal_table_written() else
                                             "RUNS: beside smoke-macos on this Mac, each row carried by its key"))
            else:
                lines.append("  %-19s RUNS: the macOS wheel is not built yet" % "metal column")
        except (Owed, Failed, OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.CalledProcessError) as e:
            lines.append("  (the plan could not read this freeze's files: %s)" % e)
        lines.append("  brew, install rows  run at every freeze (the Linux build's languages, the Mac's brew, the "
                     "toolbox); a GPU gate's linked rows of an earlier freeze count when their keys and files are "
                     "this commit's (verdict_table.install_gate)")
        if self.repo == ROOT:
            lines.append("  (read in the release checkout: the frozen tree is made at the next run, and a key that "
                         "hashes a runner file may then differ)")
        return lines

    def take_carried(self, column, entry, key):
        """A carried column's evidence document and record kept as this freeze's (keep_report, keep_record), after
        checking once more that the kept files are the bytes kept under KEY; where it came from (the freeze, the box
        tag, the GPU, the kept files and their sha256) goes into state["carried"], which admit re-hashes and record
        writes into the evidence set's manifest. FAILS when the kept evidence is not what was kept."""
        if entry.get("key") != key or self.kept_sha(entry.get("report") or "") != entry.get("report_sha256"):
            raise Failed("the carried %s column's evidence (%s) is not what was kept under its key: --redo the step"
                         % (column, entry.get("report")))
        self.keep_report(column, Path(entry["report"]))
        self.keep_record(column, Path(entry.get("record") or self.rel / "no-record"))
        self.state.setdefault("carried", {})[column] = {k: entry.get(k) for k in (
            "key", "commit", "tag", "gpu", "at", "report", "report_sha256", "record", "record_sha256")}
        self.save()

    @staticmethod
    def gate_parts(dest):
        """{part: its verdict words} of a fetched gate job: the `verdict <part>: ...` lines of its gate summary
        (tools/ops/capi_gpu_gate_job.sh; gate-SUMMARY.md under the columns' job, SUMMARY.md when the gate ran alone)."""
        found = sorted(p for p in Path(dest).rglob("*SUMMARY.md") if p.name in ("gate-SUMMARY.md", "SUMMARY.md")
                       and p.parent.name not in PART_DIRS)
        parts = {}
        for p in found:
            parts.update(dict(VERDICT_RE.findall(p.read_text(errors="replace"))))
        return parts

    def gate(self, vendor):
        step = "gate-" + vendor
        if not self.done("stage-linux"):
            raise Owed("the gates' Linux inputs are not staged yet (stage-linux)")
        st = self.state["steps"].get(step) or {}
        logs = self.rel / "logs"
        cols = [c for c, (src, _lib) in COLUMNS.items() if src == step]
        inputs = self.state.get("linux_sums_sha256")
        # (audit w501a) the Linux files on disk are still the staged ones: the keys below are computed from them and
        # the box downloads the staged bytes (a --redo build-linux after stage-linux would key one set and run another)
        # (hashed in parallel, one file a thread: asset_hashes)
        present = [self.rel / n for n in (self.state.get("linux_assets") or {}) if (self.rel / n).is_file()]
        moved = self.staged_changes({str(p.relative_to(self.rel)): h for p, h in
                                     (asset_hashes(present) if present else {}).items()})
        if moved:
            raise Failed("%s: the Linux files changed after stage-linux staged them (%s): --refreeze" % (
                step, "; ".join(moved[:4])))
        if not st.get("tag"):
            # THE CARRY (lane w501): only the parts whose inputs changed since a green freeze of this version run
            plan = self.gate_plan(vendor)
            run_cols = [c for c in cols if not plan["columns"][c][1]]
            smoke, linked, fast = not plan["smoke"][1], bool(plan["linked"]), bool(plan["fast"])
            devices = bool(plan["devices"])   # (lane w507) the device table of this GPU, owed for this commit
            carried = ["%s %s" % (c, plan["columns"][c][2]) for c in cols if c not in run_cols]
            if not smoke:
                carried.append("the installed smoke %s" % plan["smoke"][2])
            if fast and plan["fast_carry"][1]:
                why = self.restore_fast(vendor, plan["fast_carry"][1])
                if not why:
                    fast = bool(self.fast_owed(vendor))
                    if not fast:
                        carried.append("the fast table %s" % plan["fast_carry"][2])
            # (lane w505; w501a's open doubt, decided conservatively) THE GPU A CARRY CLAIMS: every carried part keeps
            # the GPU model and driver it ran on (the job's box.txt), stated in the release record (state["carried"],
            # the evidence set's tools.carried), and is carried only within this version's freezes and on the gate's
            # GPU model (carried). When no job runs at all, nothing reads the box's current driver, so the parts of one
            # gate are carried together only when they all ran on ONE model and driver; otherwise every part runs (one
            # job, one GPU, one driver for the whole gate): the release never states two drivers for one gate
            gpus = self.carried_gpus(vendor, plan, cols, run_cols, smoke, linked, fast)
            if len(gpus) > 1:
                run_cols, smoke, linked, fast = list(cols), True, True, True
                carried = ["nothing: the carried parts ran on %d GPUs or drivers (%s), so every part runs on one" % (
                    len(gpus), " | ".join(sorted(g[:60] for g in gpus)))]
            if not (run_cols or smoke or linked or fast or devices):
                for c in cols:
                    self.take_carried(c, plan["columns"][c][1], plan["columns"][c][0])
                self.state.setdefault("carried", {})["smoke:" + vendor] = {
                    k: plan["smoke"][1].get(k) for k in ("key", "commit", "tag", "gpu", "at")}
                gpu = next(iter(gpus), "")
                self.state["steps"][step] = dict(st, inputs=inputs)
                self.save()
                return "carried, no box job: %s; the linked rows, the fast table and the device table of %s are in " \
                       "the evidence table; every part ran on %s" % ("; ".join(carried), self.commit[:12], gpu or "?")
            # THE BOX JOB: the columns that run (tools/release_core_columns.py job: tools/ops/core_verify_column.sh over
            # the staged library bytes) and then the gate (tools/ops/capi_gpu_gate_job.sh, CAPI_VERIFY=quick: the full
            # verify ran once, in the columns); with every column carried, the gate job alone
            # THE FAST ROWS, PER CHECK (lane w506; tools/release_fast_rows.py): when the fast part runs, the job starts
            # from the rows an earlier gate of this version kept over these very library bytes, and carries each row
            # that passed at its own unchanged key; the checks whose key moved, or that were red, run. No such rows: no
            # seed, CAPI_FAST_CARRY=0, every fast check runs. (The rows of a pre-freeze pass are never offered: they ran
            # beside other bytes.)
            seed, seed_why = FR.seed(self, vendor, step) if fast else (None, "")
            seed_word = ""
            if seed and vendor == "amd":
                seed_word = self.stage_amd_fast_seed(logs, seed)
                if not seed_word:
                    seed, seed_why = None, "every fast check runs: the kept rows could not be staged on the droplet " \
                                           "(%s)" % (logs / "gate-amd-seed.log")
            parts = dict(columns=run_cols, smoke=smoke, linked=linked, fast=fast, fast_carry=bool(seed),
                         devices=devices)
            if seed:
                parts["fast_seed"] = FR.carried_info((self.state.get("carry") or {}).get(FR.NAME % vendor) or {})
            env = self.gate_env(vendor, parts)
            if seed_word:
                env.append(seed_word)
            script = COLUMN_JOB if run_cols else GATE_JOB
            keys = {"column:" + c: plan["columns"][c][0] for c in cols}
            keys["smoke:" + vendor] = plan["smoke"][0]
            keys["fast:" + vendor] = plan["fast_carry"][0]
            keys[FR.NAME % vendor] = FR.rows_key(self, vendor)
            notes = ["the fast checks: " + seed_why] if fast else []
            # THE COLUMN RECORDS IN R2 (lane w504; wired by w505): the columns that run take, beside the box's own
            # records, those an earlier box of this version put (a fresh box no longer reruns every unit), and a green
            # column puts its record for the next; the map is a 0600 file staged beside the job, removed after the submit
            with (self.records_map(run_cols, {c: self.library_sha(COLUMNS[c][1]) for c in run_cols}) if run_cols
                  else contextlib.nullcontext()) as recmap:
                tag = self.submit_gate(vendor, env, script, recmap, logs, fast_seed=seed)
            if not tag:
                raise Failed("the %s gate's R2 tag was not found under %s (%s)" % (vendor, PERSIST_HOME, logs))
            self.mark(step, "owed", "submitted", tag=tag, inputs=inputs, keys=keys, parts=parts)
            raise Owed("submitted (%s%s%s); rerun the release to read it (tools/box_persist.py fetch --tag %s)" % (
                "runs: %s" % ", ".join(run_cols + [p for p in ("smoke", "linked", "fast", "devices") if parts[p]]),
                ("; carried: " + "; ".join(carried)) if carried else "", ("; " + "; ".join(notes)) if notes else "",
                tag))
        return self.read_gate(vendor, st, cols, inputs, logs)

    def gate_env(self, vendor, parts=None):
        """THE GPU GATE JOB'S ENVIRONMENT WORDS (lane w505, w502's NEED 2: the rehearsal's dry submit uses these very
        words), for the PARTS gate() decided (dict columns, smoke, linked, fast, fast_carry); None: a gate that runs
        every part with no row carried into its fast checks. Plain words (nvidia_central.sh env_kv_ok): no URL, no map."""
        step = "gate-" + vendor
        cols = [c for c, (src, _lib) in COLUMNS.items() if src == step]
        if parts is None:
            parts = dict(columns=cols, smoke=True, linked=True, fast=True, fast_carry=False, devices=True)
        inputs = self.state.get("linux_sums_sha256") or ""
        env = ["CAPI_CANDIDATE_TAG=" + self.linux_tag, "CAPI_COLUMNS=" + ",".join(GATE_COLUMNS[vendor]),
               "CAPI_REPO=" + REPO, "CAPI_VERIFY=quick",
               # the library choice with no MOJOLEARN_LIB_NAME: the held NVIDIA pod is an L40S (sm_89), AMD an MI300X
               "CAPI_EXPECT_AUTO=" + GATE_COLUMNS[vendor][0],
               # (audit w501a) THE STAGED SUMS, pinned: the job refuses a SHA256SUMS, NATIVE-SHA256SUMS or
               # FAST-SHA256SUMS of other bytes than stage-linux staged, and names the SHA256SUMS it ran in its
               # summary (`inputs: <sha256>`), which the read below and admit compare with the staged one
               "CAPI_SUMS_SHA256=" + inputs,
               "CAPI_NATIVE_SUMS_SHA256=" + (self.staged_sha(self.native("linux") / "NATIVE-SHA256SUMS")
                                             if self.commit else ""),
               "CAPI_FAST_SUMS_SHA256=" + (self.staged_sha(self.rel / FAST_DIR / FAST_SUMS) if self.commit else "")]
        if parts.get("columns"):
            env += ["CORE_COLUMNS=" + ",".join(parts["columns"]), "CORE_THEN_GATE=1"]
        if not parts.get("smoke"):
            # (lane w501) the installed smoke of these very wheels was green in an earlier freeze of this version
            env.append("CAPI_SMOKE=carried")
        if parts.get("linked"):
            # THE LINKED LANGUAGES ON THE GPU (tools/ops/capi_gpu_gate_job.sh CAPI_INSTALL_LINKED): after the smoke,
            # tools/ops/install_checks.sh with INSTALL_EXPECT_AUTO = that library over the staged wheels and native
            # archives: go, rust, cpp and mojo must take the GPU library with no library named (rows
            # <language>-<vendor>: never the Linux build's install rows) and, on AMD, the row bound-hip measures the
            # device memory a linked program holds (the linked default's deciding measurement); read below
            env.append("CAPI_INSTALL_LINKED=1")
        if parts.get("fast"):
            # THE FAST CHECKS (capi_gpu_gate_job.sh CAPI_FAST_CHECKS): the native checks that reach code only a
            # `fast` build compiles, over the staged fast library of this commit; their table is written below
            env.append("CAPI_FAST_CHECKS=" + str(self.commit))
            # (lane w506) CAPI_FAST_CARRY=1 only with the kept rows of an earlier gate of this version over these very
            # library bytes staged as the job's one starting table (tools/release_fast_rows.py seed); else 0: every
            # fast check runs (capi_gpu_gate_job.sh: NC_CARRY; nvidia_central.sh stages no seed)
            env.append("CAPI_FAST_CARRY=%d" % (1 if parts.get("fast_carry") else 0))
        if parts.get("devices"):
            # (lane w507) THE DEVICE COLUMN'S CHECKS (capi_gpu_gate_job.sh CAPI_DEVICE_CHECKS): every check marked gpu
            # beside the candidate's identical library of this GPU, carried by key from the frozen tree's table; the
            # device table the publish gate needs is written from it below (write_devices), in this one box job
            env.append("CAPI_DEVICE_CHECKS=" + str(self.commit))
        if self.record_all:
            env.append("CORE_RECORD_ALL=1")   # lane changed-only: every unit of the columns runs
        elif self.state.get("keys_bundle_sha256"):
            # audit changed-only: the keys bundle's sha256 as stage-linux wrote it; the gate uses a fetched bundle only
            # when it has these bytes (else every unit is recorded: never an error, never a silent reuse)
            env.append("CORE_KEYS_SHA256=" + self.state["keys_bundle_sha256"])
        return env

    def carried_gpus(self, vendor, plan, cols, run_cols, smoke, linked, fast):
        """The distinct GPU words (model and driver, one space between words) of every part of VENDOR's gate that would
        be carried: its carried columns and smoke, its linked rows of an earlier commit, a restored fast table."""
        found = []
        found += [plan["columns"][c][1].get("gpu") for c in cols if c not in run_cols and plan["columns"][c][1]]
        if not smoke and plan["smoke"][1]:
            found.append(plan["smoke"][1].get("gpu"))
        linked_from = (self.state.get("carry") or {}).get("linked:" + vendor) or {}
        if not linked and linked_from.get("key") not in (None, self.commit):
            found.append(linked_from.get("gpu"))
        restored = (self.state.get("carried") or {}).get("fast:" + vendor)
        if not fast and restored:
            found.append(restored.get("gpu"))
        return {" ".join(str(g or "").split()) for g in found}

    def submit_gate(self, vendor, env, script, recmap, logs, fast_seed=None):
        """VENDOR's gate job submitted (NVIDIA: queued on the held pod; AMD: held by do_amd_steward.sh run to its end)
        with ENV and, when given, the records map file RECMAP (--records-r2). FAST_SEED (lane w506): the kept fast rows
        to stage as the job's starting table; NVIDIA's submit tool stages the directory NVC_FAST_SEED names (the AMD
        seed is staged by gate(), its word already in ENV). Returns the job's R2 tag (None when not found)."""
        records = ["--records-r2", str(recmap)] if recmap else []
        if vendor == "nvidia":
            # EXACTLY THE FROZEN COMMIT (lane w492, 2026-12-18): a clean worktree of self.commit is synced, never this
            # checkout. By this step the checkout's docs/tests/latest/ is rewritten (the evidence table is written after
            # the freeze, by design), so syncing ROOT shipped a dirty tree and the pod's jobs refused it
            # (tools/ops/tree_commit.sh sync_state_ok); the 0.9.1 gate needed it done by hand. As the AMD side
            # (`do_amd_steward.sh update <commit>`), the box gets the commit's bytes and nothing else, and no job is
            # told to accept a dirty sync (BOX_EXPECT_DIRTY_SYNC is never set here).
            tree = self.rel / "gate-nvidia-tree"
            if tree.exists():
                git("worktree", "remove", "--force", str(tree), check=False)
                shutil.rmtree(tree, ignore_errors=True)
            # (audit w492a) a registration whose directory is already gone (a run killed between add and remove) makes
            # `worktree add` refuse the path: pruned first, so the add always makes it afresh at self.commit
            git("worktree", "prune", check=False)
            git("worktree", "add", "--detach", str(tree), self.commit)
            try:
                # (a measurement build's commit may be given short: both sides as full shas)
                head = git("-C", str(tree), "rev-parse", "HEAD")
                want = git("rev-parse", self.commit + "^{commit}")
                dirty = git("-C", str(tree), "status", "--porcelain", "--untracked-files=no")
                if head != want or dirty:
                    raise Failed("the gate's clean worktree %s is at %s%s, not exactly the frozen commit %s" % (
                        tree, head[:12], " with changes" if dirty else "", want[:12]))
                run(["bash", "tools/nvidia_central.sh", "sync", GATE_LANE, tree], logs / "gate-nvidia-sync.log",
                    env=self.orch)
            finally:
                git("worktree", "remove", "--force", str(tree), check=False)
            cmd = ["bash", "tools/nvidia_central.sh", "submit", GATE_LANE, "--note", "capi gate " + self.version]
            for e in env:
                cmd += ["--env", e]
            run(cmd + records + [script], logs / "gate-nvidia-submit.log",
                env=dict(self.orch, NVC_FAST_SEED=str(fast_seed)) if fast_seed else self.orch)
            job = re.search(r"\b(nvc\d+-\d+)\b", (logs / "gate-nvidia-submit.log").read_text(errors="replace"))
            return tag_of_job(job.group(1), GATE_LANE) if job else None
        # tools/do_amd_steward.sh run holds the ssh to the end of the job (the droplet runs one job at a time)
        run(["bash", "tools/do_amd_steward.sh", "update", self.commit], logs / "gate-amd-update.log", env=self.orch)
        prefix = "capi-gate-amd-%s" % self.commit[:12]
        # (audit w501a) the tags of this prefix before the run: a run that made none (the ssh failed) must not be read
        # as an earlier job of this commit, whose parts were other
        before = {p.name for p in PERSIST_HOME.glob(prefix + "*")}
        run(["bash", "tools/do_amd_steward.sh", "run", *records, prefix, "box-out/" + prefix,
             " ".join(env) + " bash " + script], logs / "gate-amd-run.log", env=self.orch, check=False)
        tag = newest_tag(prefix)
        if tag in before:
            raise Failed("the AMD gate made no new job (its newest tag %s is an earlier one; %s)" % (
                tag, logs / "gate-amd-run.log"))
        return tag

    def read_gate(self, vendor, st, cols, inputs, logs):
        """A submitted gate job of VENDOR read (owed until its final results are in R2): its inputs, its parts' verdicts,
        THE CARRY's green parts, the columns' evidence, the linked rows and the fast table written. FAILS on a red part
        or a job of other inputs."""
        step = "gate-" + vendor
        dest = self.rel / step
        rc = run([PY, "tools/box_persist.py", "fetch", "--tag", st["tag"], "--dest", dest, "--extract"],
                 logs / (step + "-fetch.log"), check=False)
        # (the job's own SUMMARY.md: the linked languages and the fast checks keep theirs in their own directories)
        summary = sorted(p for p in dest.rglob("SUMMARY.md") if p.parent.name not in PART_DIRS)
        if rc != 0 or not summary:
            raise Owed("no final results of %s yet" % st["tag"])
        # what the job was asked to run (a record of a job submitted before lane w501: every part)
        asked = st.get("parts") or dict(columns=cols, smoke=True, linked=True, fast=True, devices=False)
        keys = st.get("keys") or {}
        run_cols = [c for c in cols if c in asked.get("columns", cols)]
        # (audit w501a) THE INPUTS THE JOB RAN: its summary's `inputs:` line (the sha256 of the SHA256SUMS it downloaded
        # and checked every wheel against) must be the staged one this step submitted with; nothing of a job that ran
        # other inputs is kept or written
        ran_on = self.gate_inputs(dest)
        result = re.search(r"^result: (.*)$", summary[-1].read_text(), re.M)
        if ran_on != inputs or st.get("inputs") != inputs:
            raise Failed("%s: the job %s ran the Linux inputs %s, not the staged %s (submitted with %s; its result: %s)"
                         ": --redo %s" % (step, st["tag"], (ran_on or "unnamed")[:12], str(inputs)[:12],
                                          str(st.get("inputs"))[:12], result.group(1) if result else "none", step))
        gpu = self.gate_gpu(dest)
        self.carry_green_parts(vendor, dest, run_cols, asked, keys, st["tag"], gpu)
        linked = self.linked_installs(dest) if asked.get("linked") else ""
        # WHAT A RED JOB KEEPS (lane w506; the 0.9.1 NVIDIA gate of 52e3809cde was red for 1 of 31 fast checks and kept
        # nothing of its linked languages and its 30 passed checks): each part is judged by its own verdict line, so
        # the linked rows are written when THEIR part is green, and the fast part's rows are kept per check whatever
        # the job's result (tools/release_fast_rows.py: the next gate of this version carries each row that passed at
        # its own unchanged key over the same library bytes, and runs the rest)
        kept = []
        linked_written = False
        if asked.get("linked") and not linked and self.gate_parts(dest).get("linked") == "green":
            self.write_linked(vendor, st["tag"], dest)
            # (audit w501a) the commit, job and GPU of these linked rows, for a later freeze's linked_carry
            self.carry_put("linked:" + vendor, self.commit, tag=st["tag"], gpu=gpu)
            linked_written = True
            kept.append("the linked rows are written")
        if asked.get("fast"):
            rows_line = FR.keep(self, vendor, dest, keys.get(FR.NAME % vendor), st["tag"], gpu)
            if rows_line:
                kept.append(rows_line)
            # the rows this job was offered (an earlier gate's): where they came from, re-hashed at admit and publish
            if asked.get("fast_seed"):
                self.state.setdefault("carried", {})[FR.NAME % vendor] = dict(asked["fast_seed"])
            else:
                self.state.setdefault("carried", {}).pop(FR.NAME % vendor, None)
            self.save()
        if not result or result.group(1) != "green":
            green = ["%s column" % c for c in run_cols
                     if ((self.state.get("carry") or {}).get("column:" + c) or {}).get("tag") == st["tag"]]
            if asked.get("smoke") and ((self.state.get("carry") or {}).get("smoke:" + vendor) or {}).get("tag") == st["tag"]:
                green.append("the installed smoke")
            raise Failed("%s: %s%s%s" % (
                step, result.group(1) if result else "no result line",
                (" | the linked languages: " + linked) if linked else "",
                (" | KEPT from this job, not run again while their inputs are unchanged: %s" % "; ".join(green + kept))
                if green or kept else ""), kind=kind_of_gate(result.group(1) if result else ""))
        if linked:
            raise Failed("%s: the linked languages on the GPU: %s" % (step, linked), kind="product")
        carried = []
        for c in cols:
            if c not in run_cols:
                # carried at the submit: the same entry, still of this freeze's key, computed again now (audit w501a:
                # the submit's key was taken as given, so a key that moved since was not seen)
                key = self.column_key(c)
                if keys.get("column:" + c) and keys["column:" + c] != key:
                    raise Failed("%s: the %s column's key moved since the submit (%s, now %s): --redo %s" % (
                        step, c, keys["column:" + c][:12], key[:12], step))
                entry, why = self.carried("column:" + c, key, step)
                if not entry:
                    raise Failed("%s: the %s column was carried at the submit but is not now (%s): --redo %s" % (
                        step, c, why, step))
                self.same_gpu(step, "the %s column" % c, entry, gpu)
                self.take_carried(c, entry, key)
                carried.append("%s %s" % (c, why))
                continue
            self.state.setdefault("carried", {}).pop(c, None)   # run now: no carried evidence stands for it
            # the column's evidence document (tools/ops/core_verify_column.sh core-verify.json), whose library the
            # job checked against the candidate's columns.json (core-verify/columns.json)
            reports = sorted(dest.rglob("core-verify/%s/core-verify.json" % c))
            if not reports:
                raise Failed("%s left no core verify evidence of the %s column (%s)" % (step, c, dest))
            ran_files = sorted(dest.rglob("core-verify/columns.json"))
            if not ran_files:
                raise Failed("%s left no core-verify/columns.json (%s)" % (step, dest))
            ran = json.loads(ran_files[-1].read_text())
            lib_sha = ((ran.get("columns") or {}).get(c) or {}).get("library_sha256")
            if lib_sha != self.library_sha(COLUMNS[c][1]):
                raise Failed("%s verified %s bytes %s, not the candidate's %s" % (
                    step, COLUMNS[c][1], str(lib_sha)[:12], str(self.library_sha(COLUMNS[c][1]))[:12]))
            self.keep_report(c, reports[-1])
            self.keep_record(c, reports[-1].parent / "column.record.json.gz")
        restored = (self.state.get("carried") or {}).get("fast:" + vendor)
        if restored and not asked.get("fast"):
            self.same_gpu(step, "the fast table", restored, gpu)
        linked_from = (self.state.get("carry") or {}).get("linked:" + vendor) or {}
        if not asked.get("linked") and linked_from.get("key") not in (None, self.commit):
            self.same_gpu(step, "the linked rows", linked_from, gpu)
        if asked.get("linked") and not linked_written:
            self.write_linked(vendor, st["tag"], dest)
            # (audit w501a) the commit, job and GPU of these linked rows, for a later freeze's linked_carry
            self.carry_put("linked:" + vendor, self.commit, tag=st["tag"], gpu=gpu)
        if asked.get("fast"):
            self.write_fast(vendor, st["tag"], dest)
            # (audit w501a) the green fast table kept under the key it was submitted with, for a later freeze
            if keys.get("fast:" + vendor):
                self.keep_fast(vendor, keys["fast:" + vendor], st["tag"], gpu)
            self.state.setdefault("carried", {}).pop("fast:" + vendor, None)
        if asked.get("devices"):
            # (lane w507) the device table of this GPU at the frozen commit, from the job's device-checks/ (no other
            # job, no second rental, no `nvidia_central.sh evidence` by hand)
            self.write_devices(vendor, st["tag"], dest)
        if not asked.get("smoke"):
            key = self.smoke_key(vendor)
            entry, why = self.carried("smoke:" + vendor, key, step)
            if not entry or (keys.get("smoke:" + vendor) and keys["smoke:" + vendor] != key):
                raise Failed("%s: the installed smoke was carried at the submit but is not now (%s): --redo %s" % (
                    step, why if not entry else "its key moved since the submit", step))
            self.same_gpu(step, "the installed smoke", entry, gpu)
            self.state.setdefault("carried", {})["smoke:" + vendor] = {
                k: entry.get(k) for k in ("key", "commit", "tag", "gpu", "at")}
            carried.append("the installed smoke %s" % why)
        else:
            self.state.setdefault("carried", {}).pop("smoke:" + vendor, None)
        self.save()
        return "green (%s)%s" % (st["tag"], ("; carried: " + "; ".join(carried)) if carried else "")

    @staticmethod
    def _gate_files(dest, names):
        """The files NAMES of a fetched gate job that are the job's own (not the linked languages', the fast checks' or
        the device column's checks')."""
        return sorted(p for p in Path(dest).rglob("*") if p.name in names and p.is_file()
                      and p.parent.name not in PART_DIRS)

    @classmethod
    def gate_inputs(cls, dest):
        """The sha256 of the SHA256SUMS a fetched gate job downloaded (its summary's `inputs:` line), "" when it names
        none (tools/ops/capi_gpu_gate_job.sh, audit w501a)."""
        for p in cls._gate_files(dest, ("gate-SUMMARY.md", "SUMMARY.md")):
            found = re.search(r"^inputs: ([0-9a-f]{64})\s*$", p.read_text(errors="replace"), re.M)
            if found:
                return found.group(1)
        return ""

    @classmethod
    def gate_gpu(cls, dest):
        """The GPU a fetched gate job ran on: its box.txt (model and driver as nvidia-smi or rocm-smi state them),
        without the host line, one space between words; "" when there is none."""
        for p in cls._gate_files(dest, ("box.txt",)):
            text = " ".join(ln.strip() for ln in p.read_text(errors="replace").splitlines()
                            if ln.strip() and not ln.startswith("host "))
            if text:
                return " ".join(text.split())[:400]
        return ""

    @staticmethod
    def same_gpu(step, what, entry, gpu):
        """(audit w501a) A part carried into a job that ran on this freeze's box: the box's GPU (model and driver) must
        be the one the carried part ran on, else the carried part is not this box's evidence and FAILS (--redo)."""
        if gpu and " ".join((entry.get("gpu") or "").split()) != gpu:
            raise Failed("%s: %s was carried from a run on %s, but this freeze's job ran on %s: --redo %s" % (
                step, what, (entry.get("gpu") or "an unrecorded GPU")[:80], gpu[:80], step))

    def carry_green_parts(self, vendor, dest, run_cols, asked, keys, tag, gpu):
        """THE GREEN PARTS of a fetched gate job, each put in THE CARRY under the key it was submitted with, also when
        another part of the job is red (a fix then reruns only that part): a column whose own run exited 0 over the
        staged library bytes with no owed lane, and the installed smoke when its verdict line is green; each with the
        GPU it ran on (GPU). A part that ran red drops a green entry of the same key (carry_drop). (The job's inputs
        were checked to be the staged ones before this.)"""
        ran_files = sorted(Path(dest).rglob("core-verify/columns.json"))
        ran = json.loads(ran_files[-1].read_text()) if ran_files else {}
        for c in run_cols:
            rec = (ran.get("columns") or {}).get(c) or {}
            reports = sorted(Path(dest).rglob("core-verify/%s/core-verify.json" % c))
            try:
                owed = CC.held_lanes(json.loads(reports[-1].read_text())) if reports else ["no report"]
            except (OSError, ValueError):
                owed = ["unreadable report"]
            if rec.get("rc") == 0 and reports and not owed \
                    and rec.get("library_sha256") == self.library_sha(COLUMNS[c][1]):
                self.carry_put("column:" + c, keys.get("column:" + c), report=reports[-1],
                               record=reports[-1].parent / "column.record.json.gz", tag=tag, gpu=gpu)
            elif "rc" in rec:
                self.carry_drop("column:" + c, keys.get("column:" + c))
        if asked.get("smoke"):
            verdict = self.gate_parts(dest).get("smoke") or ""
            if verdict == "green":
                self.carry_put("smoke:" + vendor, keys.get("smoke:" + vendor), tag=tag, gpu=gpu)
            elif verdict.startswith("red"):
                self.carry_drop("smoke:" + vendor, keys.get("smoke:" + vendor))

    def step_gate_nvidia(self):
        return self.gate("nvidia")

    def step_gate_amd(self):
        return self.gate("amd")

    def step_admit(self):
        reports = {c: self.rel / "reports" / ("%s.json" % c) for c in COLUMNS}
        missing = [c for c, p in reports.items() if not p.is_file()]
        if missing:
            raise Owed("the core verify reports of %s" % ", ".join(missing))
        if not ADMIT_TOOL.is_file():
            raise Owed("%s does not exist yet (WIRING: lane verify-in-core)" % ADMIT_TOOL.relative_to(ROOT))
        # THE GATED BYTES (lane w501): the gates ran stage-linux's files, staged before the candidate; nothing is
        # admitted unless they are the candidate's, by sha256
        if not self.done("candidate"):
            raise Owed("the candidate is not sealed yet: the gated wheels are compared with it")
        gated = self.gated_problems()
        if gated:
            raise Failed("admit refuses: the gates did not run the candidate's Linux wheels: %s" % "; ".join(gated[:6]))
        # (audit w501a) THE CARRIED EVIDENCE, re-hashed: every column this freeze took from an earlier one is still the
        # kept bytes, and this freeze's report is those bytes; a carried pointer to a deleted or edited file refuses
        carried = self.carried_problems()
        if carried:
            raise Failed("admit refuses: carried evidence is not what was kept: %s" % "; ".join(carried[:6]))
        cmd = [PY, ADMIT_TOOL, "--version", self.version, "--out", self.rel / "admit.json"]
        for c, p in sorted(reports.items()):
            cmd += ["--report", "%s=%s" % (c, p)]
        run(cmd, self.rel / "logs" / "admit.log")
        ok, reasons = self.ledger()
        if not ok:
            raise Failed("the release ledger over the core verify records: " + "; ".join(reasons)[:600])
        # the admitted columns join THE EVIDENCE TABLE of the frozen commit (its `verify <column>` rows; every other row
        # and log kept), which the publish step's gate reads over every column
        rc, line = VT.add_columns(self.repo, reports, self.commit)
        if rc != 0:
            raise Failed("the evidence table with the admitted columns: %s" % line)
        return "every identical lane agrees across %s; ledger %s passed; the columns joined %s/verdicts.tsv" % (
            ", ".join(sorted(reports)), self.rel / "ledger.json", LATEST_DIR)

    def carried_problems(self):
        """(audit w501a) What is wrong with the evidence this freeze CARRIED (state["carried"]): for a column, its kept
        report and record must still be there with the sha256 kept, this freeze's reports/<column>.json must be those
        bytes, and THE CARRY must still hold the entry under the column's key now; for the fast table, its kept table;
        a carried part's entry must be of this version and green (an entry exists only for a green run). [] when all
        hold (or nothing was carried)."""
        problems = []
        carry = self.state.get("carry") or {}
        for part, info in sorted((self.state.get("carried") or {}).items()):
            name = part if ":" in part else "column:" + part
            entry = carry.get(name) or {}
            if not entry or entry.get("version") != self.version or entry.get("key") != info.get("key"):
                problems.append("%s: no green %s of %s under the key it was carried with" % (part, name, self.version))
                continue
            for f in ("report", "record", "table"):
                if info.get(f) and (not Path(info[f]).exists() or self.kept_sha(info[f]) != info.get(f + "_sha256")):
                    problems.append("%s: the kept %s %s is gone or changed" % (part, f, info[f]))
            if part in COLUMNS:
                if info.get("key") != self.column_key(part):
                    problems.append("%s: its key moved since it was carried" % part)
                mine = self.rel / "reports" / ("%s.json" % part)
                if not mine.is_file() or sha256(mine) != info.get("report_sha256"):
                    problems.append("%s: reports/%s.json is not the carried evidence" % (part, part))
        return problems

    def ledger(self):
        """THE LEDGER over the new records (tools/release_core_columns.py): a row per column (its evidence document
        complete, of this version, identical, of its device) and the admission's row (ADMITTED, every column in it,
        each document still the bytes it admitted). Written to ledger.json; (ok, reasons)."""
        reports = {c: self.rel / "reports" / ("%s.json" % c) for c in COLUMNS}
        rows = CC.ledger(self.version, reports, self.rel / "admit.json", required=tuple(COLUMNS))
        (self.rel / "ledger.json").write_text(json.dumps(rows, indent=1, sort_keys=True) + "\n")
        return CC.ready(rows)

    # ---- publication
    def gh_run(self, workflow, inputs, log):
        cmd = ["gh", "workflow", "run", workflow, "--repo", REPO, "--ref", self.candidate_tag]
        for k, v in inputs.items():
            cmd += ["-f", "%s=%s" % (k, v)]
        run(cmd, log)
        time.sleep(10)
        run(["gh", "run", "list", "--repo", REPO, "--workflow", workflow, "--branch", self.candidate_tag,
             "--event", "workflow_dispatch", "--limit", "1", "--json", "databaseId"], log.with_suffix(".list.log"))
        ids = json.loads(log.with_suffix(".list.log").read_text() or "[]")
        if not ids:
            raise Failed("no %s run found for %s" % (workflow, self.candidate_tag))
        run_id = str(ids[0]["databaseId"])
        rc = run(["gh", "run", "watch", run_id, "--repo", REPO, "--exit-status"], log.with_suffix(".watch.log"),
                 check=False)
        if rc != 0:
            raise Failed("%s run %s did not pass (%s)" % (workflow, run_id, log.with_suffix(".watch.log")))
        return run_id

    # (byte_lm_receipt, the byte-LM evidence gate's receipt uploaded with the candidate, went 2026-12-15: the 128-step
    # byte LM is the release check tests/native/release_byte_lm_check.mojo, a native check of the release tier, so
    # VT.release_gate below requires it passed for the frozen commit with every other native check)

    def step_publish(self):
        target = self.args.publish
        if not target:
            return "skipped (no --publish)"
        for s in ("audit", "smoke-macos", "candidate", "toolbox", "gate-nvidia", "gate-amd", "admit"):
            if not self.done(s):
                raise Owed("%s has not passed: nothing is published before every gate and the verification" % s)
        # (audit w501a) the gated bytes and the carried evidence read again: admit's refusals hold at publication too (a
        # step redone between the two is not passed over); (lane w505) and each fast table is still the gate's own
        again = self.gated_problems() + self.carried_problems() + [
            p for vendor in GATE_COLUMNS for p in self.fast_owed(vendor)]
        if again:
            raise Failed("the release gate blocks publication: %s" % "; ".join(again[:6]))
        # the ledger read again from the records themselves (a step's "done" is not the evidence)
        ok, reasons = self.ledger()
        if not ok:
            raise Failed("the release ledger blocks publication: " + "; ".join(reasons)[:600])
        # THE RELEASE GATE over every device column (tools/ops/verdict_table.py release_gate): the evidence table of
        # exactly the frozen commit, with every native check, the C program's replay of every case, the nine
        # languages' forms rows, every unit's verify on the CPU and the admitted columns cpu, metal, cuda, ptx and hip
        # passed, and each language's install check of this release's package executed at the frozen commit over these
        # very wheels (verdict_table.install_gate with the digest of dist/linux/SHA256SUMS; AGENTS.md part 2 "One
        # install check per language at the release"; build-linux wrote the rows), the brew row of the macOS wheel
        # (the digest of dist/macos/SHA256SUMS; smoke-macos wrote it), and the MATLAB toolbox's row, made of the
        # candidate's native archives (the digest of NATIVE-SHA256SUMS; .github/workflows/matlab-toolbox.yml's result,
        # written with `verdict_table.py install --unit mltbx`: docs/release/MATLAB.md). No waiver.
        # DEVICES (2026-12-15): the release checks' rows of the device tables too, each passed for the frozen commit
        # (verdict_table.release_device_gate; the GPU columns of the byte LM, the pretrained network, the tokenizer and
        # the tree import); the gates wrote those tables in their own box jobs (lane w507: write_devices)
        ok, problems = VT.release_gate(self.repo, self.commit, tuple(COLUMNS), install=self.linux_artifacts(),
                                       brew=self.macos_artifacts(), native=self.native_artifacts(), devices=True)
        if not ok:
            raise Failed("the release gate blocks publication (%s/verdicts.tsv; %d items): %s" % (
                LATEST_DIR, len(problems), "; ".join(problems[:15])
                + ("; and %d more" % (len(problems) - 15) if len(problems) > 15 else "")))
        # (lane w22-tools) the gated verdict table travels WITH the candidate: release-provenance.yml gates it again for
        # its checkout's commit (the candidate tag's) before any upload, so a dispatch of that workflow by hand cannot
        # publish bytes whose release run did not pass (it checked only that the wheels were the candidate's)
        # (with the device tables the gate read: release-provenance.yml gates them again, --devices)
        directory = self.repo / LATEST_DIR
        self.seal_candidate([directory / "verdicts.tsv", directory / VT.INSTALL_TABLE,
                             *(directory / VT.column_table(c) for c in VT.device_columns_in(directory))])
        # TESTPYPI BEFORE PYPI (audit cicd-eval, 2026-12-10; restores v0.9.0's testpypi-rehearsal, which ran inside
        # `--publish pypi` before the first real upload: "everything that can be checked before the real publish is
        # checked before it", Andrew 2026-11-06). The same bytes (manifest) go to TestPyPI first, once: a TestPyPI
        # publish of this manifest already recorded (an earlier `--publish testpypi` or an earlier pypi attempt) is
        # not repeated ("every check runs once per content").
        manifest = self.state["manifest_sha256"]
        if target == "pypi" and (self.state.get("testpypi") or {}).get("manifest_sha256") != manifest:
            tp = self.gh_run("release-provenance.yml", {"publish": "testpypi", "candidate_tag": self.candidate_tag,
                                                        "manifest_sha256": manifest},
                             self.rel / "logs" / "publish-testpypi.log")
            self.state["testpypi"] = {"manifest_sha256": manifest, "run_id": tp}
            self.save()
        run_id = self.gh_run("release-provenance.yml", {"publish": target, "candidate_tag": self.candidate_tag,
                                                        "manifest_sha256": manifest},
                             self.rel / "logs" / ("publish-%s.log" % target))
        if target == "testpypi":
            self.state["testpypi"] = {"manifest_sha256": manifest, "run_id": run_id}
        return "published to %s (run %s)" % (target, run_id)

    def step_published(self):
        if self.args.publish != "pypi":
            return "skipped (not published to PyPI)"
        if not self.done("publish") or self.state["steps"]["publish"].get("publish") != "pypi":
            raise Owed("PyPI publication has not passed")
        run_id = self.gh_run("published-check.yml", {"version": self.version, "candidate_tag": self.candidate_tag},
                             self.rel / "logs" / "published.log")
        return "published check passed (run %s)" % run_id

    def crates_published(self):
        """The crates of this release already on crates.io (state["crates"]: written after each `cargo publish`)."""
        rec = self.state.get("crates") or {}
        return list(rec.get("published") or []) if rec.get("version") == self.version else []

    def crates_index_lists(self, crate, version):
        """True when crates.io's sparse index lists VERSION of CRATE (its file: <2 letters>/<2 letters>/<name> for a
        name of four letters or more), the index cargo resolves `=VERSION` from."""
        import urllib.request
        url = "%s/%s/%s/%s" % (CRATES_INDEX, crate[:2], crate[2:4], crate)
        try:
            with urllib.request.urlopen(url, timeout=30) as fh:
                lines = fh.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return False
        return any(json.loads(ln).get("vers") == version for ln in lines if ln.strip())

    def step_crates(self):
        """THE RUST CRATES ON crates.io (docs/release/RUST.md), only when asked: `--crates` with `--publish pypi`, and
        a credential cargo can find itself (cargo_credential_source: CARGO_REGISTRY_TOKEN in the environment, or a
        credential provider of cargo's own configuration such as the macOS Keychain; this tool never reads, prints or
        stores the token: only cargo does). From a clean worktree of the
        frozen commit (cargo packs what git holds there): mojolearn-sys first, then crates.io's index is read until it
        lists that version, then mojolearn, which requires exactly it. `--no-verify`: these crates were packed and built
        from scratch at the frozen commit by the rust install check (`cargo publish --dry-run --workspace`, over the
        release's native archive), whose row the publish gate required; the sources are the same (only the Cargo.lock
        cargo writes into each .crate is resolved again), so they are not built again ("every check runs once per
        content"), and the Mac needs no library for this step. A published version is permanent (never overwritten or
        deleted; only yanked), so this comes after the PyPI publication and its check. Resumable: each crate is
        recorded as published as soon as cargo says so, and a recorded crate is not sent again; a crate whose version
        crates.io already has (a run stopped between the upload and the record) fails its `cargo publish`, which is
        read as published only on cargo's or crates.io's words for that or when the index lists the version."""
        if not getattr(self.args, "crates", False):
            return "skipped (no --crates: the Rust crates are published only when asked, docs/release/RUST.md)"
        if self.args.publish != "pypi" or not self.done("published"):
            raise Owed("the crates go to crates.io after the PyPI publication and its check (published, --publish "
                       "pypi): a crates.io version is permanent")
        if not cargo_credential_source():
            raise Owed("no crates.io credential for cargo: CARGO_REGISTRY_TOKEN is not in the environment, cargo's "
                       "home holds no credentials.toml, and its config.toml names no credential provider beside "
                       "cargo:token (docs/release/RUST.md)")
        if not shutil.which("cargo"):
            raise Failed("no cargo on PATH (the crates are published with `cargo publish`)")
        try:
            version = CV.cargo_version(self.version)
        except ValueError as e:
            raise Failed(str(e))
        tree = self.rel / "crates-tree"
        if tree.exists():
            git("worktree", "remove", "--force", str(tree), check=False)
            shutil.rmtree(tree, ignore_errors=True)
        git("worktree", "add", "--detach", str(tree), self.commit)
        try:
            for crate in CRATES:
                if crate in self.crates_published():
                    continue
                if crate != CRATES[0]:
                    # the crate before it must be in the index cargo resolves from (cargo publish waits for it too,
                    # but only for a while): read it for up to ten minutes
                    deadline = time.time() + 600
                    while not self.crates_index_lists(CRATES[0], version):
                        if time.time() > deadline:
                            raise Owed("crates.io's index does not list %s %s yet: run the step again" % (
                                CRATES[0], version))
                        time.sleep(15)
                log = self.rel / "logs" / ("crates-%s.log" % crate)
                rc = run(["cargo", "publish", "-p", crate, "--no-verify"], log, check=False, cwd=tree / "rust")
                text = log.read_text(errors="replace")
                # a failed publish of a version crates.io already has (an earlier upload whose record was lost, or an
                # upload that went through before the connection failed) is published: cargo's or crates.io's own words
                # for it ("crate <name>@<v> already exists on crates.io index", "... is already uploaded"), else the
                # index itself. Any other failure (a refused manifest, a network error before the upload) stops here
                if rc != 0 and not ("already exists on crates.io" in text or "is already uploaded" in text
                                    or self.crates_index_lists(crate, version)):
                    raise Failed("cargo publish -p %s failed (rc %d, %s): %s" % (
                        crate, rc, log, " | ".join(text.splitlines()[-5:])))
                self.state["crates"] = {"version": self.version, "cargo_version": version,
                                        "published": self.crates_published() + [crate]}
                self.save()
        finally:
            git("worktree", "remove", "--force", str(tree), check=False)
        return "crates.io: %s %s (permanent; logs %s)" % (" and ".join(CRATES), version, self.rel / "logs")

    def step_record(self):
        if self.args.publish != "pypi":
            return "skipped (not published to PyPI)"
        if not self.done("published") or self.state["steps"]["published"].get("publish") != "pypi":
            raise Owed("the PyPI installation check has not passed")
        # A failure in the last GitHub edit happens AFTER both tags have been pushed.
        # Retrying record must not write the evidence or create the same tags again.
        receipt = self.state.get("tags_pushed", {})
        if receipt.get("commit") != self.commit or receipt.get("tag") != self.candidate_tag:
            summary = self.record_and_tag()
            # (audit w505a) the evidence commit (the frozen tree's HEAD right after record_and_tag committed and pushed
            # it to the freeze branch): what move_main fast-forwards main to, also on a rerun
            receipt = dict(commit=self.commit, tag=self.candidate_tag, summary=summary,
                           evidence=self.repo_git("rev-parse", "HEAD"))
            self.state["tags_pushed"] = receipt
            self.save()
        rc = run(["gh", "release", "edit", self.candidate_tag, "--repo", REPO, "--prerelease=false", "--latest",
                  "--title", "Mojolearn %s" % self.version], self.rel / "logs" / "release-final.log", check=False)
        if rc:
            raise Failed("tags pushed, but GitHub promotion failed. See release-final.log and retry the record step")
        return "%s; %s" % (receipt["summary"], self.move_main())

    def move_main(self):
        """MAIN MOVES HERE AND NOWHERE ELSE IN THIS TOOL (lane w505; AGENTS.md "Main moves only to a commit whose CPU
        run is green", 2026-12-18). The freeze works from the integration branch (freeze-commit pushes HEAD to its own
        branch and the freeze branch; it never touches main), and after the publication main is moved, FAST-FORWARD
        ONLY, to the evidence commit on the freeze branch: the frozen commit (its release run green, every gate passed)
        plus docs/tests/latest/ and the evidence set, so main's tip is that evidence's own commit. A push git refuses
        (main has commits the freeze branch lacks) moves nothing and leaves the step OWED, naming the branch to merge by
        hand (rule files and plans may be on main: AGENTS.md); a rerun tries again and repeats nothing else (the tags and
        the evidence commit are recorded). Never a force push."""
        moved = self.state.get("main_moved") or {}
        branch = self.freeze_branch
        if moved.get("commit") == self.commit:
            return "main at %s (the evidence commit of %s)" % (moved.get("to", "?")[:12], branch)
        # (audit w505a) THE EVIDENCE COMMIT as the record step made it (its receipt), never the frozen tree's HEAD: a
        # rerun of the record step after a refused fast-forward runs ensure_tree first, which finds the tree one commit
        # past the frozen commit and moves it back, so HEAD would have pushed main to the frozen commit WITHOUT the
        # evidence. A receipt without it (written before) takes the freeze branch's tip on origin. Either way the tip
        # must descend from the frozen commit
        tip = (self.state.get("tags_pushed") or {}).get("evidence") or ""
        if not tip:
            listed = git("ls-remote", "origin", "refs/heads/" + branch, check=False).split()
            tip = listed[0] if listed else ""
        if not re.fullmatch(r"[0-9a-f]{40}", tip) or subprocess.run(
                ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", self.commit, tip]).returncode != 0:
            raise Failed("main was NOT moved: the evidence commit of %s (%s) is not known or does not descend from the "
                         "frozen %s" % (branch, tip[:12] or "none", self.commit[:12]))
        try:
            git("push", "-q", "origin", "%s:refs/heads/main" % tip)
        except subprocess.CalledProcessError as e:
            # (audit w505a) after the hand merge this message asks for, origin's main HOLDS the evidence commit and a
            # push of it would move main back (refused for ever): read origin's main and take that as moved
            try:
                git("fetch", "-q", "origin", "+refs/heads/main:refs/remotes/origin/main")
                held = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", tip,
                                       "refs/remotes/origin/main"]).returncode == 0
            except subprocess.CalledProcessError:
                held = False
            if held:
                self.state["main_moved"] = dict(commit=self.commit, to=tip, at=now(), merged=True)
                self.save()
                return "main already holds the evidence commit %s of %s (merged by hand)" % (tip[:12], branch)
            raise Owed("published and tagged; main was NOT moved: the fast-forward of main to %s (%s) was refused (%s). "
                       "Merge %s into main by hand (never a force push), then rerun the record step" % (
                           tip[:12], branch, ((e.stderr or "") if isinstance(e.stderr, str) else "").strip()[-200:],
                           branch))
        self.state["main_moved"] = dict(commit=self.commit, to=tip, at=now())
        self.save()
        return "main fast-forwarded to %s (the evidence commit of %s)" % (tip[:12], branch)

    def record_and_tag(self):
        # THE RELEASE EVIDENCE SET (tools/release_evidence_set.py): the core records of the one verification (every
        # column's evidence document, the admission, the ledger, the references' summary), the audit, the sums and
        # the steps, at the one fixed directory, written only when the records still pass the ledger
        import release_evidence_set as ES
        # (lane w501) in THE FROZEN TREE, on the freeze branch: the evidence commit's parent is the frozen commit, and a
        # commit on the release checkout's branch meanwhile changes nothing here; step_record then fast-forwards main to
        # this evidence commit (move_main)
        out = self.repo / ES.EVIDENCE_DIR
        try:
            manifest = ES.write_set(self.evidence_context(), self.repo)
        except ES.EvidenceError as e:
            raise Failed(str(e))
        self.repo_git("add", "-A", str(out))
        # the release run's logs and verdict table (docs/tests/latest/, written after the freeze: AGENTS.md "Test
        # results in the repository: the latest release run only"), committed with the evidence
        self.repo_git("add", "-A", LATEST_DIR)
        # (the byte-LM record's re-check went 2026-12-15 with verification/records/byte_lm: its run is the release
        # check release_byte_lm_check, a row of docs/tests/latest/ added above)
        # (audit w501a) a record step retried after its commit and before its push commits nothing new (git commit with
        # nothing staged fails): the commit is made only when something is staged
        if subprocess.run(["git", "-C", str(self.repo), "diff", "--cached", "--quiet"]).returncode != 0:
            self.repo_git("commit", "-q", "-m", "Release evidence for %s" % self.version)
        try:
            if self.repo == ROOT:
                git("push", "-q", "origin", "HEAD")
            else:
                self.repo_git("push", "-q", "origin", "HEAD:refs/heads/%s" % self.freeze_branch)
        except subprocess.CalledProcessError as e:
            # (audit w505a) was uncaught (a traceback); the retry keeps the tree with its evidence commit (ensure_tree
            # evidence_on) and commits nothing new
            raise Failed("the evidence commit was not pushed to %s: %s; retry the record step" % (
                self.freeze_branch, ((e.stderr or "") if isinstance(e.stderr, str) else "").strip()[-300:]))
        # the release's tag and THE GO MODULE's (docs/release/GO.md: github.com/mojolearn/mojolearn/go/mojolearn lives
        # in the repository's go/mojolearn, so its versions are the tags go/mojolearn/v<semver>), both on the frozen
        # commit, pushed together. Once anyone fetches a Go tag, the Go module proxy and the checksum database keep its
        # contents for ever: a tag is never moved, deleted or reused, a fix is a new version. --atomic: both tags land
        # or neither (never the release's tag without the module's)
        go_tag = go_module_tag(self.version)
        for t in ("v" + self.version, go_tag):
            # (audit w505a) a retry after a failed push finds its own local tags: taken when they name the frozen
            # commit (`git tag` refused them, uncaught); a tag of another commit is never moved
            have = git("rev-parse", "-q", "--verify", "refs/tags/%s^{commit}" % t, check=False)
            if have and have != git("rev-parse", self.commit + "^{commit}"):
                raise Failed("the tag %s exists at %s, not the frozen %s: never moved" % (t, have[:12], self.commit[:12]))
            if not have:
                git("tag", t, self.commit)
        try:
            git("push", "-q", "--atomic", "origin", "v" + self.version, go_tag)
        except subprocess.CalledProcessError as e:
            raise Failed("the tags v%s and %s were not pushed: %s; retry the record step" % (
                self.version, go_tag, ((e.stderr or "") if isinstance(e.stderr, str) else "").strip()[-300:]))
        return "evidence committed (%d items, branch %s); tagged v%s and %s at %s" % (
            len(manifest["items"]), self.freeze_branch, self.version, go_tag, self.commit[:12])

    def evidence_context(self):
        """tools/release_evidence_set.py's view of this release: the core records and what the steps left."""
        import release_evidence_set as ES
        refs_text = git("show", "%s:src/core/verify_references.json" % self.commit, check=False)
        refs = None
        if refs_text:
            refs = self.rel / "record-references.json"
            refs.write_text(refs_text + "\n")
        published = sorted((self.rel / "published").rglob("published-report.json")) \
            if (self.rel / "published").is_dir() else []
        return ES.Context(
            version=self.version, commit=self.commit, tooling_commit=git("rev-parse", "HEAD"),
            date=dt.date.today().isoformat(), rel=self.rel,
            columns={c: self.rel / "reports" / ("%s.json" % c) for c in COLUMNS},
            records={c: self.rel / "records" / ("%s.record.json.gz" % c) for c in COLUMNS},
            admit=self.rel / "admit.json", ledger=self.rel / "ledger.json", references=refs,
            references_ref="%s:src/core/verify_references.json" % self.commit if refs else "",
            publish=self.args.publish or "", published=sorted(p.name for p in self.wheels()),
            wheels={p.name: p for p in self.wheels()}, steps=dict(self.state.get("steps") or {}),
            audit=self.rel / "audit.json", sums=self.rel / "SHA256SUMS", keys_bundle=self.rel / CC.KEYS_BUNDLE,
            published_check=published[-1] if published else None,
            logs=[self.rel / "logs"], box_tags=[st["tag"] for st in self.state["steps"].values() if st.get("tag")],
            # (audit w501a) where every carried part came from (its freeze, box tag, GPU, key and the sha256 of the kept
            # evidence, which is this set's core-verify/<column>.json itself): the published record stands alone
            tools=dict(release_capi_py_sha256=sha256(Path(__file__)), candidate=self.candidate_tag,
                       carried=dict(self.state.get("carried") or {})))

    # ---- driver
    def go(self):
        order = STEPS if not self.args.only else tuple(s for s in STEPS if s in self.args.only.split(","))
        if getattr(self.args, "status", False):
            # WHERE THE RELEASE STANDS (tools/release_status.py): reads the state, runs and changes nothing
            for line in STATUS.lines(self):
                print(line)
            return 0
        # --redo <step>: its record is dropped and nothing is carried for it (every part of it runs). --retry <step>
        # (lane w506): its record is dropped and THE CARRY stands: the step is submitted again with unchanged inputs and
        # runs only what is not carried. The answer to an infrastructure failure (a box that died, a fetch that failed,
        # a runner GitHub did not give): never a re-freeze
        retry = [s for s in (getattr(self.args, "retry", "") or "").split(",") if s]
        for s in (self.args.redo.split(",") if self.args.redo else []) + retry:
            self.state["steps"].pop(s, None)
        self.save()
        if self.args.plan:
            for s in STEPS:
                st = self.state["steps"].get(s) or {}
                print("%-17s %-6s %s" % (s, st.get("status", "owed"), st.get("line", "")))
            for line in self.carry_plan():
                print(line)
            print("\nTHE PREFLIGHT (preflight: each step's preconditions here, nothing run):")
            for s, ok, line in preflight(self.version, self.fast_pass_asked, bool(getattr(self.args, "crates", False))):
                print("  %-17s %-4s %s" % (s, "ok" if ok else "RED", line))
            # THE COST of what is left (lane w506): the machine, the time of earlier runs, what overlaps
            for line in STATUS.cost_lines(self):
                print(line)
            return 0
        bad = 0
        # AUDIT cicd-eval (2026-12-10): publish, published and record are done FOR ONE --publish target. They were done
        # for any: a `--publish testpypi` run marked them done (published and record as "skipped (not published to
        # PyPI)"), so the later `--publish pypi` run skipped the PyPI upload, the published check and the evidence set.
        # Done for PyPI is done for every later run (a rerun without --publish never redoes or overwrites it)
        by_target = ("publish", "published", "record")
        for s in order:
            rec = (self.state["steps"].get(s) or {}).get("publish")
            # the crates step done as "skipped (no --crates)" is not done for a later run that asks for the crates
            asked = (s == "crates" and getattr(self.args, "crates", False)
                     and self.crates_published() != list(CRATES))
            # (lane w505) a fast-pass step done as "skipped (no --fast-pass)" runs when a later run asks for it before
            # the freeze
            asked = asked or (s == "fast-pass" and self.fast_pass_asked and not self.commit
                              and (self.state.get("fast_pass") or {}).get("status") != "green")
            if self.done(s) and not asked and (s not in by_target or rec == "pypi"
                                               or rec == (self.args.publish or None)):
                print("== %s: done (%s)" % (s, self.state["steps"][s]["line"]))
                continue
            needs_commit = s not in PRE_FREEZE
            if needs_commit and not self.commit:
                print("== %s: owed (not frozen)" % s)
                continue
            # THE PREFLIGHT (lane w505), once, before the first step that submits anything for a freeze (the fast pass
            # when asked: its CPU job is the release run; else freeze-commit)
            if s in ("fast-pass", "freeze-commit") and (s == "freeze-commit" or self.fast_pass_asked) \
                    and (not self.commit or getattr(self.args, "refreeze", False)) \
                    and not getattr(self, "_preflighted", False):
                if not self.preflight_ok(s):
                    bad = 1
                    break
                self._preflighted = True
            try:
                if needs_commit and self.uses_tree:
                    # THE FROZEN TREE (lane w501): every step after the freeze reads and writes a clean worktree of
                    # exactly the frozen commit (made once, then reused)
                    self.ensure_tree()
                line = getattr(self, "step_" + s.replace("-", "_"))()
                prev = self.state["steps"].get(s) or {}
                kept = {k: v for k, v in prev.items() if k in KEPT}
                if s in by_target:
                    kept["publish"] = self.args.publish or None
                self.mark(s, "done", line, **kept)
                print("== %s: done (%s)" % (s, line))
            except Owed as e:
                prev = self.state["steps"].get(s) or {}
                self.mark(s, "owed", str(e), **{k: v for k, v in prev.items() if k in KEPT})
                print("== %s: %s (%s)" % (s, STATUS.state_of(self.state["steps"][s])[0].lower(), e))
                if s == "publish":
                    # No published checks, crate uploads or version tags until publication succeeds.
                    bad = 1
                    break
            except Failed as e:
                prev = self.state["steps"].get(s) or {}
                kind = STATUS.kind_of("failed", str(e), getattr(e, "kind", ""))
                self.mark(s, "failed", str(e), kind=kind, **{k: v for k, v in prev.items() if k in KEPT})
                print("== %s: FAILED [%s] (%s)%s" % (s, kind, e, ("; the inputs are unchanged: `--retry %s` runs it again, "
                                                                  "nothing is re-frozen" % s) if kind == "infrastructure" else ""))
                bad = 1
                if s in PRE_FREEZE or s in ("candidate", "publish", "published"):
                    break
        return bad

    def preflight_ok(self, step):
        """THE PREFLIGHT before a freeze (lane w505): every step's preconditions on this machine (preflight); a red row
        marks STEP (the first that would submit something) failed, naming each, and nothing is frozen, built or
        submitted. True when all pass."""
        rows = preflight(self.version, self.fast_pass_asked, bool(getattr(self.args, "crates", False)))
        bad = ["%s: %s" % (s, line) for s, ok, line in rows if not ok]
        if bad:
            prev = self.state["steps"].get(step) or {}
            self.mark(step, "failed", "the preflight: " + "; ".join(bad),
                      **{k: v for k, v in prev.items() if k in KEPT})
            print("== %s: FAILED (the preflight: %s)" % (step, "; ".join(bad)))
            return False
        return True


class Candidate(Release):
    """`release candidate --commit <sha>`: a measurement build (wheels of a commit), never a release candidate: it
    runs build-linux only, in its own state directory, and touches no tag, no main and no index. (Its native-checks
    step went with tools/release_native_checks.py: a commit's checks are the `affected` tier,
    tools/cpu_central.sh check <sha>, and the release's are the release tier the freeze gates.)"""

    #: (lane w501) a measurement build works in the checkout: it has no freeze, no freeze branch and no frozen tree
    uses_tree = False

    def __init__(self, args):
        super().__init__(args)
        self.dir = EVIDENCE / "measurement-builds" / args.commit[:12]
        self.state_path = self.dir / "capi-state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.is_file() else {"steps": {}}
        self.state["commit"] = args.commit
        self.version = read_versions()["adapter"]

    # (its step_build_linux, which dispatched verify-smoke.yml and adapter-tests.yml for every measurement build, is
    # gone: both are release-only, Release.dispatch_release_workflows; lane w13-ci, 2026-12-12)


def preflight(version, fast_pass=False, crates=False):
    """THE RELEASE TOOL'S PREFLIGHT (lane w505, w502's NEED 1): [(step, ok, line)] for every step of STEPS, each step's
    own preconditions on this machine read WITHOUT running the step (no box, no build, no GitHub write, no network but
    nothing: files, PATH, the checkout's git refs). tools/release_rehearsal.py's unit release-tool-preflight calls it
    and the release runs it once before freeze-commit (go()): a red row stops the freeze, before anything is built.
    The rehearsal's own units prove what needs GitHub or credentials (gh-auth, workflows, pypi-environments,
    cargo-credential, r2-access, box-keys): the two never check one thing twice. PARALLEL PLAN: one thread a step
    (each reads a few files)."""
    def need(paths):
        return [p for p in paths if not (ROOT / p).exists()]

    def row(step):
        try:
            if step == "freeze-version":
                if not VERSION_RE.match(version):
                    return False, "%s is not a release version (0.9.2, 0.9.2rc1)" % version
                return True, "the Go module's tag would be %s" % go_module_tag(version)
            if step == "freeze-changelog":
                text = (ROOT / "CHANGELOG.md").read_text() if (ROOT / "CHANGELOG.md").is_file() else ""
                ok = bool(re.search(r"^## %s\b" % re.escape(version), text, re.M))
                return ok, "CHANGELOG.md %s `## %s`" % ("has" if ok else "has no", version)
            if step == "fast-pass":
                missing = need([FAST_PASS_TOOL, "tools/nvidia_central.sh", "tools/do_amd_steward.sh"])
                if missing:
                    return False, "missing %s" % ", ".join(missing)
                return True, ("asked: the NVIDIA pod and the AMD droplet must be up before the run (it rents nothing)"
                              if fast_pass else "not asked (--fast-pass)")
            if step == "freeze-commit":
                branch = git("rev-parse", "--abbrev-ref", "HEAD", check=False)
                if branch in ("", "HEAD"):
                    return False, "the checkout is on a detached HEAD: freeze-commit pushes HEAD to its branch (check " \
                                  "out the integration branch)"
                if branch == "main":
                    return False, "the checkout is on main: a freeze works from the integration branch (AGENTS.md " \
                                  "\"Main moves only to a commit whose CPU run is green\")"
                return True, "on branch %s; tools/cpu_central.sh check <sha> release%s" % (
                    branch, " --fast-pass" if fast_pass else "")
            if step in ("build-linux", "stage-linux"):
                missing = need(["tools/cpu_central.sh", "tools/column_records.py", "tools/box_persist.py"])
                missing += [] if shutil.which("gh") else ["gh on PATH"]
                return not missing, ("missing %s" % ", ".join(missing)) if missing else "the CPU box tools and gh"
            if step in ("gate-nvidia", "gate-amd"):
                tool = "tools/nvidia_central.sh" if step == "gate-nvidia" else "tools/do_amd_steward.sh"
                missing = need([tool, COLUMN_JOB, GATE_JOB, "tools/ops/core_verify_column.sh",
                                "bench/results/dataset_store/manifest.tsv"])
                return not missing, ("missing %s" % ", ".join(missing)) if missing else "%s, %s, %s" % (
                    tool, COLUMN_JOB, GATE_JOB)
            if step == "build-macos":
                if sys.platform != "darwin":
                    return False, "the Apple libraries are built on this Mac only (%s is not macOS)" % sys.platform
                missing = need([APPLE_BUILD, "tools/ops/native_archive.py", "tools/ops/capi_wheel.py"])
                return not missing, ("missing %s" % ", ".join(missing)) if missing else \
                    "%s in the background (its own worktree, its unit store)" % APPLE_BUILD
            if step == "audit":
                return (ROOT / "tools/ops/capi_wheel.py").is_file(), "tools/ops/capi_wheel.py audit"
            if step == "candidate":
                return bool(shutil.which("gh")), "gh %s" % ("on PATH" if shutil.which("gh") else "not on PATH")
            if step == "toolbox":
                wf = ROOT / ".github" / "workflows" / TOOLBOX_WORKFLOW
                text = wf.read_text() if wf.is_file() else ""
                ok = bool(re.search(r"^\s+token:\s*$", text, re.M)) and "inputs.token" in text
                return ok, "%s %s the input `token` in its run-name" % (TOOLBOX_WORKFLOW, "takes" if ok else
                                                                       "does not take")
            if step == "smoke-macos":
                if sys.platform != "darwin":
                    return False, "smoke-macos runs on this Mac (%s is not macOS)" % sys.platform
                missing = need(["tools/mac_slot.py", "tools/ops/install_checks.sh"])
                missing += [] if shutil.which("brew") else ["brew on PATH (the brew row)"]
                return not missing, ("missing %s" % ", ".join(missing)) if missing else "the Metal lock, brew"
            if step == "admit":
                return ADMIT_TOOL.is_file(), str(ADMIT_TOOL.relative_to(ROOT))
            if step in ("publish", "published"):
                wf = "release-provenance.yml" if step == "publish" else "published-check.yml"
                ok = (ROOT / ".github" / "workflows" / wf).is_file()
                return ok, ".github/workflows/%s %s" % (wf, "present" if ok else "missing")
            if step == "crates":
                if not crates:
                    return True, "not asked (--crates)"
                where = cargo_credential_source()
                ok = bool(where) and bool(shutil.which("cargo"))
                return ok, "cargo %s; credential: %s" % ("on PATH" if shutil.which("cargo") else "not on PATH",
                                                         where or "none")
            if step == "record":
                return True, "tags v%s and %s; main fast-forwarded to the evidence commit (move_main)" % (
                    version, go_module_tag(version))
            return False, "no preflight for %s" % step
        except (Failed, OSError, ValueError, subprocess.CalledProcessError) as e:
            return False, str(e)[:300]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(STEPS), os.cpu_count() or 1))) as pool:
        rows = list(pool.map(row, STEPS))
    return [(s, bool(ok), line) for s, (ok, line) in zip(STEPS, rows)]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["candidate"]:
        ap = argparse.ArgumentParser(prog="release candidate")
        ap.add_argument("--commit", required=True)
        ap.add_argument("--modes", default="")
        ap.add_argument("--redo", default="")
        args = ap.parse_args(argv[1:])
        args.commit = git("rev-parse", "--verify", args.commit + "^{commit}")
        args.version, args.only, args.plan, args.publish, args.macos_libs, args.refreeze, args.record_all = (
            "", "build-linux", False, None, "", False, False)
        args.crates = False   # a measurement build never publishes crates (and runs build-linux only)
        args.fast_pass = False   # (lane w505) nor runs the pre-freeze fast pass
        return Candidate(args).go()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("version")
    ap.add_argument("--plan", action="store_true", help="the steps and their state; runs nothing")
    ap.add_argument("--publish", choices=("testpypi", "pypi"))
    ap.add_argument("--crates", action="store_true",
                    help="with --publish pypi and CARGO_REGISTRY_TOKEN set: publish the Rust crates to crates.io "
                         "(permanent; docs/release/RUST.md)")
    ap.add_argument("--only", default="", help="comma list of steps to run")
    ap.add_argument("--redo", default="", help="comma list of steps whose record is discarded first")
    ap.add_argument("--retry", default="",
                    help="comma list of steps to submit again with unchanged inputs (after an infrastructure failure): "
                         "what is carried stays carried, nothing is re-frozen")
    ap.add_argument("--status", action="store_true",
                    help="where the release stands, by device and part (tools/release_status.py); runs nothing")
    ap.add_argument("--refreeze", action="store_true", help="move the frozen commit to HEAD")
    ap.add_argument("--macos-libs", default="", help="the Apple core libraries of the frozen commit")
    ap.add_argument("--modes", default="", help="identical,fast (default both)")
    # lane changed-only (2026-12-10; AGENTS.md part 4: changed-only is the default, a full record the flag)
    ap.add_argument("--record-all", action="store_true",
                    help="every unit of every column runs (no unit taken from a prior record)")
    # lane w505: the pre-freeze GPU fast pass (the orchestrator brings the NVIDIA pod and the AMD droplet up first)
    ap.add_argument("--fast-pass", action="store_true",
                    help="before the freeze, run the fast checks on the NVIDIA pod and the AMD droplet that are up "
                         "(tools/ops/fast_pass.sh; rents nothing): a fast failure stops the freeze")
    # (audit w505a) the orchestrator's explicit word to take a toolbox whose macOS jobs did not pass (Linux only)
    ap.add_argument("--toolbox-linux-only", action="store_true",
                    help="accept a MATLAB toolbox run whose macOS jobs failed or were never run (the toolbox then "
                         "carries Linux only; said in the toolbox step's record)")
    args = ap.parse_args(argv)
    if not VERSION_RE.match(args.version):
        ap.error("version must look like 0.9.2 (or 0.9.2a1)")
    r = Release(args)
    if args.refreeze:
        # the old freeze set aside (refreeze); THE CARRY stays: a later freeze takes its green parts by their keys
        r.refreeze()
    # Only a real release on the maintainer's machine. Keep inbox data out of the evidence and CI.
    selected = args.only.split(",") if args.only else STEPS
    starting = "freeze-commit" in selected and not r.commit
    publishing = "publish" in selected and args.publish
    if (starting or publishing) and not args.plan and not args.status and not os.environ.get("CI") and REPO == security_inbox.REPO:
        security_inbox.release_notice()
    return r.go()


if __name__ == "__main__":
    raise SystemExit(main())
