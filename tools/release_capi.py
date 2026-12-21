#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE RELEASE of the core's C library and the Python adapter over it (lane old-python-release, 2026-12-08; Andrew:
"MOVE EVERYTHING ... from old python into mojo core", "DO NOT USE OLD PYTHON ONLY CODE").

    pixi run release 0.9.2 --status               where the release stands, by device and part; runs nothing
    pixi run release 0.9.2 --plan                 the steps, what each runs, what is carried, the cost; runs nothing
    pixi run release 0.9.2                        every step up to publication (resumable: a rerun does what is left)
    pixi run release 0.9.2 --retry <step>         a step again with unchanged inputs (a box that died, a fetch that
                                                  failed): what is carried stays carried, nothing is re-frozen
    pixi run release 0.9.2 --publish testpypi|pypi   ... and the publication, the published check, the record
    pixi run release 0.9.2 --publish pypi --crates   ... and the Rust crates on crates.io (cargo finds its credential)
    pixi run release 0.9.2 --publish pypi --tail [--crates] [--channels homebrew,julia]
                                                  after the gate and the sealed candidate, the rest runs on GitHub
                                                  (release-tail.yml, one dispatch); a rerun reads it
    pixi run release 0.9.2 --retool               the checks move to HEAD, the frozen bytes stay: for a commit that
                                                  changes only check programs, this tool, gate scripts or documents
                                                  (what a moved file feeds runs again by its key; the rest is carried)
    pixi run release candidate --commit <sha>     a measurement build: build-linux only (wheels of a commit; never a
                                                  release candidate: no tag, no main, no PyPI)

WHERE THE CODE IS (lane w506, 2026-12-19). This file is the command and nothing else: the tool is the package
tools/release_tool/, one module a subject, each with its own note:
    base.py          the names every part shares (the steps, the columns, the runner files of each key, run, git)
    state.py         the state file, the frozen tree, the freeze branch
    carry.py         THE CARRY: the content keys and what a freeze may take from an earlier one
    freeze.py        freeze-version, freeze-changelog, fast-pass, freeze-commit
    build_linux.py   build-linux          build_macos.py   build-macos, audit, smoke-macos
    candidate.py     stage-linux, candidate, toolbox, and every upload to a GitHub release
    cpu_runners.py   cpu-runners: the CPU columns on GitHub's free runners (cpu-arm64-macos)
    evidence.py      what a gate leaves (reports, linked rows, fast table) and the plan of one gate
    gates.py         gate-nvidia, gate-amd
    fast_rows.py     a gate's fast rows, kept per check
    publication.py   admit, publish, published, crates, record
    channels.py      THE SEAL, the channel ref, ONE readiness gate for every channel, --hold, the channels' order
    tail.py          --tail: the publication's last stages handed to GitHub (release-tail.yml)
    unchanged.py     --plan --expect-unchanged: an unchanged release compiles and verifies nothing, as a proof
    status.py        --status, the cost lines of --plan, the kinds of a failure
    driver.py        the Release object, the order of the steps, the preflight, the command line
A change to one module moves no other step's carry key: the keys hash the files a step's job reads on its machine
(base.py COLUMN_RUNNER, SMOKE_RUNNER, FAST_RUNNER, MAC_SMOKE_RUNNER), never this tool. `import release_capi` gives every
name of the package (tools/release_rehearsal.py and the tests read it so).

What ships: `pip install mojolearn` / `import mojolearn` is the generated Python adapter (python_capi/, installed as
`mojolearn`) over the core's C library (tools/ops/capi_build.sh: the CPU column and the GPU targets of THE ONE LIST,
tools/ops/release_targets.py: sm_75 / sm_80 / sm_89 / gfx942 on Linux, Metal on macOS, each in `identical` and `fast`
but sm_89, which is `identical` only: NVIDIA's `fast` libraries are the PTX ones). ONE VERIFICATION PER VENDOR,
however many targets it has (that list's VERIFY: NVIDIA's column `cuda` runs sm_80's PTX library). The Linux projects are the old split ones, so their Trusted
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
                    refuses any that changed; admit refuses a gated wheel whose sha256 is not the candidate's.
                    NO LARGE FILE GOES THROUGH THIS MAC WHEN A COPY OF KNOWN sha256 IS OFF IT (lane w506): the Linux
                    files are in R2 (the build job's bundle), so .github/workflows/release-assets.yml sends them to the
                    release from there on a GitHub runner, each checked against the sha256 this step pinned
                    (candidate.py remote_upload); this Mac uploads only what exists nowhere else, one file at a time,
                    each retried, a file the release already holds with the right bytes skipped (upload_assets);
                    --status shows the megabytes sent, the speed and the time left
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
                    `--retry audit` dispatches it once more over the same wheels (a runner GitHub did not give); a
                    red smoke of the product is a new freeze
  candidate        Stage the frozen wheels (all five), keys, native archives of both platforms, the formula and the fast
                    checks on an immutable gate-inputs-<version>-<commit12> prerelease (the MATLAB toolbox's input). Its
                    downloads need no credentials. Every Linux file stage-linux staged must be there with the same sha256
                    (else it FAILS: "a gated Linux input changed"). It needs the audit only, so it comes before
                    smoke-macos (lane w505): the toolbox runs on GitHub while this Mac runs the Apple column. The Linux
                    files are copied to it from the gate-linux release by release-assets.yml (GitHub to GitHub); this
                    Mac sends the macOS wheel, its native archive and the formula. THE FREEZE AS BYTES: the step
                    writes state["freeze_manifest"], the sha256 of every file a user receives and of every library
                    inside the wheels, with the source commit (two freezes of one manifest sha256 ship the same bytes)
  cpu-runners       (lane w525, audit w525a; AGENTS.md "Two CPU architectures at the release") THE CPU COLUMNS ON
                    GITHUB'S FREE RUNNERS (tools/release_tool/cpu_runners.py), right after candidate (the first step at
                    which the sealed macOS package exists): for each CPU column of tools/ops/release_targets.py
                    CPU_COLUMNS run on GitHub (cpu-arm64-macos: the macOS package's CPU library on Apple Arm macOS, on
                    GitHub's free standard runner of the wheel's platform tag floor, macos-15 or macos-26; the standard
                    labels only), .github/workflows/cpu-column.yml dispatched once on the freeze branch with the checks
                    commit, the gate-inputs tag and the sealed package's name and sha256; it takes that package by its
                    digest,
                    installs it and runs tools/ops/core_verify_column.sh --target host over its CPU library and its
                    models, every verify test against the references recorded from the x86-64 Linux column (no
                    --allow-owed, no record), the units planned from the runner's own memory, the busy cores in its
                    log. Read by its whole run-name: owed while it runs; cancelled or timed out, FAILED; red, FAILED
                    naming every test that did not match with both digests; green, its machine.json (this dispatch,
                    system, architecture, package, installed library's sha256) and the evidence document (host library,
                    identical, version, machine) checked and kept as reports/cpu-arm64-macos.json for admit. It
                    overlaps the GPU gates, toolbox and smoke-macos; only admit and publish wait for it. Carried by its
                    key (carry.column_key over the macOS wheel's CPU library set and the workflow) when the macOS CPU
                    library did not change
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
                    (SHA256SUMS, columns.json) and tools/ops/core_verify_column.sh on NVIDIA's one column (cuda: sm_80), then
                    tools/ops/capi_gpu_gate_job.sh smokes the installed wheels (quick verify, the library choice, the
                    fast libraries imported) and runs the install checks of the languages that link the core when a
                    program is built (tools/ops/install_checks.sh with INSTALL_EXPECT_AUTO: go, rust, cpp and mojo
                    must take the GPU library with no library named; rows <language>-<vendor>; on AMD the row
                    bound-hip, the device memory a linked program holds) and THE FAST CHECKS (tools/ops/check_tiers.py
                    THE FAST CHECKS: the few native checks that cover the code only a `fast` build compiles, their
                    programs taken by build-linux from the set the release run of the same program inputs packed, run on
                    this GPU beside the candidate's fast library; the table verdicts-<target>_fast.tsv, which counts only
                    when this freeze's gate wrote or carried it: fast_owed). THE FAST ROWS ARE KEPT PER CHECK (lane w506,
                    tools/release_tool/fast_rows.py): every gate job's rows are kept, green job or red, and the next
                    gate of this version starts its fast part from them when the fast and CPU library bytes, the runner
                    and the GPU model are the same; the job then carries each row that PASSED at its own unchanged key
                    ("reused: N") and runs the rest (one red check of 31: one check runs). No kept rows:
                    CAPI_FAST_CARRY=0, every fast check runs. The columns that run get THE COLUMN
                    RECORDS IN R2 (--records-r2 FILE): a fresh box takes the units an earlier box of this version
                    recorded instead of rerunning every lane, and a green column puts its record for the next.
                    Submitted, then read on a rerun. Each part's verdict is its own line of the gate's summary
                    (`verdict <part>: ...`), so a part that was green is carried by its key and a rerun runs only the
                    parts that are not; A RED JOB KEEPS WHAT WAS GREEN IN IT (its columns, the smoke, the linked rows,
                    each passed fast check)
  gate-amd          the AMD droplet (tools/do_amd_steward.sh up by the orchestrator): the same for gfx942 (hip); the
                    kept fast rows are staged on the droplet as the fast part's starting table (stage_amd_fast_seed)
  admit             THE RELEASE'S ONE VERIFICATION: first THE GATED BYTES (gated_problems): every Linux wheel the gates
                    ran (stage-linux) is the candidate's, by sha256, and each gate's record names those staged inputs;
                    a gated wheel whose sha256 is not the candidate's REFUSES the admission. Then the core verify
                    evidence of every column (cpu from build-linux's
                    box, cpu-arm64-macos from cpu-runners, metal from smoke-macos, cuda from gate-nvidia, hip from
                    gate-amd) admitted by
                    tools/ops/core_verify_admit.py (format mojolearn.core-verify-admit.v1), then THE LEDGER over those
                    records (tools/release_core_columns.py: a row per column and one for the admission, ledger.json);
                    a column carried from an earlier freeze of this version (THE CARRY) is admitted like one run now:
                    AGENTS.md "every check runs once per content". publish and record read the same ledger.
                    The admitted columns join the evidence table as its `verify <column>` rows (verdict_table.py
                    add-columns)
  publish           --publish testpypi|pypi: THE RELEASE GATE again, now over every device column (cpu,
                    cpu-arm64-macos, metal, cuda, hip) and every install row, the MATLAB toolbox's included
                    (.github/workflows/matlab-toolbox.yml run on the gate-inputs tag, its result written by
                    `verdict_table.py install --unit mltbx`: docs/release/MATLAB.md). Seal
                    release-candidate-<version>-<commit12> with the same assets, the verdicts and the toolbox (the
                    files copied from the gate-inputs release by release-assets.yml). Dispatch release-provenance.yml
                    with that immutable tag and the SHA256SUMS digest (core first, then the vendors, then mojolearn;
                    the Trusted Publisher environments pypi[-core|-nvidia|-amd] and testpypi[...]), then watched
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
  record            --publish pypi: THE RELEASE RECORD (tools/ops/verdict_table.py) at
                    docs/tests/latest/release/: every column's core verify evidence document, the admission, the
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
on the NVIDIA pod, hip on the AMD droplet) is tools/ops/core_verify_column.sh with priors: the machine's own
records of that column and the last recorded release's (docs/tests/latest/release/core-verify/<column>.record.json.gz,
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

SAME INPUTS, SAME SHIPPED BYTES (lane w506; Andrew, 2026-12-18). One stored library per key (tools/ops/unit_store.py):
a unit, front or helper built once is copied byte for byte afterwards. A copied Linux library's run path is rewritten
in place, the same length, never by rewriting the file (tools/ops/check_tiers.py repoint_in_place). The Mac front is
compiled from one fixed staging directory (tools/ops/capi_split.py stage_directory) and the owned math library is
signed under a fixed name (tools/ops/host_math.py), so neither carries a path, a process number or a time. THE ALARM:
a library built again for a key the store already holds is compared with the stored one, and a difference is written
to the store's REBUILT.tsv and shown by --status until it is looked at.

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
    column cuda, hip       column_key: the column's library set in the Linux      the key equals an earlier green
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
      -> audit -> candidate -> [cpu-runners: the Arm CPU column on GitHub's free macOS runner | toolbox on GitHub's
                                runners | smoke-macos on this Mac]   (the gates still running on their boxes)
      -> admit -> publish -> published -> crates -> record (main moves here) -> the channels by hand.
THE ARM CPU COLUMN'S TRUE ORDER (audit w525a): it runs the SEALED macOS package, which exists only once candidate has
sealed it on the gate-inputs tag (candidate needs the audit: both platforms' wheels and the verify smoke). So it starts
right after candidate and cannot overlap the x86 column, which build-linux runs before any seal; it overlaps
everything after: the GPU gates (submitted at stage-linux, still on their boxes), toolbox and this Mac's Apple column.
Nothing waits on it but admit, which admits every column together, and so publish.
build-linux (the CPU box), build-macos + audit + smoke-macos (this Mac), the toolbox (GitHub) and the two gates (their
boxes) are independent once their inputs exist: the gates need only stage-linux, so one run submits build-linux, then
(on its rerun, green) both gate jobs and the Apple build, and goes on while they work; a run never waits on a box job, a
workflow or the Apple build (a rerun reads each). The library digests of the carry keys are read in a thread pool, one
wheel a thread; the preflight one step a thread. Inside each job the units are spread over the box's cores (the job
scripts' headers); the Apple build is serial by the laptop's one-compiler rule (its header).
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from release_tool import (base, build_linux, build_macos, candidate, carry, channels, cpu_runners,  # noqa: E402
                          driver, evidence, freeze, gates, publication, state, tail, unchanged)
from release_tool import fast_rows, status  # noqa: E402,F401
from release_tool.driver import Candidate, Release, preflight  # noqa: E402,F401

#: the package's modules, the most specific first: where a name asked of this module is looked for
PARTS = (driver, unchanged, tail, channels, publication, gates, evidence, cpu_runners, candidate, build_macos,
         build_linux, freeze, carry, state, base)


def source():
    """The text of the whole tool (this command and every module of the package), for a reader that looks for a word
    in the release tool wherever it lives."""
    here = Path(__file__).resolve()
    files = [here] + sorted((here.parent / "release_tool").glob("*.py"))
    return "\n".join(p.read_text() for p in files)


class _Names(types.ModuleType):
    """This module as the package's one face. A name not defined here is read from the package's modules; a name set
    or deleted here is set or deleted in every module of the package that holds it, so a caller that replaces a shared
    name (a test's `run`, `git`, `EVIDENCE`) replaces it for every step, as when the tool was one file."""

    def __getattr__(self, name):
        for part in PARTS:
            if name in vars(part):
                return vars(part)[name]
        raise AttributeError("the release tool has no %r" % name)

    def __setattr__(self, name, value):
        held = [part for part in PARTS if name in vars(part)] if not name.startswith("__") else []
        for part in held:
            setattr(part, name, value)
        if not held or name in vars(self):
            super().__setattr__(name, value)

    def __delattr__(self, name):
        held = [part for part in PARTS if name in vars(part)] if not name.startswith("__") else []
        for part in held:
            delattr(part, name)
        if not held or name in vars(self):
            super().__delattr__(name)


sys.modules[__name__].__class__ = _Names


def main(argv=None):
    return driver.main(argv, doc=__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
