#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE EVIDENCE TABLE: the accumulated record of what really ran, one row per check, keyed by what decides its answer
(lane w26-evidence, 2026-12-12; tools/cpu_central.sh check <sha> affected|main|release, tools/cpu_central.sh evidence).

Andrew, 2026-12-12: "i want evidence of things WORKING in main but without REDUNDANT runs."

THE ROWS (kind, name) and their KEYS (sha256 over canonical JSON; the commit is never an input: two commits with the
same inputs have the same key):
  native <check>     every native check of the CPU column (tools/ops/native_checks_report.py testsuite_paths). Its
                     verdict key, tools/ops/native_testsuite_cache.py check_fields: its own source closure, the run-time
                     data its literals name, the member copy it is compiled from, the flags, the compiler (never the
                     check machinery: KEYS DEPEND ON CHECK INPUTS, COMPILER AND FLAGS ONLY there); a LINKED check (it
                     imports mojo_api, so its answers are the C library's) also the library key
  adapter <name>     the ONE replay of every conformance case over the built library, the C program's (`c`;
                     tools/ops/check_tiers.py ADAPTERS; the Mojo adapter's went 2026-12-14): the blobs of every file it reads
                     (its own tree, its generator template, the shared value forms and ABI, the case file:
                     tools/ops/check_tiers.py ADAPTER_PATHS, TEMPLATE_ADAPTER, ALL_ADAPTERS, CASES, less
                     ADAPTER_MACHINERY, what runs them), pixi.toml and pixi.lock, and the library key
  forms <language>   each language adapter's forms test over the stub library (tools/ops/adapter_forms.sh, the laptop's;
                     check_tiers.FORMS_ADAPTERS), in its own file verdicts-forms.tsv (THE FORMS ROWS below): the
                     adapter's files, its template, the shared adapter inputs, the stub library; never the core library
  verify cpu/<unit>  THE RELEASE TIER ONLY (lane w99-verify-release-only, below): the C runner's verify lanes of one
                     library unit (MOJOLEARN_VERIFY_UNITS): the unit's verify key
                     (tools/ops/capi_split.py verify_keys: its closure, the front's, its references, flags, toolchain),
                     the C runner's files (src/capi/tests/, tools/ops/capi_smoke.sh) and the unit keys of the units its
                     lanes reach through a seam (tools/ops/check_tiers.py THE SEAM REACH: a stack unit's edit moves its
                     callers' rows)
  verify-smoke cpu   THE AFFECTED AND MAIN TIERS, in place of the 25 rows above: THE VERIFY SMOKE, the verify lanes of
                     ONE unit (smoke_unit: the unit with the fewest lanes among those with at least one lane and at
                     least one recorded reference, else among those with a lane) with the verify command's refusals and
                     the tamper check, keyed by that unit's verify row key (its unit key, the C runner's files, its
                     reach) and the unit's name; with them THE MODEL-IMPORT LANES (lane w621, Andrew 2026-12-23: "the
                     model imports are cheap and belong in CI": the data file src/capi/tests/verify_smoke_lanes.txt,
                     which the C runner reads, smoke_model_lanes), whose units' verify keys join the row's key
                     (smoke_model_units) and whose counts line the row requires: every listed lane run, none refused,
                     unstable or answering wrong; a lane with no recorded reference yet is REFERENCE OWED, counted and
                     named in the row's detail (the row passes: a round never records, AGENTS.md part 1), and the
                     orchestrator records the CPU column (docs/verification/PAPER_EVIDENCE.md, the run list)
  verify <column>    the release only: a device column's core verify as the release admitted it (cpu, metal, cuda,
                     hip; tools/release_capi.py admit), keyed by the sha256 of its evidence document
The LIBRARY KEY is the key over every library's BUILD key (the front and every unit: library_build_key, lane
w53-core-reach), so a change to any library's bytes moves every linked check and adapter; a unit-front check holds the
units' build keys only (units_build_key).

A ROW holds: verdict (passed | failed | owed: a verify unit whose lanes match but some reference is not recorded yet,
RECORD OWED in a round, AGENTS.md "RELEASE-ONLY WORK"), key, ran_sha and ran_date (the commit and day at which that
exact code last really ran), job (the box job's results tag), seconds, log (its log beside the table) and detail.

VERIFICATION IS RECORDED ONCE, AT THE RELEASE (lane w99-verify-release-only, 2026-12-14; Andrew: "do what you think is
best"; AGENTS.md "Verify once, before the release, at the very end"). Outside the release no reference is recorded for
most lanes (2,959 of 3,596 owed, 222 differing from a stale reference), so the 25 `verify cpu/<unit>` rows of every
main job came back owed: minutes of every job on rows that could verify nothing. The affected and main tiers' keys
therefore hold no `verify cpu/<unit>` row and one `verify-smoke cpu` row, which keeps verify WORKING and able to FAIL
between releases (AGENTS.md "The verify command is protected"): it passes when the C runner's verify of the smoke unit
answered (`verify units <unit>` line), refused nothing, gave one digest per lane twice (unstable is a failure), ran at
least one lane, and the tamper check ran (its line) with no failed check of the verify part (src/capi/tests/
smoke_verify.h: the verify refusals, the tamper's digest move). Owed lanes, and lanes the runner calls RECORD OWED (a
reference older than the code: bits may change between versions), do not fail it. The release tier is unchanged: every
unit's row, strict, required passed. A `verify cpu/<unit>` row a main job finds in the box's table is not in its keys,
so it is neither planned, run, refused nor written: it stays on the box for the release to overwrite.
THE SMOKE'S UNIT (audit w99a-verify-release-only): the smallest unit (fewest lanes) among those that HAVE a recorded
reference (src/core/verify_references/<unit>.json), so the smoke also takes the verify's compare-against-a-reference
path, not only the owed one; when no unit has a reference, the smallest unit with a lane; never an opt-in unit
(tools/ops/opt_in_units.py), whose few tests all ask for one parameter value. 2026-12-14: the smallest
units (nnscvi 5 lanes, formats 11, lmtok 12, lmbyte and lmcausal 25) have no reference, kernel (48 lanes, 5 references)
is the smoke. A reference that differs is still RECORD OWED (bits may change between versions), never a failure of the
smoke: nothing is recorded during development.
THE RELEASE'S VERIFY SCOPE (audit w984a, 2026-12-28; was: one stale unit ran every lane). The release job
(tools/ops/cpu_box_checks_job.sh) runs the stale units' lanes strictly, each unit in a process of its own
(MOJOLEARN_VERIFY_EACH, tools/ops/capi_smoke.sh; `unit_verdicts` reads each one's lines and `update --units <list>`
records those rows), beside the C runner's refusals and tamper checks under the same strict word. When every unit is
stale the whole run (MOJOLEARN_VERIFY_UNITS=all) runs too, for the checks of its one report. When the plan carries every
unit: no lane and no strict word (`none`: nothing to record, the carried rows kept). No unit can be left out unseen: the
writer and the gate refuse a unit's row that is missing, of another key or not passed (`complete`, `release_gate`).

CARRIED BY BUILT BYTES (2026-12-16; tools/ops/built_bytes.py says what a digest is and what it leaves out). The keys
above are over SOURCES, computed before anything is built. A `fast`-only edit of two files the `identical` units also
import made 451 of 946 rows stale and run again (job cpc1-0020) although the `identical` libraries compiled to the same
code. A row that runs in the built library therefore has a second key, its BUILT-BYTES KEY (`bytes_keys`): the rest of
its key (what decides its answer besides the library) and the digest of every built library it runs in, with the
helper libraries' bytes:
  native <check>, linked   the whole library (the front and every unit); the rest: its own verdict fields with the
                           library's place marked (its program's sources, data, flags, compiler)
  native <check>, unit-front  every unit (its program stands in the front's place); the rest: likewise. Its own source
                           closure is its program's, so an edit of a file it compiles still runs it
  adapter <name>           the whole library; the rest: the files it reads
  verify cpu/<unit>, verify-smoke cpu   the front, the unit's own library and the library of every unit its lanes reach
                           (check_tiers.unit_reach; the whole library when the reach is not known); the rest: the C
                           runner's files, the unit's references and lane table, the toolchain pin (`verify_rest`)
  every other row          none (a native check that compiles its own code and opens no built library: its key is its
                           program's sources, which is already what runs)
`keys` writes each such row's cell (the libraries and the rest) into the keys file. The job's library step writes the
record of the built directory (tools/ops/check_tiers.py lib: built-bytes.json, read before the copy's runtime
directory is repointed). `plan --built-bytes` (the job's SECOND plan, once its library is built; the first, before any
build, is by the keys alone) also carries a PASSED row whose key moved while its stored built-bytes key equals its key
now, and `update --built-bytes` stores each really-run row's built-bytes key (the bytes it ran against) and brings the
key of every row kept that way to the commit's, its last real run unchanged. THE ROWS THAT STILL RUN: a row with no
stored built-bytes key (never run under this tooling, or run when a library had no recorded digest); a row any of
whose libraries has no digest now (its units.json row absent, its file not the row's bytes, a library built before
digests were recorded); a row whose library bytes differ in anything but a build id and the build's own paths (two
builds in worktrees whose paths differ in LENGTH, a compiler that is not deterministic: AMD on a cold cache, a macOS
library, which is signed); a row whose rest moved (its own sources, the runner, a reference, the toolchain pin); a
failed row, always; every native check with no built library in its key; the device columns' rows (their job builds
its libraries inside its build step, after its plan: they are decided by their keys). The built-bytes key is kept in
the table's key cell after `+` (BYTES_SEP), so the table's columns are unchanged.

CARRIED BY WHAT IT OPENED (lane w976a, 2026-12-28). A linked or unit-front check's key holds EVERY library's build key,
because the units a program opens are chosen at run time and no reading of its imports can name them
(native_testsuite_cache._check_row EVERY UNIT). So an edit of one unit made every such check run again (round r50: 904
stale rows; the reviewer's count, 1,022 of 1,050). What a reading cannot say the loader does: the check's run records the
built libraries its process opened (tools/ops/native_testsuite.sh `opened:`; every column, lane w984: glibc's
LD_DEBUG=files on Linux, the GPU boxes included, dyld's DYLD_PRINT_LIBRARIES on macOS), and the table keeps beside the
result the key of exactly those: the rest of the row's key (its program's sources and data, flags, compiler) and those
libraries' build keys (`opened_key`). A PASSED row whose key moved is carried when that key is the same now, in the first
plan already, before anything is built.
  WHY NO STALE PASS CAN BE CARRIED. The process is the same program on the same data. It runs as it did up to its first
open, so it opens the same first library; that library's build key is the same, so its code is, and it goes on as it did
to the next open; and so to the end. A library it would open only because another one changed is one it cannot reach,
because the one that changed would be among those it opened. A check with no record (a first run, a trace that does not
show the program, a Mac whose dyld was not shown to name what a program opens, a library file the column's keys do not
name) is decided by its key, as before.
  WHAT THE KEY LEAVES OUT, and why: the libraries of the build the process did not open (above); what every built library
is beside (libMojolearnMath, made by a build step every library's key holds); the driver's and the system's own libraries
(the driver is in a device row's key; the OS, glibc and the toolchain are in the program's part, and those of the machine
that built a library in that library's).
  A DEVICE COLUMN (lane w984) opens up to three libraries of ours: its own (`front` and the units' names), the CPU
column's for device='cpu' (`cpu:front`, `cpu:<unit>`) and, on a fast column, the target's identical one
(`identical:...`); each has its own build key in the job's keys (`device_libraries`), and the rest of the row's key also
holds the device architecture, ptxas, the GPU model and the driver.
  A VERIFY UNIT (audit w984a, 2026-12-28). `verify cpu/<unit>` holds every library the unit's lanes could reach, and the
front calls every classless unit for lanes no table can name (check_tiers.unit_reach), so an edit of almost any unit made
all 78 rows stale. The release runs each stale unit's lanes in one process, traced as a check is (tools/ops/
capi_smoke.sh; the log's line `verify unit <unit> opened <libraries>`), and the row keeps, first in its detail, the key
of those libraries and of the rest that decides it: the C runner's files, its references, table, index slice and fixtures
and the toolchain pin (`verify_rest`). The argument above holds as it stands: every lane of the unit runs in every such
process, and each opens the same first library. A row without that word is decided by its key, over the whole reach. The
columns of the release keep the same record by the libraries' bytes (tools/release_changed.py WHAT THE LANES OPENED).
  THE VERIFY SMOKE keeps the whole reach: it is one row of a few dozen lanes, seconds of a round, and the one thing that
shows between releases that verify works and can fail.
  THE C RUNNER'S CASES (`adapter c`) are one row over the whole library, and what replays is already the changed units'
and their callers' cases (check_tiers.py evidence_scope, by the built bytes and the seam reach).

THE ACCUMULATION. Every run, of any tier, UPDATES ONLY THE ROWS IT REALLY RAN (`update`): a native check that ran (not
carried), an adapter that replayed every case (a scoped replay of the affected tier is not the suite; a failure is
recorded whatever its scope), the verify units its C runner ran. A row whose key is unchanged keeps its verdict, sha
and log. A run CARRIES, never reruns, every PASSED row whose stored key equals its key now (`plan`): unchanged
code gives the same answer (AGENTS.md "Every check runs once per content"). A FAILED row runs again in every run until
it passes (lane w32-tools-audit, 2026-12-12): keys hold check inputs, compiler and flags only, never the tooling
(tools/ops/native_testsuite_cache.py KEYS DEPEND ON CHECK INPUTS, COMPILER AND FLAGS ONLY), so a failure the
machinery caused (box job cpc1-0101: the forms and tools units red on the box's environment) is turned green by
fixing the machinery, never carried red until the check's own code moves. The table is overwritten in
place on the box ($CPU_CHECKS_HOME/tiers/table/: verdicts.tsv and logs/; a new box starts from the committed
docs/tests/latest/), and a copy goes into every job's results (verdict-table/), which tools/box_persist_run.sh keeps in R2:
the complete history is there, never in the tree.

THE REPOSITORY COPY, docs/tests/latest/ (verdicts.tsv, logs/, README.md, and verify-times.tsv: lane w644, every verify
row's tests and their wall times from that row's log, `write_verify_times`), is written by `write` ONLY in the all-green
state for one sha: every row that sha has (verdict-table/keys.tsv of a job at that sha) present, of the same key and passed
(an owed verify unit is refused: only the release's keys hold verify units; a main job's hold the smoke). A red,
missing or stale-key row refuses the whole write and is named; nothing is written. So main shows only passing
evidence, each row naming the sha that proved it. The directory is deleted and written whole each time: no dated
file, no second copy. `add-columns` joins the release's admitted device columns; `gate` is THE RELEASE GATE
(tools/release_capi.py freeze-commit and publish, .github/workflows/release-provenance.yml).

    keys --sha S --out FILE [--tier T] [--names FILE] [--adapters all|a,b] [--flags F] [--timeout T] [--unit-keys-out F]
         [--unit-reach-out F] [--unit-shapes-out F] [--lib-facts-out F]
        every row's key at S (one line each; `-` when a native key cannot be computed); the unit keys, the seam
        reach and the library build keys and seams (one staging per job) for `lib`; the units' shapes of the same walk
        for the compile plans (compile_sched.py)
    plan --keys FILE --table DIR --out DIR [--native FILE] [--adapters a,b] [--units all] [--results DIR] [--all]
        the rows to really run (stale, missing or failed) and the carried ones; DIR/run-native.txt, run-adapters.txt,
        run-units.txt, run.tsv (every row run with its cause), carried.txt (run-forms.txt went 2026-12-14 with the box's forms unit, lane
        w131-tools-off-box); the carried native checks' results into --results (marked `reused:`);
        prints EVIDENCE lines: the counts, the estimated time of the runs, no compile in it (and `EVIDENCE seconds N`),
        the tree-hash fallbacks
    update --table DIR --keys FILE --run RES --sha S --job TAG [--units U]   the rows RES really ran, nothing else
    last --table DIR --names FILE                     per check: the sha it last really ran at
    write --run DIR [--repo R]                        docs/tests/latest/ from a fetched job (tools/cpu_central.sh evidence)
    add-columns --sha S --column-report C=FILE ... [--repo R]   the release's admitted device columns join the table
    gate --sha S [--columns cpu,metal,cuda,hip] [--install --install-artifacts SHA256SUMS
                 --brew-artifacts MACOS_SHA256SUMS --install-native NATIVE-SHA256SUMS] [--devices] [--repo R]
        (--install: the publish gate; the install rows must be of the wheels SHA256SUMS lists, the brew row of the
        macOS wheels MACOS_SHA256SUMS lists, the toolbox's of the archives NATIVE-SHA256SUMS lists; --devices: the
        release checks' rows of the device tables, each passed: release_device_gate)
    forms [--run build/adapter_forms] [--repo R]       the laptop's forms run into verdicts-forms.tsv (THE FORMS ROWS)
    install --run DIR [--job J] [--unit mltbx|cuda|hip] [--repo R]   the release's install checks into verdicts-install.tsv (THE
                                                       INSTALL ROWS); --unit mltbx: the toolbox workflow's result,
                                                       its row only (THE MLTBX ROW); cuda or hip: a GPU gate's
                                                       install-linked/ (THE LINKED ROWS)
    brew --run DIR [--job J] [--repo R]                the Mac's brew install check into verdicts-install.tsv (THE
                                                       BREW ROW)

THE RELEASE (tools/release_capi.py, `check <sha> release`) reads the same table: rows proven at an earlier sha with the
same key are carried. What still really runs at the release, once: every row with no stored verdict or a moved key,
and the cross-device verify of every unit whose key changed since its reference was recorded. The device columns'
reuse stays tools/release_changed.py's, through tools/ops/core_verify_column.sh --reuse-unchanged with the priors the
release passes (none under --record-all): this table never stands in for a device column; it only records what the
release admitted. `check <sha> release --all` carries nothing.

THE DEVICE COLUMNS (lane w100-gpu-evidence, 2026-12-14; Andrew: a GPU run must not redo checks whose inputs did not
change, and its evidence belongs in the repository, the latest only, overwritten, as the CPU column's). The table has a
COLUMN: `cpu` (everything above: one table, docs/tests/latest/verdicts.tsv) and one table per device column, named by
its library target (tools/ops/native_testsuite.sh lib gpu: `sm_89` the L40S, `gfx942` the MI300X, `metal` Apple;
DEVICE_COLUMN). A device table holds `native <check>` rows only, the device column's TestSuite checks
(native_checks_report.py list --column gpu), and its header names the column, the GPU model and the driver. A row's
DEVICE KEY (compute_device_keys) is over: the check program's verdict key on the device column
(native_testsuite_cache.check_fields, column gpu: its sources and data, the flags, the toolchain, the device
architecture and ptxas), the BUILT LIBRARIES it can run in (device_library_keys: the device library's build keys, front
and every unit, AND the CPU column's, which a device library opens for device='cpu'; a linked check holds the whole
pair, a unit-front check the units' pair: every unit, since the units a front program opens are chosen at run time,
native_testsuite_cache._check_rows, so a changed unit makes stale every check that can run in it, the seam reach of
check_tiers.unit_reach included), the GPU model and the DRIVER (gpu_word; the driver compiles what a check loads, so a
driver change can change bits: audit w100a-gpu-evidence). Without the library keys (a staging that failed) a linked
or unit-front check has no key and always runs; a device whose model or driver the probe could not name gets no key at
all (two such devices would be keyed alike). The device job (tools/ops/native_checks_gpu_job.sh, the same script on
NVIDIA, AMD and Apple) keys, PLANS (the same `plan`: a passed row of the same key is carried) and builds and runs only
the rest, then UPDATES (the same `update`, --native-dir: its results/ and logs/ sit at the top of its results). Its
table lives on the machine ($NC_TABLE_HOME/<column>/table), starts from the merge (`merge`) of the committed repository
copy and of the Mac's copy that tools/nvidia_central.sh submit stages with the job (rows taken by their run's time,
stamp), and goes to R2 with every job's results (verdict-table/). `write` of a device job's results writes
docs/tests/latest/verdicts-<column>.tsv and logs/<column>/ only (refused, every row named, unless every planned row is
present, of its key and passed, and the job was not filtered); the CPU write keeps every device column's files and the
device write the CPU's; README.md states each column's sha, GPU model, driver and counts. The write also refuses a check
the job planned without a key row and, when the checkout is that commit, a check of the column the job did not plan.
`import` takes a finished device job's results into a table as the rows it really ran at its sha, keyed by a keys file of
that sha (the seed). THE SEED'S KEYS (audit w100a-gpu-evidence): a commit older than this tooling has no keys-only mode
(its job would build and run every check), so its keys come from a tree of that commit with this tooling's SEED_OVERLAY
checked out over it, synced dirty, submitted with NC_KEYS_ONLY=1 (which records the tree, TREE_BLOBS, before anything
writes); `import` refuses unless that tree is the commit byte for byte but SEED_OVERLAY, the compiler line, GPU model and
driver are the run's, and the run was a clean sync.

THE FAST COLUMNS (2026-12-16). `sm_80_fast` (NVIDIA's one fast library, run on the L40S: tools/ops/capi_wheel.py
MODES_OF) and `gfx942_fast` are device columns like the others, of the same device job
with NC_MODE=fast: their rows are the cover of tools/ops/check_tiers.py THE FAST CHECKS, keyed with the fast flags and
the fast library's build keys, in docs/tests/latest/verdicts-<target>_fast.tsv. The GPU gates run them
(tools/ops/capi_gpu_gate_job.sh CAPI_FAST_CHECKS) and the publish gate requires that the passed rows of each stand for
every fast file a check can stand for (release_fast_gate), whichever checks those are. No row of a fast column is
compared with another vendor's: each check asserts its own values.

    keys --column C --gpu MODEL --driver D [--filter F] ...   a device column's keys (native rows only)
    blobs --out FILE                                  the checkout's files as git blob ids (the seed's TREE_BLOBS)
    merge --table DIR (--from DIR | --from-repo) [--column C]   rows of the other table newer than this one's
    import --keys FILE --run DIR --table DIR --job TAG [--date D]   a finished device job's rows at the keys' sha
    write --run DIR --device [--table-copy DIR]       a device job's column (tools/nvidia_central.sh evidence)

Parallel: the native keys are one parse of the import graph across the cores (check_sources.SourceGraph), the unit
keys' closure walks run on a thread pool (capi_split.verify_keys), the adapter keys read one `git ls-tree`; the rest
reads and writes small files. Python is a testing tool here (no product logic).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import check_tiers as CT  # noqa: E402  (the adapters' file sets, the unit keys)
import verify_data as VD  # noqa: E402  (lane w591: the verify's data files: lane counts, a unit's own verify part)
import release_targets  # noqa: E402  (THE ONE LIST of GPU targets: the release's device columns, one per vendor)

FORMAT = "mojolearn.verdict-table.v2"
KEYS_FORMAT = "mojolearn.verdict-keys.v1"
KEY_SCHEMA = "mojolearn.verdict-key.v1"
COLUMNS = ("kind", "name", "verdict", "key", "ran_sha", "ran_date", "job", "seconds", "log", "detail")
TABLE = "verdicts.tsv"
#: THE ONE FIXED PLACE in the repository (AGENTS.md "Test results in the repository")
LATEST = Path("docs") / "tests" / "latest"
#: the release's device columns (tools/release_capi.py COLUMNS)
#: (lane w521, 2026-12-20: `cpu` and ONE column per vendor, from tools/ops/release_targets.py VERIFY; audit w525a: every
#: CPU column, x86-64 Linux and Arm macOS, then one per vendor: release_columns)
DEVICE_COLUMNS = tuple(release_targets.release_columns())
#: the files of the C runner, whose verify lanes the `verify cpu/<unit>` rows are
C_RUNNER = CT.ADAPTER_PATHS["c"]
#: lane w1113: THE CASE DATA of that directory, which a verify row does not read. The replay's cases (their JSON sources,
#: conformance.d made from them) are the `adapter c` row's: the runner loads the case file at its start, for every part,
#: and its verify parts (src/capi/tests/smoke_verify.h) judge what the library answers and read no case
#: (tools/tests/test_verdict_table.py holds them to it). An edit of any family's schema rewrites conformance.d, so with it
#: in every verify row's key each such edit ran all of them. The stand-in library and the one-time cross-language programs
#: are other programs'. A new kind of file there is in the key until it is named here
C_CASE_DATA = re.compile(r"src/capi/tests/(?:conformance\.d/[^/]+\.cases|[^/]+\.json|stand_in/.*|cross_language/.*)")
#: the toolchain pin the adapters' test environments come from
TOOLCHAIN = ("pixi.toml", "pixi.lock")
#: what RUNS the adapter suites (their scheduler and the toolchain installs), in no adapter key (lane w32-tools-audit:
#: keys depend on check inputs, compiler and flags only); still selected by a change (check_tiers.ALL_ADAPTERS), and a
#: failed row always runs again, so a fix here turns a red adapter green
ADAPTER_MACHINERY = ("tools/ops/adapter_tests_job.sh", "tools/ops/adapter_toolchains.sh")
#: the largest single log the repository copy takes
MAX_BYTES = 20 * 1024 * 1024
#: a row never timed: the estimate, seconds
DEFAULT_SECONDS = {"native": 120, "adapter": 900, "verify": 60, "verify-smoke": 60}
NO_KEY = "-"
#: CARRIED BY BUILT BYTES (module note): a row's built-bytes key is kept in its key cell after BYTES_SEP (the table's
#: columns and every other reader of a row's "key" stay as they are; a tool older than this reads the whole cell as a
#: key that equals none, so it runs the row: never a wrong carry), and in a row as row[BYTES_FIELD]
BYTES_SEP, BYTES_FIELD = "+", "bytes"
_BYTES_KEY = re.compile(r"[0-9a-f]{64}")
#: the word a row's key is computed with in the library's place, to give the part of the key that is not the library
BYTES_MARK = "@built-bytes"
#: the cell of a keys file row that says which built libraries the row runs in and the rest of its key: `<set>|<rest>`,
#: <set> `*` (the front and every unit), `*units` (every unit) or a comma list of library names ("front" included)
_BYTES_SPEC = re.compile(r"^(\*|\*units|[a-z]+(?:,[a-z]+)*)\|([0-9a-f]{64})$")
#: THE VERIFY SMOKE's row of the affected and main tiers (module note VERIFICATION IS RECORDED ONCE, AT THE RELEASE)
SMOKE = ("verify-smoke", "cpu")
_ADAPTER_LINE = re.compile(r"^- ([a-z]+): (green|red|skipped)\b(.*)$", re.M)
_C_VERIFY = re.compile(r"capi_smoke: verify (\d+) lanes: (\d+) matched, (\d+) differ, (\d+) owed, (\d+) refused")
#: the C runner's line when it ran named units (MOJOLEARN_VERIFY_UNITS a list: the smoke's unit, or the units a run
#: names; src/capi/tests/smoke_verify.h), the units first. Box job cpc1-0011 (2026-12-14): only the whole-run line above
#: was read, so a green main job recorded no verify row and `write` refused all 25 as missing
_C_VERIFY_UNITS = re.compile(r"capi_smoke: verify units (\S+): exit -?\d+, (\d+) matched, (\d+) differ, (\d+) owed, "
                             r"(\d+) refused, (\d+) unstable")
#: the C runner's tamper line (smoke_verify.h verify_tamper: printed after its checks, whatever they found)
# (2026-12-14: the line gained "digest differs from this run's untampered digest; " before "outcome", and its
# parenthesis may carry a reason after a colon: both forms are read; the unchanged pattern read the new line as "no
# tamper line" and refused a green table)
_C_TAMPER = re.compile(r"capi_smoke: verify tamper \S+ (?:[^\n]*?; )?outcome (\S+) \(untampered (\w+)")
#: a failed check of the verify part (capi_smoke.c CHECK: `capi_smoke: FAIL <file>:<line>: `, to the log's stderr):
#: the verify refusals, the twice-run and the tamper's digest move are all checks of smoke_verify.h
_C_VERIFY_FAIL = re.compile(r"capi_smoke: FAIL \S*smoke_verify\.h:\d+")
#: the C runner's own word that the lanes differing from a reference are RECORD OWED (a round, not the strict release
#: verify: bits may change between versions, the reference is recorded at the release); without it a differ is a failure
_C_RECORD_OWED_LINE = re.compile(r"^capi_smoke: verify RECORD OWED: .*$", re.M)
#: 2026-12-14: THE ANSWERS of the verify (src/capi/tests/smoke_verify.h): the whole run's and a units run's counts of
#: lanes whose outputs hold / do not hold the expectations their cases state, judged in the same fit as the digest (a
#: wrong answer is a failure in every tier, never record owed), and the answer tamper's line per lane it moved
_C_ANSWERS = re.compile(r"capi_smoke: verify answers: (\d+) correct, (\d+) wrong, (\d+) state no expectation")
_C_UNITS_ANSWERS = re.compile(r"capi_smoke: verify units (\S+) answers: (\d+) correct, (\d+) wrong")
#: lane w621: THE MODEL-IMPORT LANES the verify smoke runs beside its unit (SMOKE_LANES_SOURCE, smoke_model_lanes
#: below): their counts line, their answers line and their own RECORD OWED word
_C_VERIFY_MODELS = re.compile(r"capi_smoke: verify lanes model-import: exit -?\d+, (\d+) matched, (\d+) differ, "
                              r"(\d+) owed, (\d+) refused, (\d+) unstable")
_C_MODELS_ANSWERS = re.compile(r"capi_smoke: verify lanes model-import answers: (\d+) correct, (\d+) wrong")
_C_MODELS_RECORD_OWED = re.compile(r"^capi_smoke: verify RECORD OWED: \d+ lanes of lanes model-import ", re.M)
#: THE MODEL-IMPORT LANES' one home (lane w621; audit w621a: a data file, no longer a list in the C runner's source):
#: the file the C runner reads (src/capi/tests/smoke_verify.h verify_smoke_lanes), read here for the smoke row's key and
#: judgment. Under C_RUNNER, so an edit of it also moves every verify row key, as an edit of the runner always did
SMOKE_LANES_SOURCE = "src/capi/tests/verify_smoke_lanes.txt"
_C_TAMPER_ANSWER = re.compile(r"capi_smoke: verify tamper answer (\S+): untampered (\w+), expectation moved (\w+), "
                              r"digest (\w+)")
_SECONDS = re.compile(r"\b(\d+)s\b")
#: a line naming a credential is dropped whole (an environment variable naming a secret, an HTTP credential header, a
#: presigned URL's signature, an AWS-style key id, a private key block, a JSON credential field). Narrow on purpose: a
#: log line about a tokenizer or a table's "key" stays
_SECRET = re.compile(
    r"\b[A-Z0-9_]*(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY|R2_KEY)[A-Z0-9_]*="
    r"|(?i:authorization:\s|bearer\s+[A-Za-z0-9._~+/-]{12,}|x-amz-(credential|signature|security-token)"
    r"|[?&](signature|x-amz-signature|sig)=|\"(access_key_id|secret_access_key|session_token|token)\"\s*:)"
    r"|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY")
#: a box's worktree path of a run (`/root/cpu-checks/wt/<tag>/`; a device pod's lane tree `/root/mojolearn-<lane>/`,
#: tools/nvidia_central.sh submit, whose check logs name `/root/mojolearn-measure/box-out/<tag>.work/...`: audit
#: w100a-gpu-evidence): made repository-relative
_BOX_PATH = re.compile(r"/root/cpu-checks/wt/[^/\s'\"]+/|/root/mojolearn-[^/\s'\"]+/")
#: a DEVICE COLUMN's name (module note THE DEVICE COLUMNS): its library target (NVIDIA sm_NN, AMD gfxNNN, Apple metal).
#: Never a word the CPU column's logs use (native, adapter, verify). `_fast` after it: THE FAST COLUMNS (module note)
DEVICE_COLUMN = re.compile(r"^(sm_[0-9]+[a-z]?|gfx[0-9a-z]+|metal)(_fast)?$")


def column_build(column: str) -> tuple[str, str]:
    """(the library target, the numeric mode) of a device column's name: `sm_80_fast` is ("sm_80", "fast")."""
    m = DEVICE_COLUMN.fullmatch(column)
    if not m:
        raise ValueError(f"{column} is no device column")
    return m.group(1), "fast" if m.group(2) else "identical"


#: the UTC time a box job's results tag carries (tools/box_persist_lib.sh: <prefix>-YYYYMMDDTHHMMSSZ-<hex>)
_STAMP = re.compile(r"\d{8}T\d{6}Z")
#: the device job's host line (tools/ops/native_checks_gpu_job.sh notes.txt): `host: <hostname> <GPU model>, <driver>`
_HOST_LINE = re.compile(r"^(?:- )?host: \S+ (.+), (\S+)\s*$", re.M)
#: THE SEED's tooling overlay (import_run; audit w100a-gpu-evidence): the evidence tooling a keys-only job of a PAST
#: commit runs in place of that commit's own (a commit older than the device table has no NC_KEYS_ONLY and no
#: `keys --column`: synced alone, its job would build and run every check, a full paid run). These files compute keys,
#: plans and tables; none decides what a check compiles or runs (the build steps are capi_split.KEY_BUILD, keyed
#: through the library build keys, and the compile flags are native_testsuite.sh's, both the commit's own). Every
#: other file of the keys job's tree must be the commit's, byte for byte (TREE_BLOBS)
SEED_OVERLAY = ("tools/ops/verdict_table.py", "tools/ops/check_tiers.py", "tools/ops/native_checks_gpu_job.sh",
                "tools/ops/gpu_probe.sh")
#: the keys-only job's record of its tree as synced, beside keys.tsv: `<git blob id>\t<path>` a line (worktree_blobs)
TREE_BLOBS = "tree-blobs.tsv"


def gpu_word(text) -> str:
    """A GPU model or driver as one header word (spaces and punctuation as `_`): `NVIDIA L40S` -> `NVIDIA_L40S`;
    `unknown` when empty."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip()).strip("_") or "unknown"


def column_table(column: str) -> str:
    """The repository copy's table file of COLUMN: verdicts.tsv for cpu, verdicts-<column>.tsv for a device column."""
    return TABLE if column == "cpu" else f"verdicts-{column}.tsv"


def column_logs(column: str) -> str:
    """The repository copy's log prefix of COLUMN (a box table's is always `logs/`)."""
    return "logs/" if column == "cpu" else f"logs/{column}/"


def key_of(fields) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _cell(text, limit: int | None = None) -> str:
    text = " ".join(str(text if text is not None else "").split())
    return text[:limit] if limit else text


def clean_text(text: str) -> tuple[str, int]:
    """(the text with every credential line dropped and box worktree paths made repository-relative, lines dropped)."""
    out, dropped = [], 0
    for line in text.splitlines():
        if _SECRET.search(line):
            dropped += 1
            continue
        out.append(_BOX_PATH.sub("", line))
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), dropped


# ---- the table ------------------------------------------------------------------------------------------------------

def read_table(directory, table_name: str = TABLE) -> tuple[dict, dict]:
    """({format, sha, ...} of line 1, {(kind, name): row}) of DIRECTORY/TABLE_NAME (verdicts.tsv; a device column's in
    the repository copy: column_table); ({}, {}) when absent. A table of another format carries no row (its keys are not
    these keys)."""
    path = Path(directory) / table_name
    if not path.is_file():
        return {}, {}
    lines = path.read_text(errors="replace").splitlines()
    words = lines[0].lstrip("# ").split() if lines else []
    head = {"format": words[0] if words else ""}
    head.update(dict(zip(words[1::2], words[2::2])))
    if head["format"] != FORMAT:
        return head, {}
    rows = {}
    for line in lines[2:]:
        cells = line.split("\t")
        if len(cells) == len(COLUMNS):
            row = dict(zip(COLUMNS, cells))
            # the key cell also holds the row's built-bytes key, after `+` (CARRIED BY BUILT BYTES)
            key, sep, built = row["key"].partition(BYTES_SEP)
            if sep and _BYTES_KEY.fullmatch(built):
                row["key"], row[BYTES_FIELD] = key, built
            rows[(row["kind"], row["name"])] = row
    return head, rows


def _key_cell(row: dict) -> str:
    """A row's key cell: its key and, when it has one, its built-bytes key after `+` (read_table splits them)."""
    key, built = _cell(row.get("key")), row.get(BYTES_FIELD) or ""
    return key + BYTES_SEP + built if _BYTES_KEY.fullmatch(built) and key and key != NO_KEY else key


def write_table(directory, rows: dict, table_name: str = TABLE, **head) -> Path:
    """DIRECTORY/TABLE_NAME (verdicts.tsv), rows sorted, written whole (a temporary file renamed over it)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    words = " ".join(f"{k} {v}" for k, v in head.items())
    body = ["\t".join(_key_cell(row) if c == "key" else _cell(row.get(c), 480 if c == "detail" else None)
                      for c in COLUMNS)
            for _, row in sorted(rows.items())]
    tmp = directory / f".{table_name}.{os.getpid()}.part"
    tmp.write_text("\n".join([f"# {FORMAT} {words}".rstrip(), "\t".join(COLUMNS)] + body) + "\n")
    os.replace(tmp, directory / table_name)
    return directory / table_name


# ---- the keys -------------------------------------------------------------------------------------------------------

def tree_blobs(repo: Path, sha: str = "HEAD") -> dict[str, str]:
    """{path: blob id} of every file of the commit (one `git ls-tree`: git has hashed them already)."""
    out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "-z", sha], check=True, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE).stdout.decode(errors="replace")
    blobs = {}
    for entry in out.split("\0"):
        meta, _, path = entry.partition("\t")
        parts = meta.split()
        if path and len(parts) == 3 and parts[1] == "blob":
            blobs[path] = parts[2]
    return blobs


def adapter_reads(adapter: str, path: str, data: tuple = ()) -> bool:
    """A file whose change can change ADAPTER's suite: its own files, its generator template (another adapter's
    template is not its input), what every adapter reads, the case file, the toolchain pin; for `c`, DATA too (audit
    w679a: check_tiers.c_runner_data, the oracle fixture directories the C runner opens at run time; the `adapter c`
    row's key moves once with them)."""
    name = Path(path).name
    if path in ADAPTER_MACHINERY or install_program(path):
        # (an install-check program is its language's install row's input only: INSTALL_PROGRAMS)
        return False
    if path.startswith("tools/ops/adapter_templates/") and name in CT.TEMPLATE_ADAPTER:
        return CT.TEMPLATE_ADAPTER[name] == adapter
    return (CT._under(path, CT.ADAPTER_PATHS[adapter]) or CT._under(path, CT.ALL_ADAPTERS)
            or CT._under(path, CT.CASES) or path in TOOLCHAIN
            or (adapter == "c" and bool(data) and CT._under(path, data)))


def adapter_key(blobs: dict, adapter: str, library: str, files: dict | None = None, data: tuple = ()) -> str:
    """FILES: the adapter's files of BLOBS ({path: blob} of those adapter_reads) when the caller has them already. DATA:
    adapter_reads'."""
    files = {p: b for p, b in blobs.items() if adapter_reads(adapter, p, data)} if files is None else files
    return key_of({"schema": KEY_SCHEMA, "kind": "adapter", "adapter": adapter, "files": files, "library": library})


# THE FORMS ROWS (2026-12-14; Andrew: "do what you think is best": the forms test is the adapter test). Each language's
# adapter is tested by its forms test over the stub library (tools/ops/adapter_forms.sh, on the laptop: no core
# library, no box), one row per language, kind `forms`, in docs/tests/latest/verdicts-forms.tsv with its logs in
# logs/forms/ (`forms --run DIR` from that run; every other column's files kept, and the CPU and device writes keep
# these). Its KEY holds what decides its answer: the adapter's own files and its generator template, what every adapter
# reads (check_tiers.ALL_ADAPTERS: the headers, the manifest, the generator), the stub library and its export
# generator, the toolchain pin; never the core library (the forms test loads none) nor what runs it (FORMS_MACHINERY).
FORMS_TABLE = "verdicts-forms.tsv"
FORMS_LOGS = "logs/forms/"
#: the stand-in library the forms tests load, its data and what builds it
# (2026-12-14: the Mojo stand-in: under src/capi/tests/stand_in/ its engine stand_in.mojo, canned.json,
# expected_calls.json, language_facts.json and forms_exclusions.json; the core files it imports; its generators and
# build. The C stub and its export generator are deleted.)
FORMS_SHARED = ("src/capi/tests/stand_in/", "tools/ops/gen_stand_in.py", "tools/ops/gen_expected_calls.py",
                "tools/ops/stand_in_build.sh", "src/capi/result_c.mojo", "src/capi/capi_abi.mojo",
                "src/capi/capi_error.mojo", "src/core/result_store.mojo", "src/core/result_array.mojo",
                "src/core/refusal_result.mojo", "src/core/refusal_fields.mojo", "src/core/last_error.mojo",
                "src/core/error_identifiers.mojo", "src/core/near_word.mojo", "src/capi/error_origin.mojo",
                "src/core/float_text.mojo", "src/core/member_dtypes.mojo", "src/core/member_convert.mojo",
                "src/core/shared_slot.mojo", "src/core/member_schema_hash.mojo",
                # (agent task w281: capi/result_c.mojo reads a field name through the core's one text rule)
                "src/core/text_utf8.mojo")
#: what runs the forms (its scheduler, the toolchain installs): in no key
FORMS_MACHINERY = ("tools/ops/adapter_forms.sh", "tools/ops/adapter_toolchains.sh", "tools/ops/adapter_tests_job.sh")
#: each language's install-check program, kept beside its adapter (tools/ops/install_checks.sh runs it): an input of that
#: language's INSTALL row only. No adapter's forms test, deliberate-mistake check or own suite builds or reads it (each
#: sits outside the package its adapter builds: go/install_check/ beside the go/mojolearn module, rust/install_check/
#: outside the workspace's members, r/install_check/ beside the r/mojolearn package, ...), so a change of it re-executes
#: none of them (2026-12-15: adding the nine programs had moved every language's forms and deliberate-mistake key).
INSTALL_PROGRAMS = {a: CT.ADAPTER_PATHS[a][0] + "install_check/" for a in CT.FORMS_ADAPTERS}


#: (audit w620a) THE ONE-TIME CROSS-LANGUAGE TEST'S PROGRAMS (docs/verification/CROSS_LANGUAGE_ONCE.md): each language's
#: generated case runner beside its adapter (<adapter tree>cross_language/, the C one under src/capi/), and the module
#: that makes its cases plain. No row runs or reads them (the test is never a row: it is run by hand, once), and no
#: adapter file is generated from that module, so they are in NO key: a change of the test's case list moves no
#: language's forms, adapter or install row.
ONE_TIME_PROGRAMS = tuple(CT.ADAPTER_PATHS[a][0] + "cross_language/" for a in CT.FORMS_ADAPTERS) + (
    "src/capi/tests/cross_language/", "tools/ops/adapter_templates/cross_language.py")


#: the prefixes install_program tests, made once at import (it is asked once per file of a key: was a tuple per call)
_PROGRAM_PREFIXES = tuple(INSTALL_PROGRAMS.values()) + ONE_TIME_PROGRAMS


def install_program(path: str) -> bool:
    """PATH is one language's install-check program (INSTALL_PROGRAMS), or a one-time test's program, which is in no
    row's key at all (ONE_TIME_PROGRAMS)."""
    return CT._under(path, _PROGRAM_PREFIXES)


def forms_reads(adapter: str, path: str) -> bool:
    """A file whose change can change ADAPTER's forms test (THE FORMS ROWS)."""
    name = Path(path).name
    if path in FORMS_MACHINERY or install_program(path) or CT._under(path, (FRAMEWORK_TESTS_DIR,)):
        # (the framework adapters' tests: no forms test nor install program reads them; THE FRAMEWORK ROWS' input)
        return False
    if path.startswith("tools/ops/adapter_templates/") and name in CT.TEMPLATE_ADAPTER:
        return CT.TEMPLATE_ADAPTER[name] == adapter
    return (CT._under(path, CT.ADAPTER_PATHS[adapter]) or CT._under(path, CT.ALL_ADAPTERS)
            or CT._under(path, FORMS_SHARED) or path in TOOLCHAIN)


def forms_key(blobs: dict, adapter: str) -> str:
    files = {p: b for p, b in blobs.items() if forms_reads(adapter, p)}
    return key_of({"schema": KEY_SCHEMA, "kind": "forms", "adapter": adapter, "files": files})


def write_forms(repo: Path, run: Path) -> tuple[int, str]:
    """docs/tests/latest/verdicts-forms.tsv and logs/forms/ from a forms run (tools/ops/adapter_forms.sh's output
    directory: rc/<adapter>, seconds/<adapter>, logs/<adapter>.log), keyed at the checkout's HEAD: (0, what was
    written) or (1, why nothing was written). Refused, every language named, unless every language of
    check_tiers.FORMS_ADAPTERS passed (a skipped one is not a pass) and the checkout is that commit (no changed file
    but the evidence directory's)."""
    return write_language_rows(repo, run, "forms", FORMS_TABLE, FORMS_LOGS, forms_key,
                               "the forms test over the stub library (tools/ops/adapter_forms.sh)")


# THE DELIBERATE-MISTAKE ROWS (2026-12-14; Andrew: "Reuse successful deliberate-mistake evidence when its inputs have
# not changed"). tools/ops/stand_in_sabotage.py's result per language, kind `sabotage`, one more row kind in the forms
# table (verdicts-forms.tsv; the forms writer keeps them). Its KEY holds what decides it: everything the language's
# forms key holds (its adapter files, generated and hand-written, its forms tests, its generator template, the
# stand-in's sources and data, the headers) and the mistake tool with its list (SABOTAGE_TOOL), over the files AS ON
# DISK (worktree_blobs: the local forms run is of the working tree). A row is reused (`--reuse`, adapter_forms.sh's
# step 3) only when it passed at the key the files have now; a red row is recorded and never reused; the release
# freeze runs every language (no --reuse) ONCE per freeze: a freeze call that finds every language's row passed,
# executed at the freeze's commit and at its key now (sabotage_gate) executes nothing (tools/release_capi.py
# release_sabotage; before 2026-12-15 every call of the freeze, each poll of the pending release run, executed it).
SABOTAGE_KIND = "sabotage"
SABOTAGE_TOOL = ("tools/ops/stand_in_sabotage.py", "tools/ops/stand_in_sabotage.json")


def sabotage_key(blobs: dict, adapter: str) -> str:
    files = {p: b for p, b in blobs.items() if forms_reads(adapter, p) or p in SABOTAGE_TOOL}
    return key_of({"schema": KEY_SCHEMA, "kind": SABOTAGE_KIND, "adapter": adapter, "files": files})


def sabotage_reusable(repo: Path, keys: dict) -> dict:
    """{language: its stored row} for each language of KEYS ({language: key now}) whose stored deliberate-mistake row
    PASSED at that same key (THE DELIBERATE-MISTAKE ROWS); every other language is run."""
    _head, rows = read_table(Path(repo) / LATEST, FORMS_TABLE)
    out = {}
    for lang, key in keys.items():
        row = rows.get((SABOTAGE_KIND, lang))
        if row is not None and row["verdict"] == "passed" and row["key"] == key:
            out[lang] = row
    return out


def write_sabotage(repo: Path, results: dict) -> Path:
    """The rows of the languages just run into the forms table, every other row kept: RESULTS {language: (caught
    every mistake, key, seconds, log)}; a language that did not catch every mistake is recorded `failed`."""
    repo = Path(repo)
    dest = repo / LATEST
    head, rows = read_table(dest, FORMS_TABLE)
    sha = CT.git(repo, "rev-parse", "HEAD").strip()
    date = time.strftime("%Y-%m-%d", time.gmtime())
    for lang, (ok, key, seconds, log) in results.items():
        rows[(SABOTAGE_KIND, lang)] = dict(
            kind=SABOTAGE_KIND, name=lang, verdict="passed" if ok else "failed", key=key, ran_sha=sha, ran_date=date,
            job="laptop", seconds=str(seconds), log=log,
            detail="every deliberate mistake caught" if ok else "a deliberate mistake NOT caught (never reused)")
    words = {k: v for k, v in head.items() if k != "format"} if head.get("format") == FORMAT else {}
    words.setdefault("sha", sha)
    words.setdefault("column", "forms")
    return write_table(dest, rows, FORMS_TABLE, **words)


# THE INSTALL ROWS (2026-12-14; AGENTS.md part 2: "One install check per language at the release"). Each language's
# package, as the release ships it, installed into a fresh directory and its small program run over the real library
# once at the release (tools/ops/install_checks.sh, run by the release's Linux build, tools/ops/capi_release_build_job.sh):
# one row per language of check_tiers.FORMS_ADAPTERS, kind `install`, in docs/tests/latest/verdicts-install.tsv with
# its logs in logs/install/ (`install --run DIR`, DIR holding rc/<language>, seconds/<language>, logs/<language>.log as
# the forms run does, detail/<language> the library's version, schema hash and column the program printed, and
# artifacts.sha256). The publish gate (release_gate with install=<the artifacts' digest>) wants every language's row
# passed, EXECUTED AT THE RELEASE'S COMMIT (an install check is of that release's packages, never carried from an
# earlier commit) and of THE RELEASE'S ARTIFACTS. Its key holds the adapter's files (its program beside it included),
# the headers, the manifest and the generator (what its forms key holds but the stand-in), the install script
# (INSTALL_TOOL: what a user does to install is what is checked) and THE ARTIFACTS: the sha256 of the SHA256SUMS of the
# wheels it installed (artifacts.sha256), whose core wheel carries the library's bytes, so a row of another build of the
# same commit is refused (the gate takes the digest of the release's own dist/linux/SHA256SUMS).
INSTALL_TABLE = "verdicts-install.tsv"
INSTALL_LOGS = "logs/install/"
# (2026-12-15) the install script and the tool that writes the native archive every language but python installs
# from and brew's formula (tools/ops/native_archive.py: the wheels' library files with the commit's headers; what pack
# put in the wheels is in the key through the artifacts)
INSTALL_TOOL = ("tools/ops/install_checks.sh", "tools/ops/native_archive.py")
# THE BREW ROW (2026-12-15; docs/release/HOMEBREW.md): the release's Homebrew formula installed from a local tap over
# the release's macOS core archive and its own test run (tools/ops/install_checks.sh unit_brew), ON THE MAC: the macOS
# release leg (tools/release_capi.py smoke-macos) runs `install_checks.sh brew` and writes it here (`brew --run DIR`,
# write_brew) as kind `brew`, name `brew`, in the install table, its log in logs/brew/; the Linux run states the unit
# "not on this machine" (rc word `elsewhere`) and writes the languages only (write_install), each write keeping the
# other's rows. Its key: the formula's template and the tap's README (packaging/homebrew/), the headers the archive
# carries, the install script and the archive and formula tool (INSTALL_TOOL), and the artifacts: the sha256 of the
# macOS dist/macos/SHA256SUMS (the archive is repackaged from that wheel). The publish gate wants it (install_gate)
BREW = "brew"
BREW_KIND = "brew"
BREW_LOGS = "logs/brew/"
BREW_FILES = ("packaging/homebrew/", "src/capi/mojolearn_core.h", "src/capi/mojolearn_estimators.h",
              "src/capi/mojolearn_functions.h",
              # (2026-12-15) what else the core archive carries from the commit, and so the keg: the C++ adapter's
              # headers and CMake package, and the Mojo API the archive's mojo_api.mojoc is precompiled from
              # (tools/ops/native_archive.py cpp_files, mojo)
              "cpp/include/mojolearn/", "cpp/cmake/", "src/mojo_api/")
#: every unit tools/ops/install_checks.sh knows (its ALL): the languages (the Linux run's rows), then brew (the Mac's)
INSTALL_UNITS = tuple(CT.FORMS_ADAPTERS) + (BREW,)
#: what one language's install check reads besides its adapter's files and its program (2026-12-15, Julia's General
#: registration, docs/release/JULIA.md): the julia unit writes the package's Artifacts.toml from the template with the
#: generator (tools/ops/julia_artifacts.jl) and checks that the package's LICENSE is the repository's: in that row's key
#: only (no forms test reads them)
INSTALL_EXTRA = {"julia": ("packaging/julia/", "tools/ops/julia_artifacts.jl", "LICENSE")}
# THE MLTBX ROW (2026-12-15; docs/release/MATLAB.md): one more install row, kind `install`, name `mltbx`: the release's
# MATLAB toolbox file built, installed into a clean MATLAB and run there (one fit, one predict, on Linux x86-64, which
# decides the row, and on macOS arm64, recorded in the row's detail and log and never blocking it; the log opens with
# each platform's MATLAB release, version, computer('arch') and runner) by .github/workflows/matlab-toolbox.yml, whose
# artifact `mltbx-result` is the run directory
# (`install --unit mltbx --run <it>`). Not a unit of tools/ops/install_checks.sh (the CPU box has no MATLAB; its matlab
# row stays the Octave one): it is written on its own, after the candidate holds both platforms' native archives, and
# the other install rows are kept. Its ARTIFACTS are the sha256 of the release's NATIVE-SHA256SUMS (the archives the
# toolbox is made of); its key holds the MATLAB adapter's files (matlab/: the package, the gateway's source, the
# packaging script, the getting-started script), its install-check programs (matlab/install_check/), the headers and
# the manifest and generator every adapter reads, and the workflow itself.
MLTBX = "mltbx"
MLTBX_FILES = (".github/workflows/matlab-toolbox.yml",)
# THE LINKED ROWS (2026-12-16): the install checks of the languages that link the core when a program is built, run on
# each GPU gate (tools/release_capi.py gate-nvidia, gate-amd; tools/ops/capi_gpu_gate_job.sh CAPI_INSTALL_LINKED:
# tools/ops/install_checks.sh with INSTALL_EXPECT_AUTO over the candidate's Linux wheels and archives): the program
# takes that GPU's library with no library named. Kind `install`, names `<language>-<vendor>` (go-hip, cpp-cuda: the
# vendor word of columns.json), and on AMD `bound-hip`, the device memory a linked program holds, the measurement that
# decides the linked default (adapters/select/mojolearn_select.c SEL_LINKED_AMD; with the switch at 0 the run has no
# such row and none is wanted). Written by the gate step (`install --unit cuda|hip --run <the job's install-linked/>`),
# beside the other install rows and never over them, keyed as they are: the language's files and program, the install
# script, the artifacts (the Linux wheels' SHA256SUMS, the same lines the release's dist/linux/SHA256SUMS holds), and
# the two files that say which library a linked program takes and how it is bounded (LINKED_FILES). The publish gate
# wants every one executed at the release's commit.
LINKED_LANGUAGES = ("go", "rust", "cpp", "mojo")
#: {the vendor word of the rows: the release step that runs them}
LINKED_VENDORS = {"cuda": "gate-nvidia", "hip": "gate-amd"}
BOUND = "bound-hip"
LINKED_SWITCH = "adapters/select/mojolearn_select.c"
LINKED_FILES = (LINKED_SWITCH, "src/core/process_setup.mojo")
#: every linked row there can be: {name: the language whose program it runs} (the bound row runs the C++ program)
LINKED_ROWS = {**{f"{x}-{v}": x for v in LINKED_VENDORS for x in LINKED_LANGUAGES}, BOUND: "cpp"}
#: THE ROWS THE PUBLISH GATE WANTS (install_gate), the one list: the nine languages (the Linux install checks), brew
#: (the Mac's, kind `brew`), the toolbox (mltbx, written from the MATLAB workflow) and the linked rows of the GPU gates
GATE_INSTALL_ROWS = tuple(CT.FORMS_ADAPTERS) + (BREW, MLTBX) + tuple(LINKED_ROWS)
# AN INSTALL ROW OF ANOTHER COMMIT (audit w501a, 2026-12-18; tools/release_capi.py THE CARRY: a --refreeze whose
# packages are byte-equal must not run a GPU gate's linked languages again). A passed row executed at an earlier commit
# stands for the release's commit only when (1) its key is the key its files and the release's artifacts give at the
# release's commit (the adapter's files and program, the install script, the wheels' SHA256SUMS: install_key) and (2)
# nothing else it ran over moved between its commit and the release's (INSTALL_CARRY_ALSO, read from git: the toolchain
# that compiles the Mojo package and the programs, the machinery that sets up the language toolchains, the sources the
# native archive is made of beside the wheels' library files, the selector and the gate job that runs the linked rows).
# The native archives' own bytes are not in the key: they are made from the wheels (in the key) and those sources (here).
# Never: the bound row (a measurement of the device's memory). A row whose commit git cannot read is stale.
# THE TOOLBOX AND BREW ROWS (lane w506, 2026-12-19; Andrew: "freeze the shipped bytes, not a commit"): they were never
# carried, so a commit that changed only a check program or a tool ran the MATLAB workflow and the Mac's brew install
# again over the very same archives. Each row's key already holds what it ran over: the toolbox's, the sha256 of the
# NATIVE-SHA256SUMS it was made of, the MATLAB adapter's files and the workflow; brew's, the sha256 of the macOS
# SHA256SUMS, the formula, the headers and the install script. So they are carried by the one rule above: the same key
# at the release's commit and no INSTALL_CARRY_ALSO file moved. Other archives, another formula, another workflow or
# a moved install script: another key, and the row runs.
INSTALL_CARRY_ALSO = TOOLCHAIN + FORMS_MACHINERY + ADAPTER_MACHINERY + INSTALL_TOOL + LINKED_FILES + (
    "src/capi/", "cpp/include/mojolearn/", "cpp/cmake/", "src/mojo_api/", "adapters/select/",
    "tools/ops/capi_gpu_gate_job.sh")
INSTALL_PER_COMMIT = (BOUND,)


def install_carry(repo: Path, sha: str, row: dict, name: str, blobs: dict) -> str:
    """"" when the passed install ROW of NAME, executed at another commit and at the key BLOBS (the checkout's files)
    give now, stands for the release's commit SHA (AN INSTALL ROW OF ANOTHER COMMIT), else why it does not. The
    checkout must BE the release's commit (its HEAD is SHA): the key was computed from its files."""
    if name in INSTALL_PER_COMMIT:
        return f"{name} is never carried from another commit"
    try:
        head = CT.git(Path(repo), "rev-parse", "HEAD").strip()
    except (subprocess.CalledProcessError, OSError) as e:
        return f"the checkout's commit cannot be read ({str(e)[:80]})"
    if head != sha:
        return f"the checkout is at {head[:12]}, not the release's commit (the key is of the checkout's files)"
    try:
        then = tree_blobs(Path(repo), row["ran_sha"])
    except (subprocess.CalledProcessError, OSError, KeyError) as e:
        return f"its commit {str(row.get('ran_sha'))[:12]} cannot be read ({str(e)[:80]})"
    if not then:
        return f"its commit {str(row.get('ran_sha'))[:12]} holds no files"
    moved = sorted(p for p in set(then) | set(blobs) if CT._under(p, INSTALL_CARRY_ALSO) and then.get(p) != blobs.get(p))
    if moved:
        return f"{len(moved)} files it ran over moved since ({', '.join(moved[:3])})"
    return ""


def linked_names(repo: Path, vendor: str) -> tuple[str, ...]:
    """The linked rows of VENDOR (THE LINKED ROWS) the checkout REPO's GPU gate makes: the languages', and bound-hip
    on AMD unless the selector's switch reads 0 (a switch that cannot be read wants the row)."""
    names = tuple(f"{x}-{vendor}" for x in LINKED_LANGUAGES)
    if vendor != "hip":
        return names
    try:
        text = (Path(repo) / LINKED_SWITCH).read_text(errors="replace")
    except OSError:
        text = ""
    return names if re.search(r"^#define SEL_LINKED_AMD 0$", text, re.M) else names + (BOUND,)


def install_key(blobs: dict, adapter: str, artifacts: str) -> str:
    if adapter == MLTBX:
        files = {p: b for p, b in blobs.items()
                 if (forms_reads("matlab", p) and not CT._under(p, FORMS_SHARED))
                 or CT._under(p, (INSTALL_PROGRAMS["matlab"],)) or p in MLTBX_FILES}
        return key_of({"schema": KEY_SCHEMA, "kind": "install", "adapter": adapter, "files": files,
                       "artifacts": artifacts})
    if adapter == BREW:
        files = {p: b for p, b in blobs.items() if CT._under(p, BREW_FILES) or p in INSTALL_TOOL}
        return key_of({"schema": KEY_SCHEMA, "kind": "install", "adapter": adapter, "files": files,
                       "artifacts": artifacts})
    # (its own program, INSTALL_PROGRAMS, is in this key and in no forms key)
    language, also = LINKED_ROWS.get(adapter, adapter), LINKED_FILES if adapter in LINKED_ROWS else ()
    files = {p: b for p, b in blobs.items()
             if (forms_reads(language, p) and not CT._under(p, FORMS_SHARED)) or p in INSTALL_TOOL or p in also
             or CT._under(p, (INSTALL_PROGRAMS[language],) + INSTALL_EXTRA.get(language, ()))}
    return key_of({"schema": KEY_SCHEMA, "kind": "install", "adapter": adapter, "files": files,
                   "artifacts": artifacts})


def install_artifacts(run: Path) -> str:
    """The artifacts' digest an install run names (artifacts.sha256: the sha256 of the SHA256SUMS it installed from),
    "" when it names none."""
    path = Path(run) / "artifacts.sha256"
    word = path.read_text().strip() if path.is_file() else ""
    return word if re.fullmatch(r"[0-9a-f]{64}", word) else ""


def write_install(repo: Path, run: Path, job: str = "laptop", unit: str = "", ran_at: str = "") -> tuple[int, str]:
    """docs/tests/latest/verdicts-install.tsv and logs/install/ from the release's install checks (THE INSTALL ROWS):
    (0, what was written) or (1, why nothing was written); refused, every language named, as write_forms is, and when
    the run names no artifacts (artifacts.sha256) or ran at another commit than the checkout's HEAD (commit: the
    checkout the box read the programs and the adapters' sources from). JOB: the box job that ran them (the release
    build's). The languages only: brew is not on that machine (THE BREW ROW, write_brew); its row is kept. UNIT `mltbx`
    (THE MLTBX ROW): RUN is the toolbox workflow's result and only its row is written, the languages' rows and logs
    kept; the install checks' write keeps the mltbx row in turn. UNIT `cuda` or `hip` (THE LINKED ROWS): RUN is a GPU
    gate job's install-linked/ and only that vendor's rows are written; every write keeps the rows of the others."""
    if unit and unit != MLTBX and unit not in LINKED_VENDORS:
        return 1, (f"REFUSED: --unit {unit}: only {MLTBX} is written on its own, and the linked rows of "
                   f"{' or '.join(LINKED_VENDORS)} (the others come from install_checks.sh)")
    names = (linked_names(repo, unit) if unit in LINKED_VENDORS else (unit,) if unit else tuple(CT.FORMS_ADAPTERS))
    # (the rows this write stands for: a bound row the switch no longer makes goes with its vendor's write)
    mine = set(names) | {n for n in LINKED_ROWS if unit in LINKED_VENDORS and n.endswith("-" + unit)}
    keep = tuple(n for n in tuple(CT.FORMS_ADAPTERS) + (MLTBX,) + tuple(LINKED_ROWS) if n not in mine)
    artifacts, why = _install_run(repo, run, ran_at)
    if why:
        return 1, why
    detail = ("a program linked against the release's package took this GPU's library with no library named"
              if unit in LINKED_VENDORS else
              "the language's release package installed and its program run over the real library")
    commit_file = Path(run) / "commit"
    ran = commit_file.read_text().strip() if commit_file.is_file() else ""
    return write_language_rows(repo, run, "install", INSTALL_TABLE, INSTALL_LOGS,
                               lambda blobs, a: install_key(blobs, a, artifacts), detail,
                               job=job, names=names, keep=keep, ran_sha=ran if ran_at and ran == ran_at else "")


def write_brew(repo: Path, run: Path, job: str = "laptop") -> tuple[int, str]:
    """THE BREW ROW from the Mac's `install_checks.sh brew` run (tools/release_capi.py smoke-macos): kind `brew` in
    verdicts-install.tsv, its log in logs/brew/, keyed with the artifacts the run names (the sha256 of dist/macos/
    SHA256SUMS); refused as write_install is. The languages' rows are kept."""
    artifacts, why = _install_run(repo, run)
    if why:
        return 1, why
    return write_language_rows(repo, run, BREW_KIND, INSTALL_TABLE, BREW_LOGS,
                               lambda blobs, a: install_key(blobs, a, artifacts),
                               "the release's Homebrew formula installed over the release's core archive and its test run",
                               job=job, names=(BREW,))


def _install_run(repo: Path, run: Path, ran_at: str = "") -> tuple[str, str]:
    """(the artifacts' digest, "") of an install checks' directory run at the checkout's HEAD, else ("", why not).
    RAN_AT (lane w506; tools/release_tool: the release's source commit when its checks commit moved): a run at that
    commit is taken too; its rows are then written as executed at RAN_AT with the keys RAN_AT's files give, and count
    for the checkout's commit only by AN INSTALL ROW OF ANOTHER COMMIT (install_carry)."""
    # (THE MLTBX ROW: a trial of matlab-toolbox.yml from a branch, input trial, writes `trial` beside its result; it is
    # never a row, whatever its rc)
    if (Path(run) / "trial").is_file():
        return "", (f"REFUSED: {run} is a trial run of matlab-toolbox.yml ({(Path(run) / 'trial').read_text().strip()}): "
                    "a trial never makes the publish gate's row; run the workflow on the candidate tag")
    artifacts = install_artifacts(run)
    if not artifacts:
        return "", (f"REFUSED: {run} names no artifacts (artifacts.sha256, the sha256 of the SHA256SUMS installed): "
                    "not an install checks' directory of tools/ops/install_checks.sh")
    commit_file = Path(run) / "commit"
    ran = commit_file.read_text().strip() if commit_file.is_file() else ""
    head = CT.git(Path(repo).resolve(), "rev-parse", "HEAD").strip()
    if ran != head and not (ran_at and ran == ran_at):
        return "", (f"REFUSED: {run} ran at {ran[:12] or 'no named commit (commit)'}, not the checkout's {head[:12]}: "
                    "an install row is of the commit whose sources were installed")
    return artifacts, ""


# THE FRAMEWORK ROWS (2026-12-16; Andrew: "they get rerun but only when those adapters change?"). The Python package's
# framework adapters (AnnData, MuData, PyTorch program admission) are tested by their own test files
# (python_capi/tests/framework/) and installed-wheel checkers, which the wheel verify smoke's adapters step runs with
# each extra in its own venv (tools/ops/wheel_verify_smoke.py ADAPTER_EXTRAS). One row per extra and side
# (`anndata@cpu`, `torch@gpu`), kind `framework`, in docs/tests/latest/verdicts-framework.tsv with its log in
# logs/framework/ (`framework --run <smoke OUT>/framework`, written as the install rows are: every row green, the
# checkout clean at the commit the smoke's tooling ran). Its KEY holds what decides its answer: THE ARTIFACTS (the
# sha256 of the core wheel's and the GPU plugin wheel's bytes the step installed: the package and its adapters as
# shipped), the framework tests and their conftests, the package's pytest settings, the adapters' sources and the
# checkers the step runs (FRAMEWORK_FILES); never what runs them (wheel_verify_smoke.py, its shell). The adapters step
# reads this table first and CARRIES an extra and side whose row passed at the key it computes now: nothing of it
# runs again (wheel_verify_smoke.py `framework_carried`).
FRAMEWORK_KIND = "framework"
FRAMEWORK_TABLE = "verdicts-framework.tsv"
FRAMEWORK_LOGS = "logs/framework/"
FRAMEWORK_TESTS_DIR = "python_capi/tests/framework/"
FRAMEWORK_FILES = (FRAMEWORK_TESTS_DIR, "python_capi/tests/conftest.py", "python_capi/pyproject.toml",
                   "python_capi/mojolearn_capi/adapters/", "tools/check_anndata_adapter.py",
                   "tools/check_mudata_adapter.py", "tools/check_native_adapters.py", "tools/check_max_adapter.py",
                   "tools/python_test_inventory.py")


def framework_key(blobs: dict, name: str, artifacts: str) -> str:
    """THE FRAMEWORK ROWS' key of NAME (`<extra>@<side>`) for the wheels whose bytes' digest is ARTIFACTS."""
    files = {p: b for p, b in blobs.items() if CT._under(p, FRAMEWORK_FILES)}
    return key_of({"schema": KEY_SCHEMA, "kind": FRAMEWORK_KIND, "name": name, "files": files,
                   "artifacts": artifacts})


def write_framework(repo: Path, run: Path, job: str = "laptop") -> tuple[int, str]:
    """docs/tests/latest/verdicts-framework.tsv and logs/framework/ from the smoke's RUN (<smoke OUT>/framework: rc/,
    seconds/, logs/ per `<extra>@<side>`, artifacts.sha256, commit); refused as write_install is. The rows of the other
    sides (a CPU smoke's write keeps the GPU smoke's rows, and the other way) are kept."""
    artifacts, why = _install_run(repo, run)
    if why:
        return 1, why
    names = tuple(sorted(p.name for p in (Path(run) / "rc").iterdir())) if (Path(run) / "rc").is_dir() else ()
    if not names:
        return 1, f"REFUSED: {run} holds no framework unit (rc/<extra>@<side>)"
    _head, old = read_table(Path(repo).resolve() / LATEST, FRAMEWORK_TABLE)
    keep = tuple(n for k, n in old if k == FRAMEWORK_KIND and n not in names)
    return write_language_rows(repo, run, FRAMEWORK_KIND, FRAMEWORK_TABLE, FRAMEWORK_LOGS,
                               lambda blobs, a: framework_key(blobs, a, artifacts),
                               "the framework adapter's tests and checkers over the installed wheels, with its extra",
                               job=job, names=names, keep=keep)


def framework_carried(repo: Path, names, artifacts: str) -> dict:
    """{name: the row} of NAMES whose framework row passed at the key the checkout's HEAD and ARTIFACTS give now: the
    adapters step runs nothing of them. None carried when the checkout differs from HEAD in a key file (the key is of
    HEAD's files), when git cannot be read, or with no table."""
    repo = Path(repo).resolve()
    try:
        dirty = CT.git(repo, "status", "--porcelain", "--untracked-files=all", "--", *FRAMEWORK_FILES).strip()
        blobs = tree_blobs(repo, "HEAD")
    except (OSError, subprocess.SubprocessError):
        return {}
    if dirty:
        return {}
    _head, rows = read_table(repo / LATEST, FRAMEWORK_TABLE)
    out = {}
    for n in names:
        row = rows.get((FRAMEWORK_KIND, n))
        if row and row.get("verdict") == "passed" and row.get("key") == framework_key(blobs, n, artifacts):
            out[n] = row
    return out


def write_language_rows(repo: Path, run: Path, kind: str, table: str, logs: str, key_fn, detail: str,
                        job: str = "laptop", names=CT.FORMS_ADAPTERS, keep=(), ran_sha: str = "") -> tuple[int, str]:
    """The one writer of the per-language rows run on this machine (THE FORMS ROWS, THE INSTALL ROWS): TABLE and LOGS
    under docs/tests/latest/ from RUN, one row of KIND per name of NAMES (the languages of check_tiers.FORMS_ADAPTERS;
    THE BREW ROW: brew alone, kind `brew`; THE MLTBX ROW: mltbx alone), keyed by KEY_FN at the checkout's HEAD; nothing
    written unless every one passed and the checkout is that commit; the table's rows of another kind are kept. A
    row's detail is RUN/detail/<name> when the run wrote one (the install checks: what the program printed), else
    DETAIL. KEEP: names of KIND whose rows and logs, written by another run, stay as they are (THE MLTBX ROW beside the
    languages' install rows, and they beside it); every other row of KIND is replaced."""
    repo, run = Path(repo).resolve(), Path(run)
    sha = CT.git(repo, "rev-parse", "HEAD").strip()
    # every changed or untracked FILE outside the evidence directory and build/ (2026-12-14: plain `--porcelain` names
    # an untracked directory once, `?? docs/`, so a first evidence directory in a checkout without docs/tests read as a
    # change of the checkout and the write was refused)
    dirty = [ln[3:] for ln in CT.git(repo, "status", "--porcelain", "--untracked-files=all", "--", ".",
                                     f":(exclude){LATEST}", ":(exclude)build").splitlines() if ln[3:]]
    if dirty:
        return 1, (f"REFUSED: the checkout differs from {sha[:12]} ({len(dirty)} files: {', '.join(dirty[:5])}): "
                   f"commit first, then run the {kind} checks")
    # RAN_SHA (lane w506; _install_run RAN_AT): the run was executed at that commit, not the checkout's: its rows say
    # so and are keyed by that commit's files (what it really ran with), never by the checkout's
    blobs = tree_blobs(repo, ran_sha or sha)
    date = time.strftime("%Y-%m-%d", time.gmtime())
    rows, problems = {}, []
    for a in names:
        rc_path = run / "rc" / a
        rc = rc_path.read_text().strip() if rc_path.is_file() else "none"
        secs = (run / "seconds" / a).read_text().strip() if (run / "seconds" / a).is_file() else ""
        if rc != "0":
            problems.append(f"{kind} {a}: {'skipped' if rc == 'skip' else 'not run' if rc == 'none' else 'rc ' + rc}")
            continue
        own = run / "detail" / a
        # (one line, no tab: a table field)
        # (400: the install detail's version, schema hash, column and what it installed from)
        text = " ".join(own.read_text(errors="replace").split())[:400] if own.is_file() else ""
        rows[(kind, a)] = dict(kind=kind, name=a, verdict="passed", key=key_fn(blobs, a), ran_sha=ran_sha or sha,
                               ran_date=date, job=job, seconds=secs, log=f"{logs}{a}.log", detail=text or detail)
    if problems:
        return 1, f"REFUSED: {len(problems)} languages are not green (nothing written): " + "; ".join(problems)
    dest = repo / LATEST
    # the table's rows of another kind are kept (THE DELIBERATE-MISTAKE ROWS live in the forms table), and of this kind
    # the rows of KEEP (THE MLTBX ROW)
    _old_head, old_rows = read_table(dest, table)
    rows.update({k: r for k, r in old_rows.items() if (k[0] != kind or k[1] in keep) and k not in rows})
    _remove(dest / table)
    if keep and (dest / logs).is_dir():
        # (every log but KEEP's, as the whole directory went before)
        for old in (dest / logs).iterdir():
            if old.name not in {f"{a}.log" for a in keep}:
                _remove(old)
    else:
        _remove(dest / logs.rstrip("/"))
    dropped = 0
    for a in names:
        src = run / "logs" / f"{a}.log"
        text, n = clean_text(src.read_text(errors="replace")) if src.is_file() else ("", 0)
        dropped += n
        (dest / logs).mkdir(parents=True, exist_ok=True)
        (dest / f"{logs}{a}.log").write_text(text)
    write_table(dest, rows, table, sha=sha, column=kind)
    (dest / "README.md").write_text(cpu_readme(repo, dest))
    return 0, (f"{LATEST}/{table} written for {sha[:12]}: {len(rows)} languages, all green; {dropped} credential "
               "lines dropped")


def forms_section(dest: Path) -> str:
    """README.md's part of the forms rows (THE FORMS ROWS), "" when DEST holds none."""
    head, rows = read_table(dest, FORMS_TABLE)
    if head.get("format") != FORMAT or not rows:
        return ""
    return "\n".join([
        "## The adapters' forms tests", "",
        f"`{FORMS_TABLE}` shows that commit `{head.get('sha', '?')}` passes the forms test of every language adapter "
        f"({', '.join(sorted(n for k, n in rows if k == 'forms'))}): each adapter over the stub library, no core "
        f"library; the logs are in `{FORMS_LOGS}`.", "",
        "- a row's key holds the adapter's files, its generator template, the headers and the manifest, the stub "
        "library and its generator: it is carried only while all of them are unchanged",
        "- reproduce: check out the commit, `bash tools/ops/adapter_forms.sh`, then "
        "`python3 tools/ops/verdict_table.py forms --run build/adapter_forms`", ""])


def library_key(units: dict) -> str:
    return key_of({"schema": KEY_SCHEMA, "kind": "library", "units": units})


# THE LIBRARY'S BYTES, NOT THE VERIFY'S INPUTS (lane w53-core-reach, 2026-12-13). A linked check and an adapter run the
# built C library, a unit-front check runs its own program beside the built UNITS: what decides their answers is those
# libraries' bytes, whose inputs are the LIBRARY BUILD KEYS (tools/ops/core_reach.py library_build_keys: each library's
# own closure, a unit's seam, flags, toolchain, byte-changing build steps). The verify keys (library_key above) also
# hold the front's whole closure in every unit, the verify references, tables and reached units, so an edit of a verify
# reference or of any front file re-ran every unit-front check and adapter. Used when the caller has the build keys
# (cmd_keys); library_key stays the form without them.
def library_build_key(build: dict) -> str:
    """The key of the whole built library (the front and every unit): linked checks and adapters."""
    return key_of({"schema": KEY_SCHEMA, "kind": "library-build", "libraries": build})


def units_build_key(build: dict) -> str:
    """The key of the built UNITS (the front left out: a unit-front check compiles its own front code, its program
    stands in the front's place in its run directory and never loads the front library)."""
    return key_of({"schema": KEY_SCHEMA, "kind": "units-build", "units": {u: k for u, k in build.items() if u != "front"}})


def runner_blobs(blobs: dict) -> dict:
    """{path: blob} of the C runner's files in BLOBS that a verify row reads (C_RUNNER less C_CASE_DATA): read once by
    compute_keys for every unit's row."""
    return {p: b for p, b in blobs.items() if CT._under(p, C_RUNNER) and not C_CASE_DATA.fullmatch(p)}


def verify_key(blobs: dict, unit_key: str, reached: dict | None = None, runner: dict | None = None) -> str:
    """A unit's verify row key: its unit key, the C runner's files and, when it reaches any, the unit keys of the
    units its lanes reach through a seam (REACHED {unit: key}; check_tiers.py THE SEAM REACH): a stack unit's edit then
    moves the rows of the units whose lanes run its code. A unit that reaches none keeps the key it had before.
    RUNNER: runner_blobs(BLOBS) when the caller has it.
    WHY THIS ROW IS NOT SPLIT BY TEST (audit w1114a), as a device column's units are (tools/release_changed.py THE TESTS OF
    A CHANGED UNIT). The row is evidence of the C program: that `verify` started and read through the exported C functions
    answers for a whole unit in ONE call (smoke_verify.h `verify_selected_lanes`), and its checks are of that call's answer:
    its exit, its counts, its report. The row keeps that one verdict and the counts, no test's digest or outcome, so there
    is nothing in it to carry for one test, and a row made of some tests of this run and some of another would be a call
    that never took place. The tests' own verdicts on this column are the CPU column's record, which is per test. So a
    unit's row runs whole when its unit, or a library its process opened, moved."""
    runner = runner_blobs(blobs) if runner is None else runner
    fields = {"schema": KEY_SCHEMA, "kind": "verify", "column": "cpu", "unit": unit_key, "runner": runner}
    if reached:
        fields["reach"] = dict(sorted(reached.items()))
    return key_of(fields)


def lane_counts(repo: Path, units) -> dict[str, int]:
    """{unit: its verify lane count} for each of UNITS with a verify table (lane w591: the index's places,
    tools/ops/verify_data.py `unit_lanes`, over REPO's python_capi/mojolearn_capi/models); a unit with no table (a
    stack unit) is absent, and every unit when the index does not read."""
    try:
        lanes = VD.unit_lanes(Path(repo) / "python_capi" / "mojolearn_capi" / "models")
    except VD.DataError:
        return {}
    return {u: len(lanes[u]) for u in units if u in lanes}


_DATA_AT: dict = {}


def _data_at(repo: Path, sha: str | None, rel: str) -> bytes | None:
    """The bytes of REPO's file REL at commit SHA (`git show`, read once per (repo, sha, file) per process), or of the
    working tree when SHA is None; None when absent. Audit w591a: the verify part was read from the working tree while
    every other input of the same key is the commit's blobs (`tree_blobs`), so keys computed for a commit other than
    the checked-out tree named the wrong tables."""
    at = (str(repo), sha, rel)
    if at not in _DATA_AT:
        data = None
        if sha is None:
            try:
                data = (Path(repo) / rel).read_bytes()
            except OSError:
                data = None
        else:
            r = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{rel}"], stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL)
            data = r.stdout if r.returncode == 0 else None
        _DATA_AT[at] = data
    return _DATA_AT[at]


def verify_part(repo: Path, unit: str, sha: str | None = None) -> dict:
    """THE UNIT'S OWN PART OF THE VERIFY (lane w591; tools/ops/capi_split.py `verify_keys` keys the same): its table
    file's body sha256, its slice of the index (the fixtures its tests read with it) and the fixtures no test names, read
    from REPO's data files at commit SHA (the working tree when None; "-" each when absent or unreadable). The packaged
    files the code opens itself are in `verify_rest`, by their blobs."""
    models = "python_capi/mojolearn_capi/models/"
    part = {"index": "-", "fixtures": "-", "table": "-"}
    data = _data_at(repo, sha, models + VD.INDEX_NAME)
    if data is not None:
        try:
            parsed = (str(repo), sha, "#index")  # the index parsed once per (repo, sha), not once per unit
            if parsed not in _DATA_AT:
                ix = VD.index_of(data, VD.INDEX_NAME)
                # lane w1111: which fixtures each unit's tests read is said by the tables' rows (VD.fixture_reads): the
                # tables of the same commit, a missing or unreadable one None (its unit then holds every fixture)
                ix["table_data"] = {}
                for u in ix["tables"]:
                    raw = _data_at(repo, sha, models + VD.table_name(u))
                    try:
                        ix["table_data"][u] = VD.table_of(raw, u, VD.table_name(u)) if raw is not None else None
                    except VD.DataError:
                        ix["table_data"][u] = None
                _DATA_AT[parsed] = ix
            ix = _DATA_AT[parsed]
            part["index"] = hashlib.sha256(VD.unit_slice(ix, unit)).hexdigest()
            part["fixtures"] = VD.fixtures_sha(ix)
        except VD.DataError:
            pass
    data = _data_at(repo, sha, models + VD.table_name(unit))
    if data is not None:
        try:
            part["table"] = VD.table_of(data, unit, VD.table_name(unit))["sha"]
        except VD.DataError:
            pass
    return part


def reference_counts(repo: Path, units) -> dict[str, int]:
    """{unit: its recorded references} for each of UNITS with a references file (src/core/verify_references/<unit>.json
    `lanes`: one digest per lane, tools/ops/gen_verify_table.py --record); a unit with no readable file is absent."""
    out = {}
    for u in units:
        path = Path(repo) / "src" / "core" / "verify_references" / f"{u}.json"
        try:
            lanes = json.loads(path.read_text(errors="replace")).get("lanes")
        except (OSError, ValueError, AttributeError):
            continue
        out[u] = sum(1 for v in lanes.values() if v) if isinstance(lanes, dict) else 0
    return out


def smoke_unit(repo: Path, units) -> tuple[str, int] | None:
    """THE VERIFY SMOKE's unit, by rule (module note THE SMOKE'S UNIT): (the unit with the fewest verify lanes among
    those with at least one lane and at least one recorded reference, else among those with a lane; its lane count),
    the first by name on a tie; None when no unit has a lane. (2026-12-14: kernel, 48 lanes, 5 references; the smaller
    nnscvi, formats, lmtok, lmbyte and lmcausal have none.) An OPT-IN unit (tools/ops/opt_in_units.py) is never the
    smoke: its table is the few tests that ask for one parameter value (operandsnn's), not a unit's whole code."""
    import opt_in_units
    opted = {u for u, _seam, _param, _value in opt_in_units.of_repo(repo)}
    counts = {u: n for u, n in lane_counts(repo, units).items() if n > 0 and u not in opted}
    if not counts:
        return None
    refs = reference_counts(repo, counts)
    pool = [u for u in counts if refs.get(u, 0) > 0] or list(counts)
    u = min(sorted(pool), key=lambda x: counts[x])
    return u, counts[u]


def smoke_model_lanes(text: str) -> list[str]:
    """THE MODEL-IMPORT LANES the verify smoke runs beside its unit (lane w621; the one list, SMOKE_LANES_SOURCE): the
    lane names of that file's TEXT, in order, read as the C runner reads it (smoke_verify.h verify_smoke_lanes: one name
    a line, '#' lines and blank lines skipped, spaces around a name dropped); [] when it has none."""
    return [s for s in (ln.strip(" \t\r") for ln in (text or "").split("\n")) if s and not s.startswith("#")]


def smoke_model_units(repo: Path, lanes: list[str]) -> list[str]:
    """The units whose verify tables hold any of LANES (tools/ops/verify_data.py `unit_lanes`, the index of REPO's
    python_capi/mojolearn_capi/models), sorted; [] when the index does not read. Their verify keys join the smoke row's
    key (compute_keys), so the smoke runs again when a unit the model-import lanes run in changes."""
    if not lanes:
        return []
    try:
        per_unit = VD.unit_lanes(Path(repo) / "python_capi" / "mojolearn_capi" / "models")
    except VD.DataError:
        return []
    wanted = set(lanes)
    return sorted(u for u, names in per_unit.items() if wanted.intersection(names))


def smoke_key(blobs: dict, unit: str, unit_key: str, reached: dict | None = None,
              models: dict | None = None) -> str:
    """The `verify-smoke cpu` row's key: the smoke unit's name and its verify row key (verify_key: the unit key, the C
    runner's files, the unit keys of its reach), so it moves when they do, or when another unit becomes the smoke's.
    MODELS (lane w621): {unit: its verify row key} of the units holding THE MODEL-IMPORT LANES the smoke also runs
    (smoke_model_units), so the row moves when any of them changes."""
    fields = {"schema": KEY_SCHEMA, "kind": "verify-smoke", "column": "cpu", "unit": unit,
              "verify": verify_key(blobs, unit_key, reached)}
    if models:
        fields["models"] = dict(sorted(models.items()))
    return key_of(fields)


def native_cell(fields: dict) -> tuple[str, str, str | None]:
    """(a native row's key, its note, its built-bytes cell or None) from its check's fields (compute_keys). A linked
    check runs in the whole built library, a unit-front check beside the built units: the rest of its key is its own
    fields with the library's place marked (its program's sources, data, flags, compiler)."""
    import native_testsuite_cache as ntc
    unresolved = fields.get("unresolved") or []
    note = ("tree-hash fallback: " + "; ".join(unresolved[:3])) if unresolved else ""
    spec = None
    if fields.get("kind") == "linked-check":
        spec = bytes_spec("*", ntc.key_of(dict(fields, library=BYTES_MARK)))
    elif fields.get("form") == "unit-front":
        spec = bytes_spec("*units", ntc.key_of(dict(fields, units=BYTES_MARK)))
    return ntc.key_of(fields), note, spec


def compute_keys(repo: Path, sha: str, names: list[str], flags: list[str], timeout: str = "900",
                 adapters=CT.ADAPTERS, units: dict | None = None, environ=None,
                 build: dict | None = None, check_tree: Path | None = None,
                 reach: dict | None = None, tier: str = "release",
                 specs: dict | None = None, product: dict | None = None) -> list[tuple[str, str, str, str]]:
    """[(kind, name, key, note)] of every row at SHA: each named native check (NO_KEY when its key cannot be computed:
    a checkout without a compiler, or a fault named in the environment), each adapter, and for the `release` TIER each
    unit's verify, for any other tier the one `verify-smoke cpu` row (module note VERIFICATION IS RECORDED ONCE, AT THE
    RELEASE; NO_KEY when no unit has a lane, its note naming the smoke's unit and lane count otherwise). NOTE names
    a tree-hash fallback (an import the walker could not resolve) or why a key is missing. BUILD: the library build
    keys (library_build_key); without them the library is keyed by the verify keys (library_key). CHECK_TREE: the check
    tree a unit-front check's source is read in (native_testsuite_cache.check_fields). REACH: {unit: the units its
    lanes reach} (check_tiers.unit_reach), whose PRODUCT keys join that unit's verify key (PRODUCT, capi_split.verify_keys
    "product_key", as every caller with the verify keys at hand gives it; without it the library build keys of BUILD when
    known, else the units' verify keys; never another unit's verify part, so a test added to a
    reached unit moves no other unit's row). SPECS: when a dict, filled
    with {(kind, name): the row's built-bytes cell} (bytes_spec; CARRIED BY BUILT BYTES) for every row that runs in the
    built library and has a key."""
    import native_testsuite_cache as ntc
    units = units if units is not None else CT.unit_keys(repo, "host", "identical")
    library = library_build_key(build) if build else library_key(units)
    front_units = units_build_key(build) if build else library
    keyed = {n: f for n, f in ntc.check_fields(repo, "cpu", names, flags, timeout, environ, library=library,
                                               units=front_units, check_tree=check_tree)}
    specs = specs if specs is not None else {}
    out = []
    # each check's key and built-bytes rest: canonical JSON and sha256 over thousands of source hashes a check, split
    # over the cores (native_testsuite_cache.fork_map: the fields stay in this process's memory, the answers come back
    # in the names' order)
    present = [n for n in names if n in keyed]
    cells = dict(zip(present, ntc.fork_map(native_cell, [keyed[n] for n in present])))
    for n in names:
        if n in cells:
            key, note, spec = cells[n]
            out.append(("native", n, key, note))
            if spec is not None:
                specs[("native", n)] = spec
        else:
            out.append(("native", n, NO_KEY, "no key: no compiler in the checkout, a fault in the environment or not "
                                             "a check"))
    blobs = tree_blobs(repo, sha)
    # each adapter's files read out of the commit's blobs once, for its key and its built-bytes rest (was twice)
    runner_data = CT.c_runner_data(repo)   # (audit w679a: the fixtures the C runner opens, in the `adapter c` key)
    adapter_files = {a: {p: b for p, b in blobs.items() if adapter_reads(a, p, runner_data)} for a in adapters}
    out += [("adapter", a, adapter_key(blobs, a, library, adapter_files[a]), "") for a in adapters]
    for a in adapters:
        specs[("adapter", a)] = bytes_spec("*", adapter_key(blobs, a, BYTES_MARK, adapter_files[a]))
    known_reach = reach is not None
    reach = reach or {}

    def reached(u):
        # lane w591: a reached unit's PRODUCT key, never its verify key, which holds its own
        # verify part (its table, references, index slice): the rows of the units reaching it move with its code only.
        # Lane w1113: and not its library build key, which holds the words that change no answer (capi_split.py
        # KEY_SCHEMA_MODULE, KEY_SEAL_MODULE): every unit reaches the evidence unit, whose library compiles both, so any
        # family's schema edit moved every row by its build key
        known = product or build or units
        return {v: known.get(v, units[v]) for v in reach.get(u, ()) if v in units}

    def unit_libraries(u):
        # the libraries unit U's lanes run in: the front (it runs every lane), U's own and every unit U reaches; the
        # whole library when the reach is not known for U (a miss would carry a stale verdict)
        return ["front", u, *reach[u]] if known_reach and u in reach else "*"
    if tier == "release":
        runner = runner_blobs(blobs)   # once for every unit's two cells (was two scans of the commit a unit)
        out += [("verify", f"cpu/{u}", verify_key(blobs, k, reached(u), runner), "") for u, k in sorted(units.items())]
        for u in units:
            specs[("verify", f"cpu/{u}")] = bytes_spec(unit_libraries(u), verify_rest(blobs, u, runner, repo, sha))
        return out
    smoke = smoke_unit(repo, units)
    if smoke is None:
        out.append((*SMOKE, NO_KEY, "no key: no unit of the library has a verify lane "
                                    "(python_capi/mojolearn_capi/models/verify_index.rows)"))
    else:
        u, n = smoke
        # lane w621: THE MODEL-IMPORT LANES run beside the smoke's unit; the units holding them join the key, the
        # libraries they run in and the rest (each unit's verify part), so a change to any of them reruns the smoke
        text = _data_at(repo, sha, SMOKE_LANES_SOURCE)
        model_units = [v for v in smoke_model_units(repo, smoke_model_lanes(text.decode(errors="replace") if text
                                                                           else "")) if v in units]
        models = {v: verify_key(blobs, units[v], reached(v)) for v in model_units}
        out.append((*SMOKE, smoke_key(blobs, u, units[u], reached(u), models), smoke_note(u, n)))
        libraries = unit_libraries(u)
        for v in model_units:
            more = unit_libraries(v)
            libraries = "*" if "*" in (libraries, more) else [*libraries, *more]
        rest = {"schema": KEY_SCHEMA, "kind": "verify-smoke-rest", "unit": u,
                "verify": verify_rest(blobs, u, repo=repo, sha=sha)}
        if model_units:
            rest["models"] = {v: verify_rest(blobs, v, repo=repo, sha=sha) for v in model_units}
        specs[SMOKE] = bytes_spec(libraries, key_of(rest))
    return out


# ---- CARRIED BY BUILT BYTES (module note) -----------------------------------------------------------------------------

def bytes_spec(libraries, rest: str) -> str:
    """The built-bytes cell of a keys file row (_BYTES_SPEC): the libraries the row runs in (`*`, `*units`, or names)
    and REST, the key of everything else that decides its answer."""
    names = libraries if isinstance(libraries, str) else ",".join(sorted(set(libraries)))
    return f"{names}|{rest}"


def verify_rest(blobs: dict, unit: str, runner: dict | None = None, repo: Path | None = None,
                sha: str | None = None) -> str:
    """What decides a unit's verify row besides the built libraries its lanes run in: the C runner's files, the unit's
    recorded references, ITS OWN PART OF THE VERIFY's data (lane w591: its table file, its slice of the index and the
    fixtures, `verify_part` over REPO; read at run time, in no library's bytes, so named here) and the toolchain pin
    (the Mojo runtime the libraries load at run time comes from that environment, not from the libraries' bytes).
    RUNNER: runner_blobs(BLOBS) when the caller has it."""
    runner = runner_blobs(blobs) if runner is None else runner
    own = {p: blobs.get(p, "-") for p in (f"src/core/verify_references/{unit}.json",)}
    # lane w1111: the packaged models and the Sobol' numbers, opened by code at run time and in no library's bytes: any
    # unit's lanes may read them (VD.shared_files is the same set, in capi_split.verify_keys through VD.fixtures_sha)
    models = "python_capi/mojolearn_capi/models/"
    own.update({p: b for p, b in blobs.items() if p.startswith(models) and VD.is_shared(p[len(models):])})
    part = verify_part(repo, unit, sha) if repo is not None else {"index": "-", "fixtures": "-", "table": "-"}
    pin = {p: blobs.get(p, "-") for p in TOOLCHAIN}
    return key_of({"schema": KEY_SCHEMA, "kind": "verify-rest", "column": "cpu", "unit": unit, "runner": runner,
                   "own": own, "part": part, "toolchain": pin})


def bytes_keys(specs: dict, record: dict | None) -> dict:
    """{(kind, name): its built-bytes key} of the rows of SPECS (read_specs) whose every library has a usable digest in
    RECORD (built_bytes.read_record of the library directory the job runs its checks in): sha256 over the rest of the
    row's key, the digests of the libraries it runs in, the helpers' bytes and the column. A row without a cell, with a
    cell that does not parse, or with any digest missing has NO key here: it is never carried by bytes."""
    import built_bytes
    out = {}
    for k, cell in specs.items():
        m = _BYTES_SPEC.match(cell or "")
        if not m:
            continue
        names = m.group(1) if m.group(1).startswith("*") else m.group(1).split(",")
        digests = built_bytes.digests_of(record, names)
        if digests is None:
            continue
        out[k] = key_of({"schema": KEY_SCHEMA, "kind": "built-bytes", "set": m.group(1), "rest": m.group(2),
                         "built": digests})
    return out


# ---- CARRIED BY WHAT IT OPENED (module note) ---------------------------------------------------------------------------

def libraries_file(keys_path) -> Path:
    """The file beside a keys file that names every library's build key at that commit (cmd_keys)."""
    return Path(str(keys_path) + ".libraries.json")


def read_libraries(keys_path) -> dict:
    """{library: its build key} beside KEYS_PATH; {} when there is none (then no row is carried by what it opened)."""
    try:
        doc = json.loads(libraries_file(keys_path).read_text())
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def head_line(text: str, word: str) -> str:
    """The value of the line `WORD <value>` in the head of a result file's TEXT (before its first error), "" when none."""
    import native_checks_report as ncr
    head = text.partition(ncr._ERROR_HEADER)[0]
    return next((ln[len(word):].strip() for ln in head.splitlines() if ln.startswith(word)), "")


#: the reading of a trace a record was made by (tools/ops/opened_lib.sh; raised with any change of what it reads): in the
#: key, so a record of an older reading carries nothing
OPENED_FORM = "v1"


def opened_key(cell: str, opened: str, libraries: dict, kind: str = "native") -> str:
    """The key of a row's answer by the libraries its process OPENED (a native result's OPENED line; for the KIND
    `verify`, the unit's line of the C runner's log, unit_opened): the rest of its key (the built-bytes CELL's: a check's
    program's sources and data, the flags, the toolchain; a verify unit's runner, references, tables and fixtures,
    verify_rest) and the build keys of those libraries alone. "" when it is not known: no cell, no OPENED line, a library
    with no key, or a linked check or a verify unit said not to have opened the front. A unit-front check's own program
    stands in the front's place (units_build_key), so `front` is not one of its libraries."""
    m = _BYTES_SPEC.match(cell or "")
    if not m or not opened or not libraries or (kind == "native" and m.group(1) not in ("*", "*units")):
        return ""
    names = set() if opened == "none" else set(opened.split(","))
    if m.group(1) == "*units":
        names.discard("front")
    elif "front" not in names:
        return ""
    if not names <= set(libraries):
        return ""
    # (a verify cell's own set, the units its lanes could reach, is not in the key: it may move with another unit's code)
    return key_of({"schema": KEY_SCHEMA, "kind": "opened", "set": m.group(1) if kind == "native" else kind,
                   "form": OPENED_FORM, "rest": m.group(2), "libraries": {n: libraries[n] for n in sorted(names)}})


#: a verify row's OPENED key, first in its detail (the row has no result file; the log it names has the libraries' line)
_DETAIL_KEY = re.compile(r"^opened_key ([0-9a-f]{64}); ")
#: the C runner's log: the libraries the process of one unit's lanes opened (tools/ops/capi_smoke.sh)
_C_UNIT_OPENED = re.compile(r"^capi_smoke: verify unit (\S+) opened (\S+)$", re.M)


def unit_opened(table: Path, row: dict | None, logs: dict) -> str:
    """The libraries the lanes of a verify ROW's unit opened, from the log the row names in TABLE; "" when it does not
    say. LOGS: {log: {unit: libraries}} read so far (every unit of one job names one log)."""
    rel = (row or {}).get("log") or ""
    if rel not in logs:
        try:
            logs[rel] = dict(_C_UNIT_OPENED.findall((Path(table) / rel).read_text(errors="replace"))) if rel else {}
        except OSError:
            logs[rel] = {}
    return logs[rel].get((row or {}).get("name", "").split("/", 1)[-1], "")


def opened_same(table: Path, specs: dict, libraries: dict, rows: dict | None = None) -> set:
    """The rows whose last run says which libraries its process opened, none of which moved since, its program and data
    neither: {(kind, name)}, native checks (one small file read per check) and verify units (ROWS: the table's, read here
    when not given), once per plan or update."""
    out, logs = set(), {}
    if not libraries:
        return out
    rows = read_table(table)[1] if rows is None else rows
    for (kind, name), cell in specs.items():
        if kind == "verify":
            row = rows.get((kind, name)) or {}
            stored = _DETAIL_KEY.match(row.get("detail") or "")
            if stored and stored.group(1) == opened_key(cell, unit_opened(table, row, logs), libraries, kind):
                out.add((kind, name))
            continue
        if kind != "native":
            continue
        try:
            text = (Path(table) / "logs" / "native" / f"{name}.txt").read_text(errors="replace")
        except OSError:
            continue
        stored = head_line(text, OPENED_KEY_LINE)
        if stored and stored == opened_key(cell, head_line(text, OPENED_LINE), libraries):
            out.add((kind, name))
    return out


def store_opened(table: Path, new: dict, specs: dict, libraries: dict) -> None:
    """The OPENED key of each passed row of NEW, made of the libraries' keys of the commit it ran at: a native result's
    OPENED_KEY line, a verify row's first word of detail (_DETAIL_KEY); a row whose run does not say what it opened gets
    none, and any older line goes."""
    logs: dict = {}
    for (kind, name), row in new.items():
        if kind == "verify" and row["verdict"] == "passed":
            key = opened_key(specs.get((kind, name), ""), unit_opened(table, row, logs), libraries, kind)
            if key:
                row["detail"] = f"opened_key {key}; {row['detail']}"
            continue
        path = Path(table) / "logs" / "native" / f"{name}.txt"
        if kind != "native" or row["verdict"] != "passed" or not path.is_file():
            continue
        text = path.read_text(errors="replace")
        key = opened_key(specs.get((kind, name), ""), head_line(text, OPENED_LINE), libraries)
        path.write_text(with_head_line(text, OPENED_KEY_LINE, key))


# ---- THE DEVICE COLUMNS' keys (module note) --------------------------------------------------------------------------

#: the names a device column's opened libraries go by beside the device library's own (`front`, a unit): the CPU column's
#: (device='cpu') and, on a fast column, the same target's identical ones (`identical` asked of a fast library). The
#: words are tools/ops/native_testsuite.sh opened_libraries's
BESIDE_CPU, BESIDE_IDENTICAL = "cpu:", "identical:"


def device_library_keys(device_build: dict | None, host_build: dict | None,
                        identical_build: dict | None = None) -> tuple[str | None, str | None]:
    """(the key of the libraries a LINKED check runs in, the key of the units a UNIT-FRONT check runs beside) on a device
    column: the device library's build keys (library_build_key, units_build_key: the front left out of the second) and
    the CPU column's whole library (a device library opens libmojolearn_core from its own directory for device='cpu',
    src/core/column_forward.mojo, and so does a front program's run directory, tools/ops/check_overlay.py run_dir). Both
    None unless BOTH build key sets are known: a key missing the CPU library would carry a pass over a change to it.
    IDENTICAL_BUILD (lane w984): on a fast column, the same target's identical library, which a fast library opens from
    its own directory when a call asks for `identical` (column_forward.mojo; the release directory holds both)."""
    if not device_build or not host_build:
        return None, None
    beside = {"cpu": library_build_key(host_build)}
    if identical_build:
        beside["identical"] = library_build_key(identical_build)
    return (key_of({"schema": KEY_SCHEMA, "kind": "device-library", "device": library_build_key(device_build), **beside}),
            key_of({"schema": KEY_SCHEMA, "kind": "device-units", "device": units_build_key(device_build), **beside}))


def device_libraries(device_build: dict | None, host_build: dict | None, identical_build: dict | None = None) -> dict:
    """{library: its build key} of every library a device column's check can open, by the names its run records
    (BESIDE_CPU, BESIDE_IDENTICAL): what `opened_key` reads; {} unless both build key sets are known."""
    if not device_build or not host_build:
        return {}
    return {**device_build, **{BESIDE_CPU + n: k for n, k in host_build.items()},
            **{BESIDE_IDENTICAL + n: k for n, k in (identical_build or {}).items()}}


def compute_device_keys(repo: Path, column: str, gpu: str, names: list[str], flags: list[str], timeout: str = "900",
                        library: str | None = None, units: str | None = None, environ=None,
                        check_tree: Path | None = None, driver: str = "",
                        specs: dict | None = None) -> list[tuple[str, str, str, str]]:
    """[(kind, name, key, note)] of the device COLUMN's rows: one `native <check>` per name (module note THE DEVICE
    COLUMNS). The key is over the check's verdict key on the device column (native_testsuite_cache.check_fields, column
    gpu, with LIBRARY and UNITS from device_library_keys), the column, the GPU model and the DRIVER (gpu_word). NO_KEY
    when the check cannot be keyed (no compiler, a fault in the environment, a linked or unit-front check without the
    library keys, a name that is no check): it always runs, and `write` refuses it.
    SPECS (CARRIED BY WHAT IT OPENED, as compute_keys fills it): when a dict, filled with {(kind, name): the row's cell}
    for every linked and unit-front check, its rest being the row's whole key with the libraries' place marked: the
    program's sources and data, flags, compiler, device architecture, ptxas, column, GPU model and driver.
    THE DRIVER IS AN INPUT (audit w100a-gpu-evidence): the device driver compiles what the check loads (NVIDIA's JIT of
    PTX, Metal's compiler in macOS, ROCm's runtime), so a driver change can change a check's bits; a pass on one driver
    is never carried onto another (a pod of another driver reruns the column)."""
    import native_testsuite_cache as ntc
    model = gpu_word(gpu)
    keyed = {n: f for n, f in ntc.check_fields(repo, "gpu", names, flags, timeout, environ, library=library,
                                               units=units, check_tree=check_tree)}

    def on_device(check: str) -> str:
        return key_of({"schema": KEY_SCHEMA, "kind": "native-device", "column": column, "gpu": model,
                       "driver": gpu_word(driver), "check": check})
    specs = specs if specs is not None else {}
    out = []
    # (split over the cores as compute_keys's: canonical JSON and sha256 over thousands of source digests a check)
    present = [n for n in names if n in keyed]
    cells = dict(zip(present, ntc.fork_map(native_cell, [keyed[n] for n in present])))
    for n in names:
        if n not in cells:
            out.append(("native", n, NO_KEY, "no key: no compiler in the checkout, a fault in the environment, a linked "
                                             "or unit-front check without the library keys, or not a check"))
            continue
        key, note, spec = cells[n]
        out.append(("native", n, on_device(key), note))
        if spec is not None:
            libraries, _, rest = spec.partition("|")
            specs[("native", n)] = bytes_spec(libraries, on_device(rest))
    return out


#: the smoke row's note in a keys file: its unit and lane count (smoke_of reads the unit back)
_SMOKE_NOTE = re.compile(r"^smoke unit (\S+) \((\d+) lanes\)")


def smoke_note(unit: str, lanes: int) -> str:
    return f"smoke unit {unit} ({lanes} lanes)"


def smoke_of(notes: dict) -> str:
    """The smoke's unit named by a keys file's notes (read_keys), "" when it has no smoke row (a release keys file)."""
    m = _SMOKE_NOTE.match(notes.get(SMOKE, ""))
    return m.group(1) if m else ""


def write_keys(path: Path, sha: str, tier: str, rows, specs: dict | None = None, **extra) -> None:
    """The keys file: its header `# <format> sha S tier T` and EXTRA words (a device column's `column C gpu G filter
    F`), then one row a line: kind, name, key, note and, for a row of SPECS ({(kind, name): bytes_spec}), its
    built-bytes cell (CARRIED BY BUILT BYTES; read_keys reads the first four, read_specs the fifth)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    words = "".join(f" {k} {v}" for k, v in extra.items())
    specs = specs or {}

    def line(r):
        cell = specs.get((r[0], r[1]))
        return "\t".join(tuple(r[:4]) + ((cell,) if cell and r[2] != NO_KEY else ())) + "\n"
    path.write_text(f"# {KEYS_FORMAT} sha {sha} tier {tier}{words}\n" + "".join(line(r) for r in rows))


def read_specs(path: Path) -> dict:
    """{(kind, name): its built-bytes cell} of a keys file's rows that carry one (write_keys); {} when absent."""
    path = Path(path)
    if not path.is_file():
        return {}
    out = {}
    for ln in path.read_text(errors="replace").splitlines()[1:]:
        cells = ln.split("\t")
        if len(cells) >= 5 and _BYTES_SPEC.match(cells[4]):
            out[(cells[0], cells[1])] = cells[4]
    return out


def read_keys(path: Path) -> tuple[dict, dict, dict]:
    """({sha, tier, and a device column's column, gpu, filter}, {(kind, name): key}, {(kind, name): note}) of a keys
    file; empties when absent."""
    path = Path(path)
    if not path.is_file():
        return {}, {}, {}
    lines = path.read_text(errors="replace").splitlines()
    words = lines[0].lstrip("# ").split() if lines else []
    head = dict(zip(words[1::2], words[2::2])) if words and words[0] == KEYS_FORMAT else {}
    keys, notes = {}, {}
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) >= 3:
            keys[(cells[0], cells[1])] = cells[2]
            notes[(cells[0], cells[1])] = cells[3] if len(cells) > 3 else ""
    return head, keys, notes


def fallbacks(notes: dict) -> list[str]:
    return [f"{k} {n}: {v[len('tree-hash fallback: '):]}" for (k, n), v in sorted(notes.items())
            if v.startswith("tree-hash fallback: ")]


# ---- the plan: what really runs, what is carried --------------------------------------------------------------------

def plan(keys: dict, rows: dict, table: Path, native=None, adapters=None, units: bool = False,
         everything: bool = False, smoke: str = "",
         bytes_now: dict | None = None, opened=frozenset()) -> tuple[dict, list, dict]:
    """({"native": [...], "adapter": [...], "verify": [units]}, carried rows, {stale, missing, failed, for_verify}) over
    the rows KEYS has, restricted to the NATIVE checks and ADAPTERS given (None: every keyed one) and to the verify units
    when UNITS. A row is carried when its stored key equals its key now and it PASSED (and, for a native check, its
    result text is beside the table: the reused result is written from it); otherwise it runs. EVERYTHING carries
    nothing (`release --all`). An OWED verify unit is never carried (lane w46-plan): only a release keys file holds
    verify units (compute_keys), and the release's writer and gate refuse an owed row (`complete`, `release_gate`), so
    it runs under the release's strict verify. (Lane w99-verify-release-only removed the main tier's carry of an owed
    unit, and the `strict` switch that turned it off for the release: a main keys file holds no verify unit.) Any
    verdict other than passed (owed, a blank or unknown cell) runs.
    A verify unit to run makes the C runner run (its log is the verify's): then the C runner is not carried.
    THE VERIFY SMOKE (the `verify-smoke cpu` row of an affected or main keys file; SMOKE: its unit, smoke_of) is
    considered in every tier whose keys hold it: run, it is its unit in the verify list (the C runner's
    MOJOLEARN_VERIFY_UNITS), carried like any passed row.
    A pass that printed NOT ASSERTED (native_checks_report.NOT_ASSERTED) is carried like any pass, on every column
    (lane w507: the device column's rerun-to-assert exception, the `device` switch, existed only for the multi-GPU
    release check, which left the release tier, and is removed).
    BYTES_NOW (CARRIED BY BUILT BYTES; bytes_keys of the library the job built): a PASSED row whose key moved is
    carried all the same when its stored built-bytes key equals its built-bytes key now (the copy in the carried list
    is marked `by: bytes`; the counts' `by_bytes`). A row with no stored bytes key, or none now, is decided by its key
    alone.
    OPENED (CARRIED BY WHAT IT OPENED; opened_same): the rows none of whose opened libraries moved: a PASSED one
    whose key moved is carried too (`by: opened`; the counts' `by_opened`)."""
    run = {"native": [], "adapter": [], "verify": []}
    carried, stale, missing, failed, for_verify, by_bytes, by_opened = [], 0, 0, 0, 0, 0, 0
    causes = []
    bytes_now = bytes_now or {}
    for (kind, name), key in sorted(keys.items()):
        if kind == "native" and native is not None and name not in native:
            continue
        if kind == "adapter" and adapters is not None and name not in adapters:
            continue
        if kind == "verify" and not units:
            continue
        if (kind, name) == SMOKE and not smoke:
            continue   # no unit has a lane (its key is NO_KEY): nothing to run; `write` names the row
        row = rows.get((kind, name))
        # a FAILED row always runs again (module note THE ACCUMULATION): its key holds no tooling, so a fix to the
        # machinery that made it fail (an environment, a runner, a box) must be able to turn it green
        good = row is not None and row["verdict"] == "passed"
        same_key = good and key != NO_KEY and row["key"] == key
        same_bytes = (good and key != NO_KEY and not same_key and bool(row.get(BYTES_FIELD))
                      and bytes_now.get((kind, name)) == row[BYTES_FIELD])
        same_opened = good and key != NO_KEY and not same_key and not same_bytes and (kind, name) in opened
        usable = ((same_key or same_bytes or same_opened)
                  and (kind != "native" or (table / "logs" / "native" / f"{name}.txt").is_file()))
        if usable and not everything:
            carried.append(dict(row, by="bytes" if same_bytes else "opened") if same_bytes or same_opened else row)
            by_bytes += 1 if same_bytes else 0
            by_opened += 1 if same_opened else 0
            continue
        # (lane w679: each row run with its cause, run.tsv, for the plan before a box is rented and the job's summary)
        if row is None or key == NO_KEY:
            missing += 1
            causes.append((kind, name, "missing: " + ("no key at this commit" if key == NO_KEY else "no recorded run")))
        elif row["key"] == key and row["verdict"] == "failed" and not everything:
            failed += 1
            causes.append((kind, name, "failed before: a failed row always runs again (at %s)" % row["ran_sha"][:10]))
        else:
            stale += 1
            causes.append((kind, name, "every row (--all)" if everything and (same_key or same_bytes or same_opened) else
                           "stale: its key moved since its last run at %s%s" % (
                               row["ran_sha"][:10], "" if not row.get(BYTES_FIELD) or (kind, name) not in bytes_now
                               else ", and its built library's bytes are not the ones it passed on")))
        if (kind, name) == SMOKE:
            run["verify"].append(smoke)
        else:
            run[kind].append(name.split("/", 1)[1] if kind == "verify" else name)
    # a considered check with no line in KEYS is missing, never silently dropped
    for name in sorted(set(native or ()) - {n for k, n in keys if k == "native"}):
        run["native"].append(name)
        missing += 1
        causes.append(("native", name, "missing: no line in the keys file"))
    if run["verify"] and "c" not in run["adapter"]:
        run["adapter"].append("c")
        by_bytes -= sum(1 for r in carried if (r["kind"], r["name"]) == ("adapter", "c") and r.get("by") == "bytes")
        carried = [r for r in carried if (r["kind"], r["name"]) != ("adapter", "c")]
        for_verify = 1
        causes.append(("adapter", "c", "for the verify lanes: the C runner runs them"))
    run["adapter"].sort(key=lambda a: CT.ADAPTERS.index(a) if a in CT.ADAPTERS else len(CT.ADAPTERS))
    return run, carried, {"stale": stale, "missing": missing, "failed": failed, "for_verify": for_verify,
                          "by_bytes": by_bytes, "by_opened": by_opened, "causes": causes}


def reused_result(text: str, row: dict) -> str:
    """A carried check's result file: its stored result with a `reused: <sha> <date>` line after `check:`
    (tools/ops/native_checks_report.py parse_result reads it; rc and counts stay the stored run's)."""
    lines = [ln for ln in text.splitlines() if not ln.startswith("reused:")]
    at = 1 if lines and lines[0].startswith("check:") else 0
    return "\n".join(lines[:at] + [f"reused: {row['ran_sha']} {row['ran_date']}"] + lines[at:]) + "\n"


def estimate(run: dict, rows: dict, cores: int) -> int:
    """Seconds the rows RUN: the native checks' last run times spread over the cores, plus the slowest adapter (they run
    side by side); a row never timed counts DEFAULT_SECONDS. NO COMPILE is in it, and the lines that print it say so:
    the check programs' compiles, like the library's, are the compile plan's, which has their recorded seconds
    (tools/ops/compile_sched.py ONE OWNER OF THE CHECK PROGRAMS' COMPILES; lane w976, 2026-12-28: 90 s a check was
    also added here, and the job's cap counted both)."""

    def secs(kind, name):
        row = rows.get((kind, name))
        try:
            return int(row["seconds"]) if row and row["seconds"] else DEFAULT_SECONDS[kind]
        except ValueError:
            return DEFAULT_SECONDS[kind]
    native = sum(secs("native", n) for n in run["native"]) / max(1, cores)
    adapter = max([secs("adapter", a) for a in run["adapter"]] or [0])
    return int(native + adapter)


def cmd_plan(a) -> int:
    table, out = Path(a.table), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, keys, notes = read_keys(Path(a.keys))
    _, rows = read_table(table)
    native = None
    if a.native:
        native = {ln.strip() for ln in Path(a.native).read_text().splitlines() if ln.strip()} \
            if Path(a.native).is_file() else set()
    adapters = None if a.adapters in ("", "all") else {x for x in a.adapters.split(",") if x}
    if a.adapters == "":
        adapters = set()
    # CARRIED BY BUILT BYTES: the second plan of a job, once its library is built (--built-bytes: the record
    # tools/ops/check_tiers.py lib wrote beside the library the checks run in)
    built = getattr(a, "built_bytes", "")
    now = {}
    if built:
        import built_bytes
        now = bytes_keys(read_specs(Path(a.keys)), built_bytes.read_record(built))
    run, carried, counts = plan(keys, rows, table, native, adapters, a.units == "all", a.all, smoke=smoke_of(notes),
                                bytes_now=now, opened=opened_same(table, read_specs(Path(a.keys)), read_libraries(a.keys)))
    if a.results:
        results = Path(a.results)
        results.mkdir(parents=True, exist_ok=True)
        for row in carried:
            if row["kind"] == "native":
                text = (table / "logs" / "native" / f"{row['name']}.txt").read_text(errors="replace")
                (results / f"{row['name']}.txt").write_text(reused_result(text, row))
    (out / "run-native.txt").write_text("".join(n + "\n" for n in run["native"]))
    (out / "run-adapters.txt").write_text(",".join(run["adapter"]) + "\n")
    (out / "run-units.txt").write_text((",".join(run["verify"]) or "none") + "\n")
    # (lane w679) every row to run with its cause: tools/ops/compile_sched.py plan --explain reads it
    (out / "run.tsv").write_text("".join(f"{k}\t{n}\t{why}\n" for k, n, why in counts["causes"]))
    (out / "carried.txt").write_text("".join(
        f"CARRIED {r['kind']} {r['name']} {r['verdict']} at {r['ran_sha'][:10]}"
        + {"bytes": " by the built library's bytes (its key moved)",
           "opened": " by the libraries it opened (none of them moved)"}.get(r.get("by"), "") + "\n" for r in carried))
    n_run = sum(len(v) for v in run.values())
    cores = a.cores or os.cpu_count() or 1
    falls = fallbacks(notes)
    why = f"{counts['stale']} stale, {counts['missing']} missing, {counts['failed']} failed before" + (
        f", {counts['for_verify']} for the verify lanes" if counts["for_verify"] else "")
    secs = estimate(run, rows, cores)
    lines = [f"EVIDENCE PLAN: {n_run} rows really run ({why}), {len(carried)} carried; estimated time of the runs about "
             f"{max(1, round(secs / 60))} min on {cores} cores (no compile in it: the PLAN lines of the compiles count "
             "the library's and the check programs')",
             f"EVIDENCE run: {len(run['native'])} native checks, adapters {','.join(run['adapter']) or 'none'}, verify "
             f"units {','.join(run['verify']) or 'none'}"
             + (f" (the verify smoke, unit {smoke_of(notes)}; the per-unit verify is the release's)"
                if SMOKE in keys else ""),
             *([f"EVIDENCE opened: {counts['by_opened']} of the carried rows are native checks or verify units none of "
                "whose opened libraries moved (another library of the build did)"] if counts["by_opened"] else []),
             f"EVIDENCE tree-hash fallbacks: {len(falls)}" + (f" ({'; '.join(falls[:5])})" if falls else ""),
             *([f"EVIDENCE built bytes: {counts['by_bytes']} of the carried rows are carried by the built library's "
                f"bytes (their key moved, the bytes they last passed against did not); {len(now)} rows have a bytes "
                f"key in this library, {sum(1 for k in read_specs(Path(a.keys)) if k not in now)} have none (a "
                "library with no recorded digest: they are decided by their key)"] if built else []),
             # the machine-readable estimate the job sets its own wall-clock cap from (tools/ops/cpu_box_checks_job.sh
             # THE CAP FROM THE PLAN)
             f"EVIDENCE seconds {secs}"]
    (out / "plan.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


# ---- the update: only what really ran -------------------------------------------------------------------------------

def _copy_log(src: Path | None, table: Path, rel: str) -> str:
    """SRC into TABLE/REL (the table's own copy, kept until the row runs again); REL, or "" without a source."""
    if src is None or not src.is_file():
        return ""
    dst = table / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return rel


#: the line the table's copy of a native result carries: the sha256 of the check's own file when it ran (CASE COUNTS)
OWN_LINE = "own_sha256:"
#: CARRIED BY WHAT IT OPENED: the libraries the check's process opened (written by native_checks_report.py result), and
#: the key made of them when the table took the result (store_opened). OPENED_LINE is no prefix of the other
OPENED_LINE, OPENED_KEY_LINE = "opened:", "opened_key:"


def executed_cases(result: dict | None) -> int | None:
    """The cases a result really ran (its TestSuite summary's tests run less skipped), None when it printed none."""
    if not result or result.get("cases") is None:
        return None
    return result["cases"] - (result.get("skipped") or 0)


def bincache_sha(path: Path) -> str:
    """The sha256 of a file (bincache.sha256_file: one implementation), "" when it cannot be read."""
    import bincache
    try:
        return bincache.sha256_file(path)
    except OSError:
        return ""


def own_sha(text: str) -> str:
    return next((ln.split(":", 1)[1].strip() for ln in text.splitlines() if ln.startswith(OWN_LINE)), "")


def with_own(text: str, sha: str) -> str:
    """A result's text with its OWN_LINE (after `check:`), the old one dropped."""
    return with_head_line(text, OWN_LINE, sha)


def with_head_line(text: str, word: str, value: str) -> str:
    """A result's text with the line `WORD VALUE` after its `check:` line, the old one dropped ("": dropped only)."""
    lines = [ln for ln in text.splitlines() if not ln.startswith(word)]
    at = 1 if lines and lines[0].startswith("check:") else 0
    return "\n".join(lines[:at] + ([f"{word} {value}"] if value else []) + lines[at:]) + "\n"


def unit_verdicts(text: str) -> dict:
    """{unit: (verdict, words)} of the C runner's processes of one unit each in its log TEXT (tools/ops/capi_smoke.sh
    MOJOLEARN_VERIFY_EACH): judged as a whole run's lanes are (ran_rows). A process that ran no lane answers `no lane`."""
    answers = {u: (int(c), int(w)) for u, c, w in _C_UNITS_ANSWERS.findall(text)}
    owed_words = " ".join(_C_RECORD_OWED_LINE.findall(text))
    out = {}
    for m in _C_VERIFY_UNITS.finditer(text):
        unit = m.group(1)
        if "," in unit:
            continue   # several units in one process: no unit's own
        matched, differ, owed, refused, unstable = (int(x) for x in m.groups()[1:])
        lanes = matched + differ + owed + refused + unstable
        correct, wrong = answers.get(unit, (0, -1))
        excused = f"lanes of units {unit} DIFFER" in owed_words
        verdict = ("failed" if refused or unstable or (differ and not excused) or wrong != 0
                   else "no lane" if lanes == 0 else "owed" if owed or differ else "passed")
        out[unit] = (verdict, f"{lanes} lanes of unit {unit}, a process of its own: {matched} matched, {differ} differ, "
                              f"{owed} owed, {refused} refused, {unstable} unstable; "
                              + (f"answers {correct} correct, {wrong} wrong" if wrong >= 0
                                 else "no answers line (the answers were not judged)"))
    return out


def unit_row(unit: str, alone: dict, repo: Path | None) -> tuple[str, str]:
    """(verdict, detail) of UNIT's verify row from its own process (ALONE: unit_verdicts). A process that ran no lane, or
    none at all, passes only a unit the verify's index holds no lane of (a stack unit: nothing to compare)."""
    verdict, words = alone.get(unit, ("no lane", f"unit {unit}'s lanes did not run (no line of its process)"))
    if verdict != "no lane":
        return verdict, words
    counts = lane_counts(repo, unit_names(repo)) if repo is not None else {}
    if counts and not counts.get(unit) and unit in alone:
        return "passed", f"unit {unit} holds no verify lane: nothing to compare"
    return "failed", words


def ran_rows(keys: dict, run: Path, table: Path, sha: str, job: str, units: str, repo: Path | None = None,
             smoke: str = "", native_dir: Path | None = None, date: str | None = None, own_of=None) -> dict:
    """{(kind, name): row} of every row RUN really ran (the module note THE ACCUMULATION), their logs copied beside
    TABLE.
    CASE COUNTS (lane w46-plan, 2026-12-13): a native check that passed while really running FEWER cases (its summary's
    tests run less skipped) than its stored passed result, with its own file unchanged (the table's copy of each result
    carries OWN_LINE, the sha256 of the check's file under REPO), is FAILED: a check whose code did not move cannot
    lose cases on its own (a refusal turned skip, a device path that stopped running), and a passed row must not hide
    it. The stored result is then kept as the reference, so the row stays red until the count returns or the check's
    own file changes (a case removed on purpose: the new count is then taken, named in the row's detail).
    NATIVE_DIR: where the native results/ and logs/ are (default RUN/native; a device job's are at the top of its
    results, THE DEVICE COLUMNS). DATE: the rows' ran_date (default today; `import` gives the run's). OWN_OF(name, path):
    the sha256 of a check's own file (default read in REPO; `import` reads it at the run's sha)."""
    import native_checks_report as ncr
    date = date or time.strftime("%Y-%m-%d", time.gmtime())
    out = {}
    _, before = read_table(table)
    try:   # (a name in two directories is refused by the discovery: no own-file shas, every drop then only named)
        paths = {n: p for n, (p, _cols) in ncr.testsuite_paths(Path(repo)).items()} if repo is not None else {}
    except ValueError:
        paths = {}

    def row(kind, name, verdict, seconds, log, detail):
        out[(kind, name)] = dict(kind=kind, name=name, verdict=verdict, key=keys[(kind, name)], ran_sha=sha,
                                 ran_date=date, job=job, seconds=str(seconds or ""), log=log, detail=detail)
    native = Path(native_dir) if native_dir is not None else run / "native"
    for r in (ncr.read_results(native) if native.is_dir() else []):
        name = r["task"]
        if r.get("reused") or keys.get(("native", name), NO_KEY) == NO_KEY:
            continue
        if ncr.machine_stopped(r):
            # the machine's full disk or its out-of-memory killer stopped it (native_checks_report.machine_stopped): no
            # verdict of the check, no row; its stored row (or none) stays as it was, so the next job runs it
            continue
        log = next((p for p in (native / "logs" / f"{name}.log", native / "logs" / f"build-ts-{name}.log")
                    if p.is_file()), None)
        # CASE COUNTS (docstring): this run's count against the stored passed result's, with the check's own file
        stored = table / "logs" / "native" / f"{name}.txt"
        old_text = stored.read_text(errors="replace") if stored.is_file() else ""
        old = ncr.parse_result(stored) if old_text else None
        own = ((own_of(name, paths[name]) if own_of is not None else bincache_sha(Path(repo) / paths[name]))
               if name in paths else "")
        now_n, old_n = executed_cases(r), executed_cases(old)
        dropped = (r["rc"] == 0 and old is not None and old["rc"] == 0 and now_n is not None and old_n is not None
                   and now_n < old_n)
        verdict, detail = ("passed" if r["rc"] == 0 else "failed"), r.get("first_error") or ""
        if verdict == "passed" and r.get("not_asserted"):
            # A PASS THAT DID NOT ASSERT EVERYTHING (native_checks_report.NOT_ASSERTED: a check that prints which of
            # its assertions this build cannot make): the row's detail is the check's own line,
            # so the table and SUMMARY.md tell it from a full pass (it is carried and gated as a pass: lane w507)
            detail = r["not_asserted"]
        if dropped and own and own_sha(old_text) == own:
            prior = before.get(("native", name), {}).get("ran_sha", "")[:10] or "the stored run"
            verdict = "failed"
            detail = (f"CASES DROPPED: ran {now_n} cases, {old_n} at {prior}, its own file unchanged (the stored result "
                      "is kept as the reference)")
        else:
            if dropped:
                detail = f"ran {now_n} cases, {old_n} before: its own file changed, the new count is the reference"
            src = native / "results" / f"{name}.txt"
            # a failure keeps a stored PASSED result as the reference (a red run between two green ones must not
            # reset the count); otherwise this run's result is stored
            if src.is_file() and (r["rc"] == 0 or old is None or old["rc"] != 0):
                stored.parent.mkdir(parents=True, exist_ok=True)
                stored.write_text(with_own(src.read_text(errors="replace"), own))
        row("native", name, verdict, r.get("seconds"), _copy_log(log, table, f"logs/native/{name}.log"), detail)
    summary = run / "adapters" / "SUMMARY.md"
    c_ran = False
    for name, word, rest in _ADAPTER_LINE.findall(summary.read_text(errors="replace") if summary.is_file() else ""):
        if word == "skipped" or ("adapter", name) not in keys:
            continue
        c_ran = c_ran or name == "c"
        if word == "green" and not re.search(r"\bcases all\b", rest):
            continue   # a scoped replay (the affected tier) is not the suite; a failure is evidence at any scope
        secs = _SECONDS.search(rest)
        row("adapter", name, "passed" if word == "green" else "failed", secs.group(1) if secs else "",
            _copy_log(run / "adapters" / "logs" / f"{name}.log", table, f"logs/adapter/{name}.log"), rest.strip(" :"))
    c_log = run / "adapters" / "logs" / "c.log"
    c_text = c_log.read_text(errors="replace") if c_ran and c_log.is_file() else ""
    m, mu = _C_VERIFY.search(c_text), _C_VERIFY_UNITS.search(c_text)
    alone = unit_verdicts(c_text)   # (EACH UNIT IN A PROCESS OF ITS OWN: the release tier)
    if alone and not m and any(k == "verify" for k, _n in keys):
        # the stale units' lanes, a unit a process (cpu_box_checks_job.sh THE RELEASE'S VERIFY SCOPE)
        ran = [u for u in units.split(",") if ("verify", f"cpu/{u}") in keys]
        log = _copy_log(c_log, table, f"logs/verify/cpu.{job}.log") if ran else ""
        for u in ran:
            verdict, detail = unit_row(u, alone, repo)
            row("verify", f"cpu/{u}", verdict, "", log, detail)
    elif m or mu:
        if m:
            lanes, matched, differ, owed, refused = (int(x) for x in m.groups())
            unstable = 0
        else:
            matched, differ, owed, refused, unstable = (int(x) for x in mu.groups()[1:])
            lanes = matched + differ + owed + refused + unstable
        known = sorted(n.split("/", 1)[1] for k, n in keys if k == "verify")
        ran = known if units == "all" else [u for u in units.split(",") if u in known]
        # the runner said so: a round, not strict (lane w621: the model-import lanes' own RECORD OWED line excuses
        # only their differ, never the unit's)
        record_owed = bool(differ and any("of lanes model-import" not in ln
                                          for ln in _C_RECORD_OWED_LINE.findall(c_text)))
        # 2026-12-14: THE ANSWERS beside the digests. A wrong answer fails the row in every tier (it is a wrong result,
        # never a stale reference); a runner that printed no answers line judged none, which is no pass either
        answers = _C_ANSWERS.search(c_text) if m else _C_UNITS_ANSWERS.search(c_text)
        if answers is None:
            correct, wrong = 0, -1
        elif m:
            correct, wrong = int(answers.group(1)), int(answers.group(2))
        else:
            correct, wrong = int(answers.group(2)), int(answers.group(3))
        verdict = ("failed" if refused or unstable or lanes == 0 or (differ and not record_owed) or wrong != 0
                   else "owed" if owed or differ else "passed")
        answer_words = (f"; answers {correct} correct, {wrong} wrong" if wrong >= 0
                        else "; no answers line (the answers were not judged)")
        log = _copy_log(c_log, table, f"logs/verify/cpu.{job}.log") if ran else ""
        for u in ran:
            if u in alone:   # (its own process beside the whole run: a failure there is the unit's)
                own, words = unit_row(u, alone, repo)
                if own == "failed":
                    row("verify", f"cpu/{u}", own, "", log, words)
                    continue
            row("verify", f"cpu/{u}", verdict, "", log,
                f"{lanes} lanes of units {units}: {matched} matched, {differ} differ, {owed} owed, {refused} refused"
                + answer_words)
        # THE VERIFY SMOKE (module note VERIFICATION IS RECORDED ONCE, AT THE RELEASE): its row when the C runner ran
        # exactly the smoke's unit. Owed and RECORD OWED lanes do not fail it; a refusal, an unstable lane, no lane, a
        # differ the runner did not call RECORD OWED, no tamper line or a failed check of the verify part do
        if SMOKE in keys and smoke and mu and mu.group(1) == smoke:
            tamper = _C_TAMPER.search(c_text)
            checks = len(_C_VERIFY_FAIL.findall(c_text))
            # 2026-12-14: the answer tamper ran and caught its moved expectations (a lane answering wrong with its
            # digest unchanged), on at least one lane
            moved = [t for t in _C_TAMPER_ANSWER.findall(c_text) if t[1] == "correct" and t[2] == "wrong"
                     and t[3] == "unchanged"]
            ok = not (refused or unstable or lanes == 0 or (differ and not record_owed) or tamper is None or checks
                      or wrong != 0 or not moved)
            # lane w621: THE MODEL-IMPORT LANES the runner lists (smoke_model_lanes of the commit's SMOKE_LANES_SOURCE)
            # are judged as the unit's lanes are: their line is required, no refusal, no unstable lane, a differ only
            # with their own RECORD OWED word, no wrong answer and an answers line; and (audit w621a) EVERY listed lane
            # ran (a lane the library left out, NOT_ON_COLUMN on the CPU, fails: no lane of the list may need a GPU).
            # A lane with no recorded reference yet is REFERENCE OWED: counted and said in the detail, never a pass
            # word and never a failure (AGENTS.md part 1: a round never records; the orchestrator records the CPU
            # column at once, docs/verification/PAPER_EVIDENCE.md)
            source = _data_at(Path(repo), sha, SMOKE_LANES_SOURCE) if repo is not None else None
            listed = smoke_model_lanes(source.decode(errors="replace") if source else "")
            mm = _C_VERIFY_MODELS.search(c_text)
            model_words = ""
            if listed:
                if mm is None:
                    ok = False
                    model_words = f"; model-import lanes ({len(listed)} listed) not run"
                else:
                    m_matched, m_differ, m_owed, m_refused, m_unstable = (int(x) for x in mm.groups())
                    m_lanes = m_matched + m_differ + m_owed + m_refused + m_unstable
                    m_record_owed = bool(m_differ and _C_MODELS_RECORD_OWED.search(c_text))
                    ma = _C_MODELS_ANSWERS.search(c_text)
                    m_correct, m_wrong = (int(ma.group(1)), int(ma.group(2))) if ma else (0, -1)
                    ok = ok and not (m_refused or m_unstable or m_lanes != len(listed)
                                     or (m_differ and not m_record_owed) or m_wrong != 0)
                    model_words = (f"; model-import lanes: {m_lanes} of {len(listed)}"
                                   + ("" if m_lanes == len(listed) else
                                      f" (FAILED: {len(listed) - m_lanes} listed lanes did not run)")
                                   + f": {m_matched} matched, {m_differ} differ"
                                   + (" (RECORD OWED)" if m_differ and m_record_owed else "")
                                   + f", {m_owed} owed" + (f" (REFERENCE OWED: {m_owed} lanes have no recorded "
                                                           "reference; record the CPU column)" if m_owed else "")
                                   + f", {m_refused} refused, {m_unstable} unstable; answers "
                                   + (f"{m_correct} correct, {m_wrong} wrong" if m_wrong >= 0 else "not judged"))
            row(*SMOKE, "passed" if ok else "failed", "",
                _copy_log(c_log, table, f"logs/verify/smoke.{job}.log"),
                f"unit {smoke}: {lanes} lanes: {matched} matched, {differ} differ"
                + (" (RECORD OWED)" if differ and record_owed else "")
                + f", {owed} owed, {refused} refused, {unstable} unstable; tamper "
                + (f"{tamper.group(1)} (untampered {tamper.group(2)})" if tamper else "not run")
                + answer_words + f"; answer tamper caught on {len(moved)} lanes"
                + (f"; {checks} failed checks of the verify part" if checks else "") + model_words)
    return out


def prune_logs(table: Path, rows: dict) -> None:
    """Delete the files under TABLE/logs that no row names any more (overwritten in place, no pile-up)."""
    named = {r["log"] for r in rows.values() if r.get("log")} | {f"logs/native/{r['name']}.txt" for r in rows.values()
                                                                if r["kind"] == "native"}
    for path in (table / "logs").rglob("*") if (table / "logs").is_dir() else []:
        if path.is_file() and str(path.relative_to(table)) not in named:
            path.unlink()


def update(table: Path, keys: dict, run: Path, sha: str, job: str, units: str = "none",
           repo: Path | None = None, smoke: str = "", native_dir: Path | None = None, head: dict | None = None,
           date: str | None = None, own_of=None, bytes_now: dict | None = None,
           counts: dict | None = None, bytes_record: dict | None = None, specs: dict | None = None,
           libraries: dict | None = None) -> tuple[int, int]:
    """Merge the rows RUN really ran into TABLE (every other row kept as it is); the logs no row names any more are
    deleted. (rows updated, rows in the table). REPO: the checkout the run is of (ran_rows CASE COUNTS). SMOKE: the
    verify smoke's unit (smoke_of the keys file's notes; ran_rows). NATIVE_DIR, DATE, OWN_OF: ran_rows'. HEAD: more
    header words (a device column's `column`, `gpu`, `driver`: THE DEVICE COLUMNS).
    BYTES_NOW (CARRIED BY BUILT BYTES; bytes_keys of the library the run's checks ran in): each row that really ran
    takes its built-bytes key (the bytes it ran against; none: the row has none). A row that did NOT run, passed, whose
    key moved and whose stored built-bytes key equals its key in BYTES_NOW, is KEPT: its key becomes this commit's (its
    verdict, sha, date, job and log stay those of its last real run), so the next plan carries it by its key and the
    writer of the repository copy finds it of the commit's key. COUNTS, when a dict, gets `kept_by_bytes`. BYTES_RECORD
    (the built-bytes record BYTES_NOW was made of): THE LIBRARY BYTES beside the table (write_library_bytes).
    SPECS, LIBRARIES (CARRIED BY WHAT IT OPENED; read_specs, read_libraries of the keys file): each stored result of this
    run takes its key by what it opened, and a row that did not run and is carried by it is kept as above (COUNTS'
    `kept_by_opened`, when there is one)."""
    table = Path(table)
    _, rows = read_table(table)
    new = ran_rows(keys, run, table, sha, job, units, repo, smoke, native_dir, date, own_of)
    store_opened(table, new, specs or {}, libraries or {})
    opened = opened_same(table, specs or {}, libraries or {})
    bytes_now = bytes_now or {}
    for k, row in new.items():
        if bytes_now.get(k):
            row[BYTES_FIELD] = bytes_now[k]
    rows.update(new)
    kept = by_opened = 0
    for k, key in keys.items():
        row = rows.get(k)
        if k in new or row is None or key == NO_KEY or row["verdict"] != "passed" or row["key"] == key:
            continue
        if row.get(BYTES_FIELD) and bytes_now.get(k) == row[BYTES_FIELD]:
            kept += 1
        elif k in opened:
            by_opened += 1
        else:
            continue
        row["key"] = key
    if counts is not None:
        counts["kept_by_bytes"] = kept
        if by_opened:
            counts["kept_by_opened"] = by_opened
    write_table(table, rows, sha=sha, job=job, **(head or {}))
    prune_logs(table, rows)
    write_library_bytes(table, new, bytes_record, bytes_now, repo)
    return len(new), len(rows)


#: THE LIBRARY BYTES (lane w679; tools/ops/check_tiers.py CHANGED AGAINST THE EVIDENCE): the record
#: (tools/ops/built_bytes.py directory_record) of the built library the C runner last replayed EVERY case over and
#: passed, beside the table and in the repository copy, with that row's built-bytes key. tools/ops/check_tiers.py lib
#: decides the scope of a scoped replay against it: a library whose code is the code this record names is the code the
#: evidence ran on. Written only with a really-run, passed `adapter c` row (a scoped replay of the affected tier is no
#: such row: ran_rows records an adapter's pass only for `cases all`), so it never names bytes no whole replay passed on
LIBRARY_BYTES = "library-bytes.json"
LIBRARY_BYTES_SCHEMA = "mojolearn.evidence-library-bytes.v1"


def toolchain_pin(repo) -> dict:
    """{pixi.toml, pixi.lock: the sha256 of its bytes in REPO's checkout, "-" when absent}: the runtime the libraries load
    at run time (audit w679a; check_tiers.evidence_scope THE RUNTIME THE LIBRARIES LOAD), in no library's bytes."""
    import hashlib
    out = {}
    for rel in TOOLCHAIN:
        path = Path(repo) / rel
        try:
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            out[rel] = "-"
    return out


def write_library_bytes(table: Path, new: dict, record: dict | None, bytes_now: dict | None,
                        repo: Path | None = None) -> bool:
    """LIBRARY_BYTES beside TABLE when NEW (the rows really run) holds a passed `adapter c` row and RECORD (the job's
    built-bytes record) is given; the record left as it is otherwise. True when written. REPO: the checkout the run is of,
    whose toolchain pin (toolchain_pin) is recorded beside the bytes; none: no pin, so a scope read against this record
    is every case (check_tiers.evidence_scope)."""
    row = new.get(("adapter", "c"))
    if not record or row is None or row.get("verdict") != "passed":
        return False
    doc = {"schema": LIBRARY_BYTES_SCHEMA, "row_bytes": (bytes_now or {}).get(("adapter", "c"), ""),
           "ran_sha": row.get("ran_sha", ""), "record": record}
    if repo is not None:
        doc["toolchain"] = toolchain_pin(repo)
    path = Path(table) / LIBRARY_BYTES
    tmp = path.with_name(".%s.%d.part" % (path.name, os.getpid()))
    tmp.write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n")
    os.replace(tmp, path)
    return True


def read_library_bytes(path) -> dict | None:
    """The built-bytes record a LIBRARY_BYTES file names (a file, or the directory holding it); None when absent,
    unreadable or of another schema (then every case of a scoped replay runs)."""
    path = Path(path)
    if path.is_dir():
        path = path / LIBRARY_BYTES
    try:
        doc = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema") != LIBRARY_BYTES_SCHEMA or not isinstance(doc.get("record"), dict):
        return None
    return doc


def device_head(column: str, gpu: str, driver: str) -> dict:
    """The header words of a device column's table (THE DEVICE COLUMNS); {} on the CPU column (its header is unchanged)."""
    return {} if column == "cpu" else {"column": column, "gpu": gpu_word(gpu), "driver": gpu_word(driver)}


def cmd_update(a) -> int:
    _, keys, notes = read_keys(Path(a.keys))
    if not keys:
        print(f"verdict_table update: no keys in {a.keys}: the table is not updated")
        return 1
    now, counts, record = {}, {}, None
    if getattr(a, "built_bytes", ""):
        import built_bytes
        record = built_bytes.read_record(a.built_bytes)
        now = bytes_keys(read_specs(Path(a.keys)), record)
    n, total = update(Path(a.table), keys, Path(a.run), a.sha, a.job, a.units, Path(a.repo).resolve(),
                      smoke_of(notes), Path(a.native_dir) if a.native_dir else None,
                      device_head(a.column, a.gpu, a.driver), bytes_now=now, counts=counts,
                      bytes_record=record if a.column == "cpu" else None,
                      specs=read_specs(Path(a.keys)), libraries=read_libraries(a.keys))
    print(f"verdict_table update: {n} rows really ran at {a.sha[:10]} ({a.job}); {total} rows in {a.table}"
          + (f"; {counts.get('kept_by_bytes', 0)} rows kept by the built library's bytes (their key brought to this "
             f"commit's, their last real run unchanged)" if now else "")
          + (f"; {counts['kept_by_opened']} rows kept by the libraries they opened"
             if counts.get("kept_by_opened") else ""))
    return 0


# ---- THE DEVICE COLUMNS: the merge of two copies of a table, and the import of a finished job -----------------------

def stamp(row: dict) -> str:
    """When ROW's run happened, comparable as text: the UTC time its job's results tag carries, else its ran_date at
    midnight; "" when neither is known."""
    m = _STAMP.search(row.get("job") or "")
    if m:
        return m.group(0)
    day = (row.get("ran_date") or "").replace("-", "")
    return day + "T000000Z" if re.fullmatch(r"\d{8}", day) else ""


def merge(table: Path, src: Path, src_name: str = TABLE, src_prefix: str = "logs/",
          column: str | None = None) -> tuple[int, int, str]:
    """Take into TABLE every row of SRC/SRC_NAME (a table whose logs are under SRC_PREFIX: `logs/` on a box or the Mac,
    `logs/<column>/` in the repository copy) that TABLE lacks or holds from an EARLIER run (stamp; the same time keeps
    TABLE's), with its log and stored result. Carrying stays decided by `plan` (the key and the verdict), so taking a
    row of either copy is safe; the newer one is the later run of that check. (rows taken, rows in TABLE, "" or why
    nothing was taken). A table of another column is refused; COLUMN, when given, is the column both must be (a new
    TABLE takes only a table of that column: audit w100a-gpu-evidence)."""
    table, src = Path(table), Path(src)
    head_t, rows_t = read_table(table)
    head_s, rows_s = read_table(src, src_name)
    if head_s.get("format") != FORMAT:
        return 0, len(rows_t), f"{src / src_name}: no table of {FORMAT}"
    if column is not None and head_s.get("column", "cpu") != column:
        return 0, len(rows_t), f"{src / src_name} is of column {head_s.get('column', 'cpu')}, not {column}"
    if head_t and head_t.get("column", "cpu") != head_s.get("column", "cpu"):
        return 0, len(rows_t), (f"{src / src_name} is of column {head_s.get('column', 'cpu')}, {table / TABLE} of "
                                f"{head_t.get('column', 'cpu')}")
    taken = 0

    def local(rel: str) -> str:
        return "logs/" + rel[len(src_prefix):] if rel.startswith(src_prefix) else rel
    for key, row in sorted(rows_s.items()):
        cur = rows_t.get(key)
        if cur is not None and stamp(row) <= stamp(cur):
            continue
        new = dict(row)
        new["log"] = _copy_log(src / row["log"], table, local(row["log"])) if row.get("log") else ""
        if row["kind"] == "native":
            _copy_log(src / f"{src_prefix}native/{row['name']}.txt", table, f"logs/native/{row['name']}.txt")
        rows_t[key] = new
        taken += 1
    if taken:
        head = {k: v for k, v in (head_t or head_s).items() if k != "format"}
        write_table(table, rows_t, **head)
        prune_logs(table, rows_t)
    return taken, len(rows_t), ""


def cmd_merge(a) -> int:
    repo = Path(a.repo).resolve()
    if a.from_repo:
        if not DEVICE_COLUMN.fullmatch(a.column or ""):
            print(f"verdict_table merge: --from-repo needs a device --column (not {a.column or 'none'})")
            return 2
        src, name, prefix = repo / LATEST, column_table(a.column), column_logs(a.column)
    else:
        src, name, prefix = Path(a.from_dir), TABLE, "logs/"
    if not (src / name).is_file():
        print(f"verdict_table merge: no {src / name}: nothing taken")
        return 0
    n, total, why = merge(Path(a.table), src, name, prefix, a.column or None)
    print(f"verdict_table merge: {n} rows taken from {src / name}; {total} rows in {a.table}" + (f" ({why})" if why else ""))
    return 1 if why else 0


def run_host(run: Path) -> tuple[str, str]:
    """(GPU model, driver) of a device job's results (its notes.txt or SUMMARY.md `host:` line); ("", "") when absent."""
    for name in ("notes.txt", "SUMMARY.md"):
        try:
            m = _HOST_LINE.search((Path(run) / name).read_text(errors="replace"))
        except OSError:
            continue
        if m:
            return m.group(1).strip(), m.group(2).strip()
    return "", ""


def worktree_blobs(repo: Path) -> dict[str, str]:
    """{path: the git blob id of its bytes on disk} of every regular file of the checkout REPO that git tracks or would
    track (`git ls-files --cached --others --exclude-standard`; one `git hash-object --stdin-paths`, the attributes'
    filters applied as a commit's blobs have them): THE SEED's record of the keys job's tree (TREE_BLOBS)."""
    repo = Path(repo)
    r = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    paths = sorted({p for p in r.stdout.decode(errors="replace").split("\0")
                    if p and "\n" not in p and (repo / p).is_file() and not (repo / p).is_symlink()})
    if not paths:
        return {}
    h = subprocess.run(["git", "-C", str(repo), "hash-object", "--stdin-paths"], check=True, text=True,
                       input="\n".join(paths) + "\n", stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ids = h.stdout.split()
    if len(ids) != len(paths):
        raise ValueError(f"git hash-object gave {len(ids)} ids for {len(paths)} files")
    return dict(zip(paths, ids))


def write_blobs(path: Path, blobs: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{b}\t{p}\n" for p, b in sorted(blobs.items())))


def read_blobs(path: Path) -> dict[str, str]:
    out = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        blob, _, p = line.partition("\t")
        if p:
            out[p] = blob
    return out


def seed_tree_problems(repo: Path, sha: str, blobs: dict) -> list[str]:
    """[one line per file of commit SHA (in REPO's git) whose bytes in the keys job's tree (BLOBS, TREE_BLOBS) are not
    the commit's], SEED_OVERLAY excepted, symlinks and submodules left out (hash-object reads a link's target). An empty
    list: the keys were computed over exactly that commit's inputs."""
    out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "-z", sha], check=True, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE).stdout.decode(errors="replace")
    problems = []
    for entry in out.split("\0"):
        meta, _, path = entry.partition("\t")
        parts = meta.split()
        if not path or len(parts) != 3 or parts[1] != "blob" or parts[0] == "120000" or path in SEED_OVERLAY:
            continue
        got = blobs.get(path)
        if got != parts[2]:
            problems.append(f"{path}: {'absent from' if got is None else 'other bytes in'} the keys job's tree")
    return problems


def compiler_line(res: Path) -> str:
    """The compiler's version line of a job's results (compiler-version.log: its `Mojo ` line, else its first), "" when
    absent (the log's first line can be an allocator warning: job nvc1c-0001)."""
    try:
        lines = (Path(res) / "compiler-version.log").read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return next((ln.strip() for ln in lines if ln.startswith("Mojo ")), lines[0].strip() if lines else "")


def import_run(repo: Path, keys_path: Path, run: Path, table: Path, job: str, date: str = "") -> tuple[int, str]:
    """THE SEED (module note THE DEVICE COLUMNS): a FINISHED device job's results directory RUN into TABLE as the rows
    it really ran, at its sha, with the keys of KEYS_PATH, a keys file computed AT THAT SHA (a job of the same column
    with NC_KEYS_ONLY=1 on a tree of that commit with this tooling's SEED_OVERLAY: keys hold the toolchain, the device,
    the GPU model and the driver, so they are computed on such a machine). Refused (audit w100a-gpu-evidence: an
    imported row is carried by every later job whose key equals it, so its key must be of exactly what the run ran)
    unless: the keys are of a device column and of RUN's source-commit.txt; RUN's host line names a GPU model and a
    driver and they are the keys'; the compiler's version line of the keys job (KEYS_PATH/../../compiler-version.log)
    is RUN's; and the keys job's tree (TREE_BLOBS beside KEYS_PATH) is that commit byte for byte but SEED_OVERLAY. Each
    row's ran_date is the run's (DATE, else its source-commit.txt's day); its own-file sha (CASE COUNTS) is read at that
    sha in REPO's git. (0, what was taken) or (1, why nothing was)."""
    keys_path = Path(keys_path)
    head, keys, _ = read_keys(keys_path)
    sha = head.get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or not keys:
        return 1, f"REFUSED: {keys_path} names no full sha or no row"
    column = head.get("column", "cpu")
    if not DEVICE_COLUMN.fullmatch(column):
        return 1, f"REFUSED: {keys_path} is no device column's keys ({column}): `import` takes a device job"
    run = Path(run)
    rec = run / "source-commit.txt"
    ran = rec.read_text(errors="replace").strip() if rec.is_file() else ""
    if ran != sha:
        return 1, (f"REFUSED: {run} ran {ran[:12] or 'an unrecorded commit (no source-commit.txt)'}, the keys are of "
                   f"{sha[:12]}: a keys file of the run's own commit is needed")
    notes = "\n".join((run / n).read_text(errors="replace") for n in ("notes.txt", "SUMMARY.md") if (run / n).is_file())
    if re.search(r"worktree_dirty=1\b", notes):
        return 1, f"REFUSED: {run} ran a dirty sync of {sha[:12]} (worktree_dirty=1): not that commit's code"
    model, driver = run_host(run)
    if not model or not driver:
        return 1, f"REFUSED: {run} names no GPU model and driver (no `host:` line in notes.txt or SUMMARY.md)"
    if gpu_word(model) != head.get("gpu"):
        return 1, f"REFUSED: {run} ran on {gpu_word(model)}, the keys are of {head.get('gpu') or 'no GPU model'}"
    if gpu_word(driver) != head.get("driver"):
        return 1, (f"REFUSED: {run} ran on driver {gpu_word(driver)}, the keys are of driver "
                   f"{head.get('driver') or 'none'}: compute the keys on a machine of the run's driver")
    mine, theirs = compiler_line(run), compiler_line(keys_path.parent.parent)
    if not mine or mine != theirs:
        return 1, (f"REFUSED: the run's compiler is `{mine or 'unrecorded'}`, the keys job's `{theirs or 'unrecorded'}` "
                   f"({keys_path.parent.parent / 'compiler-version.log'})")
    blobs_path = keys_path.parent / TREE_BLOBS
    if not blobs_path.is_file():
        return 1, (f"REFUSED: no {blobs_path}: the keys job recorded no tree (NC_KEYS_ONLY=1 records it), so the keys "
                   "cannot be shown to be of that commit's inputs")
    try:
        problems = seed_tree_problems(Path(repo), sha, read_blobs(blobs_path))
    except (OSError, subprocess.CalledProcessError) as exc:
        return 1, f"REFUSED: the tree of {sha[:12]} could not be read in {repo} ({exc}): fetch that commit first"
    if problems:
        return 1, (f"REFUSED: the keys job's tree is not {sha[:12]} (only {', '.join(SEED_OVERLAY)} may differ): "
                   + "; ".join(problems[:10]) + (f"; and {len(problems) - 10} more" if len(problems) > 10 else ""))
    t_head, _ = read_table(Path(table))
    if t_head and t_head.get("column", "cpu") != column:
        return 1, f"REFUSED: {table} is a table of column {t_head.get('column', 'cpu')}, the keys are of {column}"
    native = run / "native" if (run / "native" / "results").is_dir() else run
    if not date:
        date = time.strftime("%Y-%m-%d", time.gmtime(rec.stat().st_mtime))

    def own_of(_name: str, rel: str) -> str:
        r = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:{rel}"], stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL)
        return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else ""
    n, total = update(Path(table), keys, run, sha, job, "none", repo, "", native,
                      device_head(column, head.get("gpu") or model, driver), date, own_of,
                      specs=read_specs(keys_path), libraries=read_libraries(keys_path))
    return 0, f"{n} rows of {job} at {sha[:10]} ({column}, {head.get('gpu') or gpu_word(model)}) taken; {total} rows in {table}"


def cmd_import(a) -> int:
    rc, line = import_run(Path(a.repo).resolve(), Path(a.keys), Path(a.run), Path(a.table), a.job, a.date)
    print(f"verdict_table import: {line}")
    return rc


def cmd_last(a) -> int:
    _, rows = read_table(Path(a.table))
    names = [ln.strip() for ln in Path(a.names).read_text().splitlines() if ln.strip()] if Path(a.names).is_file() else []
    never = 0
    for n in names:
        row = rows.get(("native", n))
        if row:
            print(f"LAST {n}: last really ran at {row['ran_sha'][:10]} ({row['ran_date']}, {row['verdict']})")
        else:
            never += 1
            print(f"LAST {n}: no recorded run")
    print(f"verdict_table last: {len(names)} checks not run in this job; {never} with no recorded run")
    return 0


# ---- the repository copy ---------------------------------------------------------------------------------------------

def find_evidence(run: Path) -> Path | None:
    """The verdict-table/ directory of a fetched job (the one holding keys.tsv and table/), shallowest first."""
    hits = sorted((p.parent for p in Path(run).rglob("keys.tsv") if (p.parent / "table" / TABLE).is_file()),
                  key=lambda p: len(p.parts))
    return hits[0] if hits else None


def complete(keys: dict, rows: dict) -> tuple[dict, list[str]]:
    """({(kind, name): row} of every row KEYS has, each present, of the same key and passed, [one line per row that is
    not]). An owed verify unit is refused: only a release keys file holds verify units, and the release verifies every
    one (lane w99-verify-release-only removed the main tier's owed allowance with the main tier's unit rows)."""
    out, problems = {}, []
    for (kind, name), key in sorted(keys.items()):
        row = rows.get((kind, name))
        if key == NO_KEY:
            problems.append(f"{kind} {name}: no key at this commit (its inputs could not be read)")
        elif row is None:
            problems.append(f"{kind} {name}: missing (no recorded run)")
        elif row["key"] != key:
            problems.append(f"{kind} {name}: stale (its last run, at {row['ran_sha'][:10]}, was of other code)")
        elif row["verdict"] == "passed":
            out[(kind, name)] = row
        else:
            problems.append(f"{kind} {name}: {row['verdict']} at {row['ran_sha'][:10]} ({row['detail'][:120]})")
    return out, problems


def not_planned(repo: Path) -> dict[str, str]:
    """{check: its marked columns} of the checks no runner plans (native_checks_report.other_columns: marked `apple`
    only): shown under the table, never a row (never passed, never failed)."""
    import native_checks_report as ncr
    return ncr.other_columns(ncr.load_checks(Path(repo)), "cpu")


def readme(sha: str, tier: str, rows: dict, elsewhere: dict[str, str] | None = None) -> str:
    """docs/tests/latest/README.md, in the reader's voice. ELSEWHERE (not_planned): the checks no runner plans, listed
    as not run on any column so the table never hides them (lane w50-tools; the w48-finish Apple-column rows reached
    SUMMARY.md only)."""
    elsewhere = elsewhere or {}
    count = {k: sum(1 for r in rows.values() if r["kind"] == k) for k in ("native", "adapter", "verify")}
    shas = sorted({r["ran_sha"] for r in rows.values()})
    smoke = rows.get(SMOKE)
    if tier == "release":
        verify = [f"- {count['verify']} verify rows"]
    else:
        # VERIFICATION IS RECORDED ONCE, AT THE RELEASE (module note): said in words, the smoke named
        unit = re.match(r"unit (\S+):", smoke["detail"]) if smoke else None
        verify = [
            "- verification is recorded once, at the release: the release's table holds one verify row per library",
            "  unit, each passed against its recorded reference. Between releases this table holds the verify smoke",
            f"  (`verify-smoke cpu`): the verify lanes of one unit ({'`' + unit.group(1) + '`' if unit else 'the unit'}"
            ": the smallest unit with a recorded reference, or with a lane when none has one), the verify command's",
            "  refusals and",
            "  the tamper check (a lane with one input value moved must differ), so the verify command is shown to",
            "  work and to be able to fail" + (f" ({smoke['detail']})" if smoke else "")]
    return "\n".join([
        "# Test evidence", "",
        f"This directory shows that commit `{sha}` passes Mojolearn's tests. Every row of `verdicts.tsv` passed for",
        "the exact code of that commit; the table is written only when every row passes, and it replaces this directory",
        "whole (older tables are not kept here).", "",
        f"- {count['native']} native checks, {count['adapter']} replays of every conformance case over the built "
        "library (the C program and the Mojo adapter; every language adapter's forms test is in verdicts-forms.tsv)"]
        + verify + [
        f"- written for: the {'release' if tier == 'release' else 'merge to main'} of `{sha}`",
        f"- the rows were proven at {len(shas)} commit{'s' if len(shas) != 1 else ''}", "",
        "## How to read a row", "",
        "`kind` and `name` say what ran: a native check, an adapter suite, the verify smoke (`verify-smoke cpu`), or",
        "at a release the verify lanes of one library unit (`cpu/<unit>`) and each device column. `verdict` is its",
        "result. `key` is a fingerprint of",
        "everything that decides the answer: the check's sources and data, the compiler and its flags, the library",
        "units it calls. A row's sha is the commit at which that exact code last ran. When a later commit leaves a",
        "row's inputs unchanged, its key is unchanged and the earlier run still holds, so it is not run again.",
        "`ran_date`, `job` and `seconds` say when, in which run and how long; `log` is its full log in `logs/`;",
        "`detail` is the first error, the cases replayed or the lane counts.", "",
        "## How to reproduce one check", "",
        "Check out the row's commit (`ran_sha`), then:", "",
        "- a native check: `tools/cpu_central.sh check <ran_sha> native --filter <name>`",
        "- an adapter: `AT_ADAPTERS=<name> AT_LIB_DIR=<built library> MOJOLEARN_RESULTS_DIR=out "
        "bash tools/ops/adapter_tests_job.sh`",
        "- a commit's whole table: `tools/cpu_central.sh check <sha> main`, then `tools/cpu_central.sh evidence <id>`",
        ""] + ([
        "## Not run on any column", "",
        f"{len(elsewhere)} checks are marked only for a column no runner plans yet; they are no row of the table "
        "(neither passed nor failed):", ""] + [f"- `{n}` (marked `{marks}`)" for n, marks in elsewhere.items()] + [""]
        if elsewhere else [])) + "\n"


def device_columns_in(dest: Path) -> list[str]:
    """The device columns whose table the repository copy DEST holds (verdicts-<column>.tsv; THE DEVICE COLUMNS)."""
    return sorted(p.name[len("verdicts-"):-len(".tsv")] for p in Path(dest).glob("verdicts-*.tsv")
                  if DEVICE_COLUMN.fullmatch(p.name[len("verdicts-"):-len(".tsv")]))


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def clear_cpu(dest: Path) -> None:
    """The repository copy DEST emptied of everything but the device columns' files (verdicts-<column>.tsv and
    logs/<column>/ of each device column it holds): the CPU write replaces its own files whole and never a device
    column's (THE DEVICE COLUMNS)."""
    dest = Path(dest)
    if not dest.is_dir():
        return
    keep = set(device_columns_in(dest))
    for p in dest.iterdir():
        # (the forms rows and the install rows are kept too: THE FORMS ROWS, THE INSTALL ROWS, written on this machine;
        # and the release record, THE RELEASE RECORD below, written by the release's record step; and the report of
        # tools/ops/capability_coverage.py, which reads the sources, and its record of the residency tests that passed on a GPU;
        # and the reports of tools/ops/reference_inventory.py, which reads the sources too; and the record of the numerical
        # formats, tools/ops/format_record.py, written by its own run)
        if p.name in ({column_table(c) for c in keep} | {FORMS_TABLE, INSTALL_TABLE, Path(EVIDENCE_DIR).name}
                      | {"capability_coverage.md", "capability_coverage.tsv", "residency_passed.tsv", "format_record.md",
                         "format_record.tsv"}) \
                or p.name.endswith(("_inventory.md", "_inventory.tsv")):
            continue
        if p.name == "logs" and p.is_dir() and not p.is_symlink():
            for q in p.iterdir():
                if not (q.is_dir() and (q.name in keep or q.name in (FORMS_LOGS.split("/")[1],
                                                                     INSTALL_LOGS.split("/")[1],
                                                                     BREW_LOGS.split("/")[1]))):
                    _remove(q)
            continue
        _remove(p)


def device_sections(dest: Path) -> str:
    """README.md's part of the device columns (THE DEVICE COLUMNS): per column its sha, GPU model, driver and counts;
    "" when DEST holds none."""
    out = []
    for column in device_columns_in(dest):
        head, rows = read_table(dest, column_table(column))
        if head.get("format") != FORMAT:
            continue
        shas = {r["ran_sha"] for r in rows.values()}
        native = sum(1 for r in rows.values() if r["kind"] == "native")
        what = ("the native checks that stand for the code only the `fast` mode compiles, built for `fast`"
                if column_build(column)[1] == "fast" else "every native check of the device column")
        out += [f"## Device column `{column}`", "",
                f"`{column_table(column)}` shows that commit `{head.get('sha', '?')}` passes {what}:", "",
                f"- GPU: `{head.get('gpu', 'unknown')}`, driver `{head.get('driver', 'unknown')}`",
                f"- {native} native checks, every one passed for the exact code of that commit, proven at {len(shas)} "
                f"commit{'s' if len(shas) != 1 else ''}; their logs are in `{column_logs(column)}`",
                "- a row's key also holds the built device and CPU libraries the check can run in and the GPU model, so "
                "a row is carried, not run again, only while all of them are unchanged",
                "- reproduce: check out the commit, `tools/nvidia_central.sh submit <lane> tools/ops/native_checks_gpu_job.sh` "
                "(NVIDIA; the same script on AMD and Apple), then `tools/nvidia_central.sh evidence <id>`", ""]
    return "\n".join(out)


def times_section(dest: Path) -> str:
    """README.md's part of the verify times (lane w644; write_verify_times): the CPU column's count, total and slowest
    test from DEST/verify-times.tsv; "" when DEST holds none."""
    import verify_times as VT
    path = Path(dest) / VT.LATEST_NAME
    if not path.is_file():
        return ""
    rows = VT.ordered(VT.read_table(path.read_text(errors="replace")))
    if not rows:
        return ""
    over = VT.over_budget(rows)
    return "\n".join([
        "## Verify times", "",
        f"`{VT.LATEST_NAME}` holds the wall time of each verify test of the rows above (test, unit, seconds, verdict), "
        "slowest first.", "",
        f"- {len(rows)} tests, {sum(r[2] for r in rows):.3f} s in all; the slowest is `{rows[0][0]}` at "
        f"{rows[0][2]:.3f} s",
        f"- {len(over)} over the budget of {VT.BUDGET_SECONDS:g} s a test", ""])


def full_readme(text: str, dest: Path) -> str:
    """TEXT (the CPU column's README, readme()) with the device columns' part after it, when DEST holds any."""
    devices = "\n\n".join(x.rstrip("\n") for x in (times_section(dest), device_sections(dest), forms_section(dest))
                          if x)
    return text if not devices else text.rstrip("\n") + "\n\n" + devices.rstrip("\n") + "\n"


def cpu_readme(repo: Path, dest: Path) -> str:
    """README.md from what DEST holds: the CPU column's part from its verdicts.tsv (a short line when it has none),
    then the device columns'."""
    head, rows = read_table(dest)
    if head.get("format") == FORMAT and head.get("sha"):
        text = readme(head["sha"], head.get("tier", "main"), rows, not_planned(repo))
    else:
        text = ("# Test evidence\n\nThis directory holds the latest passing test evidence of Mojolearn, one table per "
                "column. The CPU column's table is not written here yet.\n")
    return full_readme(text, dest)


def write_device(repo: Path, ev: Path, head: dict, keys: dict) -> tuple[int, str]:
    """A device column's repository copy (THE DEVICE COLUMNS): docs/tests/latest/verdicts-<column>.tsv and
    logs/<column>/ replaced whole, every other column's files kept; refused, with every row named, unless every row of
    the keys is present, of its key and passed, and the job planned every check of the column (no filter)."""
    column, sha, tier = head.get("column", ""), head.get("sha", ""), head.get("tier", "")
    if not DEVICE_COLUMN.fullmatch(column):
        return 1, f"REFUSED: {ev / 'keys.tsv'} names no device column ({column or 'none'})"
    if tier != "main":
        return 1, f"REFUSED: a {tier or '?'} job of the {column} column: the repository copy is written from a full job"
    # (THE PUBLISH GATE'S DEVICE PART, below) a job of exactly the release checks writes the table too
    release_job = release_filter(head.get("filter", ""))
    if head.get("filter") != "*" and not release_job:
        return 1, (f"REFUSED: a job of the {column} column filtered to {head.get('filter') or 'an unrecorded filter'}: "
                   "the repository copy holds every planned check of the column (submit it with no NC_FILTER), or the "
                   "release checks of the publish gate (a filter of release_ globs only)")
    thead, rows = read_table(ev / "table")
    out, problems = complete(keys, rows)
    if release_job:
        problems += [f"native {n}: a release check of the publish gate, not keyed by the job"
                     for n in release_gate_checks(Path(repo)) if ("native", n) not in keys]
    # EVERY CHECK OF THE COLUMN, NOT ONLY EVERY KEYED ONE (audit w100a-gpu-evidence): `complete` reads the keys, which
    # the job computed for its planned.txt; a check the job planned but keyed no row for, and, when this checkout is
    # that commit, a check of the column the job did not plan at all, would otherwise vanish from a green table
    keyed = {n for k, n in keys if k == "native"}
    planned_file = ev.parent / "planned.txt"
    planned = ({ln.strip() for ln in planned_file.read_text(errors="replace").splitlines() if ln.strip()}
               if planned_file.is_file() else None)
    if planned is None:
        problems.append(f"no {planned_file}: the job's planned checks are not known")
    else:
        problems += [f"native {n}: planned by the job, no key row" for n in sorted(planned - keyed)]
    here = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True).stdout.strip()
    if here == sha:
        import native_checks_report as ncr
        if column_build(column)[1] == "fast":   # (the cover's files, not every check: THE FAST COLUMNS)
            try:
                problems += [f"{f}: no check the job planned stands for it ({CT.FAST_LIST})"
                             for f in CT.fast_gaps(CT.fast_checks(Path(repo)), keyed)]
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                problems.append(f"the fast checks could not be read at this commit: {e}")
        elif not release_job:   # (a release-checks job holds the release checks: named above when one is absent)
            problems += [f"native {n}: a check of the device column at this commit, not planned by the job"
                         for n in ncr.column_names(ncr.load_checks(Path(repo)), "gpu") if n not in keyed]
    if problems:
        return 1, (f"REFUSED: {len(problems)} rows of {sha[:12]} on {column} are not green (nothing written): "
                   + "; ".join(problems[:30]) + (f"; and {len(problems) - 30} more" if len(problems) > 30 else ""))
    for row in out.values():
        src = ev / "table" / row["log"] if row["log"] else None
        if src is not None and src.is_file() and src.stat().st_size > MAX_BYTES:
            return 1, f"REFUSED: {row['log']} is {src.stat().st_size} bytes, over 20 MB: nothing written"
    dest = Path(repo) / LATEST
    prefix = column_logs(column)
    (dest / column_table(column)).unlink(missing_ok=True)
    shutil.rmtree(dest / prefix, ignore_errors=True)
    dropped, written = 0, {}
    for key, row in out.items():
        new = dict(row, log="")
        for rel in [row["log"]] + ([f"logs/native/{row['name']}.txt"] if row["kind"] == "native" else []):
            src = ev / "table" / rel if rel else None
            if src is None or not src.is_file():
                continue
            text, n = clean_text(src.read_text(errors="replace"))
            dropped += n
            to = prefix + rel[len("logs/"):] if rel.startswith("logs/") else prefix + rel
            (dest / to).parent.mkdir(parents=True, exist_ok=True)
            (dest / to).write_text(text)
            if rel == row["log"]:
                new["log"] = to
        written[key] = new
    write_table(dest, written, table_name=column_table(column), sha=sha, tier=tier, column=column,
                gpu=gpu_word(head.get("gpu") or thead.get("gpu")),
                driver=gpu_word(head.get("driver") or thead.get("driver")))
    (dest / "README.md").write_text(cpu_readme(Path(repo), dest))
    return 0, (f"{LATEST / column_table(column)} rewritten for {sha[:12]} ({column}, {gpu_word(head.get('gpu'))}): "
               f"{len(written)} rows, all green, proven at {len({r['ran_sha'] for r in written.values()})} commits; "
               f"{dropped} credential lines dropped; the other columns' files kept")


def write_verify_times(dest: Path, rows: dict) -> str:
    """THE VERIFY TIMES of the CPU column (lane w644, Andrew 2026-12-23: "time verify runs"; tools/ops/verify_times.py):
    every verify row's tests (the verify smoke, and at the release tier each `verify cpu/<unit>` row) read from the
    timed lines of that row's log as `write_latest` copied it into DEST, written as DEST/verify-times.tsv beside
    verdicts.tsv by the same write (latest only: clear_cpu removed the previous one with the CPU column's other files),
    with the total, the twenty slowest and every OVER BUDGET test printed. Fail-soft: an over-budget test is a loud
    line and a count, never a refusal. Returns the summary words ("" when no verify row has a timed line)."""
    import verify_times as VT
    units = VT.units_of()
    timed, seen = [], set()
    for (kind, _name), row in sorted(rows.items()):
        if kind not in ("verify", "verify-smoke") or not row.get("log"):
            continue
        path = Path(dest) / row["log"]
        if not path.is_file():
            continue
        for r in VT.rows_from_log(path.read_text(errors="replace"), units):
            if r[0] not in seen:   # (a test that two rows ran is kept once: the first row's, in row order)
                seen.add(r[0])
                timed.append(r)
    if not timed:
        return ""
    VT.write_table(timed, Path(dest) / VT.LATEST_NAME)
    for line in VT.report_lines(timed, VT.TOP, "cpu"):
        print("verdict_table write: " + line)
    over = len(VT.over_budget(timed))
    return f"{VT.LATEST_NAME}: {len(timed)} tests timed, {over} over the {VT.BUDGET_SECONDS:g} s budget"


def write_latest(repo: Path, run: Path, column_reports: dict | None = None,
                 table_copy: Path | None = None, device_only: bool = False) -> tuple[int, str]:
    """docs/tests/latest/ from a fetched job (module note THE REPOSITORY COPY): (0, what was written) or (1, why
    nothing was written). A device job's results write only its column (write_device). TABLE_COPY: a device job's table
    is first merged into TABLE_COPY/<column>/table (the Mac's copy, which tools/nvidia_central.sh submit stages with the
    next job), red rows included, whether or not the repository copy is written. DEVICE_ONLY (`write --device`,
    tools/nvidia_central.sh evidence): a CPU job's results are refused (the CPU column's write is tools/cpu_central.sh
    evidence, which first requires the job's summary green)."""
    repo = Path(repo).resolve()
    ev = find_evidence(Path(run))
    if ev is None:
        return 1, f"REFUSED: {run} holds no verdict-table/ (keys.tsv and table/verdicts.tsv of a tier job)"
    head, keys, _ = read_keys(ev / "keys.tsv")
    sha, tier = head.get("sha", ""), head.get("tier", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or not keys:
        return 1, f"REFUSED: {ev / 'keys.tsv'} names no full sha or no row"
    if device_only and head.get("column", "cpu") == "cpu":
        return 1, f"REFUSED: {ev / 'keys.tsv'} is a CPU column job's: its write is tools/cpu_central.sh evidence"
    if head.get("column", "cpu") != "cpu":
        copied = ""
        if table_copy is not None and DEVICE_COLUMN.fullmatch(head["column"]):
            n, total, why = merge(Path(table_copy) / head["column"] / "table", ev / "table", column=head["column"])
            copied = f"; the Mac's copy {Path(table_copy) / head['column'] / 'table'}: " + (
                why or f"{n} rows taken, {total} rows")
        rc, line = write_device(repo, ev, head, keys)
        return rc, line + copied
    if tier not in ("main", "release"):
        return 1, (f"REFUSED: a {tier or '?'} job: the repository copy is written from a `main` or `release` job (it "
                   "checks every row; an affected job checks only what the change reaches)")
    _, rows = read_table(ev / "table")
    out, problems = complete(keys, rows)
    if problems:
        return 1, (f"REFUSED: {len(problems)} rows of {sha[:12]} are not green (nothing written): "
                   + "; ".join(problems[:30]) + (f"; and {len(problems) - 30} more" if len(problems) > 30 else ""))
    for row in out.values():
        src = ev / "table" / row["log"] if row["log"] else None
        if src is not None and src.is_file() and src.stat().st_size > MAX_BYTES:
            return 1, f"REFUSED: {row['log']} is {src.stat().st_size} bytes, over 20 MB: nothing written"
    dest = repo / LATEST
    # the CPU column's files replaced whole; the device columns' files stay (THE DEVICE COLUMNS)
    clear_cpu(dest)
    dropped = 0
    for row in out.values():
        for rel in [row["log"]] + ([f"logs/native/{row['name']}.txt"] if row["kind"] == "native" else []):
            src = ev / "table" / rel if rel else None
            if src is None or not src.is_file():
                continue
            text, n = clean_text(src.read_text(errors="replace"))
            dropped += n
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_text(text)
    write_table(dest, out, sha=sha, tier=tier)
    # THE LIBRARY BYTES (lane w679) beside the rows, so a new box seeds them with the table: only when they are the
    # bytes of the `adapter c` row written here (its built-bytes key, else its last real run's commit)
    lib_bytes, crow = read_library_bytes(ev / "table"), out.get(("adapter", "c"))
    if lib_bytes and crow and ((lib_bytes.get("row_bytes") and lib_bytes["row_bytes"] == crow.get(BYTES_FIELD))
                               or (lib_bytes.get("ran_sha") and lib_bytes["ran_sha"] == crow.get("ran_sha"))):
        shutil.copyfile(ev / "table" / LIBRARY_BYTES, dest / LIBRARY_BYTES)
    timed = write_verify_times(dest, out)
    (dest / "README.md").write_text(full_readme(readme(sha, tier, out, not_planned(repo)), dest))
    rc, line = (0, "")
    if column_reports:
        rc, line = add_columns(repo, column_reports, sha)
    return rc, (f"{LATEST} rewritten for {sha[:12]} ({tier}): {len(out)} rows, all green, proven at "
                f"{len({r['ran_sha'] for r in out.values()})} commits; {dropped} credential lines dropped"
                + (f"; {timed}" if timed else "") + (f"; {line}" if line else ""))


def column_row(column: str, path: Path, sha: str) -> dict:
    """The `verify <column>` row of a device column's core verify evidence document (passed only with exit 0 and
    every cell MATCHED or NOT_ON_COLUMN)."""
    date = time.strftime("%Y-%m-%d", time.gmtime())
    base = dict(kind="verify", name=column, ran_sha=sha, ran_date=date, job="release", seconds="", log="")
    try:
        data = Path(path).read_bytes()
        doc = json.loads(data)
    except (OSError, ValueError) as e:
        return dict(base, verdict="failed", key=NO_KEY, detail=f"no evidence document ({e})")
    cells = doc.get("cells") or []
    bad = sorted({str(c.get("outcome")) for c in cells} - {"MATCHED", "NOT_ON_COLUMN"})
    ok = doc.get("exit") == 0 and bool(cells) and not bad
    # (audit w525a) a CPU column names its machine (x86-64 Linux; Arm macOS: release_targets.column_machine)
    machine = release_targets.column_machine(column)
    return dict(base, verdict="passed" if ok else "failed", key=hashlib.sha256(data).hexdigest(),
                detail=(f"the CPU library on {machine}; " if machine else "")
                + f"{len(cells)} lanes, exit {doc.get('exit')}" + (f"; outcomes {', '.join(bad)}" if bad else "")
                # (lane w1473: tests that did not run there; the admission says what stands in their place)
                + (f"; {len(doc['inherited'])} more inherited, not run there" if doc.get("inherited") else ""))


def add_columns(repo: Path, reports: dict, sha: str) -> tuple[int, str]:
    """The release's admitted device columns join docs/tests/latest/verdicts.tsv of exactly SHA (its other rows and
    logs kept); README.md rewritten."""
    dest = Path(repo) / LATEST
    head, rows = read_table(dest)
    if head.get("sha") != sha:
        return 1, f"REFUSED: {dest / TABLE} is of {head.get('sha', 'nothing')[:12]}, not {sha[:12]}"
    for column, path in sorted(reports.items()):
        rows[("verify", column)] = column_row(column, Path(path), sha)
    write_table(dest, rows, sha=sha, tier="release")
    (dest / "README.md").write_text(full_readme(readme(sha, "release", rows, not_planned(repo)), dest))
    bad = [c for c in reports if rows[("verify", c)]["verdict"] != "passed"]
    return 0, f"device columns {','.join(sorted(reports))} joined ({len(bad)} not passed{': ' + ','.join(bad) if bad else ''})"


def cmd_write(a) -> int:
    rc, line = write_latest(Path(a.repo), Path(a.run), table_copy=Path(a.table_copy) if a.table_copy else None,
                            device_only=a.device)
    print(f"verdict_table write: {line}")
    return rc


def cmd_blobs(a) -> int:
    """`blobs --out FILE` (THE SEED, TREE_BLOBS): the checkout's files as their git blob ids, before anything writes."""
    blobs = worktree_blobs(Path(a.repo).resolve())
    write_blobs(Path(a.out), blobs)
    print(f"verdict_table blobs: {len(blobs)} files of {Path(a.repo).resolve()} in {a.out}")
    return 0


def cmd_add_columns(a) -> int:
    rc, line = add_columns(Path(a.repo), dict(x.split("=", 1) for x in a.column_report), a.sha)
    print(f"verdict_table add-columns: {line}")
    return rc


# ---- THE RELEASE GATE ------------------------------------------------------------------------------------------------

def unit_names(repo: Path) -> list[str]:
    """The library units (tools/ops/capi_units.json), each with its `verify cpu/<unit>` row."""
    path = Path(repo) / "tools" / "ops" / "capi_units.json"
    try:
        return sorted(u["unit"] for u in json.loads(path.read_text())["units"])
    except (OSError, ValueError, KeyError, TypeError):
        return []


FORMS_RUN_DIR = "build/adapter_forms"   # adapter_forms.sh's default ADAPTER_FORMS_DIR, where `forms --run` reads


def forms_gate(repo: Path, sha: str) -> list[str]:
    """What is missing, red or stale among the forms rows (THE FORMS ROWS) of the checkout REPO, whose commit is the
    gate's SHA (the release's freeze: HEAD is the frozen commit; at the publish HEAD is the record step's commit over
    it, which changes only docs/tests/latest, in no forms key): every language of check_tiers.FORMS_ADAPTERS needs
    its row passed at the key its files have at the checkout's HEAD (a row proven at an earlier commit whose inputs
    did not change since is carried). The forms are run on the laptop, never on the box: the release gets them from
    tools/release_capi.py's freeze, which runs tools/ops/adapter_forms.sh at the frozen commit and writes the rows
    (write_forms) when this list is not empty."""
    fhead, frows = read_table(Path(repo) / LATEST, FORMS_TABLE)
    if fhead.get("format") != FORMAT or not frows:
        return [f"forms: no forms table ({LATEST}/{FORMS_TABLE}): bash tools/ops/adapter_forms.sh, then "
                f"python3 tools/ops/verdict_table.py forms --run {FORMS_RUN_DIR}"]
    try:
        blobs = tree_blobs(Path(repo), "HEAD")
    except (subprocess.CalledProcessError, OSError) as e:
        # (before 2026-12-14 a failed read keyed every language over no files: each was named stale, never the cause)
        return [f"forms: the checkout's files could not be read ({e}): no forms row can be checked for {sha[:12]}"]
    problems = []
    for x in CT.FORMS_ADAPTERS:
        row = frows.get(("forms", x))
        if row is None:
            problems.append(f"forms {x}: no verdict in the forms table")
        elif row["verdict"] != "passed":
            problems.append(f"forms {x}: {row['verdict']}")
        elif row["key"] != forms_key(blobs, x):
            problems.append(f"forms {x}: stale (proven at {row['ran_sha'][:10]}; its inputs changed since)")
    return problems


INSTALL_HOW = ("the release's Linux build runs them (tools/ops/install_checks.sh in tools/ops/capi_release_build_job.sh), "
               "tools/release_capi.py build-linux writes them (python3 tools/ops/verdict_table.py install --run "
               "<the build's install-checks/>); the brew row: tools/release_capi.py smoke-macos on the Mac "
               "(install_checks.sh brew, then python3 tools/ops/verdict_table.py brew --run <its install-checks/>)")
MLTBX_HOW = ("after the candidate: tools/release_capi.py toolbox dispatches matlab-toolbox.yml on the candidate tag and "
             "writes it from the run's mltbx-result (by hand: gh run download <run id> -n mltbx-result -D <dir> and "
             "python3 tools/ops/verdict_table.py install --unit mltbx --run <dir> --job gh-<run id>; "
             "docs/release/MATLAB.md)")
LINKED_HOW = ("tools/release_capi.py %s runs them on the GPU and writes them (python3 tools/ops/verdict_table.py install "
              "--unit %s --run <the job's install-linked/>)")


def install_gate(repo: Path, sha: str, artifacts: str, brew=None, native=None, linked=(), languages=True) -> list[str]:
    """What is missing, red, stale, of another commit or of other artifacts among the install rows (THE INSTALL ROWS,
    GATE_INSTALL_ROWS) for the release of SHA whose Linux wheels' SHA256SUMS has the sha256 ARTIFACTS: every language of
    check_tiers.FORMS_ADAPTERS needs its row passed at the key its files have at the checkout's HEAD with those
    artifacts, executed at SHA or, executed at another commit, carried by install_carry (AN INSTALL ROW OF ANOTHER
    COMMIT: the checkout is SHA and nothing else the row ran over moved; never the toolbox, brew or the bound row).
    BREW (THE BREW ROW): None leaves it out (build-linux, right after the languages' write: the Mac's row may come
    later); a string (the publish gate) also wants the brew row, of the macOS wheels whose dist/macos/SHA256SUMS has
    that sha256, "" refused as not named. NATIVE (THE MLTBX ROW): None leaves it out (build-linux: the toolbox
    is made later, from the candidate); a string (the publish gate) also wants the toolbox's row, of the native
    archives whose NATIVE-SHA256SUMS has that sha256, "" refused as not named. LINKED (THE LINKED ROWS): the vendors
    whose rows are wanted, of ARTIFACTS (none at build-linux; a gate step its own; the publish gate LINKED_VENDORS).
    LANGUAGES False: the languages' own rows are not asked for (a gate step's question). No ARTIFACTS ("") checks
    nothing and says so."""
    unnamed = []
    if not re.fullmatch(r"[0-9a-f]{64}", artifacts or ""):
        unnamed.append("install: the release's artifacts are not named (the sha256 of its dist/linux/SHA256SUMS): no "
                       f"install row can be checked for {sha[:12]}")
    if native is not None and not re.fullmatch(r"[0-9a-f]{64}", native):
        unnamed.append(f"install {MLTBX}: the release's native archives are not named (the sha256 of its "
                       f"NATIVE-SHA256SUMS): the toolbox row cannot be checked for {sha[:12]}")
    if unnamed:
        return unnamed
    head, rows = read_table(Path(repo) / LATEST, INSTALL_TABLE)
    if head.get("format") != FORMAT or not rows:
        return [f"install: no install table ({LATEST}/{INSTALL_TABLE}): {INSTALL_HOW}"]
    try:
        blobs = tree_blobs(Path(repo), "HEAD")
    except (subprocess.CalledProcessError, OSError) as e:
        return [f"install: the checkout's files could not be read ({e}): no install row can be checked for {sha[:12]}"]
    problems = []
    # (kind, name, the digest its key is made with) of every row of GATE_INSTALL_ROWS this gate wants
    made_of = {BREW: brew, MLTBX: native, **({} if languages else dict.fromkeys(CT.FORMS_ADAPTERS))}
    vendor_of = {n: v for v in linked for n in linked_names(repo, v)}
    made_of.update({n: artifacts if n in vendor_of else None for n in LINKED_ROWS})
    how = {MLTBX: MLTBX_HOW, **{n: LINKED_HOW % (LINKED_VENDORS[v], v) for n, v in vendor_of.items()}}
    wanted = [(BREW_KIND if x == BREW else "install", x, made_of.get(x, artifacts)) for x in GATE_INSTALL_ROWS
              if made_of.get(x, artifacts) is not None]
    if brew is not None and not re.fullmatch(r"[0-9a-f]{64}", brew):
        wanted = [w for w in wanted if w[1] != BREW]
        problems.append(f"install {BREW}: the macOS release's artifacts are not named (the sha256 of its "
                        f"dist/macos/SHA256SUMS): the brew row cannot be checked for {sha[:12]}")
    for kind, x, digest in wanted:
        row = rows.get((kind, x))
        if row is None:
            problems.append(f"install {x}: no verdict in the install table" + (f": {how[x]}" if x in how else ""))
        elif row["verdict"] != "passed":
            problems.append(f"install {x}: {row['verdict']}")
        elif row["key"] != install_key(blobs, x, digest):
            # (its files at HEAD, or the wheels it installed (the toolbox: the native archives it was made of): another
            # build of the same commit is another key)
            problems.append(f"install {x}: stale (its inputs or the wheels it installed are not the release's "
                            f"{digest[:12]})" + (f"; executed at {row['ran_sha'][:10]}" if row["ran_sha"] != sha
                                                 else ""))
        elif row["ran_sha"] != sha:
            # (audit w501a) AN INSTALL ROW OF ANOTHER COMMIT: taken only when nothing else it ran over moved
            why = install_carry(Path(repo), sha, row, x, blobs)
            if why:
                problems.append(f"install {x}: executed at {row['ran_sha'][:10]}, not the release's {sha[:10]}, and "
                                f"not carried: {why}")
    return problems


def sabotage_gate(repo: Path, sha: str) -> list[str]:
    """What is missing, red, stale or of another commit among the deliberate-mistake rows (THE DELIBERATE-MISTAKE ROWS)
    for the freeze of SHA: every language of check_tiers.FORMS_ADAPTERS needs its `sabotage` row passed, executed at SHA
    and at the key its files have now. Empty: the freeze executes the check no more (it runs ONCE per freeze,
    tools/release_capi.py release_sabotage). The key is over the files AS ON DISK (worktree_blobs), as the check itself
    keys its rows (tools/ops/stand_in_sabotage.py): an untracked file of an adapter's tree is in both, so a row the check
    just wrote is never read as stale."""
    _head, rows = read_table(Path(repo) / LATEST, FORMS_TABLE)
    try:
        blobs = worktree_blobs(Path(repo))
    except (subprocess.CalledProcessError, OSError, ValueError) as e:
        return [f"{SABOTAGE_KIND}: the checkout's files could not be read ({e})"]
    problems = []
    for x in CT.FORMS_ADAPTERS:
        row = rows.get((SABOTAGE_KIND, x))
        if row is None:
            problems.append(f"{SABOTAGE_KIND} {x}: no verdict in the forms table")
        elif row["verdict"] != "passed":
            problems.append(f"{SABOTAGE_KIND} {x}: {row['verdict']}")
        elif row["ran_sha"] != sha:
            problems.append(f"{SABOTAGE_KIND} {x}: executed at {row['ran_sha'][:10]}, not {sha[:10]}")
        elif row["key"] != sabotage_key(blobs, x):
            problems.append(f"{SABOTAGE_KIND} {x}: stale (its inputs changed since it was executed)")
    return problems


def release_gate(repo: Path, sha: str, columns=("cpu",), install=False, brew=None,
                 native: str = "", devices: bool = False) -> tuple[bool, list[str]]:
    """(ok, what is missing or failed) of docs/tests/latest/verdicts.tsv for EXACTLY SHA. Its writer checked every
    row's key against SHA; the gate wants every native check of the CPU column at the checkout passed (the Mojo check
    rows), the C program's replay of the conformance cases (`adapter c`, check_tiers.ADAPTERS) passed with every case,
    the nine languages' forms rows passed at their keys in the checkout (forms_gate), every unit's
    `verify cpu/<unit>` passed (never owed) when `cpu` is named, and each other named column's `verify <column>`
    passed and admitted at SHA; INSTALL (the publish gate: the sha256 of the release's dist/linux/SHA256SUMS; True, a
    gate that names no artifacts, is refused): every language's install row too, THE BREW ROW of the macOS wheels
    whose dist/macos/SHA256SUMS has the sha256 BREW (none named: refused) and the toolbox's (THE MLTBX ROW, of the
    native archives whose NATIVE-SHA256SUMS has the sha256 NATIVE; "" is refused), and the linked languages' rows of the
    GPU gates (THE LINKED ROWS) (install_gate, GATE_INSTALL_ROWS).
    There is no per-language end-to-end row. DEVICES (the publish gate): the release checks' rows of the device
    tables too (release_device_gate). The order: the CPU column's native checks, the C program's replay, the forms
    rows, the install rows, verify of each named column, the device tables. No waiver."""
    import native_checks_report as ncr
    head, rows = read_table(Path(repo) / LATEST)
    redo = (f"tools/cpu_central.sh check {sha} release (or main), then tools/cpu_central.sh evidence <id> "
            "(tools/release_capi.py does both)")
    if not head:
        return False, [f"no evidence table ({LATEST}/{TABLE}): {redo}"]
    if head.get("format") != FORMAT:
        return False, [f"{LATEST}/{TABLE} is not an evidence table of {FORMAT} ({head.get('format')}): {redo}"]
    if head.get("sha") != sha:
        return False, [f"the evidence table is of {head.get('sha', '?')[:12]}, not {sha[:12]}: {redo}"]
    problems = []

    def need(kind, name, ok=None, why=""):
        row = rows.get((kind, name))
        if row is None:
            problems.append(f"{kind} {name}: no verdict in the evidence table")
        elif row["verdict"] != "passed":
            problems.append(f"{kind} {name}: {row['verdict']} ({row['detail'] or row['ran_sha'][:10]})")
        elif ok is not None and not ok(row):
            problems.append(f"{kind} {name}: {why} ({row['detail']})")
    for n in sorted(n for n, (_, cols) in ncr.testsuite_paths(Path(repo)).items() if cols[ncr.COLUMNS.index("cpu")]):
        need("native", n)
    # a marked check outside the discovered directories is in no table: it never ran (check_tiers.undiscovered)
    problems += [f"native {p}: a check file no tier plans (never run)" for p in CT.undiscovered(Path(repo))]
    for x in CT.ADAPTERS:
        need("adapter", x, lambda r: re.search(r"\bcases all\b", r["detail"]) is not None,
             "passed without every conformance case replayed")
    # THE FORMS ROWS: every language's forms test passed at the key its files have in the checkout (forms_gate)
    problems += forms_gate(Path(repo), sha)
    if install is not False and install is not None:
        # (an empty digest asks for the rows too, and is refused: never a gate that skips them)
        problems += install_gate(Path(repo), sha, install if isinstance(install, str) else "",
                                 brew=brew if isinstance(brew, str) else "", native=native or "",
                                 linked=tuple(LINKED_VENDORS))
    for c in columns:
        if c == "cpu":
            units = unit_names(repo)
            if not units:
                problems.append("verify cpu: no unit list (tools/ops/capi_units.json)")
            for u in units:
                need("verify", f"cpu/{u}")
            if ("verify", "cpu") in rows:
                need("verify", "cpu", lambda r: r["ran_sha"] == sha, "admitted at another commit")
        else:
            need("verify", c, lambda r: r["ran_sha"] == sha, "admitted at another commit")
    if devices:
        problems += release_device_gate(Path(repo), sha, columns)
        problems += release_fast_gate(Path(repo), sha, columns)
    return not problems, problems


#: the device tables (DEVICE_COLUMN) that stand for each GPU column word of the release (DEVICE_COLUMNS): the NVIDIA
#: words share the NVIDIA machine's sm_ table, AMD's is gfx, Apple's metal
_DEVICE_TABLE_OF = {"cuda": "sm_", "hip": "gfx", "metal": "metal"}


#: THE PUBLISH GATE'S DEVICE PART (Andrew, 2026-12-19: "ship on verify"; first on lane/src-move 451ca7575c for 0.9.1,
#: here as the standing rule). A release is gated on the GPUs by the one cross-vendor verification (admit: every
#: identical lane the same on cpu, cuda, hip, metal) and by the release checks of AGENTS.md "The release checks"
#: on the rented GPU columns, NVIDIA and AMD, from a job run for exactly those checks (a filter of release_ globs:
#: tools/ops/capi_gpu_gate_job.sh CAPI_DEVICE_CHECKS). Apple's column is gated by verify (no metal here). The other
#: native checks of a GPU column are development checks: the CPU tiers and the device jobs of a change run them.
DEVICE_GATE_KINDS = ("sm_", "gfx")
RELEASE_FILTER_PREFIX = "release_"


def release_filter(text: str) -> bool:
    """A job's NC_FILTER names only release checks: a comma list of globs, each starting with RELEASE_FILTER_PREFIX
    (`%` is the submit form of `*`)."""
    globs = [g.strip() for g in (text or "").replace("%", "*").split(",") if g.strip()]
    return bool(globs) and all(g.startswith(RELEASE_FILTER_PREFIX) for g in globs)


def release_gate_checks(repo: Path) -> list[str]:
    """The release checks the publish gate requires on a GPU column: marked gpu and release."""
    import native_checks_report as ncr
    marks = ncr.testsuite_paths(Path(repo))
    return sorted(n for n in ncr.release_only(Path(repo)) if n in marks and marks[n][1][ncr.COLUMNS.index("gpu")])


def release_device_gate(repo: Path, sha: str, columns) -> list[str]:
    """THE RELEASE CHECKS ON THE GPU COLUMNS (2026-12-15; AGENTS.md part 2 "The release checks"): what is missing,
    red or of another commit among the device tables' rows of the release checks (native_checks_report.release_only,
    marked gpu). For each GPU column named in COLUMNS, a device table of its kind (_DEVICE_TABLE_OF) written for EXACTLY
    SHA must hold every such check passed. Lane w507 (Andrew, 2026-12-19): no release check needs a special machine, so
    nothing here asks for one asserted on a two-GPU machine (the requirement and its exception are removed); the
    multi-GPU check left the release tier (its one-GPU part is the core verify's multi-driver check, its two-vendor part
    the one-time test tools/ops/cross_vendor_once.sh). The CPU column's rows of the same checks are release_gate's
    (every native check of the CPU column)."""
    checks = release_gate_checks(Path(repo))
    dest = Path(repo) / LATEST
    wanted = {_DEVICE_TABLE_OF[c] for c in columns if c in _DEVICE_TABLE_OF}
    # THE PUBLISH GATE'S DEVICE PART (DEVICE_GATE_KINDS): the rented GPU columns always; Apple's column is gated by the
    # core verify, and its device table is read only when one was written for exactly this commit (the release tool's
    # own `--metal-devices` run made it: then it must hold every release check passed, like the others)
    kinds = sorted(k for k in wanted if k in DEVICE_GATE_KINDS or any(
        c.startswith(k) and column_build(c)[1] == "identical"
        and read_table(dest, column_table(c))[0].get("sha") == sha for c in device_columns_in(dest)))
    if not checks or not kinds:
        return []
    problems, tables = [], []
    for kind in kinds:
        # (never a fast column: release_fast_gate's)
        found = [c for c in device_columns_in(dest) if c.startswith(kind) and column_build(c)[1] == "identical"]
        mine = []
        for column in found:
            head, rows = read_table(dest, column_table(column))
            if head.get("format") == FORMAT and head.get("sha") == sha:
                mine.append((column, rows))
        if not mine:
            problems.append(f"device {kind}*: no device table of {sha[:12]} ({', '.join(found) or 'none'} in {LATEST}): "
                            "run tools/ops/native_checks_gpu_job.sh on that GPU at the frozen commit, then "
                            "tools/nvidia_central.sh evidence <id>")
        tables += mine
    for column, rows in tables:
        for n in checks:
            row = rows.get(("native", n))
            if row is None:
                problems.append(f"native {n} on {column}: no verdict in {column_table(column)}")
            elif row["verdict"] != "passed":
                problems.append(f"native {n} on {column}: {row['verdict']} ({row['detail'] or row['ran_sha'][:10]})")
    return problems


#: the GPU gate step that runs each fast column (THE FAST COLUMNS), by the library target's vendor prefix
FAST_STEP = {"sm_": "gate-nvidia", "gfx": "gate-amd"}


def release_fast_gate(repo: Path, sha: str, columns, tier=None) -> list[str]:
    """What is missing, red or of another commit among THE FAST COLUMNS (module note) for the GPU columns named in
    COLUMNS: for each target of check_tiers.FAST_TARGETS whose vendor is among them, the table verdicts-<target>_fast.tsv
    written for EXACTLY SHA, every row passed, and its checks standing for every fast file a check can stand for. TIER:
    check_tiers.fast_checks of the checkout when the caller has read it. Apple's fast library has no gate here."""
    kinds = {_DEVICE_TABLE_OF[c] for c in columns if c in _DEVICE_TABLE_OF}
    targets = [t for t in CT.FAST_TARGETS if any(t.startswith(k) and k in kinds for k in FAST_STEP)]
    if not targets:
        return []
    try:
        tier = CT.fast_checks(Path(repo)) if tier is None else tier
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return [f"the fast checks could not be read in the checkout: {e}"]
    problems = []
    for target in targets if tier.covered else ():
        column = target + "_fast"
        step = next(s for k, s in FAST_STEP.items() if target.startswith(k))
        head, rows = read_table(Path(repo) / LATEST, column_table(column))
        if head.get("format") != FORMAT or head.get("sha") != sha:
            problems.append(f"device {column}: no table of {sha[:12]} ({head.get('sha', 'none')[:12]} in {LATEST}): "
                            f"tools/release_capi.py {step} runs the fast checks and writes it")
            continue
        passed = {n for (k, n), row in rows.items() if k == "native" and row["verdict"] == "passed"}
        problems += [f"native {n} on {column}: {row['verdict']} ({row['detail'] or row['ran_sha'][:10]})"
                     for (_k, n), row in sorted(rows.items()) if row["verdict"] != "passed"]
        problems += [f"fast file {f} on {column}: no passed check stands for it ({CT.FAST_LIST})"
                     for f in CT.fast_gaps(tier, passed)]
    return problems


# A FAST TABLE OF ANOTHER COMMIT (audit w501a, 2026-12-18; tools/release_capi.py THE CARRY). A fast column's table is
# written for exactly one commit (release_fast_gate wants its head's sha to be the release's), and its programs are
# compiled at that commit by the release's Linux build (their archive names it), so no program key spans two commits.
# A table of an earlier freeze of the release is made the release commit's table (its head's sha moved, every row kept
# as it ran: ran_sha, key, log; the head names `carried_from`) only when every row passed and NO FILE A FAST CHECK CAN
# READ moved between the two commits: every file but those under FAST_NOT_READ (the documentation, the other languages'
# adapters, the packaging, the workflows, the benchmark results) and, under tools/, every file but FAST_TOOLS (what
# selects, builds, runs and writes the fast checks). The fast library's bytes are not seen here: tools/release_capi.py
# offers a table only under its key, which holds the fast library set the table ran beside, and the GPU it ran on.
FAST_NOT_READ = ("docs/", "bench/", ".github/", "r/", "julia/", "go/", "rust/", "matlab/", "lean/", "python_capi/",
                 "packaging/", "homebrew/", "CHANGELOG.md", "README.md", "AGENTS.md", "CLAUDE.md", "tools/")
FAST_TOOLS = ("tools/ops/check_tiers.py", "tools/ops/native_checks_gpu_job.sh", "tools/ops/native_testsuite.sh",
              "tools/ops/native_checks_report.py", "tools/ops/verdict_table.py", "tools/ops/capi_gpu_gate_job.sh",
              "tools/ops/capi_release_build_job.sh", "tools/ops/capi_build.sh", "tools/ops/capi_split.py",
              "tools/ops/capi_units.json", "tools/ops/box_cores_lib.sh", "tools/ops/check_overlay.py",
              "tools/release_core_columns.py")


def fast_reads(path: str) -> bool:
    """True when a fast check can read PATH (A FAST TABLE OF ANOTHER COMMIT): every file but FAST_NOT_READ's, and of
    tools/ FAST_TOOLS."""
    return path in FAST_TOOLS or not CT._under(path, FAST_NOT_READ)


# THE PROGRAM KEYS (lane w505, 2026-12-18; w501a asked it of w503). The release's Linux build keys each fast program by
# its own inputs (tools/ops/fast_check_sets.py key_fields: `checks`, one key per program of the cover over its source
# closure, generated files, member copy, run-time data, flags, toolchain and compiler environment; and the set's
# machinery: build_inputs, the target, the mode, the form, the cover, the flags, the machine) and writes those fields
# beside the programs (fast_checks_build.sh: <target>/logs/set-key.json). ONE KEY DEFINITION: the same fields decide
# whether the box compiles a set again and, here, whether a fast table of another commit stands. When both commits'
# fields are given, a source change elsewhere under src/ or tests/ no longer refuses the table: only a moved program key
# or a moved set field does (named per program), and of the files a commit holds only FAST_TOOLS (what selects, builds,
# runs and writes the fast checks, which no program key holds) are still compared by git.
FAST_SET_FIELDS = ("schema", "target", "mode", "form", "names", "args", "build_inputs", "machine")


def fast_programs_moved(then: dict, now: dict, names=()) -> list[str]:
    """What differs between two fast program sets' key fields (THE PROGRAM KEYS): each set field that moved, and each
    program (of NOW's cover, and NAMES: the table's rows) whose key moved or is not keyed in both. [] when every program
    the table holds and the set's machinery are the same."""
    if not isinstance(then, dict) or not isinstance(now, dict) or not then.get("checks") or not now.get("checks"):
        return ["no program keys of both commits"]
    moved = [f"the set's {f}" for f in FAST_SET_FIELDS if then.get(f) != now.get(f)]
    for n in sorted(set(now["checks"]) | set(names)):
        if then["checks"].get(n) is None or then["checks"].get(n) != now["checks"].get(n):
            moved.append(f"the program {n}")
    return moved


def carry_fast_table(repo: Path, sha: str, column: str, ran: str, programs=None) -> str:
    """A FAST TABLE OF ANOTHER COMMIT: the table of COLUMN (a fast column) in REPO's evidence table, written for RAN,
    rewritten for SHA when every row passed and no file a fast check reads moved from RAN to SHA (git: both commits'
    files); "" when it is (or already was) SHA's table, else why not (nothing is written). PROGRAMS: (the program key
    fields of RAN, those of SHA) (THE PROGRAM KEYS): then the sources are judged per program by those keys, and git
    compares only FAST_TOOLS."""
    if not column.endswith("_fast"):
        return f"{column} is not a fast column"
    dest = Path(repo) / LATEST
    head, rows = read_table(dest, column_table(column))
    if head.get("format") != FORMAT or not rows:
        return f"no table of {column} ({LATEST}/{column_table(column)})"
    if head.get("sha") == sha:
        return ""
    if not ran or head.get("sha") != ran:
        return f"the table is of {head.get('sha', '?')[:12]}, not the carried run's {ran[:12] or '?'}"
    red = [n for (_k, n), row in sorted(rows.items()) if row["verdict"] != "passed"]
    if red:
        return f"{len(red)} rows are not passed ({', '.join(red[:3])})"
    try:
        then, now = tree_blobs(Path(repo), ran), tree_blobs(Path(repo), sha)
    except (subprocess.CalledProcessError, OSError) as e:
        return f"the two commits' files cannot be read ({str(e)[:80]})"
    if not then or not now:
        return "a commit holds no files"
    if programs is not None:
        progs = fast_programs_moved(programs[0], programs[1], [n for (k, n) in rows if k == "native"])
        if progs:
            return f"{len(progs)} program keys moved since {ran[:12]} ({', '.join(progs[:3])})"
        moved = sorted(p for p in set(then) | set(now) if p in FAST_TOOLS and then.get(p) != now.get(p))
    else:
        moved = sorted(p for p in set(then) | set(now) if fast_reads(p) and then.get(p) != now.get(p))
    if moved:
        return f"{len(moved)} files a fast check reads moved since {ran[:12]} ({', '.join(moved[:3])})"
    words = {k: v for k, v in head.items() if k not in ("format", "sha", "carried_from")}
    write_table(dest, rows, column_table(column), sha=sha, **words, carried_from=ran)
    return ""


def carry_device_table(repo: Path, sha: str, column: str, ran: str) -> str:
    """A DEVICE TABLE OF ANOTHER COMMIT (lane w506, 2026-12-19; the rule of A FAST TABLE OF ANOTHER COMMIT for an
    `identical` device column): the table of COLUMN in REPO's evidence table, written for RAN, rewritten for SHA when
    every row passed and no file a device check can read moved from RAN to SHA (git, both commits' files: fast_reads,
    the same machinery selects, builds, runs and writes these checks); "" when it is (or already was) SHA's table,
    else why not (nothing is written). The libraries' bytes are not seen here: tools/release_tool/evidence.py offers a
    table only under its key, which holds the library set the table ran beside, and the GPU it ran on. A check
    program or a source that moved: refused, and the gate's job runs the checks (each row carried by its own key
    there)."""
    if column.endswith("_fast"):
        return f"{column} is a fast column (carry_fast_table)"
    dest = Path(repo) / LATEST
    head, rows = read_table(dest, column_table(column))
    if head.get("format") != FORMAT or not rows:
        return f"no table of {column} ({LATEST}/{column_table(column)})"
    if head.get("sha") == sha:
        return ""
    if not ran or head.get("sha") != ran:
        return f"the table is of {head.get('sha', '?')[:12]}, not the carried run's {ran[:12] or '?'}"
    red = [n for (_k, n), row in sorted(rows.items()) if row["verdict"] != "passed"]
    if red:
        return f"{len(red)} rows are not passed ({', '.join(red[:3])})"
    try:
        then, now = tree_blobs(Path(repo), ran), tree_blobs(Path(repo), sha)
    except (subprocess.CalledProcessError, OSError) as e:
        return f"the two commits' files cannot be read ({str(e)[:80]})"
    if not then or not now:
        return "a commit holds no files"
    moved = sorted(p for p in set(then) | set(now) if fast_reads(p) and then.get(p) != now.get(p))
    if moved:
        return f"{len(moved)} files a device check reads moved since {ran[:12]} ({', '.join(moved[:3])})"
    words = {k: v for k, v in head.items() if k not in ("format", "sha", "carried_from")}
    write_table(dest, rows, column_table(column), sha=sha, **words, carried_from=ran)
    return ""


def cmd_gate(a) -> int:
    columns = tuple(c for c in a.columns.split(",") if c)
    install = a.install
    if a.install and a.install_artifacts:
        # the release's dist/linux/SHA256SUMS: its sha256 is the artifacts every install row must be of
        install = hashlib.sha256(Path(a.install_artifacts).read_bytes()).hexdigest()
    # THE BREW ROW: the release's dist/macos/SHA256SUMS (with --install; none: the brew row is refused as not named)
    brew = hashlib.sha256(Path(a.brew_artifacts).read_bytes()).hexdigest() if a.brew_artifacts else ""
    native = ""
    if a.install and a.install_native:
        # the release's NATIVE-SHA256SUMS: its sha256 is the archives the toolbox row must be made of (THE MLTBX ROW)
        native = hashlib.sha256(Path(a.install_native).read_bytes()).hexdigest()
    ok, problems = release_gate(Path(a.repo).resolve(), a.sha, columns, install=install, brew=brew, native=native,
                                devices=a.devices)
    for line in problems:
        print(f"GATE {line}")
    print(f"verdict_table gate: {a.sha[:12]} {'PASSED' if ok else 'REFUSED (%d)' % len(problems)}: native checks, the "
          f"C program's replay, the {len(CT.FORMS_ADAPTERS)} languages' forms"
          + (" and installs" if a.install else "") + f", verify {','.join(columns)}"
          + (", the device tables' release checks" if a.devices else ""))
    return 0 if ok else 1


def side_by_side(calls: list) -> list:
    """[call() for call in CALLS], each in a forked process of its own (native_testsuite_cache.fork_map: the answers come
    back in order, an exception is raised here). For the stagings of the library: each copies the tree, walks it and
    folds its keys mostly on one core (round r51: 19 s and 20 s, one after the other, of a 32-core box), and only the
    parse inside it uses the others."""
    import check_sources
    import native_testsuite_cache as ntc
    return ntc.fork_map(lambda call: call(), calls, min(len(calls), check_sources.planner_workers()))


def cmd_device_keys(a, repo: Path, names: list[str]) -> int:
    """`keys --column <device column>` (THE DEVICE COLUMNS): the native rows only, keyed with the device library's and
    the CPU library's build keys (device_library_keys), the GPU model and the driver; the header names the column, the
    GPU model, the driver and the job's filter. The two or three library stagings run side by side (side_by_side)."""
    # NO KEY FOR AN UNKNOWN DEVICE (audit w100a-gpu-evidence): a probe that named no GPU model or driver (`unknown`)
    # would key two different devices alike, and a pass on one would be carried onto the other: refused, so the job
    # runs every planned check and updates no table
    if "unknown" in (gpu_word(a.gpu), gpu_word(a.driver)):
        print(f"verdict_table keys: REFUSED: the device is not known (GPU model {gpu_word(a.gpu)}, driver "
              f"{gpu_word(a.driver)}): no key without both")
        return 2
    import capi_split
    import check_overlay
    import tempfile
    m = capi_split.load_map()

    def build_keys(library):
        try:
            return CT.library_facts(m, *library)[0], ""
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return None, str(exc)
    # (a fast column's own library is the target's fast one, the target's identical one may stand beside it; the CPU
    # library beside it is identical in every mode)
    target, mode = column_build(a.column)
    wanted = [(target, mode), ("host", "identical")] + ([(target, "identical")] if mode == "fast" else [])
    got = side_by_side([lambda library=library: build_keys(library) for library in wanted])
    for library, (_keys, why) in zip(wanted, got):
        if why:
            print(f"verdict_table keys: WARNING: no {library[0]} {library[1]} library build keys ({why}): every linked "
                  "and unit-front check of the column has no key and runs")
    device, host = got[0][0], got[1][0]
    identical = got[2][0] if mode == "fast" else None
    if mode == "fast" and not identical:
        device = None   # (said above: a key without a library the check can open would carry a pass over its change)
    library, units = device_library_keys(device, host, identical)
    specs: dict = {}
    with tempfile.TemporaryDirectory(prefix="verdict_check_tree_") as tmp:
        tree = check_overlay.stage_tree(Path(tmp) / "tree")
        rows = compute_device_keys(repo, a.column, a.gpu, names, a.flags.split(), a.timeout, library, units,
                                   check_tree=tree, driver=a.driver, specs=specs)
    write_keys(Path(a.out), a.sha, a.tier, rows, specs=specs, column=a.column, gpu=gpu_word(a.gpu),
               driver=gpu_word(a.driver), filter=a.filter or "*")
    # CARRIED BY WHAT IT OPENED, as cmd_keys: the libraries' own keys beside the rows'
    libraries_file(a.out).unlink(missing_ok=True)
    opened = device_libraries(device, host, identical)
    if opened:
        libraries_file(a.out).write_text(json.dumps(opened, sort_keys=True, indent=1) + "\n")
    falls = [r for r in rows if r[3].startswith("tree-hash fallback")]
    print(f"verdict_table keys at {a.sha[:10]} on {a.column} ({gpu_word(a.gpu)}, driver {gpu_word(a.driver)}): "
          f"{len(rows)} native rows, "
          f"{sum(r[2] == NO_KEY for r in rows)} without a key; library keys "
          f"{'device and CPU' if library else 'NONE (linked and unit-front checks run)'}; tree-hash fallbacks: "
          f"{len(falls)}")
    for r in falls:
        print(f"  FALLBACK {r[0]} {r[1]}: {r[3]}")
    return 0


def cmd_keys(a) -> int:
    repo = Path(a.repo).resolve()
    names = [ln.strip() for ln in Path(a.names).read_text().splitlines() if ln.strip()] \
        if a.names and Path(a.names).is_file() else []
    if a.column != "cpu":
        if not DEVICE_COLUMN.fullmatch(a.column):
            print(f"verdict_table keys: {a.column} is no device column (sm_NN, gfxNNN, metal; _fast after it)")
            return 2
        return cmd_device_keys(a, repo, names)
    adapters = CT.ADAPTERS if a.adapters == "all" else tuple(x for x in a.adapters.split(",") if x)
    # the library build keys (library_build_key) and the check tree the unit-front checks compile against, staged once
    # here (seconds: tools/ops/check_overlay.py stage_tree), so their verdicts hold their programs' sources (lane
    # w53-core-reach); the build keys' staging also gives the closures THE SEAM REACH reads (check_tiers.unit_reach)
    import capi_split
    import check_overlay
    import tempfile
    m = capi_split.load_map()

    def library():
        seams: dict = {}
        try:
            build, closures = CT.library_facts(m, "host", "identical", seams_out=seams)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return None, None, {}, str(exc)
        return build, closures, seams, ""
    # (the verify keys' staging and the build keys' side by side: they share nothing but the checkout they read)
    facts, (build, closures, seams, why) = side_by_side([lambda: CT.unit_facts(repo, "host", "identical"), library])
    units = {u: v["key"] for u, v in facts.items()}
    if a.unit_keys_out:
        Path(a.unit_keys_out).write_text(json.dumps(units, sort_keys=True, indent=1))
    if why:
        print(f"verdict_table keys: WARNING: no library build keys ({why}): the library key is the verify keys', and "
              "every unit reaches every unit")
    reach = CT.unit_reach(m, units, closures, {u: v.get("reaches") or [] for u, v in facts.items()})
    if a.unit_reach_out:
        Path(a.unit_reach_out).write_text(json.dumps(reach, sort_keys=True, indent=1))
    # THE UNITS' SHAPES of the same walk (tools/ops/compile_sched.py THE CARRIED MEASUREMENT AND THE UNIT'S SHAPE): which
    # carried compile measurements are of the units as they are cut now. In no key; none written without the closures
    shapes_out = getattr(a, "unit_shapes_out", "")
    if shapes_out:
        Path(shapes_out).unlink(missing_ok=True)
        if closures is not None:
            import compile_sched
            Path(shapes_out).write_text(json.dumps(compile_sched.unit_shapes(m, closures, CT.seam_callees(m)),
                                                   sort_keys=True, indent=1))
    # ONE STAGING OF THE LIBRARY PER JOB (tools/ops/check_tiers.py LIB_FACTS): the build keys and seams of this walk for
    # `check_tiers.py lib --lib-facts`; none written without build keys (lib then stages and walks itself)
    lib_facts_out = getattr(a, "lib_facts_out", "")
    if lib_facts_out:
        Path(lib_facts_out).unlink(missing_ok=True)
        if build:
            try:
                # (lane w679: with the verify keys of the same staging, from which `lib` writes the key record of
                # the directory it assembles: no second staging and walk there)
                CT.write_lib_facts(lib_facts_out, "host", "identical", build, seams, repo, verify=facts)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:   # lib stages itself; the keys stand
                Path(lib_facts_out).unlink(missing_ok=True)
                print(f"verdict_table keys: WARNING: no library facts written ({exc}): `lib` stages and walks itself")
    with tempfile.TemporaryDirectory(prefix="verdict_check_tree_") as tmp:
        tree = check_overlay.stage_tree(Path(tmp) / "tree")
        specs: dict = {}
        rows = compute_keys(repo, a.sha, names, a.flags.split(), a.timeout, adapters, units, build=build,
                            check_tree=tree, reach=reach, tier=a.tier, specs=specs,
                            product={u: v["product_key"] for u, v in facts.items()})
    write_keys(Path(a.out), a.sha, a.tier, rows, specs=specs)
    # CARRIED BY WHAT IT OPENED: the libraries' own keys beside the rows'; without build keys none, so none is carried so
    libraries_file(a.out).unlink(missing_ok=True)
    if build:
        libraries_file(a.out).write_text(json.dumps(build, sort_keys=True, indent=1) + "\n")
    falls = [r for r in rows if r[3].startswith("tree-hash fallback")]
    smoke = next((r[3] for r in rows if (r[0], r[1]) == SMOKE), "")
    print(f"verdict_table keys at {a.sha[:10]}: {len(rows)} rows ({sum(r[0] == 'native' for r in rows)} native, "
          f"{sum(r[2] == NO_KEY for r in rows)} without a key), {len(units)} units "
          f"({sum(bool(v) for v in reach.values())} reaching others, "
          f"{sum(len(v) for v in reach.values())} reach edges"
          f"{'' if closures is not None else ', by no closure: every unit reaches every unit'}); "
          f"tree-hash fallbacks: {len(falls)}; verify: "
          + (f"the per-unit rows of {len(units)} units (the release)" if a.tier == "release"
             else f"the verify smoke ({smoke or 'no key'})"))
    for r in falls:
        print(f"  FALLBACK {r[0]} {r[1]}: {r[3]}")
    return 0


# ======================================================================================================================
# THE RELEASE RECORD (lane w520-c1, 2026-12-20: C2 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md; was
# tools/release_evidence_set.py, a second writer of the same kind of record into its own home, bench/results/
# release_evidence/; AGENTS.md part 2 "Evidence is stored once ... ONE HOME"). This table's tool writes it, into
# the one home: docs/tests/latest/release/ (EVIDENCE_DIR), kept by every other write of this tool (clear_cpu).
# The note of the module it was:
#
# THE RELEASE EVIDENCE SET: one committed copy, overwritten by every release (Andrew 2026-11-06).
#
# The verdict-bearing records of a release are kept as evidence in git, as ONE set at ONE fixed path, EVIDENCE_DIR.
# Each release's `record` step (tools/release_capi.py step_record, publication.py record_and_tag) deletes the previous
# set and writes its own, then commits it; the release tag v<version> points at that commit, so an older release's
# evidence is `git show v<version>:docs/tests/latest/release/manifest.json` (0.9.1 and earlier:
# `git show v<version>:bench/results/release_evidence/manifest.json`, FORMER_DIR) or any file of the set.
# No dated directory per release: the dated records releases up to 0.8.65 wrote under
# bench/results/release_verification/ stay in git history, and provenance_history() reads them through git.
#
# WHAT GOES IN (lane verify-in-core, sub-lane R3, 2026-12-08; Andrew: "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ...
# DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old Python-only code is not used", "Verify once, before the
# release"): the CORE RECORDS of the release's one verification and nothing of the old gates:
#
#   core-verify/<column>.json.gz   each column's core verify evidence document (format
#                                  mojolearn.core-verify-evidence.v1: tools/ops/core_verify_column.sh's core-verify.json;
#                                  the CPU column's from the release build's core-verify/cpu/), gzipped
#                                  byte for byte; its manifest row keeps the sha256 of the original bytes, the one the
#                                  admission recorded. Columns: cpu, metal, cuda, hip (one per vendor).
#   core-verify/<column>.record.json.gz   (optional; lane changed-only) the column's record (tools/release_changed.py
#                                  pack: its passed units' documents and its keys when they were bound to the bytes that
#                                  ran): the next release's column takes a unit unchanged against it
#   core-verify/admit.json         the admission (tools/ops/core_verify_admit.py, mojolearn.core-verify-admit.v1)
#   core-verify/ledger.json        the ledger over those records (tools/release_core_columns.py ledger)
#   core-verify/references.json    a summary of the references the frozen source compiled into every library
#                                  (core/verify_references.json: its lanes, how they were recorded, its sha256)
#   core-verify/admitted.json      an admitted record handed in as Context.identity_admitted, when there is one (optional;
#                                  the old graph's identity-admit, its one writer, is gone)
#   steps.json                     every step of this release and its recorded result
#   audit.json, SHA256SUMS         tools/ops/capi_wheel.py audit and the candidate's wheel sums (optional)
#   publish/published-check.json   tools/ops/capi_wheel.py published's report, when it is here (optional)
#   release-provenance.json, file-admission-<platform>.json   staged by the record step that writes them (optional)
#
# REMOVED (sub-lane R3, 2026-12-08; recoverable at this lane's parent of the change): the old gates' items
# (gates/<vendor>/runtime-report.json, gate-smoke.json, check-units.json, shardcheck.json, measuresmoke.json,
# autograd-smoke.json, adapter-smoke.json, job-status.json, box-facts.json, gates/apple/*, gates/cpu/checks.json), the
# old identity table's items (identity/at-freeze.json, table-summary.json, <vendor>/apple/cpu-identity-wheels.json),
# the old package's records (binding-identities.json, ptx-proof/*, self-test-*, light-smoke-*), the old rehearsal and
# compile summaries (checks/rehearsal.json, compile/*), the TestPyPI rehearsal, the finish line, soft-failures.json and
# the published check of the old package's checker (bindings/pypi/release_published_install.py). The core verify is the
# release's one verification; every one of those was a record of the old package.
#
# FAIL CLOSED: a missing required item fails with the item's name; the core records must still pass the ledger now
# (release_core_columns.ledger over the very files: every column complete, of this version, identical, exit 0; the
# admission ADMITTED with each column's bytes); a copied report that names another version or source commit is stale
# and fails; a file over FILE_CAP or a set over TOTAL_CAP fails; nothing is taken from the previous set. SCRUBBED:
# tokens, signed URLs, IP addresses and e-mail addresses are redacted from text items; in a VERBATIM item (one another
# record names by sha256: the column documents and the admission) a hit fails instead.
#
# Serial by nature: a handful of small documents read and written once (no independent units worth a pool).
#
# Tests: tools/test_release_evidence_set.py (no network, no box).

import dataclasses
import datetime as dt
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform as _platform
import re
import shutil
import subprocess
import sys

RELEASE_ROOT = Path(__file__).resolve().parents[2]


def _cc():
    """tools/release_core_columns.py (the columns and the ledger over the core records), imported at first use so that
    the evidence table's other commands do not load the release's modules."""
    if str(RELEASE_ROOT / "tools") not in sys.path:
        sys.path.insert(0, str(RELEASE_ROOT / "tools"))
    import release_core_columns as CC  # noqa: E402
    return CC


#: THE fixed directory (relative to the repository root); each release replaces its whole content
EVIDENCE_DIR = "docs/tests/latest/release"
#: the dated per-release records written up to 0.8.65; removed from the tree 2026-11-06, read through git only
LEGACY_DIR = "bench/results/release_verification"
#: where the three that documents still point at lived from 2026-11-25 (lane verify-home) until 2026-12-13 (lane
#: w61-evidence-latest removed them from the tree); read through git only, like LEGACY_DIR
MOVED_DIR = "verification/records/release_verification"
#: (audit w520-c1a) the set's home until lane w520-c1 (releases 0.8.66 to 0.9.1 overwrote it there); the 0.9.1 set was
#: moved whole to EVIDENCE_DIR, and earlier sets are read from this path through git (provenance_history)
FORMER_DIR = "bench/results/release_evidence"
SCHEMA = "mojolearn.release-evidence.v2"
#: the release tag the record step puts on the commit holding the set
TAG_FORMAT = "v{version}"
#: Size caps, worked out again for the verify as it is (audit w1114a). The 0.9.1 set: 3,730 tests a column, its document
#: 217 kB and its record 261 kB gzipped, so 58 and 70 bytes a test, half of it the digest, which does not compress. For the
#: 16,737 tests of this tree, a column: the document 1.0 MB, the record 1.4 MB (with each test's key, packed:
#: tools/release_changed.py A RECORD FILE SAYS EACH TEST'S NAME ONCE), the times table 1.0 MB (about 60 bytes of text a
#: test). So no file is over 2 MiB, and five columns with the keys bundle and the ledger are about 17 MB: a cap of 6 MiB,
#: set when a column held 3,000 tests, refused any set of this verify, records or not. A file or a set over these is
#: something else that belongs in R2.
FILE_CAP = 2 * 1024 * 1024
TOTAL_CAP = 24 * 1024 * 1024
#: the columns in the order the set lists them (tools/ops/core_verify_admit.py's words)


class EvidenceError(RuntimeError):
    """The evidence set cannot be written (a missing required item, a cap, a secret in a verbatim item)."""


# ------------------------------------------------------------------------------------------- the context
@dataclasses.dataclass
class Context:
    """Everything the collector reads, from the release driver (tools/release_tool/publication.py
    Publication.evidence_context, run by tools/release_capi.py). Nothing is run."""
    version: str
    commit: str                       # the frozen source commit
    tooling_commit: str
    date: str                         # the CHANGELOG publication date (or the record's day)
    rel: Path                         # the release evidence directory of this freeze
    columns: dict = dataclasses.field(default_factory=dict)    # column (admit word or release.py name) -> evidence
    # lane changed-only: column -> its record file (tools/release_changed.py pack), what the next release reuses from
    records: dict = dataclasses.field(default_factory=dict)
    admit: Path = None                # the admission document (core_verify_admit.py --out)
    ledger: Path = None               # the ledger rows written over those records (ledger.json)
    references: Path = None           # the frozen source's core/verify_references.json (a file)
    references_ref: str = ""          # where it is committed (commit:path)
    identity_admitted: dict = None    # an admitted record (optional; no caller hands one in since the old graph went)
    staged: Path = None               # record files a record step wrote for this release (optional)
    publish: str = "pypi"
    published: list = dataclasses.field(default_factory=list)   # what was published (platforms or packages)
    wheels: dict = dataclasses.field(default_factory=dict)      # label -> wheel Path (the bytes the columns verified)
    steps: dict = dataclasses.field(default_factory=dict)       # step -> recorded {done/status, at, result/line, ...}
    audit: Path = None                # tools/ops/capi_wheel.py audit --json
    sums: Path = None                 # the candidate's SHA256SUMS
    # audit changed-only (2026-12-10): the candidate's keys bundle (release_core_columns.KEYS_BUNDLE), kept whole so its
    # sha256 (the manifest row's) is in the set: the gates took no keys whose bytes were not this file's
    keys_bundle: Path = None
    published_check: Path = None      # tools/ops/capi_wheel.py published's published-report.json
    logs: list = dataclasses.field(default_factory=list)        # log files or directories, referenced not copied
    box_tags: list = dataclasses.field(default_factory=list)
    tools: dict = dataclasses.field(default_factory=dict)


def column_word(column):
    """The admit word of COLUMN (an admit word or a release.py name). A CPU column of release_targets.CPU_COLUMNS is
    its own word (audit w525a: the Arm column, cpu-arm64-macos, is a column of the release's evidence set, kept and
    required like every column, but run by the release step cpu-runners, never by a door of
    tools/release_core_columns.py, whose word() knows the reference CPU column and one per vendor and whose bytes are in
    every column's carry key); every other word as release_core_columns.word says."""
    return column if release_targets.is_cpu_column(column) else _cc().word(column)


def column_paths(ctx):
    """{admit word: Path or None} of ctx.columns, in the release's column order (release_targets.release_columns: the
    CPU columns, x86-64 Linux then Arm macOS, then one per vendor)."""
    given = {column_word(c): (Path(p) if p else None) for c, p in (ctx.columns or {}).items()}
    return {w: given[w] for w in DEVICE_COLUMNS if w in given}


# ------------------------------------------------------------------------------------------- THE ITEM TABLE
#: (dest in the set, producer step, when it is required, source).
#: dest may hold {column} (each column of ctx.columns) or {platform} (each of ctx.published).
#: when:  always    every release
#:        optional  kept when present, listed as absent otherwise
#: source: column:{column}  the column's evidence document (gzipped into the set, byte for byte)
#:         ctx:<field>      the file the context names (admit, ledger, audit, sums, published_check)
#:         staged:<name>    written by the record step itself
#:         derived:<name>   computed here from the context (see DERIVED)
ITEMS = (
    ("core-verify/{column}.json.gz", "verify-{column}", "always", "column:{column}"),
    # lane changed-only (2026-12-10): each column's record (its passed units' documents, its keys when they were bound
    # to the bytes that ran): the next release's columns take a unit unchanged against it (tools/release_changed.py
    # prior_records reads it here, at TREE_RECORDS). Optional: a column without one only makes the next release record
    # every unit of that column
    ("core-verify/{column}.record.json.gz", "verify-{column}", "optional", "record:{column}"),
    # lane w644 (Andrew, 2026-12-23: "time verify runs"): each column's per-test wall times (tools/ops/verify_times.py:
    # test, unit, seconds, verdict, slowest first), from the column's own document, written by this step beside it.
    # Optional only because it is derived from the column's document: no document is already a missing required item
    ("core-verify/{column}.times.tsv", "verify-{column}", "optional", "times:{column}"),
    ("core-verify/admit.json", "admit", "always", "ctx:admit"),
    ("core-verify/ledger.json", "admit", "always", "ctx:ledger"),
    ("core-verify/references.json", "freeze", "always", "derived:references"),
    ("core-verify/admitted.json", "admit", "optional", "derived:admitted"),
    ("steps.json", "record", "always", "derived:steps"),
    ("audit.json", "audit", "optional", "ctx:audit"),
    ("SHA256SUMS", "candidate", "optional", "ctx:sums"),
    # audit changed-only: the candidate's keys bundle (no wheel, no SHA256SUMS line): its own sha256 is the manifest
    # row's, the one tools/release_capi.py gave the gates (CORE_KEYS_SHA256). Optional: no bundle, every unit recorded
    ("core-verify/unit-keys.json", "candidate", "optional", "ctx:keys_bundle"),
    ("publish/published-check.json", "published", "optional", "ctx:published_check"),
    ("release-provenance.json", "record", "optional", "staged:release-provenance.json"),
    ("file-admission-{platform}.json", "publish-{platform}", "optional", "staged:file-admission-{platform}.json"),
)
#: Items another record names by sha256: a secret in one fails the set, it is never edited
VERBATIM_PREFIXES = (("core-verify/admit.json",) + tuple("core-verify/%s." % c for c in DEVICE_COLUMNS)
                     + ("file-admission-", "release-provenance.json"))


def expand(ctx):
    """[(dest, producer, required, source, against)] of ITEMS for this release."""
    rows = []
    for dest, producer, when, source in ITEMS:
        if source.startswith("staged:") and not ctx.staged:
            continue   # this release's record step stages nothing (tools/release_capi.py)
        if "{column}" in dest:
            keys = [("column", c) for c in column_paths(ctx)]
        elif "{platform}" in dest:
            keys = [("platform", p) for p in ctx.published]
        else:
            keys = [(None, None)]
        for key, value in keys:
            fmt = {key: value} if key else {}
            d, p, s = dest.format(**fmt), producer.format(**fmt), source.format(**fmt)
            rows.append((d, p, when == "always", s, sorted(ctx.wheels)))
    return rows


# ------------------------------------------------------------------------------------------- scrubbing
#: (kind, pattern, group to redact or 0 for the whole match)
SECRET_PATTERNS = (
    ("token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"), 0),
    ("token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"), 0),
    ("token", re.compile(r"\bpypi-[A-Za-z0-9_-]{30,}"), 0),
    ("token", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), 0),
    ("token", re.compile(r"\brpa_[A-Za-z0-9]{20,}"), 0),
    ("token", re.compile(r"\bdop_v1_[A-Fa-f0-9]{40,}"), 0),
    ("token", re.compile(r"\bhf_[A-Za-z0-9]{30,}"), 0),
    ("token", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"), 0),
    ("token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"), 0),
    ("token", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), 0),
    ("token", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"), 0),
    ("token", re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._~+/=-]{16,})"), 1),
    ("token", re.compile(r"(?i)\b[a-z_]*(?:token|secret|password|passwd|api[_-]?key|access[_-]?key)\\?[\"']?"
                         r"\s*[:=]\s*\\?[\"']?(?!\[REDACTED)([^\"'\\\s,}\]]{8,})"), 1),
    ("signed-url", re.compile(r"(?i)\bhttps?://[^\s\"'<>]+?(\?[^\s\"'<>]*?\b(?:x-amz-signature|x-amz-credential|"
                              r"x-amz-security-token|signature|sig|token|access_token|expires|se|sv|sp)=[^\s\"'<>]*)"), 1),
    ("email", re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"), 0),
    ("ip", re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
                      r"(?!\.?\d)(?!\.[A-Za-z])"), 0),
    ("ip", re.compile(r"(?i)(?<![\w:])(?:[0-9a-f]{1,4}:){7}[0-9a-f]{1,4}(?![\w:])"), 0),
)
#: addresses that name no machine of ours: loopback and the unspecified address
HARMLESS_IP = re.compile(r"^(?:127\.\d+\.\d+\.\d+|0\.0\.0\.0)$")
#: role addresses that name no person (commit trailers that older records embed)
HARMLESS_EMAIL = frozenset({"noreply@anthropic.com", "noreply@github.com"})


def scrub_text(text):
    """(text with every secret redacted, [kinds found])."""
    found = []
    for kind, pattern, group in SECRET_PATTERNS:
        def repl(m, kind=kind, group=group):
            if kind == "ip" and HARMLESS_IP.match(m.group(0)):
                return m.group(0)
            if kind == "email" and m.group(0).lower() in HARMLESS_EMAIL:
                return m.group(0)
            found.append(kind)
            if group:
                start, end = m.span(group)
                return m.string[m.start():start] + "[REDACTED:%s]" % kind + m.string[end:m.end()]
            return "[REDACTED:%s]" % kind
        text = pattern.sub(repl, text)
    return text, found


def scan_bytes(name, data):
    """[kinds] of the secrets in DATA (a .gz is scanned decompressed)."""
    if name.endswith(".gz"):
        try:
            data = gzip.decompress(data)
        except (OSError, EOFError):
            return ["unreadable-gzip"]
    return scrub_text(data.decode("utf-8", errors="replace"))[1]


# ------------------------------------------------------------------------------------------- reading
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return None


def home_label(path):
    """PATH with the home directory written as ~ (no user name in committed evidence)."""
    text = str(path)
    home = os.path.expanduser("~")
    return "~" + text[len(home):] if home and home != "~" and text.startswith(home) else text


def tree_digest(path):
    """(sha256 over the sorted (relative name, sha256) of every file under PATH, file count, bytes)."""
    h, count, size = hashlib.sha256(), 0, 0
    for f in sorted(p for p in Path(path).rglob("*") if p.is_file() and not p.is_symlink()):
        h.update(("%s\0%s\n" % (f.relative_to(path).as_posix(), sha256_file(f))).encode())
        count += 1
        size += f.stat().st_size
    return h.hexdigest(), count, size


# ------------------------------------------------------------------------------------------- the core records
def core_problems(ctx):
    """[why] the core records of CTX do not pass the ledger now (release_core_columns.ledger over the very files the
    set takes: every column's document and the admission), or []. The set records a release whose one verification
    passed, never another."""
    cols = column_paths(ctx)
    if not cols:
        return ["no core verify column is given: the set records the core verify of every column"]
    if "cpu" not in cols:
        return ["the CPU column is required: every GPU column is checked against it"]
    rows = _cc().ledger(ctx.version, {w: p for w, p in cols.items()}, ctx.admit, required=tuple(cols))
    ok, reasons = _cc().ready(rows)
    return [] if ok else ["the core records do not pass the ledger: " + r for r in reasons]


# ------------------------------------------------------------------------------------------- derived items
def step_done(rec):
    """A recorded step that finished: {status: done} (tools/release_capi.py), or {done: True} in a state file of the
    old graph."""
    return isinstance(rec, dict) and (rec.get("done") is True or rec.get("status") == "done")


def derived_steps(ctx):
    rows = {}
    for step, rec in sorted((ctx.steps or {}).items()):
        if not step_done(rec) or rec.get("commit") not in (None, ctx.commit):
            continue
        rows[step] = {k: rec.get(k) for k in ("at", "seconds", "result", "line", "tooling_commit", "platforms",
                                               "job", "tag") if k in rec}
    if not rows:
        return None
    return dict(schema="mojolearn.release-steps.v1", version=ctx.version, source_commit=ctx.commit, steps=rows)


def derived_admitted(ctx):
    doc = ctx.identity_admitted
    if not isinstance(doc, dict) or doc.get("source_commit") not in (None, ctx.commit):
        return None
    keep = ("source_commit", "commit", "recorded", "table_sha256", "at", "admission", "ledger")
    out = {k: doc.get(k) for k in keep if k in doc}
    out["columns"] = {c: {k: (r or {}).get(k) for k in ("label", "rc", "admissible", "where")}
                      for c, r in sorted((doc.get("columns") or {}).items())}
    if isinstance(out.get("admission"), dict) and out["admission"].get("path"):
        out["admission"] = dict(out["admission"], path=home_label(out["admission"]["path"]))
    return dict(schema="mojolearn.release-core-admitted.v1", version=ctx.version, **out)


def derived_references(ctx):
    """The references the frozen source compiled into every library (core/verify_references.json): how many lanes,
    how they were recorded, the file's sha256 and where it is committed. The file itself is referenced, not copied."""
    if not ctx.references or not Path(ctx.references).is_file():
        return None
    doc = read_json(ctx.references)
    if not isinstance(doc, dict) or not isinstance(doc.get("lanes"), dict):
        return None
    kinds = {}
    for lane in doc["lanes"]:
        kind = str(lane).partition(":")[0]
        kinds[kind] = kinds.get(kind, 0) + 1
    return dict(schema="mojolearn.release-core-references.v1", version=ctx.version, source_commit=ctx.commit,
                references=dict(ref=ctx.references_ref, sha256=sha256_file(ctx.references),
                                bytes=Path(ctx.references).stat().st_size),
                lanes=len(doc["lanes"]), lanes_by_kind=kinds, recorded=doc.get("recorded"))


DERIVED = {"steps": derived_steps, "admitted": derived_admitted, "references": derived_references}


# ------------------------------------------------------------------------------------------- collecting
def _vt():
    """tools/ops/verify_times.py (THE VERIFY TIMES: the one budget, the times file's form), imported at first use."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import verify_times as VT  # noqa: E402
    return VT


def resolve(ctx, dest, source):
    """(kind, value): ('file', Path) | ('doc', dict) | ('text', str) | ('missing', where)."""
    kind, _, name = source.partition(":")
    if kind == "derived":
        doc = DERIVED[name](ctx)
        return ("doc", doc) if doc is not None else ("missing", "derived " + name)
    if kind == "times":
        # lane w644: the column's per-test times, from its document (the cells' "ns"), with the total, the twenty
        # slowest and every OVER BUDGET test printed (fail-soft: a loud line and a count, never a refusal of the set)
        path = column_paths(ctx).get(name)
        if not path or not Path(path).is_file():
            return "missing", "no evidence document of the %s column" % name
        VT = _vt()
        rows = VT.read_report(Path(path), VT.units_of())
        if not rows:
            return "missing", "the %s column's document holds no timed cell" % name
        for line in VT.report_lines(rows, VT.TOP, name):
            print("verdict_table record: " + line)
        return "text", VT.table_text(rows)
    if kind == "column":
        path = column_paths(ctx).get(name)
        if not path:
            return "missing", "no evidence document of the %s column" % name
    elif kind == "record":
        path = {column_word(c): p for c, p in (ctx.records or {}).items() if p}.get(name)
        if not path:
            return "missing", "no record of the %s column" % name
        path = Path(path)
    elif kind == "ctx":
        path = getattr(ctx, name, None)
        if not path:
            return "missing", "no %s given" % name
        path = Path(path)
    elif kind == "staged":
        if not ctx.staged:
            return "missing", "nothing staged"
        path = Path(ctx.staged) / name
    else:
        raise ValueError("unknown source " + source)
    return ("file", path) if path.is_file() else ("missing", home_label(path))


def stale(ctx, doc):
    """Why a copied report names another release, or None."""
    if not isinstance(doc, dict):
        return None
    v = doc.get("version")
    if v is None:
        v = (doc.get("provenance") or {}).get("version") if isinstance(doc.get("provenance"), dict) else None
    if isinstance(v, str) and re.fullmatch(r"\d+(\.\d+)+", v) and v != ctx.version:
        return "it is for version %s, not %s" % (v, ctx.version)
    for key in ("source_commit", "commit"):
        c = doc.get(key)
        if isinstance(c, str) and re.fullmatch(r"[0-9a-f]{40}", c) and c != ctx.commit:
            return "its %s is %s, not the frozen %s" % (key, c[:12], ctx.commit[:12])
    return None


def collect(ctx, root=RELEASE_ROOT):
    """(entries, missing_required, missing_optional, problems). An entry is
    dict(dest, producer, required, against, data (bytes), source, source_sha256, redactions)."""
    fixed = (Path(root) / EVIDENCE_DIR).resolve()
    entries, missing, absent, problems = [], [], [], list(core_problems(ctx))
    for dest, producer, required, source, wheels in expand(ctx):
        kind, value = resolve(ctx, dest, source)
        if kind == "missing":
            (missing if required else absent).append(dict(path=dest, producer=producer, looked_for=value))
            continue
        # (lane w644) a column's times file shares the column's prefix but is derived here, named by no record's sha256:
        # it is scrubbed like any text item, never verbatim
        verbatim = dest.startswith(VERBATIM_PREFIXES) and kind != "text"
        if kind == "file":
            path = value.resolve()
            if path == fixed or fixed in path.parents:
                problems.append("%s: its source %s is inside the previous evidence set; nothing is carried over"
                                % (dest, value))
                continue
            data = path.read_bytes()
            doc_for_stale = None
            if source.startswith("record:"):
                # a record file is gzipped already: its JSON is the item (gzipped again below, mtime 0); it is of this
                # release when its keys' version is this version
                try:
                    data = gzip.decompress(data)
                    doc_for_stale = {"version": ((json.loads(data) or {}).get("keys") or {}).get("version")}
                except (OSError, EOFError, ValueError) as e:
                    problems.append("%s (from %s) is not a readable record: %s" % (dest, home_label(value), e))
                    continue
            src, src_sha = home_label(value), sha256_bytes(data)
            if not source.startswith("staged:") and (dest.endswith(".json") or dest.endswith(".json.gz")):
                why = stale(ctx, doc_for_stale if source.startswith("record:") else read_json(path))
                if why:
                    problems.append("%s (from %s) is stale: %s" % (dest, src, why))
                    continue
        elif kind == "text":
            data = value.encode()
            src, src_sha = "derived", None
        else:
            data = (json.dumps(value, indent=1, sort_keys=True, default=str) + "\n").encode()
            src, src_sha = "derived", None
        redactions = []
        if dest.endswith(".gz"):
            # a column's evidence document, gzipped byte for byte (mtime 0: the same document, the same bytes)
            found = scan_bytes(dest[:-3], data)
            if found:
                problems.append("%s holds %s; a verbatim item is never edited" % (dest, ", ".join(sorted(set(found)))))
                continue
            data = gzip.compress(data, mtime=0)
        else:
            text, redactions = scrub_text(data.decode("utf-8", errors="replace"))
            if redactions and verbatim:
                problems.append("%s holds %s; a verbatim item is never edited" % (dest, ", ".join(sorted(set(redactions)))))
                continue
            if redactions:
                data = text.encode()
        if len(data) > FILE_CAP:
            problems.append("%s is %d bytes, over the %d-byte cap per file: keep it in R2 or ~/mojolearn-evidence and "
                            "reference it" % (dest, len(data), FILE_CAP))
            continue
        entries.append(dict(dest=dest, producer=producer, required=required, against=wheels, data=data,
                            source=src, source_sha256=src_sha, redactions=len(redactions)))
    return entries, missing, absent, problems


def references(ctx):
    """What stays out of git, named by path (or R2 tag) and sha256."""
    refs = []

    def add_file(what, path):
        p = Path(path)
        if p.is_file():
            refs.append(dict(what=what, path=home_label(p), sha256=sha256_file(p), bytes=p.stat().st_size))

    def add_tree(what, path):
        p = Path(path)
        if p.is_dir():
            digest, count, size = tree_digest(p)
            refs.append(dict(what=what, path=home_label(p), tree_sha256=digest, files=count, bytes=size))

    for label, wheel in sorted(ctx.wheels.items()):
        if wheel:
            add_file("wheel " + label, wheel)
    if ctx.references and Path(ctx.references).is_file():
        p = Path(ctx.references)
        refs.append(dict(what="core verify references", ref=ctx.references_ref, sha256=sha256_file(p),
                         bytes=p.stat().st_size))
    for log in ctx.logs or []:
        p = Path(log)
        (add_tree if p.is_dir() else add_file)("log " + p.name, p)
    for tag in ctx.box_tags or []:
        refs.append(dict(what="box job results in R2", r2_tag=tag, r2_key_root="measurements/box-jobs",
                         fetch="python3 tools/box_persist.py fetch --tag " + tag))
    return refs


README = """# Release evidence

This directory holds the evidence of one Mojolearn release: the release named in `manifest.json`. Each release
replaces the whole directory, so it only ever holds one release's evidence.

It holds the machine records of the release's one verification, the core verify on every device, and no written
verdicts: a check's result is what `python -m mojolearn verify` prints when you run it.

What is here:

- `manifest.json`: the release version, the source commit the libraries and wheels were built from, every wheel's
  file name and sha256, the tools used, and for every file below its sha256 (for a gzipped document, the sha256 of
  the original bytes too), the release step that produced it and the wheels it was checked against. It also lists
  what was not copied here (logs, the wheels, the references file, box job results) by path or storage tag plus
  sha256.
- `core-verify/`: each device column's core verify evidence document (`cpu`, the CPU library on x86-64 Linux, which
  the references are recorded from; `cpu-arm64-macos`, the macOS package's CPU library on Apple Arm macOS; `metal`,
  `cuda`, `hip`; one cell per lane with its outcome, digest, reference and wall time, and the provenance of the library
  and device it ran on), the admission that every lane has one digest across the columns that ran it, the ledger over
  those records, and a summary of the references compiled into every library.
- `core-verify/<column>.times.tsv`: each column's verify tests and their wall time in seconds (test, unit, seconds,
  verdict), slowest first, read from that column's document. A test is meant to take under 10 seconds on the slowest
  device.
- `steps.json`: every step of the release and its recorded result.
- `audit.json`, `SHA256SUMS`, `publish/`: the wheel audit, the candidate's sums and the byte check of what PyPI
  serves after publishing, when they are here.

To see an earlier release's evidence, read it from that release's tag:

    git show v0.9.2:docs/tests/latest/release/manifest.json
    git ls-tree -r --name-only v0.9.2 -- docs/tests/latest/release/

Releases up to 0.8.65 kept one dated directory each under `bench/results/release_verification/`; those are in git
history.
"""


def write_set(ctx, root=RELEASE_ROOT):
    """Delete the previous set and write this release's. Returns the manifest. Raises EvidenceError naming every
    missing required item, every failing core record, every cap or secret problem, before anything is deleted."""
    entries, missing, absent, problems = collect(ctx, root)
    errors = ["missing required evidence %s (step %s; looked for %s)" % (m["path"], m["producer"], m["looked_for"])
              for m in missing] + problems
    total = sum(len(e["data"]) for e in entries)
    if total > TOTAL_CAP:
        errors.append("the set is %d bytes, over the %d-byte cap" % (total, TOTAL_CAP))
    if errors:
        raise EvidenceError("release evidence for %s not written: %s" % (ctx.version, "; ".join(errors)))
    wheels = []
    for label, wheel in sorted(ctx.wheels.items()):
        if wheel and Path(wheel).is_file():
            wheels.append(dict(platform=label, file=Path(wheel).name, sha256=sha256_file(wheel),
                               published=label in ctx.published))
    by_label = {w["platform"]: w for w in wheels}
    readme = README.encode()
    refs = references(ctx)
    items = [dict(path="README.md", sha256=sha256_bytes(readme), bytes=len(readme), producer="record",
                  required=True, source="tools/ops/verdict_table.py", against=[])]
    for e in entries:
        items.append(dict(path=e["dest"], sha256=sha256_bytes(e["data"]), bytes=len(e["data"]), producer=e["producer"],
                          required=e["required"], source=e["source"], source_sha256=e["source_sha256"],
                          redactions=e["redactions"],
                          against=[dict(platform=p, file=by_label[p]["file"], sha256=by_label[p]["sha256"])
                                   for p in e["against"] if p in by_label]))
    # the writer's own sha256 (audit w520-c1a: named for the file it hashes, tools/ops/verdict_table.py since the fold)
    tools = dict(python=_platform.python_version(), system=_platform.system(), machine=_platform.machine(),
                 verdict_table_py_sha256=sha256_file(__file__), **(ctx.tools or {}))
    manifest = dict(schema=SCHEMA, release=dict(version=ctx.version, source_commit=ctx.commit,
                                                tooling_commit=ctx.tooling_commit, date=ctx.date,
                                                written_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                                tag=TAG_FORMAT.format(version=ctx.version)),
                    columns=list(column_paths(ctx)), wheels=wheels, tools=tools,
                    caps=dict(file_bytes=FILE_CAP, total_bytes=TOTAL_CAP), items=items, absent_optional=absent,
                    references=refs)
    mdata = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()
    mtext, found = scrub_text(mdata.decode())
    if found:
        mdata = mtext.encode()
    if len(mdata) > FILE_CAP or total + len(mdata) + len(readme) > TOTAL_CAP:
        raise EvidenceError("release evidence for %s not written: the manifest takes the set over its caps" % ctx.version)
    fixed = Path(root) / EVIDENCE_DIR
    tmp = fixed.parent / (".release_evidence.new-%d" % os.getpid())
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        (tmp / "README.md").write_bytes(readme)
        for e in entries:
            out = tmp / e["dest"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(e["data"])
        (tmp / "manifest.json").write_bytes(mdata)
        leaks = audit(tmp)
        if leaks:
            raise EvidenceError("release evidence for %s not written: %s" % (ctx.version, "; ".join(leaks)))
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    # THE REPLACEMENT: the previous set goes as a whole, then this one takes its place
    if fixed.exists():
        shutil.rmtree(fixed)
    tmp.rename(fixed)
    for stray in fixed.parent.glob(".release_evidence.new-*"):
        shutil.rmtree(stray, ignore_errors=True)
    return manifest


def audit(directory):
    """[problems] of a written set: a secret anywhere outside a redaction mark, a file over the cap, the total over
    the cap, a file the manifest does not list or whose sha256 differs, a gzipped column document whose original
    bytes are not the sha256 the manifest records."""
    d = Path(directory)
    problems, total = [], 0
    manifest = read_json(d / "manifest.json")
    items = {i["path"]: i for i in (manifest or {}).get("items", [])} if isinstance(manifest, dict) else None
    if items is None:
        problems.append("no manifest.json")
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        name = f.relative_to(d).as_posix()
        data = f.read_bytes()
        total += len(data)
        if len(data) > FILE_CAP:
            problems.append("%s is over the per-file cap" % name)
        found = scan_bytes(name, data)
        if found:
            problems.append("%s holds %s" % (name, ", ".join(sorted(set(found)))))
        if items is not None and name != "manifest.json":
            if name not in items:
                problems.append("%s is not in the manifest" % name)
            elif items[name]["sha256"] != sha256_bytes(data):
                problems.append("%s does not match its manifest sha256" % name)
            elif name.endswith(".gz") and items[name].get("source_sha256"):
                try:
                    if sha256_bytes(gzip.decompress(data)) != items[name]["source_sha256"]:
                        problems.append("%s does not hold the bytes its manifest names" % name)
                except (OSError, EOFError):
                    problems.append("%s is not a readable gzip" % name)
    if items is not None:
        for name in sorted(set(items) - {f.relative_to(d).as_posix() for f in d.rglob("*") if f.is_file()}):
            problems.append("%s is in the manifest but not in the set" % name)
    if total > TOTAL_CAP:
        problems.append("the set is over the total cap")
    return problems


# ------------------------------------------------------------------------------------------- readers
def current_dir(root=RELEASE_ROOT):
    """The current set's directory in the working tree, or None when it holds no release record yet."""
    fixed = Path(root) / EVIDENCE_DIR
    return fixed if (fixed / "release-provenance.json").is_file() or (fixed / "manifest.json").is_file() else None


def provenance_history(root, revision, limit=200):
    """[(version, source_commit)] of every release-provenance.json reachable at REVISION, read THROUGH GIT (never
    the working tree): the current set at REVISION and its earlier versions (each release overwrote it), then the
    dated records releases up to 0.8.65 committed under LEGACY_DIR (removed from the tree 2026-11-06; read from
    the last commit that held them; three were under MOVED_DIR from 2026-11-25 until they too were removed from the
    tree on 2026-12-13, lane w61-evidence-latest; each removal reads as a deletion under its directory, so the
    deleting commit's parent is read)."""
    def git(*args):
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
        return p.stdout if p.returncode == 0 else ""

    path = EVIDENCE_DIR + "/release-provenance.json"
    seen, out = set(), []

    def take(text):
        try:
            doc = json.loads(text)
        except ValueError:
            return
        if (isinstance(doc, dict) and doc.get("schema") == "mojolearn.release-provenance.v1"
                and isinstance(doc.get("version"), str) and isinstance(doc.get("source_commit"), str)):
            key = (doc["version"], doc["source_commit"])
            if key not in seen:
                seen.add(key)
                out.append(key)

    # (audit w520-c1a) the current home and the former one (FORMER_DIR: every set written before lane w520-c1), newest
    # first in each; a commit that does not hold the file at that path shows nothing
    for where in (path, FORMER_DIR + "/release-provenance.json"):
        for commit in git("log", "--format=%H", "-n", str(limit), revision, "--", where).split():
            take(git("show", "%s:%s" % (commit, where)))
    points = [revision] + [c + "^" for c in git("log", "--diff-filter=D", "--format=%H", revision, "--",
                                                 LEGACY_DIR + "/", MOVED_DIR + "/").split()]
    for at in points:
        for p in git("ls-tree", "-r", "--name-only", at, LEGACY_DIR + "/", MOVED_DIR + "/").splitlines():
            if p.endswith("/release-provenance.json"):
                take(git("show", "%s:%s" % (at, p)))
    return out


def release_record_main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="the release record: audit a written set, or print its items")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="check a written set: manifest hashes, caps, no secrets")
    a.add_argument("dir", nargs="?", default=str(RELEASE_ROOT / EVIDENCE_DIR))
    sub.add_parser("items", help="print the item table (required vs optional)")
    args = ap.parse_args(argv)
    if args.cmd == "audit":
        problems = audit(args.dir)
        for p in problems:
            print("PROBLEM " + p)
        print("release-evidence audit: %s" % ("OK" if not problems else "%d problem(s)" % len(problems)))
        return 1 if problems else 0
    for dest, producer, when, source in ITEMS:
        print("%-42s %-20s %-9s %s" % (dest, producer, when, source))
    return 0


def main(argv=None) -> int:
    words = list(sys.argv[1:] if argv is None else argv)
    if words[:1] == ["release-record"]:
        # THE RELEASE RECORD's own commands (audit, items): `verdict_table.py release-record audit [DIR]`
        return release_record_main(words[1:])
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", default=".")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("keys")
    s.add_argument("--sha", required=True)
    s.add_argument("--tier", default="affected", choices=("affected", "main", "release"))
    s.add_argument("--names", default="", help="the native checks, one a line")
    s.add_argument("--adapters", default="all")
    s.add_argument("--flags", default="")
    s.add_argument("--timeout", default="900")
    s.add_argument("--unit-keys-out", default="", help="write the unit keys here (check_tiers.py lib --unit-keys)")
    s.add_argument("--unit-reach-out", default="",
                   help="write the seam reach here (check_tiers.py lib --unit-reach)")
    s.add_argument("--unit-shapes-out", default="",
                   help="write the units' shapes here (tools/ops/compile_sched.py: which carried measurements hold)")
    s.add_argument("--lib-facts-out", default="",
                   help="write the library build keys and seams here (check_tiers.py lib --lib-facts)")
    s.add_argument("--column", default="cpu", help="cpu, or a device column (sm_89, gfx942, metal): its native rows")
    s.add_argument("--gpu", default="", help="a device column's GPU model (in every row's key)")
    s.add_argument("--driver", default="", help="a device column's driver (in every row's key)")
    s.add_argument("--filter", default="*", help="the job's check filter (NC_FILTER), named in the header")
    s.add_argument("--out", required=True)
    s = sub.add_parser("blobs")
    s.add_argument("--out", required=True, help="the checkout's files as git blob ids (THE SEED: tree-blobs.tsv)")
    s = sub.add_parser("plan")
    s.add_argument("--keys", required=True)
    s.add_argument("--table", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--native", default="", help="the native checks this tier considers, one a line")
    s.add_argument("--adapters", default="all", help="the adapters this tier considers (comma list; all)")
    s.add_argument("--units", default="", help="all: the verify units are considered (main, release)")
    s.add_argument("--results", default="", help="write the carried native checks' results here")
    s.add_argument("--cores", type=int, default=0)
    s.add_argument("--all", action="store_true", help="carry nothing (check <sha> release --all)")
    s.add_argument("--built-bytes", default="",
                   help="the built library's record (built-bytes.json or its directory): also carry by built bytes")
    s = sub.add_parser("update")
    s.add_argument("--built-bytes", default="",
                   help="the record of the library the checks ran in: the rows' built-bytes keys (CARRIED BY BUILT BYTES)")
    s.add_argument("--table", required=True)
    s.add_argument("--keys", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--sha", required=True)
    s.add_argument("--job", required=True)
    s.add_argument("--units", default="none", help="the verify units the C runner ran (all | none | a comma list)")
    s.add_argument("--native-dir", default="", help="the native results/ and logs/ (default RUN/native)")
    s.add_argument("--column", default="cpu")
    s.add_argument("--gpu", default="")
    s.add_argument("--driver", default="")
    s = sub.add_parser("merge")
    s.add_argument("--table", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--from", dest="from_dir", default="", help="another copy of the table (a staged seed, a job's)")
    g.add_argument("--from-repo", action="store_true", help="the committed repository copy of --column")
    s.add_argument("--column", default="")
    s = sub.add_parser("import")
    s.add_argument("--keys", required=True, help="a keys file computed at the run's sha (NC_KEYS_ONLY=1)")
    s.add_argument("--run", required=True, help="the finished job's results directory")
    s.add_argument("--table", required=True)
    s.add_argument("--job", required=True, help="the job's name or results tag")
    s.add_argument("--date", default="", help="the run's day (default its source-commit.txt's)")
    s = sub.add_parser("last")
    s.add_argument("--table", required=True)
    s.add_argument("--names", required=True)
    s = sub.add_parser("write")
    s.add_argument("--run", required=True)
    s.add_argument("--table-copy", default="", help="a device job's table merged into DIR/<column>/table first")
    s.add_argument("--device", action="store_true", help="refuse a CPU column job (tools/nvidia_central.sh evidence)")
    s = sub.add_parser("add-columns")
    s.add_argument("--sha", required=True)
    s.add_argument("--column-report", action="append", default=[], metavar="COLUMN=FILE")
    s = sub.add_parser("gate")
    s.add_argument("--sha", required=True)
    s.add_argument("--columns", default="cpu")
    s.add_argument("--install", action="store_true", help="the publish gate: every language's install row too")
    s.add_argument("--install-artifacts", default="",
                   help="the release's dist/linux/SHA256SUMS: the install rows must be of these wheels (with --install)")
    s.add_argument("--brew-artifacts", default="",
                   help="the release's dist/macos/SHA256SUMS: the brew row must be of these wheels (with --install)")
    s.add_argument("--install-native", default="",
                   help="the release's NATIVE-SHA256SUMS: the toolbox's install row must be of these archives (with "
                        "--install)")
    s.add_argument("--devices", action="store_true",
                   help="the release checks' rows of the device tables too (release_device_gate; the publish gate)")
    s = sub.add_parser("forms")
    s.add_argument("--run", default="build/adapter_forms", help="tools/ops/adapter_forms.sh's output directory")
    s = sub.add_parser("install")
    s.add_argument("--run", required=True, help="the release's install checks' directory (rc/, seconds/, logs/)")
    s.add_argument("--job", default="laptop", help="the box job that ran them (the rows' job field)")
    s.add_argument("--unit", default="", choices=["", MLTBX, *LINKED_VENDORS],
                   help="mltbx: RUN is .github/workflows/matlab-toolbox.yml's mltbx-result; cuda or hip: RUN is a GPU "
                        "gate job's install-linked/ (THE LINKED ROWS); only those rows are written")
    s = sub.add_parser("brew")
    s.add_argument("--run", required=True, help="the Mac's `install_checks.sh brew` directory (rc/, seconds/, logs/)")
    s.add_argument("--job", default="laptop", help="the machine that ran it (the row's job field)")
    s = sub.add_parser("framework")
    s.add_argument("--run", required=True, help="the wheel verify smoke's <OUT>/framework (rc/, seconds/, logs/)")
    s.add_argument("--job", default="laptop", help="the run that executed it (the rows' job field)")
    a = p.parse_args(argv)
    return {"keys": cmd_keys, "plan": cmd_plan, "update": cmd_update, "last": cmd_last, "write": cmd_write,
            "add-columns": cmd_add_columns, "gate": cmd_gate, "merge": cmd_merge, "import": cmd_import,
            "blobs": cmd_blobs, "forms": cmd_forms, "install": cmd_install, "brew": cmd_brew,
            "framework": cmd_framework}[a.cmd](a)


def cmd_framework(a) -> int:
    """`framework --run DIR` (THE FRAMEWORK ROWS): the wheel verify smoke's framework units into
    docs/tests/latest/verdicts-framework.tsv."""
    run = Path(a.run)
    if not run.is_absolute():
        run = Path(a.repo) / run
    rc, line = write_framework(Path(a.repo), run, job=a.job)
    print(f"verdict_table framework: {line}")
    return rc


def cmd_install(a) -> int:
    """`install --run DIR` (THE INSTALL ROWS): the release's install checks into docs/tests/latest/verdicts-install.tsv."""
    run = Path(a.run)
    if not run.is_absolute():
        run = Path(a.repo) / run
    rc, line = write_install(Path(a.repo), run, job=a.job, unit=a.unit)
    print(f"verdict_table install: {line}")
    return rc


def cmd_brew(a) -> int:
    """`brew --run DIR` (THE BREW ROW): the Mac's brew install check into docs/tests/latest/verdicts-install.tsv."""
    run = Path(a.run)
    if not run.is_absolute():
        run = Path(a.repo) / run
    rc, line = write_brew(Path(a.repo), run, job=a.job)
    print(f"verdict_table brew: {line}")
    return rc


def cmd_forms(a) -> int:
    """`forms --run DIR` (THE FORMS ROWS): the laptop's forms run into docs/tests/latest/verdicts-forms.tsv."""
    run = Path(a.run)
    if not run.is_absolute():
        run = Path(a.repo) / run
    rc, line = write_forms(Path(a.repo), run)
    print(f"verdict_table forms: {line}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
