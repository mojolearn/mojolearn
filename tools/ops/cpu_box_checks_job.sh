#!/bin/bash
# tools/ops/cpu_box_checks_job.sh <sha> <suite> -- the native checks and the tool tests of one commit on the
# rented CPU box (tools/cpu_central.sh check), every group at once across all the box's cores (lane fx-cpu-box-checks,
# 2026-11-19; Andrew: "why are we waiting on things? we use runpod?": a GitHub run waited 40 minutes for runners).
# (Line 1 was a stray copy of a comment of THE PRE-FREEZE GPU PASS's LIBRARIES above `#!/bin/bash`; lane w590 put the
# interpreter line first again.)
#
# THE STAGE ORDER (lane w590, 2026-12-21; Andrew: "do we appropriately separate out compile and verify ... should we
# separate, untangle"). Job cpc1-0001 at e7142351c7: every failing library unit had failed within 165 s and the last
# passing one ended at 990 s, yet the job ran 2,630 s compiling 61 groups of check programs that could not run (737
# checks need the library; most stopped on the library's own first error, core/member_state_ops.mojo:93, 104 times)
# and the two fast libraries, which stopped on the host library's errors. The stages, each gated on the one before:
#   compile       the library units (unit lib-cpu: host identical); the fast GPU libraries (fastlib-<target>, main
#                 and compile) and the fast check programs (fastchecks-<target>) run beside it and are stopped the
#                 moment a host unit fails (STOPPED WHEN THE HOST LIBRARY IS RED, below: NOT RUN, never failed)
#   native checks the check programs and their runs. When the library is red, a program that opens the built units or
#                 whose import closure holds a module that failed in the library build is not compiled (it reads
#                 "not run: library red", native_testsuite_groups.py compile --lib-red); the others still run
#   adapters      the C runner over the built library: only after a green library (sched_on_done lib-cpu)
#   verify smoke  inside the adapters unit (MOJOLEARN_VERIFY_UNITS), `main` and `affected` only; the release's
#                 cross-vendor verification is never in a tier
# TIER `compile` (tools/cpu_central.sh check <sha> compile): the library units only, every unit's compiler log kept
# (THE UNIT LOGS below), then STOP: no selection, no check program, no adapter, no verify smoke, no evidence-table
# update. Its summary lists every failed unit with its first error. This is what a red integration branch gets.
# SERIAL BY NATURE (AGENTS.md hard rule): one library unit is ONE compiler process at one thread (`-j 1`,
# AGENTS.md "One compiler thread per unit"); the units, the fast libraries and the check programs run side by side.
# The tail of a library build is its longest unit alone (series 989 s, nnseq 669 s, stats 547 s in cpc1-0001) and is
# filled by the check programs that do not wait on it and by the fast libraries' units (in `main` and `compile`).
# THE BOX'S COMPILE CORES (lane w645): every library compile of the job waits for one of the box's cores, at most
# $CORES at once, the host library first and longest first, the GPU-target libraries on what is left at nice 10 (the
# block above `STOPPED WHEN THE HOST LIBRARY IS RED`; tools/ops/compile_sched.py); THE PLAN of the library builds
# (expected busy cores over time, the cap) is the job's first PLAN lines; a library is stored the moment it finishes
# (tools/ops/unit_store.py A FINISHED UNIT IS STORED AT ONCE); at its cap the job's last lines say what each library
# build finished, stored, compiled and never started (on_job_term). CPU_CHECK_TARGETS: ONE BOX PER TARGET (below).
#
# THE UNIT LOGS (lane w590): every library unit's whole compiler log (failed AND passed), of the host library and of
# each fast library, is copied into the results as lib/<target>-<mode>/<unit>.log (a log over 4,000 lines keeps its
# first and last 2,000 and says so in its first line) and pinned whole in the R2 upload. Before, only the few error
# lines capi_split.py prints reached logs/lib-cpu.log; the logs stayed on the box.
#
#   suite native  the CPU column's native checks: one build of the column's TestSuite group programs, then every check
#         tools   tools/run_tool_tests.sh, every tool test file
#         all     the two
# OUR OWN TOOLING'S TESTS DO NOT RUN ON A RENTED BOX (AGENTS.md part 5, "Runs: bundle first", Andrew 2026-12-14; lane
# w131-tools-off-box): the tiers (affected, main, release) run neither the tool tests (tools/run_tool_tests.sh) nor the
# adapter FORMS tests (tools/ops/adapter_forms.sh: every adapter over the plain-C STUB library, no core library and no
# Mojo build, so it is tooling of the same kind); the orchestrator runs both on the laptop before every push. Neither
# was ever a row of the evidence table (docs/tests/latest/verdicts.tsv: native, adapter and verify-smoke rows only), so
# the table, the job's exit status and `evidence <id>` do not depend on them. The suite `tools` (check <sha> tools) and
# `all` still run the tool tests on a box when the orchestrator asks for it by name.
# (suite parse, every release host and `identical` device group of the old Python package's merged bindings parsed and
# elaborated, went with those bindings, old-python-core r3, held at 59f6732427.)
#
# THE TIERS (lane w9-test-tiers, 2026-12-12; tools/ops/check_tiers.py says what each selects). CPU_CHECK_TIER:
#   suite     (the default of a direct call) the suite above exactly as before: no selection, no verdict reuse
#   affected  (tools/cpu_central.sh check's default) the native checks the change reaches (check_tiers.py select,
#             since CPU_CHECK_SINCE or the box's last release record), less those THE EVIDENCE TABLE carries (their
#             key unchanged: tools/ops/verdict_table.py plan); the library with only its changed units rebuilt
#             (unit lib-cpu: check_tiers.py lib, the box's store $CPU_CHECKS_HOME/lib/<column>); the linked checks
#             against it; the changed adapters (unit adapters: tools/ops/adapter_tests_job.sh), the C runner replaying
#             the rebuilt units' cases; THE VERIFY SMOKE when its key moved (below). Every check not run is listed
#             with the sha it last really ran at (tiers/last.txt). No tool tests and no forms (above).
#   main      THE GATE FOR MERGING TO MAIN (lane w26-evidence): every native check, adapter and the verify smoke is
#             considered and exactly the rows whose key is stale or missing in the evidence table really run (the
#             adapters replaying every case); the rest is carried. Green, tools/cpu_central.sh evidence <id> writes
#             docs/tests/latest/ from this job's verdict-table/.
#   release   every native check, adapter and EVERY UNIT'S VERIFY LANES (`verify cpu/<unit>`) with the strict verify
#             (MOJOLEARN_VERIFY_STRICT=1); CPU_CHECK_ALL=1 (check <sha> release --all) carries nothing and rebuilds
#             every unit. A release run that leaves nothing unrun is recorded on the box (tiers/last-release.json) as the
#             next affected run's <since>.
# VERIFICATION IS RECORDED ONCE, AT THE RELEASE (lane w99-verify-release-only, 2026-12-14; tools/ops/verdict_table.py
# module note): the affected and main tiers plan no `verify cpu/<unit>` row (outside the release most lanes have no
# reference, so every such row came back owed) and run THE VERIFY SMOKE instead, the one row `verify-smoke cpu`: the C
# runner's MOJOLEARN_VERIFY_UNITS is the smoke's unit (verdict_table.py smoke_unit: the fewest lanes among the units
# with a recorded reference, else among the units with a lane) when that row's key moved, else none; the verify
# command's refusals and the tamper check run whenever the C runner runs (src/capi/tests/smoke_verify.h), so verify
# still works and can still fail between releases. The release runs the stale units' lanes under the strict
# word, a unit a process (MOJOLEARN_VERIFY_EACH; THE RELEASE'S VERIFY SCOPE below).
# EVERY TIER prints its evidence plan before any unit starts (EVIDENCE PLAN: rows really run, stale and missing, rows
# carried, the estimated wall time, the tree-hash fallbacks) and, after the units, updates the box's table with the
# rows it really ran (verdict_table.py update). The tiers' box state: $CPU_CHECKS_HOME/tiers (last-release.json and
# table/: verdicts.tsv and the logs of each row's last real run; a new box seeds it from the commit's committed
# docs/tests/latest/); a copy goes into the results (verdict-table/: keys.tsv, the plan, table/), which
# tools/box_persist_run.sh takes to R2.
# THE SECOND PLAN, BY THE BUILT LIBRARY'S BYTES (2026-12-16; tools/ops/verdict_table.py CARRIED BY BUILT BYTES; job
# cpc1-0020 ran 451 of 946 rows again after a `fast`-only edit of two files the `identical` units import, the
# libraries' code unchanged). The first plan is by the rows' keys, which are over sources and known before any build.
# When unit lib-cpu has built the library, the plan runs once more with the record of the built bytes
# (check_tiers.py lib: build/capi/built-bytes.json): a passed row whose key moved and whose library bytes are the ones
# it last passed against leaves the run lists (the linked checks are not linked, the checks beside the units, the
# adapters and the verify units are not run; lines `EVIDENCE built bytes` and `CARRIED ... by the built library's
# bytes`). A check that opens the built units is dealt only after this plan (lib_ready). The update stores each
# really-run row's bytes key. Not with CPU_CHECK_ALL=1 (it carries nothing). A check program already being compiled
# for a row this plan carries is still compiled (build-cpu runs beside lib-cpu) and not run.
# THE FAST LIBRARIES (2026-12-16; an AMD break of 2026-12-07 in code only a `fast` build compiles was found by the
# release's build on 2026-12-16). The `main` tier also assembles the two fast GPU libraries, sm_80 and gfx942 (units
# fastlib-<target>: tools/ops/unit_store.py build --mode fast, what the release's build runs; sm_80 is NVIDIA's one `fast`
# library since 2026-12-16, tools/ops/capi_wheel.py MODES_OF, and the store keys the target, so an sm_89 fast build here
# would be reused by no release build): a front or unit whose store
# key some job has built is copied, only the ones whose key moved are compiled, and what was compiled is stored, so the
# release compiles none of it again. No key moved: nothing is compiled. Nothing is run here and no row is kept: the
# units' keys are the record. Cost when every unit moved: about 14,000 core seconds a target (release build of
# 2026-12-16), 15 minutes of 32 cores for the two; when one fast-only file moved: the front and the units whose closure
# holds it, about 480 core seconds each a target (14,000 over 29 libraries). What RUNS that code is a small cover of the
# native checks at the release's GPU gates (tools/ops/check_tiers.py THE FAST CHECKS).
# THE FAST CHECKS' PROGRAMS (lane w503, 2026-12-18; Andrew: "are we doing things redundantly that we should change for the
# next release?"). At 0.9.1 the `release` tier was green at a commit whose fast check program gbdt_ordered_ctr_host_check
# did not compile for sm_80 or gfx942; the release's build found it one step later, after the freeze. Now the programs
# of that cover are compiled HERE, before any freeze, for both fast GPU targets (units fastchecks-sm_80 and
# fastchecks-gfx942: tools/ops/fast_checks_build.sh, the release build's own compile and pack): `release` always,
# `affected` and `main` when the change since SINCE reaches one (check_tiers.py fast --sha --since: a fast check's import
# closure, its data, its library, or a build input of every fast program, FAST_BUILD_INPUTS), every tier with
# CPU_CHECK_FAST_PASS=1 (tools/cpu_central.sh check ... --fast-pass). A program that does not compile makes the job red
# with its first error (verdict compile). The packed set is stored on the box by key ($CPU_CHECKS_HOME/fast-check-sets:
# every cover check's program inputs, the machinery that compiles them, the target, the cover, the flags, the compiler;
# never the commit: tools/ops/fast_check_sets.py) and any later build of the same program inputs (the release build of
# that commit, or of a re-freeze that changed none of them) takes it ("reused"), compiling nothing again; it also leaves
# the box with the results (fast-checks/, FAST-SHA256SUMS) for THE PRE-FREEZE GPU PASS (tools/ops/fast_pass.sh).
# CPU_CHECK_FAST_PASS=1 also builds the two fast libraries and the CPU column's library (units fastlib-<target>,
# lib-cpu) and packs, per fast target, ONE directory of this box's bytes, the target's fast library with the CPU library
# beside it as the release ships them (fast-checks/fast-lib-<target>.tar.gz, in FAST-SHA256SUMS). The pass runs beside
# exactly those bytes, as the gate runs beside the wheel's, never beside a library the GPU box assembled or built
# (audit w503a: the AMD droplet's OS is not the CPU box's, so its unit-store keys miss and it would link its own
# libraries, whose bytes the wheel never ships, while the gate's verdict keys, library BUILD keys, would carry the pass
# onto the wheel's). Cost when the programs' keys moved: the cover is about 30 checks a target, compiled side by side
# across the cores (busy cores of total in the summary, as every unit's); a set stored for the same inputs: seconds.
# The sha and suite also come from CPU_CHECK_SHA / CPU_CHECK_SUITE (tools/cpu_central.sh check passes them as --env);
# NC_FILTER (comma separated globs over check names, `%` reads as `*`) and NC_TIMEOUT (seconds per check, default 900).
#
# NO SECOND COPY OF THE CHECK LOGIC. Each unit calls tools/ops/native_checks_steps.sh plan, build, link, shard and
# summary, and the ref's own tools/run_tool_tests.sh (which tool-tests.yml also calls). The steps script is read from
# THIS script's tree (the box's tools tree, /root/mojolearn), so an older sha is checked the same way. (The GitHub
# workflow native-checks.yml, which ran the same steps on the free runners and duplicated these tiers, was retired
# 2026-12-12, lane w13-ci.)
#
# PARALLEL PLAN (AGENTS.md hard rules: 100 percent of rented CPU; parallel by default). The units are independent: the
# checks build, the linked checks (link-cpu: the files importing mojo_api, linked against the C library, LINK_JOBS
# one-thread compiles at once, no build lock; libcore-cpu when the library must be built first), the check slices
# (each check dealt as soon as its program is built, on the cores the compiles leave: THE CHECKS RUN AS THEIR PROGRAMS
# ARE BUILT below; the linked checks once the link unit is done) and the tool tests. They
# run at once, admitted by MEMORY through tools/ops/box_mem_sched.sh: a unit starts when the box-wide reservations
# (every concurrent check job on the box shares one ledger, $CPU_CHECKS_HOME/ledger) plus its estimate fit in 85 percent
# of the allocation's memory; a unit that does not fit WAITS until memory frees (2026-11-20: six checks queued behind
# cpc1-0001 each ended in a minute with every unit "no result"); a unit larger than the budget runs when nothing else is
# reserved, and only one larger than the whole allocation is "cannot fit: needs N GiB of M". A compile unit runs ONE
# compiler thread since 2026-12-06 (AGENTS.md "Compiles": -j 1), so BUILD-CPU IS MANY PROGRAMS SIDE BY SIDE (lane
# w30-groups, 2026-12-12; tools/ops/native_testsuite_groups.py PROGRAMS SIZED FOR WALL TIME and cmd_compile): the
# selected checks are split into programs of at most 5 minutes' estimated compile (the box's record of compiles,
# $NC_TS_CACHE/compile-costs.tsv), never fewer programs than $CORES while there are that many checks, compiled longest
# first up to $CORES at once, each admitted by its measured peak within this unit's ledger entry, which grows to what
# its compiles reserve and never takes another job's memory (tools/ops/capi_split.py BoxLedger); busy cores of
# total every minute in native/logs/build-cpu.log (`testsuite compile: BUSY`). Before, one program per library unit:
# the largest (nnsession 104 checks) compiled alone for an hour at one busy core of 32 (cpc1-0098). run_tool_tests.sh workers =
# cores, so memory, not cores, bounds the count. Estimates are MEASURED (at two or more threads before 2026-12-06;
# that a one-thread unit peaks no higher is an ASSUMPTION until this job's first one-thread run records the units'
# peaks, tools/build_sizing.py): each unit
# runs under /usr/bin/time -v and its peak RSS goes to $CPU_CHECKS_HOME/peaks.tsv; the next job takes the largest of the
# last three of each class;
# until a unit has a measurement: a check 2 GiB (largest 1.64 GB), a tool test file 0.5 GiB x cores. A unit that admits
# its own compiles (the libraries, the check programs) starts with at most 2 GiB (THE START RESERVATION OF A UNIT WITH
# ITS OWN GATE, lane w873) and each of its compiles is reserved at its own carried peak (tools/ops/compile_sched.py THE
# CARRIED MEASUREMENT AND THE UNIT'S SHAPE; native_testsuite_groups.py THE ESTIMATES, THE CHECKS' SHAPES).
# Order: the checks build first, then the tool tests; the check slices go to the front as their programs are built.
# Busy cores of total are printed every minute and in SUMMARY.md.
# CORES AND BACKFILL (lane w670, 2026-12-23; tools/ops/box_mem_sched.sh THE CORES OF A UNIT and BACKFILL). Round 6 (main
# tier, 32 vCPU in a 256 GB cgroup, budget 202.7 GiB) sat at 9.5 busy cores of 32 for an hour: link-cpu's one estimate
# of 32 linked compiles (93.8 GiB: 32 x the 3000 MB default) was held while it waited, and the four 2.0 GiB check slices
# behind it waited too with 88 GiB free of running reservations. Now every unit is dealt cores as well as memory, in
# ONE TOTAL (audit w670a; tools/ops/compile_sched.py ONE TOTAL OF COMPILERS AND TESTS ON THE BOX): the library units,
# build-cpu and fastchecks-<t> are `jobs=0` (each of their compiles holds one of the box's compile cores, in THE ORDER
# OF WORK: the host library, the CPU check programs, the GPU-target libraries, the GPU-target fast check programs),
# link-cpu and the tool tests `each=` (as many one-job reservations as fit, so they wait for one job only, and a quarter
# of their jobs' cores), the adapters `each=` too (lane w679: the C replay's parts side by side, one part process a
# job), a check slice one; those dealt cores are counted by the compile
# cores' waiters, and a unit waiting for cores is served before a new compile of priority 1 or more. A
# unit that does not fit beside a hold starts into the held memory only when its recorded seconds end before the
# earliest running unit's (peaks.tsv's seconds column, THE UNITS' RECORDED SECONDS), so the held unit starts when it
# would have. When cores sit idle the minute report says why each waiting unit waits; SUMMARY.md gives mean and
# minimum busy cores of total and the longest stretch below 80 percent with its cause.
# A TIER (THE TIERS above) adds lib-cpu beside build-cpu (both lock units, so the box's build lock runs them one
# after the other: the library's changed units side by side inside capi_split.py, the unit groups side by side
# inside native_testsuite.sh), then link-cpu and the adapters unit at once when the library is ready (the adapters run
# every selected adapter at once, each on the cores, adapter_tests_job.sh), and the slices as before. The selection
# and the verdict keys before them are one parse of the import graph across the cores (check_sources.SourceGraph).
#
# BEFORE THE FIRST UNIT (audit w984a, 2026-12-28; SUMMARY.md "before the first unit (at most)"). Round r51 spent 340 s
# there, 181 core minutes of its 32 cores, by its files' times: worktree and default environment 7 s, selection 1 s, the
# build-written sources 4 s, the evidence keys 63 s (the verify keys 19, the library build keys 20, the rows' keys 24),
# the TEST environment's install 248 s, the fast selection and the plan of the compiles 18 s. The install served no unit
# of a tier and is gone from there (THE TEST ENVIRONMENT); the verify keys and the library build keys are made side by
# side (tools/ops/verdict_table.py cmd_keys) and the fast selection beside both (fast_select): by those seconds about one
# minute is left. THAT MINUTE IS SERIAL BY NATURE as a stage: which library, program and check runs at all is what the
# keys decide, so a compile started before them could be one the stores or the table already hold. Inside it the import
# walks, the digests and the rows are split over the cores.
#
# Results ($MOJOLEARN_RESULTS_DIR, persisted to R2 by tools/box_persist_run.sh): SUMMARY.md (line 3: checks: N passed: N
# failed: N not run: N; line 4: result: green | red: ...; lines 5-9: verdict compile|native|tools|adapters|forms: green (N) | red: ...
# | not in this suite | (tools in a tier, forms always) not run on a rented box, so a compile result reads apart from
# red tool tests; then each part, the first error per failed
# group and the reason per unit not run), native/ (results, logs, SUMMARY.md,
# REPORT.txt), tools/ (run_tool_tests.sh's logs and SUMMARY.txt), logs/<unit>.log, time/<unit>.txt, busy_cores.txt,
# compile-board/ (compile_board.tsv and .md: what each library of this job's library build cost; tools/ops/compile_board.py).
# Exit 0 when everything passed, 1 when anything failed, 3 when nothing failed but something was not run (or nothing was
# checked), 2 on a setup failure.
#
# job-preflight: the sha is a full commit the box's source repo holds, the suite is known, the steps script is here
set -u
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
TOOLS="$(cd "$(dirname "$SELF")/../.." && pwd)"
STEPS="$TOOLS/tools/ops/native_checks_steps.sh"
BASE=${CPU_CHECKS_HOME:-/root/cpu-checks}
SRC=$BASE/src
PRE=0; [ "${1:-}" = --preflight ] && { PRE=1; shift; }
SHA=${1:-${CPU_CHECK_SHA:-}}; SUITE=${2:-${CPU_CHECK_SUITE:-all}}; TIER=${3:-${CPU_CHECK_TIER:-suite}}
usage() { echo "usage: cpu_box_checks_job.sh <40-hex sha> [native|tools|all] [suite|compile|affected|main|release]" >&2; exit 2; }
[[ "$SHA" =~ ^[0-9a-f]{40}$ ]] || usage
case "$SUITE" in native|tools|all) ;; *) usage ;; esac
case "$TIER" in suite) ;; affected|main|release) SUITE=all ;; compile) SUITE=native ;; *) usage ;; esac
SINCE=${CPU_CHECK_SINCE:-}
[ -z "$SINCE" ] || [[ "$SINCE" =~ ^[0-9a-f]{7,40}$ ]] || usage
# ONE BOX PER TARGET (lane w645, 2026-12-23; tools/cpu_central.sh check --targets): RunPod's CPU flavors stop at 32
# vCPU, so a full rebuild of the three libraries (host identical, sm_80 fast, gfx942 fast) can run on three boxes at
# once, each building its own. CPU_CHECK_TARGETS (comma list of host, sm_80, gfx942; empty: every library the tier
# builds, as before) keeps the library units of the other targets out of this job: lib-cpu needs `host`,
# fastlib-<t> and fastchecks-<t> need <t>. A tier that runs checks needs the host library: without `host` only the
# compile tier is accepted. The boxes share R2's unit store (tools/ops/unit_store.py THE STORES).
LIB_TARGETS=${CPU_CHECK_TARGETS:-}
want_target() { [ -z "$LIB_TARGETS" ] || [[ ",$LIB_TARGETS," == *",$1,"* ]]; }
if [ -n "$LIB_TARGETS" ]; then
    for t in ${LIB_TARGETS//,/ }; do case "$t" in host|sm_80|gfx942) ;; *) usage ;; esac; done
    want_target host || [ "$TIER" = compile ] || { echo "cpu_box_checks_job.sh: CPU_CHECK_TARGETS=$LIB_TARGETS has no host: only the compile tier builds GPU-target libraries alone" >&2; exit 2; }
fi
export PATH="/root/.pixi/bin:$PATH"

if [ "$PRE" = 1 ]; then
    f=0
    if git -C "$SRC" cat-file -e "$SHA^{commit}" 2> /dev/null; then echo "PREFLIGHT ok $SHA is in $SRC"
    else echo "PREFLIGHT FAIL $SHA is not in $SRC (tools/cpu_central.sh check seeds it first)"; f=1; fi
    if [ -f "$STEPS" ]; then echo "PREFLIGHT ok steps script $STEPS"
    else echo "PREFLIGHT FAIL no $STEPS in the tools tree (tools/cpu_central.sh tools <sha>)"; f=1; fi
    command -v pixi > /dev/null && echo "PREFLIGHT ok pixi" || { echo "PREFLIGHT FAIL no pixi on the box"; f=1; }
    exit $f
fi

. "$TOOLS/tools/ops/box_cores_lib.sh"
RES=${MOJOLEARN_RESULTS_DIR:?cpu_box_checks_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
mkdir -p "$RES" && RES="$(cd "$RES" && pwd)"
mkdir -p "$RES/logs" "$RES/time" "$RES/rc" "$RES/native" "$RES/store-keys" "$BASE/ledger" "$BASE/wt"
TAG=$(basename "$RES")
say() { echo "[$(date -u +%H:%M:%S) cpu-box-checks] $*"; }
FILTER=${NC_FILTER:-*}; FILTER=${FILTER//%/*}
CORES=$(alloc_cores)

# ---- FREE DISK (lane w32-tools-audit, 2026-12-12) ----
# Box job cpc1-0101 ran the box down to 260 MB free mid-run, and nothing looked. Before the job starts and between its
# stages (each scheduler minute, disk_tick), free disk under DISK_PRUNE_GIB prunes what FINISHED jobs left whose results
# are persisted: a job is finished and persisted when tools/box_persist_run.sh no longer holds its
# <persist root>/active/<tag>.env (it is removed only after the job's final upload landed; a failed final keeps it,
# and so keeps the job's trees). Pruned: their worktrees $BASE/wt/<tag> (the check programs, the pixi environments,
# build/capi) and forms trees $BASE/forms/<tag> (left by jobs before the forms left the box, 2026-12-14); of the library stores $BASE/lib/<store>, every one but the newest
# host-* and the newest sm_89-* store, and only while no job holds the box's build lock (a store is written under it).
# Never pruned: the caches (AGENTS.md "Keep caches": $BASE/ts-cache, the toolchains, the rust target), the results
# directories (tools/cpu_central.sh summary reads them), a running job's trees. Under DISK_FLOOR_GIB after pruning:
# before any unit, the job stops (rc 2) naming the free space; between stages every unit still queued ends NOT RUN
# with that reason and the summary counts the red row `disk` (the running units finish).
DISK_FLOOR_GIB=${CPU_CHECKS_DISK_FLOOR_GIB:-20}
DISK_PRUNE_GIB=${CPU_CHECKS_DISK_PRUNE_GIB:-60}
PROOT=${BOX_PERSIST_ROOT:-$(dirname "$(dirname "${MOJOLEARN_PERSIST_RUNNER:-/root/box-persist/bin/box_persist_run.sh}")")}
DISK_RED=""; DISK_LAST=0
# The least free GiB over every filesystem a unit writes: the job trees ($BASE), the compiler's filesystem cache (the job
# worktree's pixi environment, share/max/cache/.mojo_cache: job cpc1-0101's ten checks stopped on "cannot write to file
# to filesystem cache"; resolved, so a linked environment on another disk is the one measured) and the temporary
# directory. A check that stops on a full disk anyway is a DISK row, never a check failure (native_checks_report.py).
disk_free_gib() {
    local p f min=""
    for p in "$BASE" "${WT:-$BASE}/.pixi/envs/default/share/max/cache" "${TMPDIR:-/tmp}"; do
        [ -e "$p" ] || continue
        f=$(df -Pk "$(readlink -f "$p")" 2> /dev/null | awk 'NR == 2 {printf "%d", $4 / 1048576}')
        [[ "$f" =~ ^[0-9]+$ ]] || continue
        { [ -z "$min" ] || [ "$f" -lt "$min" ]; } && min=$f
    done
    echo "$min"
}
disk_prune() {  # the trees of finished, persisted jobs; the library stores but the newest host and sm_89 ones
    local d tag store kept_host='' kept_sm89='' n=0
    for d in "$BASE"/wt/* "$BASE"/forms/*; do
        [ -d "$d" ] || continue
        tag=${d##*/}
        [ "$tag" != "$TAG" ] && [ "$tag" != rust-target ] && [ ! -e "$PROOT/active/$tag.env" ] || continue
        if [ "${d%/*}" = "$BASE/wt" ]; then
            ( flock 9; git -C "$SRC" worktree remove --force "$d" > /dev/null 2>&1 || rm -rf "$d"; git -C "$SRC" worktree prune ) 9> "$BASE/src.lock"
        else
            rm -rf "$d"
        fi
        n=$(( n + 1 )); say "disk: removed $d (job $tag finished, its results persisted)"
    done
    if [ -d "$BASE/lib" ] && ( exec 6>> "$BASE/build.lock" && flock -n 6 ) 2> /dev/null; then
        for store in $(ls -1td "$BASE"/lib/*/ 2> /dev/null); do
            store=${store%/}
            case "${store##*/}" in
                host-*) [ -n "$kept_host" ] || { kept_host=$store; continue; } ;;
                sm_89-*) [ -n "$kept_sm89" ] || { kept_sm89=$store; continue; } ;;
            esac
            rm -rf "$store"; n=$(( n + 1 )); say "disk: removed the library store $store (kept ${kept_host:-no host store} and ${kept_sm89:-no sm_89 store})"
        done
    fi
    say "disk: $n trees pruned, $(disk_free_gib) GiB free now"
}
# THE UNIT STORE IN THE DISK REPORT (2026-12-16). The box's unit store ($BASE/unit-store unless MOJOLEARN_UNIT_STORE
# names another: every front and unit any job built, by store key, tools/ops/unit_store.py) grows with every changed
# unit and is a cache: never pruned (AGENTS.md "Keep caches"). Nothing looked at it. Its size is now said where the
# free disk is judged low (the prune line, the red line) and once in SUMMARY.md, so a box filling up names it; the
# decision to move or clear it is a person's, never this job's. `du` over a few hundred large files; not on every tick.
unit_store_note() {
    local s=${MOJOLEARN_UNIT_STORE-$BASE/unit-store} kb
    [ -n "$s" ] || { echo "no unit store on this box"; return 0; }
    [ -d "$s" ] || { echo "the unit store $s is empty"; return 0; }
    kb=$(du -sk "$s" 2> /dev/null | awk 'NR == 1 {print $1}')
    if [[ "$kb" =~ ^[0-9]+$ ]]; then echo "the unit store $s holds $(( kb / 1048576 )) GiB (a cache: never pruned)"
    else echo "the unit store $s could not be measured (a cache: never pruned)"; fi
}
disk_guard() {  # <stage>: 0 when the free disk is at least the floor (pruning first when it is under DISK_PRUNE_GIB)
    local free
    free=$(disk_free_gib); [[ "$free" =~ ^[0-9]+$ ]] || return 0   # df unreadable: nothing to judge
    [ "$free" -ge "$DISK_PRUNE_GIB" ] || { say "disk: $free GiB free at $1, under $DISK_PRUNE_GIB GiB: pruning ($(unit_store_note))"; disk_prune; free=$(disk_free_gib); }
    [ "$free" -ge "$DISK_FLOOR_GIB" ] && return 0
    DISK_RED="disk: $free GiB free at $1, under the floor of $DISK_FLOOR_GIB GiB (CPU_CHECKS_DISK_FLOOR_GIB) after pruning every finished job's trees; $(unit_store_note)"
    say "$DISK_RED"
    return 1
}
disk_tick() {  # between stages, once a minute (sched_on_tick): under the floor, every unit still queued ends NOT RUN
    local now line name
    now=$(date +%s); [ $(( now - DISK_LAST )) -ge 60 ] || return 0
    DISK_LAST=$now
    disk_guard "minute $(( (now - START) / 60 ))" && return 0
    for line in ${QUEUE[@]+"${QUEUE[@]}"}; do
        IFS=$'\t' read -r name _ <<< "$line"
        echo "$DISK_RED" > "$RES/notrun/$name"
    done
    [ ${#QUEUE[@]} -eq 0 ] || say "disk: ${#QUEUE[@]} queued unit(s) end NOT RUN"
    QUEUE=()
}
mkdir -p "$BASE/wt" "$BASE/forms"
START=$(date +%s)
if ! disk_guard start; then
    printf '# CPU box checks %s suite %s tier %s\n\nchecks: 1  passed: 0  failed: 1  not run: 0\nresult: red: %s\n\n## first error per failed group\n- %s\n' \
        "${SHA:0:10}" "$SUITE" "$TIER" "$DISK_RED" "$DISK_RED" > "$RES/SUMMARY.md"
    cat "$RES/SUMMARY.md"
    exit 2
fi
TOTAL_KB=$(alloc_mem_total_kb)
BUDGET_KB=$(( TOTAL_KB * 85 / 100 ))
START=$(date +%s)
# A JOB THAT REACHES ITS CAP SAYS WHAT IT LEAVES (lane w645, 2026-12-23; round 5 ended at its cap with no word of what
# had been built). The queue sends TERM to every process of the job at its cap (tools/gpu_queue_box.sh killall_job;
# the persist wrapper kills what is left 10 s later). Each library build ends with its own lines at the same TERM
# (tools/ops/unit_store.py run_watched: finished and stored, finished and not stored, compiling, never started); this
# trap waits a few seconds for them, prints them as the job's last lines, and writes a red SUMMARY.md naming the stop
# when the job had none yet. Units run in subshells, which do not keep this trap.
# WHAT A KILLED JOB KEEPS (audit w670a): the box's records the next box plans from (THE HISTORY of the library
# compiles, the record of check-program compiles, the measured unit peaks) are copied into the results on TERM too, so
# the persist wrapper's final upload carries them; round 6's records stayed on the deleted box. Each is a copy of a
# file the box keeps (seconds of cp, no tool run).
keep_records() {
    [ ! -s "${MOJOLEARN_COMPILE_HISTORY:-}" ] || cp "$MOJOLEARN_COMPILE_HISTORY" "$RES/compile_history.tsv" 2> /dev/null
    [ ! -s "${TSC:-}/compile-costs.tsv" ] || cp "$TSC/compile-costs.tsv" "$RES/compile-costs.tsv" 2> /dev/null
    # (the checks' shapes that record was last planned at: native_testsuite_groups.py THE CHECKS' SHAPES)
    [ ! -s "${TSC:-}/compile-costs.tsv.shapes" ] || cp "$TSC/compile-costs.tsv.shapes" "$RES/compile-costs.tsv.shapes" 2> /dev/null
    return 0
}
on_job_term() {
    trap - TERM INT
    local f u any=0 mins=$(( ( $(date +%s) - START ) / 60 ))
    keep_records
    say "STOPPED by TERM after $mins min (the queue's cap, or a cancel); what each library build had done:"
    sleep "${CPU_CHECKS_TERM_SETTLE_S:-3}"
    for f in "$RES"/logs/lib-cpu.log "$RES"/logs/libcore-cpu.log "$RES"/logs/fastlib-*.log; do
        [ -f "$f" ] || continue
        u=$(basename "$f" .log); any=1
        if grep -q '^unit_store: .*: STOPPED (' "$f"; then
            grep -a -A6 '^unit_store: .*: STOPPED (' "$f" | while IFS= read -r l; do say "  $u: ${l#unit_store: }"; done
        else
            say "  $u: $(grep -a -E '^unit_store: .*(put at once|: libraries [0-9]+: )' "$f" | tail -n 1 | cut -c1-240)"
        fi
    done
    [ "$any" = 1 ] || say "  no library build had started"
    say "every library that finished is in the stores (tools/ops/unit_store.py A FINISHED UNIT IS STORED AT ONCE): the next run fetches it and builds only the rest"
    if [ ! -s "$RES/SUMMARY.md" ]; then
        { printf '# CPU box checks %s suite %s tier %s\n\nchecks: 1  passed: 0  failed: 1  not run: 0\n' "${SHA:0:10}" "$SUITE" "$TIER"
          printf 'result: red: stopped by TERM after %d min (the job'"'"'s cap or a cancel); each library build'"'"'s last lines below\n\n## stopped\n' "$mins"
          grep -a -h -A6 '^unit_store: .*: STOPPED (' "$RES"/logs/*.log 2> /dev/null | sed 's/^/    /'; } > "$RES/SUMMARY.md"
    fi
    # (audit w670a: a stopped job states its busy cores of total too, AGENTS.md hard rules; the minute records so far)
    if declare -F sched_busy_report > /dev/null; then
        u=$(sched_busy_report "$RES/busy_cores.txt" "$RES/busy_reasons.tsv" "$CORES" 2> /dev/null)
        say "$u"; printf -- '- %s\n' "$u" >> "$RES/SUMMARY.md"
        u=$(sched_idle_report "$RES/busy_reasons.tsv" "$CORES" "${UNITS_AT:-0}")
        say "$u"; printf -- '- %s\n' "$u" >> "$RES/SUMMARY.md"
    fi
    exit 143
}
trap on_job_term TERM
# THE BUDGET (lane w670, round 6's question "503 GB box, 202.7 GiB budget?"): the allocation's memory is the host's
# MemTotal capped by the cgroup's memory.max (box_cores_lib.sh alloc_mem_total_kb), as its cores are the cgroup's, never
# the host's: the RunPod flavor cpu3m "32 vCPU 256 GB" runs in a 256 GB (238.4 GiB) cgroup on a 503 GB host, and 85% of
# 238.4 GiB is the 202.7 GiB budget. The 15% left is the margin for what no ledger entry counts (the job's own shell and
# Python steps, the page cache the compilers read through, a compile above its measured peak). Said once here, both
# numbers, so a budget that does not follow the flavor is seen
HOST_KB=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2> /dev/null)
say "sha $SHA suite $SUITE on $(hostname): $CORES cores, $(( TOTAL_KB / 1048576 )) GiB ($([ "${HOST_KB:-0}" -gt "$TOTAL_KB" ] 2> /dev/null && echo "the cgroup's memory.max; the host shows $(( HOST_KB / 1048576 )) GiB" || echo "the host's MemTotal: no lower cgroup limit")), memory budget $(( BUDGET_KB / 1048576 )) GiB (85%), tools tree $TOOLS at $(git -C "$TOOLS" rev-parse --short=10 HEAD 2> /dev/null)"
[ -x /usr/bin/time ] || { apt-get install -y -q time > "$RES/logs/apt-time.log" 2>&1 || say "/usr/bin/time unavailable: peaks not measured, estimates stay at their defaults"; }

# the commit's own worktree (tools/cpu_central.sh check seeded the commit into $SRC)
WT=$BASE/wt/$TAG
( flock 9; git -C "$SRC" worktree prune; git -C "$SRC" worktree add -q --detach --force "$WT" "$SHA" ) 9> "$BASE/src.lock" \
    > "$RES/logs/worktree.log" 2>&1 || { say "worktree of $SHA failed: $(tail -n 3 "$RES/logs/worktree.log")"; exit 2; }
cd "$WT" || exit 2
# Fixture cases are tracked as one archive each (tools/fixture_packs.py): recreate the case directories.
[ -f tools/fixture_packs.py ] && python3 tools/fixture_packs.py unpack
say "worktree $WT; pixi install (default)"
pixi install --locked -e default > "$RES/logs/pixi-install.log" 2>&1 \
    || { say "pixi install failed: $(tail -n 5 "$RES/logs/pixi-install.log")"; exit 2; }
# The box image's python3 is older than the steps need, so the pixi env's python runs them.
[ -x "$WT/.pixi/envs/default/bin/python3" ] && export PATH="$WT/.pixi/envs/default/bin:$PATH"

# ---- the tier's selection (THE TIERS above; tools/ops/check_tiers.py select) ----
TIERS=$BASE/tiers; TSC=${NC_TS_CACHE-$BASE/ts-cache}
SEL_FILE=""; ADAPTERS_SEL=""
mkdir -p "$TIERS" "$RES/tiers" "$RES/plan"
if [ "$TIER" != suite ] && [ "$TIER" != compile ]; then
    [ -n "$SINCE" ] || [ "$TIER" = release ] || SINCE=$(python3 tools/ops/check_tiers.py since --store "$TIERS" 2> /dev/null)
    python3 tools/ops/check_tiers.py select --sha "$SHA" ${SINCE:+--since "$SINCE"} --tier "$TIER" --column cpu \
        --out "$RES/tiers" > "$RES/logs/select.log" 2>&1 || { say "selection failed: $(tail -n 5 "$RES/logs/select.log")"; exit 2; }
    grep -v '^  SELECT ' "$RES/logs/select.log" | while IFS= read -r l; do say "$l"; done
    SEL_FILE="$RES/tiers/native.txt"; ADAPTERS_SEL=$(tr -d ' \n' < "$RES/tiers/adapters.txt")
    # (Removed 2026-12-14, lane w131-tools-off-box: the tiers' tool test files (tiers/tools.txt) and THE LIGHT FORMS
    # TIER's unit `forms` (tiers/forms.txt, verdict-table/run-forms.txt; lanes w18-stub and w22-tools). Both are our
    # own tooling's tests and run on the laptop before every push (header).)
fi

# ---- plan (the steps script's plan step: planned.txt) ----
case "$SUITE" in native) IN_SUITE=checks ;; *) IN_SUITE=all ;; esac
if [ "$SUITE" != tools ] && [ "$TIER" != compile ]; then
    IN_SUITE=$IN_SUITE IN_FILTER=$FILTER IN_FILTER_FILE="$SEL_FILE" IN_COLUMN=cpu bash "$STEPS" plan > "$RES/logs/plan.log" 2>&1 \
        || { say "plan failed: $(tail -n 5 "$RES/logs/plan.log")"; exit 2; }
    cp planned.txt "$RES/plan/"
fi
DO_NATIVE=0; DO_TOOLS=0
case "$SUITE" in native) DO_NATIVE=1 ;; tools) DO_TOOLS=1 ;; all) DO_NATIVE=1; DO_TOOLS=1 ;; esac
# A TIER RUNS NO TOOL TESTS (header; AGENTS.md part 5): only the suites tools and all, asked for by name, run them here
TOOLS_OFF_BOX="not run on a rented box (AGENTS.md part 5); run on the laptop before the push"
[ "$TIER" = suite ] || { DO_TOOLS=0; say "tools: $TOOLS_OFF_BOX"; }
# TIER compile (THE STAGE ORDER, header): the library units only; no check program, no adapter, no verify smoke
COMPILE_ONLY="the compile tier compiles the library units only (check <sha> compile; THE STAGE ORDER)"
[ "$TIER" != compile ] || { DO_NATIVE=0; say "native checks, adapters, verify smoke: not run: $COMPILE_ONLY"; }

# ---- THE EVIDENCE TABLE (tools/ops/verdict_table.py): run.txt is what this job compiles and runs ----
# Every tier keys the rows it considers (the planned native checks; the selected adapters, every adapter for main and
# release; every verify unit for the release, the verify smoke for affected and main) and runs only those whose key is
# stale or missing in the box's
# table; a carried native check's stored result is written, marked reused. The plan is printed before any unit starts.
RUN_FILE=""
# THE FORM OF THE CHECK PROGRAMS, DECIDED ONCE HERE (lane w48-finish, wave46-cross item 1): the verdict keys
# (`verdict_table.py keys` -> native_testsuite_cache.check_fields) and the build (native_testsuite.sh build) both read
# NC_TS_FORM, so it is decided before the keys and exported to both. This job always has the column's library for the
# front programs when it builds any: a tier queues lib-cpu with every build (THE TIERS' LIBRARY below), the suite tier
# links the library there or builds it first (libcore-cpu), and the build is told so (NC_TS_LIB_LATER). So the form is
# the front unless the operator exported NC_TS_FORM=core; native_testsuite.sh build refuses (rc 2) rather than build
# another form than this one, and when the library build fails the front checks end NOT RUN (lib_ready), never re-keyed.
export NC_TS_FORM=${NC_TS_FORM:-front}
case "$NC_TS_FORM" in front|core) ;; *) say "NC_TS_FORM=$NC_TS_FORM is neither front nor core"; exit 2 ;; esac
say "check programs: form $NC_TS_FORM (decided once, before the evidence keys; the build uses the same)"
TABLE=$TIERS/table; EV=$RES/verdict-table; PLAN_UNITS=""
# fast_select: which fast check programs this job compiles (THE FAST CHECKS' PROGRAMS below; read there from its files).
# It reads the sources and no key, so a tier runs it in the background beside the keys step; its status is in fast-select.rc
FAST_PASS=${CPU_CHECK_FAST_PASS:-0}; FAST_SELECT_PID=""; fast_want=none
case "$TIER" in release) fast_want=all ;; affected|main) fast_want=reach ;; esac
[ "$FAST_PASS" != 1 ] || [ "$TIER" = suite ] || fast_want=all
fast_select() {
    [ "$fast_want" != none ] || return 0
    mkdir -p "$RES/fast-checks"
    python3 tools/ops/check_tiers.py fast --out "$RES/fast-checks" \
        $([ "$fast_want" = reach ] && echo "--sha $SHA${SINCE:+ --since $SINCE}") > "$RES/logs/fast-select.log" 2>&1
    echo $? > "$RES/fast-checks/fast-select.rc"
}
BUILD_SOURCES_OK=0   # tools/ops/write_build_sources.sh wrote the build's generated sources (a tier; THE FAST CHECKS' PROGRAMS)
PLAN_OK=0; PLAN_ADAPTERS=""   # the first evidence plan succeeded; the adapters it considered
BUILT_BYTES=""                # the built library's record, once lib-cpu is done (THE SECOND PLAN)
PLAN_TESTS_S=0                # the evidence plan's seconds of the checks this tier runs (THE CAP FROM THE PLAN)
[ ! -f "$RES/plan/planned.txt" ] || cp "$RES/plan/planned.txt" "$RES/plan/run.txt"
if [ "$TIER" != suite ] && [ "$TIER" != compile ]; then
    mkdir -p "$EV" "$RES/native/results"
    # release: every unit's verify lanes, unless the plan carries them (a failed plan: every unit); affected and main:
    # the verify smoke's unit when the plan runs it (VERIFICATION IS RECORDED ONCE, AT THE RELEASE above; a failed plan:
    # the smoke's unit, from the keys; no keys: no lane, the refusals and the tamper check still run)
    if [ "$TIER" = release ]; then PLAN_UNITS=all; else PLAN_UNITS=none; fi
    # a new box: the table starts from the commit's committed copy (the last all-green state merged to main)
    ( flock 9; [ -f "$TABLE/verdicts.tsv" ] || [ ! -f docs/tests/latest/verdicts.tsv ] \
        || { mkdir -p "$TABLE" && cp -R docs/tests/latest/. "$TABLE/"; } ) 9> "$TIERS/table.lock"
    # the keys stage the source closure, so the sources a build writes exist first (2026-12-13, job cpc1-0001 on a new
    # box: "unresolved import ... core.unicode_printable_generated", no keys and no library). A failure here shows as
    # the keys' failure below, with its line in logs/build-sources.log.
    if bash tools/ops/write_build_sources.sh cpu_box_checks_job > "$RES/logs/build-sources.log" 2>&1; then
        BUILD_SOURCES_OK=1
    else
        say "the build-written sources failed (logs/build-sources.log)"
    fi
    fast_select &   # (beside the keys: BEFORE THE FIRST UNIT, header)
    FAST_SELECT_PID=$!
    ts_flags=$(bash tools/ops/native_testsuite.sh flags cpu)
    if python3 tools/ops/verdict_table.py keys --sha "$SHA" --tier "$TIER" --names "$RES/plan/planned.txt" \
            --adapters all --flags "$ts_flags" --timeout "${NC_TIMEOUT:-900}" --unit-keys-out "$EV/unit-keys.json" \
            --unit-reach-out "$EV/unit-reach.json" --unit-shapes-out "$EV/unit-shapes.json" --lib-facts-out "$EV/lib-facts.json" \
            --out "$EV/keys.tsv" > "$RES/logs/keys.log" 2>&1; then
        say "$(grep -m 1 '^verdict_table keys' "$RES/logs/keys.log")"
        # the verify smoke's unit, named in its row's note (verdict_table.py smoke_note: `smoke unit <unit> (N lanes)`)
        SMOKE_UNIT=$(awk -F'\t' '$1 == "verify-smoke" && $2 == "cpu" && $4 ~ /^smoke unit / {split($4, w, " "); print w[3]}' \
            "$EV/keys.tsv" 2> /dev/null)
        [ "$TIER" = release ] || PLAN_UNITS=${SMOKE_UNIT:-none}
        # (the adapters this tier considers: the second plan, bytes_replan, asks with the same list)
        PLAN_ADAPTERS=$([ "$TIER" = affected ] && echo "$ADAPTERS_SEL" || echo all)
        if python3 tools/ops/verdict_table.py plan --keys "$EV/keys.tsv" --table "$TABLE" --out "$EV" --cores "$CORES" \
                --native "$RES/plan/planned.txt" --adapters "$PLAN_ADAPTERS" \
                $([ "$TIER" = affected ] || echo --units all) $([ "${CPU_CHECK_ALL:-0}" = 1 ] && echo --all) \
                --results "$RES/native/results" > "$RES/logs/evidence-plan.log" 2>&1; then
            PLAN_OK=1
            cp "$EV/run-native.txt" "$RES/plan/run.txt"
            ADAPTERS_SEL=$(tr -d ' \n' < "$EV/run-adapters.txt")
            # the verify units that really run: the release's stale or missing units, or the verify smoke's unit
            # (affected and main) when its row's key moved; none
            PLAN_UNITS=$(tr -d ' \n' < "$EV/run-units.txt")
        else
            say "the evidence plan failed (logs/evidence-plan.log): every considered row runs"
        fi
        grep '^EVIDENCE' "$RES/logs/evidence-plan.log" 2> /dev/null | while IFS= read -r l; do say "$l"; done
        # THE CAP FROM THE PLAN (lane w32-tools-audit, 2026-12-12; tools/gpu_queue_box.sh runner): the evidence plan's
        # estimate (EVIDENCE seconds: the native checks' runs over the cores, the slowest adapter; no compile, lane w976)
        # is the tier's test seconds of THE PLAN OF THE LIBRARY BUILDS below (lane w645), which owns every compile's
        # seconds, the library's and the check programs' (compile_sched.py ONE OWNER), and writes the cap
        psecs=$(sed -n 's/^EVIDENCE seconds \([0-9]*\)$/\1/p' "$RES/logs/evidence-plan.log" 2> /dev/null | tail -n 1)
        [[ "${psecs:-}" =~ ^[0-9]+$ ]] && PLAN_TESTS_S=$psecs
    else
        rm -f "$EV/keys.tsv"
        say "the evidence keys failed (logs/keys.log): every considered row runs and the table is not updated"
    fi
    RUN_FILE="$RES/plan/run.txt"
fi

# ---- THE TEST ENVIRONMENT (lane w32-tools-audit, 2026-12-12; audit w984a, 2026-12-28) ----
# One installer: the tools unit, the only unit that uses it (the suites tools and all), installs it at its start (run_unit),
# beside the compiles; a failed install ends the unit NOT RUN with the install's last lines. It was installed here before
# any unit, for the adapters unit too, whose Python runner went on 2026-12-14: the C program needs none. In round r51 that
# install held the 32 cores for 4 min 8 s (14:38 to 18:46 of the job) with nothing else running

# ---- the units: name<TAB>class<TAB>estimate kB; the command is built by run_unit from the name ----
GIB=1048576
peak_of() {  # <class> <default kB>: the largest of the last 3 measured peaks of that class on this box, else the default
    local v; v=$(awk -F'\t' -v c="$1" '$1 == c && $2 ~ /^[0-9]+$/ {a = b; b = d; d = $2} END {m = a; if (b > m) m = b; if (d > m) m = d; if (m > 0) print m}' "$BASE/peaks.tsv" 2> /dev/null)
    [[ "$v" =~ ^[0-9]+$ ]] && [ "$v" -gt 0 ] && echo "$v" || echo "$2"
}
peak_src() {  # <class>: where its estimate comes from
    local n; n=$(awk -F'\t' -v c="$1" '$1 == c && $2 ~ /^[0-9]+$/ {n++} END {print n + 0}' "$BASE/peaks.tsv" 2> /dev/null)
    [ "${n:-0}" -gt 0 ] && echo "measured on this box, largest of the last $(( n < 3 ? n : 3 )) of $n in peaks.tsv$(own_gate_note "$1")" || echo "default, not yet measured$(own_gate_note "$1")"
}
own_gate_note() {  # <class>: what its start reservation is (THE START RESERVATION OF A UNIT WITH ITS OWN GATE, below)
    case "$1" in lib-cpu|build-cpu|fastlib|fastchecks) echo "; to start with, at most $(( START_CAP_KB / GIB )) GiB: each of its compiles is then reserved at its own carried peak" ;; esac
}
# THE START RESERVATION OF A UNIT WITH ITS OWN GATE (lane w873, 2026-12-25). lib-cpu, build-cpu, fastlib-<t> and
# fastchecks-<t> admit each of their compiles themselves, by that compile's carried peak, and rewrite their ledger entry
# to what those reserve, never below what the unit started with (box_mem_sched.sh UNIT MEMORY THAT GROWS). So what they
# start with is only the room of their first compile, and a floor for their whole life. In round r41 it was the class's
# largest of the last three jobs: 56.1 GiB for lib-cpu, 58.4 for build-cpu, 58.0 for each fastlib, the peak of the unit
# `prep` before it was cut (it now compiles at 1.0 to 9.5 GiB), and 11.1 for each fastchecks: 194.7 of the 202.7 GiB
# budget held by floors, fastlib-gfx942 waiting 29 minutes for its 58.0 and holding it against every check slice. Now
# the class's measured peak counts up to START_CAP_KB, the stated default of a compile never measured (compile_sched.py
# UNMEASURED_PEAK_GIB), which is also the start of a class never measured (it was 40 and 24 GiB, the one-piece
# library's): a stale figure can never be a floor above it, and nothing starts that the gate would not admit. (Lane
# w976, 2026-12-28: 2 GiB, the median compile; it was 10, the largest one ever, and the four units of a job that wait
# side by side for their first compile core held 40 GiB of the budget for nothing.) A first compile that needs more
# raises its unit's entry as it is admitted
START_CAP_KB=$(( 2 * GIB ))
start_est() { local v; v=$(peak_of "$1" "$START_CAP_KB"); [ "$v" -le "$START_CAP_KB" ] || v=$START_CAP_KB; echo "$v"; }
QUEUE=()      # pending unit lines, in start order
# (a fourth field `lock`: the unit compiles the core, so tools/ops/box_mem_sched.sh admits it only with the box's build
# lock taken in the same decision as its memory; THE BUILD LOCK there, lane w8-boxlock)
# (a tier compiles only what it runs: run.txt; with every planned check's verdict reused there is nothing to build)
NEED_BUILD=0
[ "$DO_NATIVE" = 1 ] && [ -s "$RES/plan/run.txt" ] && NEED_BUILD=1
# THE CORES OF A UNIT (lane w670; ONE TOTAL by audit w670a; tools/ops/box_mem_sched.sh header): build-cpu's check
# programs each hold one of the box's compile cores (tools/ops/compile_sched.py ONE TOTAL, priority 1: after the host
# library, before the GPU-target work), so the unit is `jobs=0`; its memory is its largest compile's measured peak and
# its own gate grows its ledger entry by each program's measured peak
[ "$NEED_BUILD" = 1 ] && QUEUE+=("build-cpu	build-cpu	$(start_est build-cpu)	lock	jobs=0")
# THE LINKED CHECKS (lane parity-link, 2026-12-11; tools/ops/native_testsuite.sh header): the check files that import
# mojo_api link the CPU column's C library and compile no core, so they are a unit of their own beside build-cpu,
# outside the build lock, reserving one linked compile's peak (NC_TS_LINK_PEAK_MB, default 3000 MB: an estimate until
# this box records link-cpu in peaks.tsv) per concurrent compile: LINK_JOBS = min(cores, budget / that peak). The
# library is MOJOLEARN_LIB_DIR's (default the worktree's build/capi); when it is not there the unit is libcore-cpu: it
# first builds the library (tools/ops/capi_build.sh --split, under the box's build lock like every core compile, a
# core-sized reservation: 40 GiB until measured), then links. The check slices start when build-cpu AND the link unit
# are done, so a linked check is never run before its program exists.
LINK_LIB_DIR=${MOJOLEARN_LIB_DIR:-$WT/build/capi}
LINK_PEAK=$(peak_of link-cpu $(( ${NC_TS_LINK_PEAK_MB:-3000} * 1024 )))
LINK_JOBS=$(( BUDGET_KB / LINK_PEAK )); [ "$LINK_JOBS" -le "$CORES" ] || LINK_JOBS=$CORES; [ "$LINK_JOBS" -ge 1 ] || LINK_JOBS=1
# THE LINKED COMPILES ARE DEALT, NOT RESERVED WHOLE (lane w670). Round 6's 93.8 GiB hold was link-cpu's single estimate,
# LINK_JOBS x LINK_PEAK = 32 x 3000 MB (the default: no link-cpu row in that box's peaks.tsv), reserved before one linked
# compile could start; for an hour it kept four 2.0 GiB check slices waiting (box_mem_sched.sh BACKFILL). The unit is now
# `each=LINK_JOBS` over ONE compile's peak: it starts as soon as one compile's memory and one core are free, with as
# many compiles as the cores and the memory then allow (SCHED_UNIT_JOBS, passed as NC_LINK_JOBS), and reserves that
# many peaks; LINK_JOBS is its most
LINK_LINE="link-cpu	link-cpu	$LINK_PEAK	each=$LINK_JOBS"
LINK_UNIT=""
# THE TIERS' LIBRARY (unit lib-cpu, a lock unit: tools/ops/check_tiers.py lib): the box's store
# $BASE/lib/host-identical keeps the last split library built here, and only the units whose reuse key moved are
# rebuilt (none: no compile at all), then the library is copied into this job's tree; the linked checks (link-cpu) and
# the adapters (unit adapters) are queued when it is ready. Needed when this job runs a check or an adapter.
LIB_STORE=$BASE/lib/host-identical
# BUILT LIBRARIES REUSED ACROSS JOBS (2026-12-16; tools/ops/unit_store.py THE STORES, level 1): the box's unit store,
# the directory the release build (tools/ops/capi_release_build_job.sh) reads and fills too, so a front or unit either
# job built is copied by the other by its store key, not compiled; unless the caller named a store, or none (empty)
export MOJOLEARN_UNIT_STORE="${MOJOLEARN_UNIT_STORE-$BASE/unit-store}"
LIB_QUEUED=0
if [ "$TIER" = compile ]; then
    # THE STAGE ORDER (header): the library units are the whole job. The build-written sources first, as the evidence
    # keys' step writes them in the other tiers: the fast libraries start beside lib-cpu and build with --no-generate
    # (audit w590a: in this tier nothing wrote them before the fast builds' staging)
    if bash tools/ops/write_build_sources.sh cpu_box_checks_job > "$RES/logs/build-sources.log" 2>&1; then
        BUILD_SOURCES_OK=1
    else
        say "the build-written sources failed (logs/build-sources.log): lib-cpu says why in its own log"
    fi
    if want_target host; then   # (ONE BOX PER TARGET: a GPU-target box of the compile tier builds its library alone)
        LINK_LIB_DIR=$WT/build/capi; LIB_QUEUED=1
        # (jobs=0: its compiles each take one of the box's compile slots, which the scheduler counts: THE CORES OF A UNIT)
        QUEUE+=("lib-cpu	lib-cpu	$(start_est lib-cpu)	lock	jobs=0")
    fi
elif [ "$TIER" != suite ]; then
    if { [ "$DO_NATIVE" = 1 ] && [ -s "$RES/plan/run.txt" ]; } || [ -n "$ADAPTERS_SEL" ]; then
        LINK_LIB_DIR=$WT/build/capi
        [ "$DO_NATIVE" = 1 ] && [ -s "$RES/plan/run.txt" ] && LINK_UNIT=link-cpu
        LIB_QUEUED=1
        QUEUE+=("lib-cpu	lib-cpu	$(start_est lib-cpu)	lock	jobs=0")
    fi
elif [ "$DO_NATIVE" = 1 ] && [ -s "$RES/plan/planned.txt" ]; then
    if [ -f "$LINK_LIB_DIR/libmojolearn_core.so" ] || [ -f "$LINK_LIB_DIR/libmojolearn_core.dylib" ]; then
        LINK_UNIT=link-cpu; QUEUE+=("$LINK_LINE")
    else
        LINK_UNIT=libcore-cpu; LIBCORE_EST=$(peak_of libcore-cpu $(( 40 * GIB )))
        # its link half stays inside that reservation, on as many cores
        LIBCORE_LINK_JOBS=$(( LIBCORE_EST / LINK_PEAK )); [ "$LIBCORE_LINK_JOBS" -le "$LINK_JOBS" ] || LIBCORE_LINK_JOBS=$LINK_JOBS
        [ "$LIBCORE_LINK_JOBS" -ge 1 ] || LIBCORE_LINK_JOBS=1
        QUEUE+=("libcore-cpu	libcore-cpu	$LIBCORE_EST	lock	jobs=$LIBCORE_LINK_JOBS")
    fi
fi
# THE FAST LIBRARIES (header): lock units beside the others, their compiles counted with the CPU library's under the
# box's cores and memory (tools/ops/capi_split.py BoxLedger). With no unit store every unit would compile in every job:
# then none is queued, and it is said
FAST_LIBS=()
# (CPU_CHECK_FAST_PASS=1, THE FAST CHECKS' PROGRAMS below: any tier builds the fast libraries into the box's store, from
# which THE PRE-FREEZE GPU PASS's LIBRARIES, after sched_loop, packs this box's bytes for the pass)
if { [ "$TIER" = main ] || [ "$TIER" = compile ] || { [ "$FAST_PASS" = 1 ] && [ "$TIER" != suite ]; }; } && [ -n "$MOJOLEARN_UNIT_STORE" ]; then
    for t in sm_80 gfx942; do want_target "$t" && FAST_LIBS+=("$t"); done  # the release's fast sets (capi_wheel.py MODES_OF)
elif [ "$TIER" = main ] || [ "$TIER" = compile ] || [ "$FAST_PASS" = 1 ]; then say "no unit store (MOJOLEARN_UNIT_STORE is empty): the fast libraries are not built in this job"; fi
for t in ${FAST_LIBS[@]+"${FAST_LIBS[@]}"}; do QUEUE+=("fastlib-$t	fastlib	$(start_est fastlib)	lock	jobs=0"); done
# THE FAST CHECKS' PROGRAMS (lane w503, 2026-12-18; header): units fastchecks-<target>, tools/ops/fast_checks_build.sh,
# the release build's own compile and pack. `release` always; `affected` and `main` when the change since SINCE reaches
# a fast program (tools/ops/check_tiers.py fast --sha --since: fast-reach.txt); every tier with CPU_CHECK_FAST_PASS=1
# (tools/cpu_central.sh check ... --fast-pass: the set the pre-freeze GPU pass runs, tools/ops/fast_pass.sh). They are
# lock units beside the others, their compiles admitted by memory within the same ledger; their sets go to the box's
# store ($BASE/fast-check-sets, by content: tools/ops/fast_check_sets.py), from which the release build takes them when
# the program inputs are the same
FAST_PROGS=(); FAST_RED=""; FAST_NOTE=""
if [ "$fast_want" != none ]; then
    # (started beside the keys step; the compile tier has none and selects here)
    if [ -n "$FAST_SELECT_PID" ]; then wait "$FAST_SELECT_PID"; else fast_select; fi
    if [ "$(cat "$RES/fast-checks/fast-select.rc" 2> /dev/null)" != 0 ]; then
        FAST_RED="the fast checks could not be selected (logs/fast-select.log): $(tail -n 1 "$RES/logs/fast-select.log" | cut -c1-200)"
    elif [ "$fast_want" = reach ] && ! grep -qx 'reached: yes' "$RES/fast-checks/fast-reach.txt" 2> /dev/null; then
        FAST_NOTE="not compiled: $(sed -n 's/^why: //p' "$RES/fast-checks/fast-reach.txt" 2> /dev/null | cut -c1-240)"
    elif ! grep -q . "$RES/fast-checks/fast-run.txt" 2> /dev/null; then
        FAST_NOTE="not compiled: the cover names no check (logs/fast-select.log)"
    elif [ "$BUILD_SOURCES_OK" != 1 ]; then
        FAST_RED="the build-written sources failed (logs/build-sources.log): no fast program can compile"
    else
        for t in sm_80 gfx942; do want_target "$t" && FAST_PROGS+=("$t"); done   # tools/ops/check_tiers.py FAST_TARGETS
        FAST_NOTE="$(grep -m 1 '^FAST CHECKS: ' "$RES/logs/fast-select.log" | cut -c1-200)$([ "$fast_want" = reach ] \
            && echo "; $(grep -m 1 '^FAST REACH: ' "$RES/logs/fast-select.log" | cut -c1-200)")"
    fi
    say "fast check programs: ${FAST_RED:-$FAST_NOTE}"
fi
# (THE CORES OF A UNIT, ONE TOTAL by audit w670a: like build-cpu's, its programs each hold one of the box's compile
# cores, at priority 3, the last of THE ORDER OF WORK: compile-only evidence, in the cores the host library, the CPU
# check programs, the tests and the GPU-target libraries leave. Before (round 6), each of the two ran up to the box's
# cores of compilers beside build-cpu's and the library's)
for t in ${FAST_PROGS[@]+"${FAST_PROGS[@]}"}; do QUEUE+=("fastchecks-$t	fastchecks	$(start_est fastchecks)	lock	jobs=0"); done
# the pre-freeze GPU pass opens the CPU column's library beside the fast one (device='cpu'): built here too, and copied
# into the pass's library directories (THE PRE-FREEZE GPU PASS's LIBRARIES)
if [ "$FAST_PASS" = 1 ] && [ "$TIER" != suite ] && [ "$LIB_QUEUED" = 0 ] && want_target host; then
    LINK_LIB_DIR=$WT/build/capi; LIB_QUEUED=1
    QUEUE+=("lib-cpu	lib-cpu	$(start_est lib-cpu)	lock	jobs=0")
fi
# THE BOX'S COMPILE CORES AND THE PLAN OF THE LIBRARY BUILDS (lane w645, 2026-12-23; round 5: three library builds,
# 75 one-thread compilers on 32 cores, nothing finished early and each compiler's own CPU seconds rose about twentyfold,
# tools/ops/compile_sched.py THE BOX'S COMPILE CORES). Every library compile of this job's library units (lib-cpu,
# libcore-cpu, fastlib-<t>) waits for one of the box's $CORES compile cores ($BASE/compile-slots, shared with every
# job on the box), so at most $CORES library compilers run at once: the host library first (priority 0: the native
# checks, the adapters and the verify smoke need it, and they start the moment it is done), longest first by THE
# HISTORY's compiler seconds; the GPU-target libraries (priority 1, compile-only evidence) take the cores it leaves and
# go on beside the tests at `nice -n 10`, so a check or a test that wants a core has it first (the fast check
# programs, fastchecks-<t>, compile-only evidence too, at the same nice). SERIAL BY NATURE stays as it was: one
# compiler process per unit. THE PLAN (compile_sched.py plan, over this box's history $BASE/compile_history.tsv and the
# worktree's unit map; every unit of each library counted, an upper bound: which ones the stores hold is known only
# inside each build) prints, before any unit starts, each library's recorded seconds, when it should be done, the
# expected busy cores over time and THE CAP: (staging + the simulated compiles + this tier's evidence-plan seconds) x
# 1.5 + 20 min, written to the queue's $GQ_JOB_DIR/cap_min (the queue only raises a cap, never past its plan_max_cap;
# tools/gpu_queue_box.sh runner). Before, the library counted a fixed 3600 s in main and release, and the compile and
# affected tiers kept the 180-minute submit cap whatever they had to build.
# THE CHECK PROGRAMS' COMPILES (audit w645a): the native check programs compile through native_testsuite.sh's own
# own compiler lines (pixi run, the compiler, its build command), not through the slot wrapper (a wait there would land in the seconds that size the check
# programs, and so in their keys); the library compiles count those running compiles as held cores
# (compile_sched.py THE CHECK PROGRAMS' COMPILES ON THE SAME CORES), so the box runs about $CORES compilers in all.
# THE STAGING THE PLAN COUNTS (audit w645a): the seconds of this box's last library builds from this point to their
# first compile (the store's keys and fetch, capi_split's prepare: the longest of the job's builds, which run side by
# side), measured at the end of each job into $BASE/plan_staging_s (below, after sched_loop) as "<before this point>
# <after it>"; the plan here takes the second (the minutes before this point are added as elapsed), the submit's plan
# (tools/cpu_central.sh plan_cap) both. No measurement yet: compile_sched.py STAGING_S.
PLAN_AT=$(( $(date +%s) - START ))
SLOTS_DIR="$BASE/compile-slots"; mkdir -p "$SLOTS_DIR"
STAGING_ARGS=()
read -r _pre_s staging_s _rest < "$BASE/plan_staging_s" 2> /dev/null || staging_s=''
[[ "${staging_s:-}" =~ ^[0-9]+$ ]] && STAGING_ARGS=(--staging-s "$staging_s")
PLAN_BUILDS=(); PLAN_BUILD_UNITS=()
for line in ${QUEUE[@]+"${QUEUE[@]}"}; do
    case "${line%%	*}" in
        lib-cpu|libcore-cpu) PLAN_BUILDS+=(--build host:identical:0); PLAN_BUILD_UNITS+=("${line%%	*}") ;;
        fastlib-*) u=${line%%	*}; PLAN_BUILDS+=(--build "${u#fastlib-}:fast:2"); PLAN_BUILD_UNITS+=("$u") ;;
    esac
done
# THE CHECK PROGRAMS IN THE PLAN (audit w670a; compile_sched.py): a job that compiles check programs plans them too,
# from the box's record of program compiles (restored by `up`) until each set's own plan is written (replan_programs)
PLAN_RECORD=()
if [ "$NEED_BUILD" = 1 ] || [ ${#FAST_PROGS[@]} -gt 0 ]; then PLAN_RECORD=(--record "$TSC/compile-costs.tsv"); fi
# (the CPU programs of the checks this job runs, each check counted once; one in no recorded program at the default)
[ "$DO_NATIVE" != 1 ] || PLAN_RECORD+=(--run-native "$RES/plan/run.txt")
CAP_WRITTEN=0
# THE SAME CARRIED TABLE FOR THE RESERVATIONS, THE ORDER AND THE EXPECTED ENDS (lane w873; tools/ops/compile_sched.py THE
# CARRIED MEASUREMENT AND THE UNIT'S SHAPE, THE MEMORY IN THE PLAN): the units' shapes of the keys step's walk, named to
# every tool that reads the history (this plan, the builds, the claim, the check programs' plan); none written (the
# compile tier): each library build reads them from its own walk. The plan simulates the budget too: round r41's
# expected the checks' compiles done at 44 min and never saw that they reserved 62 GiB each (they ended at 102)
[ ! -s "$EV/unit-shapes.json" ] || export MOJOLEARN_UNIT_SHAPES="$EV/unit-shapes.json"
PLAN_MEMORY=(--budget-gib "$(( BUDGET_KB / GIB ))")
# (every job that compiles or tests plans here, one without a library build too: its cap was the evidence plan's alone)
if [ ${#PLAN_BUILDS[@]} -gt 0 ] || [ "$NEED_BUILD" = 1 ] || [ "$PLAN_TESTS_S" -gt 0 ]; then
    if python3 tools/ops/compile_sched.py plan --cores "$CORES" ${PLAN_BUILDS[@]+"${PLAN_BUILDS[@]}"} --tests-s "$PLAN_TESTS_S" "${PLAN_MEMORY[@]}" \
            ${STAGING_ARGS[@]+"${STAGING_ARGS[@]}"} ${PLAN_RECORD[@]+"${PLAN_RECORD[@]}"} \
            --history "$BASE/compile_history.tsv" --units-map tools/ops/capi_units.json > "$RES/logs/plan.log" 2>&1; then
        grep '^PLAN ' "$RES/logs/plan.log" | while IFS= read -r l; do say "$l"; done
        plan_cap=$(sed -n 's/^CAP \([0-9][0-9]*\)$/\1/p' "$RES/logs/plan.log" | tail -n 1)
        if [[ "${plan_cap:-}" =~ ^[0-9]+$ ]] && [ -n "${GQ_JOB_DIR:-}" ] && [ -d "$GQ_JOB_DIR" ]; then
            need=$(( ( $(date +%s) - START ) / 60 + plan_cap ))
            echo "$need" > "$GQ_JOB_DIR/cap_min"; CAP_WRITTEN=$need
            say "cap from the plan: $need min from the start (the queue raises the job's cap to it, never lowers it, up to its plan_max_cap ${GQ_PLAN_MAX_CAP_MIN:-720} min)"
            [ "$need" -le "${GQ_PLAN_MAX_CAP_MIN:-720}" ] || say "WARNING: the plan needs $need min, over the queue's plan_max_cap ${GQ_PLAN_MAX_CAP_MIN:-720} min: the job may be cut at that cap"
        fi
    else
        say "the plan of the library builds failed (logs/plan.log: $(tail -n 1 "$RES/logs/plan.log" | cut -c1-200)): the job keeps its submit cap"
    fi
fi
# the compile units' environment (run_unit): the slots, their priority (THE BOX'S COMPILE CORES above) and, ONE TOTAL
# (tools/ops/compile_sched.py, audit w670a), the scheduler's record of the cores it dealt ($BASE/jobs, box_mem_sched.sh
# SCHED_HOME), which every compile core's waiter counts as held. The check programs (build-cpu, fastchecks-<t>) take
# the same slots (native_testsuite_groups.py compile: one core held per program); none of these variables is in any
# key (capi_split.KEY_ENV is a fixed list; native_testsuite_cache keys MOJO_ and MODULAR_ only)
LIB_SLOTS_ENV=(MOJOLEARN_COMPILE_SLOTS_DIR="$SLOTS_DIR" MOJOLEARN_COMPILE_SLOTS="$CORES" MOJOLEARN_BOX_JOBS_DIR="$BASE/jobs")
# STOPPED WHEN THE HOST LIBRARY IS RED (THE STAGE ORDER, header; lane w590, audit w590a). The fast libraries and the
# fast check programs compile the host library's code for the GPU targets: in cpc1-0001 both stopped on the host
# library's own errors. They start beside lib-cpu as before (a green job runs exactly what and when it ran before: the
# lane first queued them only after lib-cpu passed, which put the fast libraries' longest unit after the host
# library's on a green job's longest path, up to its 990 s longer), and the moment a host unit has failed
# (lib_red_scan) the running ones are stopped with every process under them and the queued ones dropped
# (stop_fast_units): NOT RUN with that reason, never failed, so the next job builds them. A fast unit that had already
# ended keeps its own verdict. The stores stay whole: a unit store or fast-check-set entry is written under a temporary
# name and renamed (tools/ops/unit_store.py, tools/ops/fast_check_sets.py), and a fixed staging directory whose
# builder is gone is taken over (capi_split.py stage_directory). (The pre-freeze GPU pass packs them only beside a
# green lib-cpu anyway.)
FAST_STOPPED=""
# THE LIBRARY IS RED (THE STAGE ORDER; tools/ops/native_testsuite_groups.py LibraryRed): written by lib_red_scan as
# soon as a library unit failed; build-cpu's compile scheduler watches it
LIB_RED_FILE="$RES/plan/lib-red"; rm -f "$LIB_RED_FILE"; LIB_RED_SEEN=""
# THE MEASURED PEAKS OF THE LIBRARY UNITS ON A NEW BOX (item 3 of lane w590). capi_split.py plans each unit's memory
# from the good compiles in its history (tools/ops/compile_sched.py, keyed by target, mode and unit), else from a
# module-count estimate: cpc1-0001 ran on a new box with no history and admitted prep at 3.3 GiB (it peaked at 25.6)
# and trees at 7.0 (0.6). One box-wide history every library build of every job here appends to
# (MOJOLEARN_COMPILE_HISTORY), copied into the results and brought back to a new box by `tools/cpu_central.sh up`
# (restore_pick `history`), so a unit is reserved by its measured peak and the estimate is only for one never measured.
# A unit whose only measurement is a FAILED compile (it stopped at its first error, low) is read at its reservation,
# never below (tools/ops/compile_sched.py fold_failed_peaks, around every split build in tools/ops/unit_store.py
# assemble; audit w590a: the lane left capi_split.read_peaks reading it as the unit's peak). EXPECTED BUSY CORES: the
# fast libraries fill the host library's tail again and the check programs that cannot run no longer hold cores, so a
# green job's mean should rise from 19.2 of 32 toward the 80% floor; a red one ends at its library stage.
export MOJOLEARN_COMPILE_HISTORY="$BASE/compile_history.tsv"
# THE CHECK PROGRAMS' MEMORY ON A NEW BOX (audit w670a; tools/ops/compile_sched.py lib-peaks). A check program never
# compiled on this box is reserved at its library unit's measured compile peak, read from the library's peaks.tsv
# (native_testsuite_groups.py THE ESTIMATES, NC_TS_LIB_PEAKS); in round 6 build-cpu planned beside lib-cpu on a new box
# whose store had none yet, so every program of the three sets was reserved at FRONT_DEFAULT, 12.6 GiB with the margin
# (testsuite-plan-*.txt), against measured peaks of 0.4 to 3.5 GB: 3 CPU and 4 + 4 GPU-target compiles fitted, at 8 to
# 20 busy cores of 32. The table is now written from THE HISTORY (restored to a new box by `up`, merged by every build
# of every job), once per program set when its unit starts, and the library's own peaks.tsv only when the history has
# no row of that target and mode. One source for every job, so the programs a plan deals do not depend on whether
# lib-cpu had finished when build-cpu planned.
lib_peaks_for() {  # <target> <mode> <the library's own peaks.tsv>: the table the check programs' plan reads
    local out="$RES/plan/lib-peaks-$1-$2.tsv"
    if python3 "$TOOLS/tools/ops/compile_sched.py" lib-peaks --history "$MOJOLEARN_COMPILE_HISTORY" --target "$1" \
            --mode "$2" --out "$out" >> "$RES/logs/lib-peaks.log" 2>&1; then
        echo "$out"
    else
        echo "$3"
    fi
}
VERIFY_UNITS=""   # set when lib-cpu is done: the verify smoke's unit or none (affected, main), all or none (release)
CASE_UNITS=""     # set when lib-cpu is done: the C runner's case scope (lib's changed-units.txt)
VERIFY_STRICT=""  # set when lib-cpu is done: 1 for a release that runs any lane (THE RELEASE'S VERIFY SCOPE)
VERIFY_EACH=""    # set when lib-cpu is done: the units whose lanes run in a process of their own (release)
VERIFY_ROWS=""    # set when lib-cpu is done: the units whose lanes this job runs, for the evidence table's update
# (one C replay process's peak, the unit's largest process as /usr/bin/time measures it: round 6, the whole replay in
# one process, 0.3 GB; never measured, 2 GiB a part: lane w679, the unit is `each=` over it)
AD_PEAK=$(peak_of adapters $(( 2 * GIB )))
TT_PEAK=$(peak_of tool-test-file $(( GIB / 2 )))
mkdir -p "$RES/notrun"
if [ "$DO_TOOLS" = 1 ]; then
    # (each=: one worker per core it is dealt, each worker's measured peak reserved: THE CORES OF A UNIT)
    QUEUE+=("tools	tool-test-file	$TT_PEAK	each=$CORES")
fi

# keep_unit_logs <logs dir> <dest dir> [<unit>...]: THE UNIT LOGS (header). Each <unit>.log of the dir (only the named
# units when names are given: the host store's logs dir also holds logs of units an earlier job built) copied to
# <dest>/<unit>.log; a log over 4,000 lines keeps its first and last 2,000, said in its first line. One copy per unit,
# once per library build.
keep_unit_logs() {
    local src=$1 dst=$2 f u n; shift 2
    mkdir -p "$dst"
    for f in "$src"/*.log; do
        [ -f "$f" ] || continue
        u=$(basename "$f" .log)
        if [ $# -gt 0 ]; then case " $* " in *" $u "*) ;; *) continue ;; esac; fi
        n=$(wc -l < "$f" | tr -d ' ')
        if [ "$n" -le 4000 ]; then cp "$f" "$dst/$u.log"
        else
            { echo "# $u.log: $n lines; kept the first 2000 and the last 2000 (tools/ops/cpu_box_checks_job.sh THE UNIT LOGS)"
              head -n 2000 "$f"; echo "# ... $(( n - 4000 )) lines left out here ..."; tail -n 2000 "$f"; } > "$dst/$u.log"
        fi
    done
}
export -f keep_unit_logs
# lib_units_built: the units the host library build of this job compiled (its `capi_split: <unit> rc=` lines)
lib_units_built() { awk '$1 == "capi_split:" && $2 ~ /^[a-z0-9_]+$/ && $3 ~ /^rc=-?[0-9]+$/ {print $2}' "$RES/logs/lib-cpu.log" 2> /dev/null | sort -u; }
# stop_fast_units <reason>: STOPPED WHEN THE HOST LIBRARY IS RED (above FAST_STOPPED). Once per job: every queued fast
# unit leaves the queue and every running one is stopped with every process under it (each process stopped before its
# children are listed, so none forks a new one meanwhile; then all killed): its subshell writes no rc, the scheduler
# reaps it as rc none, and the summary counts it NOT RUN with <reason> (notrun/<unit>).
stop_fast_units() {
    local why=$1 line u rest=() tree i p k
    [ -z "$FAST_STOPPED" ] || return 0
    FAST_STOPPED=1
    for line in ${QUEUE[@]+"${QUEUE[@]}"}; do
        case "$line" in
            fastlib-*|fastchecks-*) IFS=$'\t' read -r u _ <<< "$line"; echo "$why" > "$RES/notrun/$u"; say "NOT RUN $u (queued): $why" ;;
            *) rest+=("$line") ;;
        esac
    done
    QUEUE=(${rest[@]+"${rest[@]}"})
    for u in "${!SCHED_PID[@]}"; do
        case "$u" in fastlib-*|fastchecks-*) ;; *) continue ;; esac
        [ ! -f "$RES/rc/$u" ] || continue   # it ended on its own: its verdict stands
        echo "$why" > "$RES/notrun/$u"
        tree=("${SCHED_PID[$u]}"); i=0
        while [ "$i" -lt ${#tree[@]} ]; do
            p=${tree[$i]}; kill -STOP "$p" 2> /dev/null
            for k in $(ps -e -o pid= -o ppid= 2> /dev/null | awk -v p="$p" '$2 == p {print $1}'); do tree+=("$k"); done
            i=$(( i + 1 ))
        done
        kill -KILL "${tree[@]}" 2> /dev/null
        # reaped here: the unit's subshell is this shell's child, and a zombie still answers `kill -0`, so sched_loop's
        # reaper would wait for it for ever (run_unit note)
        wait "${SCHED_PID[$u]}" 2> /dev/null
        say "STOPPED $u (${#tree[@]} processes): $why"
    done
}
# lib_red_scan [end <rc>]: THE LIBRARY IS RED (header). Once a host library unit has failed (its `rc=` line is not 0)
# the library will not be there: LIB_RED_FILE gets the reason and every module the failed units' logs name in an error
# (paths under the staged tree, read as src-relative), rewritten whole when another unit fails, and the fast units are
# stopped (stop_fast_units). Called each scheduler turn while lib-cpu runs (one sed over its log; a unit's own log only
# once, when it is first seen failed) and at its red end (`end <rc>`): a red end with no failed unit (the build-written
# sources or the keys failed before any compile) is red too, the reason alone (no module), so build-cpu still takes the
# programs that open the built units off its queue (audit w590a: the lane wrote the file only for a failed unit).
lib_red_scan() {
    local failed u mods tmp
    [ "$LIB_QUEUED" = 1 ] || return 0
    # (awk, not sed: `\|` alternation is GNU sed only, and BSD sed read no failed unit: audit w590a)
    failed=$(awk '$1 == "capi_split:" && $2 ~ /^[a-z0-9_]+$/ && $3 ~ /^rc=-?[0-9]+$/ && $3 != "rc=0" {print $2}' "$RES/logs/lib-cpu.log" 2> /dev/null | sort -u | tr '\n' ' ')
    if [ -z "$failed" ]; then
        [ "${1:-}" = end ] && [ ! -f "$LIB_RED_FILE" ] || return 0
        echo "the library (unit lib-cpu) did not build (rc ${2:-?}) before any unit failed (logs/lib-cpu.log)" > "$LIB_RED_FILE.tmp"
        mv -f "$LIB_RED_FILE.tmp" "$LIB_RED_FILE"
        say "THE LIBRARY IS RED: lib-cpu ended rc ${2:-?} with no failed unit; the check programs that open the built units are not compiled"
        stop_fast_units "not run: the host library is red (lib-cpu rc ${2:-?}; logs/lib-cpu.log)"
        return 0
    fi
    [ "$failed" != "$LIB_RED_SEEN" ] || return 0
    LIB_RED_SEEN=$failed
    mods=$(for u in $failed; do
               grep -a -o -E '[^ :]+\.mojo:[0-9]+:[0-9]+: error:' "$LIB_STORE/logs/$u.log" 2> /dev/null \
                   | sed -E 's#:[0-9]+:[0-9]+: error:$##; s#^.*/mojolearn-capi-split/[^/]*/##; s#^.*/capi_split_[^/]*/##'
           done | sort -u)
    tmp="$LIB_RED_FILE.tmp"
    { echo "library units ${failed% } did not compile (logs/lib-cpu.log; lib/host-identical/<unit>.log)"; [ -z "$mods" ] || echo "$mods"; } > "$tmp"
    mv -f "$tmp" "$LIB_RED_FILE"
    say "THE LIBRARY IS RED: ${failed% } did not compile; the check programs that open the built units or import $(grep -c . <<< "$mods") failed module(s) are not compiled"
    stop_fast_units "not run: the host library is red (units ${failed% } did not compile; logs/lib-cpu.log): the GPU targets compile the same code"
}
# run_unit <name>: starts the unit in the background FROM THIS SHELL (UNIT_PID), so this shell reaps it (a container's
# pid 1 may not reap an orphan, and kill -0 answers for a zombie); the unit is over when $RES/rc/<name> exists
run_unit() {
    local name=$1 cmd
    case "$name" in
        fastlib-*)
            # THE FAST LIBRARIES (header): the release build's own command (capi_release_build_job.sh run_unit), its
            # directory of no use after it (the stores hold the units) and removed; the GPU compile needs the stack
            # (THE UNIT LOGS, header: every unit this build compiled keeps its log in the results before the directory
            # goes; the directory is this job's own, so every log in it is of this build); THE STORE KEYS RECORD of the
            # target into the results (lane w679: tools/ops/unit_store.py decide reads it on the laptop before a rent)
            cmd=(env MOJOLEARN_UNIT_STORE_KEYS_OUT="$RES/store-keys/${name#fastlib-}-fast.json" bash -c 'ulimit -s unlimited 2> /dev/null
                 python3 tools/ops/unit_store.py build --target "$0" --mode fast --out-dir "$1" --no-generate; rc=$?
                 keep_unit_logs "$1/logs" "$2"
                 rm -rf "$1"; exit $rc' "${name#fastlib-}" "$WT/build/capi-${name#fastlib-}-fast" \
                 "$RES/lib/${name#fastlib-}-fast") ;;
        fastchecks-*)
            # THE FAST CHECKS' PROGRAMS (QUEUE note): the release build's compile and pack (one implementation), the
            # set stored by key for that build; planned against a directory of its own (NC_TS_LIB_LATER: no library is
            # needed to compile, and the fastlib unit removes its directory when it is done)
            cmd=(env FC_SHA="$SHA" FC_LIST="$RES/fast-checks/fast-run.txt" FC_OUT="$RES/fast-checks"
                 FC_BIN="$WT/bin-fast-${name#fastchecks-}" FC_LIB_DIR="$WT/build/fastchecks-lib-${name#fastchecks-}"
                 FC_SETS="${FC_SETS-$BASE/fast-check-sets}" FC_JOB="$TAG" NC_TS_CACHE="$TSC" NC_TS_UPLOADS="$RES/ts-uploads"
                 NC_TS_LIB_PEAKS="$(lib_peaks_for "${name#fastchecks-}" fast "$WT/build/fastchecks-lib-${name#fastchecks-}/peaks.tsv")"
                 NC_TS_JOBS="$CORES" bash tools/ops/fast_checks_build.sh "${name#fastchecks-}") ;;
        build-cpu)
            # NC_TS_CACHE: a group program whose inputs did not change since an earlier job on this box is copied,
            # not compiled (tools/ops/native_testsuite_cache.py); NC_TS_CACHE= (empty) compiles everything.
            # NC_TS_URLS (staged by tools/nvidia_central.sh central_submit): also reuse programs any box built, through
            # R2; this job's own new programs are recorded in its results (ts-uploads/) for the Mac's promote
            # THE PROGRAMS (tools/ops/native_testsuite_groups.py GROUPS BY PRODUCT UNIT, PROGRAMS SIZED FOR WALL TIME,
            # ONLY THE SELECTED CHECKS ARE PLANNED; lane w30-groups): run.txt's checks of each library unit split into
            # programs of at most 5 minutes' estimated compile, at least $CORES programs while there are that many
            # checks, compiled side by side, one compiler thread each, each admitted by its measured peak (the PARALLEL
            # PLAN above)
            # ONE BUILD JOB AT A TIME ON THE BOX (lane cicd-eval; the compiler segfaulted beside other builds,
            # 2026-12-10): this unit is a `lock` unit, started only while this job holds $BASE/build.lock (the
            # scheduler took it with the unit's memory; a wait past BUILD_LOCK_WAIT ends the row rc 75 naming the
            # holder). It no longer waits in `flock` here: it did so holding its ledger entry, which deadlocked cpc1
            # on 2026-12-12 (lane w8-boxlock; tools/ops/build_lock_lib.sh THE ORDER)
            # THE UNIT FRONT FOR CHECKS (tools/ops/native_testsuite.sh unit_form): the core checks compile against the
            # check tree, one program per library unit, sized from the library's own unit compiles (the store's
            # peaks.tsv: lib-cpu may still be building); the programs that open the built units run beside
            # LINK_LIB_DIR's units, dealt only once this job's library is ready (lib_ready); NC_TS_LIB_LATER: that
            # library is built by lib-cpu or libcore-cpu, so the build plans the front form though it is not there yet
            cmd=(env NC_OUT="$RES/native" NC_BIN="$WT/bin" IN_COLUMN=cpu IN_FILTER="$FILTER" IN_FILTER_FILE="$RUN_FILE"
                 NC_TS_CACHE="$TSC" NC_LINK_IN_BUILD=0 NC_TS_UPLOADS="$RES/ts-uploads" MOJOLEARN_LIB_DIR="$LINK_LIB_DIR"
                 NC_TS_LIB_PEAKS="$(lib_peaks_for host identical "$LIB_STORE/peaks.tsv")"
                 NC_TS_LIB_RED="$([ "$LIB_QUEUED" = 1 ] && echo "$LIB_RED_FILE")"
                 NC_TS_LIB_LATER="$([ "$LIB_QUEUED" = 1 ] || [ "$LINK_UNIT" = libcore-cpu ] && echo 1 || echo 0)"
                 NC_TS_JOBS="$CORES" bash "$STEPS" build) ;;
        link-cpu)
            # the linked checks (QUEUE note): no build lock, as many one-thread compiles side by side as the scheduler
            # dealt it (THE LINKED COMPILES ARE DEALT, NOT RESERVED WHOLE), LINK_JOBS at most
            cmd=(env NC_OUT="$RES/native" NC_BIN="$WT/bin" IN_COLUMN=cpu IN_FILTER="$FILTER" IN_FILTER_FILE="$RUN_FILE"
                 MOJOLEARN_LIB_DIR="$LINK_LIB_DIR" NC_LINK_JOBS="${SCHED_UNIT_JOBS:-$LINK_JOBS}" NC_LINK_BUILD_LIB=0 bash "$STEPS" link) ;;
        lib-cpu)
            # THE TIERS' LIBRARY (QUEUE note): only the changed units rebuilt in the box's store, copied here; a lock
            # unit (the scheduler holds the build lock for it); the unit keys are the evidence keys' (never walked
            # twice); `release --all` (CPU_CHECK_ALL=1) rebuilds every unit, every other tier only the moved ones; the
            # seam reach too (check_tiers.py THE SEAM REACH: the verify scope adds the units reaching a rebuilt one); and
            # the library build keys and seams of the same staging (check_tiers.py LIB_FACTS: one staging per job)
            # CHANGED AGAINST THE EVIDENCE (lane w679; check_tiers.py evidence_scope): the C records' scope is decided
            # against the library the table's C runner row last replayed every case over (--reference), never against
            # what this box had to place; and the box's store fields go to the results for the laptop's plan --explain
            cmd=(python3 tools/ops/check_tiers.py lib --store "$LIB_STORE" --out-dir "$LINK_LIB_DIR"
                 --unit-keys "$EV/unit-keys.json" --unit-reach "$EV/unit-reach.json" --lib-facts "$EV/lib-facts.json"
                 --reference "$TABLE/library-bytes.json" --system-out "$RES/store-keys/host-identical.json"
                 $([ "${CPU_CHECK_ALL:-0}" = 1 ] && echo --all)) ;;
        adapters)
            # the selected adapters over this job's library (tools/ops/adapter_tests_job.sh: every one at once): the
            # verify lanes of VERIFY_UNITS only (affected and main: the verify smoke's unit or none), plus the verify
            # refusals and the tamper check (src/capi/tests/smoke_verify.h); release: every lane,
            # strictly. THE CASE SCOPE first (lane w11-release-gate, tools/ops/check_tiers.py cases): the C runner
            # replays the cases of CASE_UNITS (the rebuilt units and those reaching them) and the changed records,
            # another adapter the cases of the forms its changed files read; main, release and a box with no record:
            # every case. A scope that cannot be computed is no scope: every case, said in the log
            # (audit w679a: --reference, the table's library-bytes.json: the C runner's own files and records are read
            # against the evidence's whole replay too, the reference its units were decided against)
            cmd=(env MOJOLEARN_VERIFY_EACH="$VERIFY_EACH" bash -c 'cases=""
                 if python3 tools/ops/check_tiers.py cases --sha "$0" ${1:+--since "$1"} --tier "$2" --adapters "$3" \
                        --units "${9:-none}" --out-dir "$5" --reference "${11}"; then cases=$5
                 else echo "the case scope failed: every adapter replays every case"; fi
                 exec env MOJOLEARN_RESULTS_DIR="$6" AT_ADAPTERS="$3" AT_LIB_DIR="$7" AT_CASES_DIR="$cases" \
                     MOJOLEARN_VERIFY_UNITS="$4" MOJOLEARN_VERIFY_STRICT="$8" CAPI_SMOKE_JOBS="${10}" \
                     bash tools/ops/adapter_tests_job.sh' \
                 "$SHA" "$SINCE" "$TIER" "$ADAPTERS_SEL" "$VERIFY_UNITS" "$RES/tiers/cases" "$RES/adapters" "$LINK_LIB_DIR" \
                 "$VERIFY_STRICT" "$CASE_UNITS" "${SCHED_UNIT_JOBS:-1}" "$TABLE/library-bytes.json") ;;
        libcore-cpu)
            # the CPU column's library first (native_testsuite.sh link_prepare; a `lock` unit, so this job holds the build
            # lock for it), then the linked checks within this unit's reservation
            cmd=(env NC_OUT="$RES/native" NC_BIN="$WT/bin" IN_COLUMN=cpu IN_FILTER="$FILTER" MOJOLEARN_LIB_DIR="$LINK_LIB_DIR"
                 NC_LINK_JOBS="$LIBCORE_LINK_JOBS" NC_LINK_BUILD_LIB=1 bash "$STEPS" link) ;;
        shard-*)
            cmd=(env TASKS="$(cat "$RES/plan/$name.tasks")" NC_OUT="$RES/native" NC_BIN="$WT/bin" IN_COLUMN=cpu IN_FILTER="$FILTER"
                 IN_TIMEOUT="${NC_TIMEOUT:-900}" MOJOLEARN_LIB_DIR="$LINK_LIB_DIR"
                 NC_TS_UNIT_KEYS="$([ -s "$EV/unit-keys.json" ] && echo "$EV/unit-keys.json")" bash "$STEPS" shard) ;;
        tools)
            # the whole history (tests read git history) and the test env; then the ref's own
            # tools/run_tool_tests.sh with one worker per core
            cmd=(bash -c '
                if [ -f "$0/.git/shallow" ] || [ -f "$(git rev-parse --git-common-dir)/shallow" ]; then
                    ( flock 9; git -C "$0" fetch -q --unshallow origin || echo "TOOLS: the box could not unshallow its repo; tests that read git history may fail where GitHub passes" ) 9> "$1/src.lock"
                fi
                # (THE TEST ENVIRONMENT: this unit alone uses it)
                if ! pixi install --locked -e test > "$2/logs/pixi-install-test.log" 2>&1 || [ ! -x "$PWD/.pixi/envs/test/bin/python" ]; then
                    echo "the test environment did not install (logs/pixi-install-test.log): $(tail -n 2 "$2/logs/pixi-install-test.log" | tr "\n" " " | cut -c1-200)" > "$2/notrun/tools"
                    exit 2
                fi
                # --filter (NC_FILTER, comma globs) selects tool test files by basename; it was not passed
                # here, so a filtered tools check ran every file (fx-tooltests, 2026-11-21).
                # (only the suites tools and all run this unit: a tier runs no tool tests, header)
                files=()
                if [ "$4" != "*" ]; then
                    IFS=, read -ra globs <<< "$4"
                    for p in tools/test_*.py tools/tests/test_*.py; do
                        for g in "${globs[@]}"; do
                            case "${p##*/}" in $g) files+=("$p"); break ;; esac
                        done
                    done
                    [ "${#files[@]}" -gt 0 ] || { echo "TOOLS: --filter $4 matches no tool test file" >&2; exit 2; }
                fi
                MOJOLEARN_TOOL_TESTS_OUT="$2/tools" MOJOLEARN_TEST_PY="$PWD/.pixi/envs/test/bin/python" MOJOLEARN_TEST_WORKERS="$3" \
                    bash tools/run_tool_tests.sh "${files[@]}"' "$SRC" "$BASE" "$RES" "${SCHED_UNIT_JOBS:-$CORES}" "$FILTER") ;;
        *) echo "unknown unit $name" >&2; UNIT_PID=''; return 2 ;;
    esac
    # THE BOX'S COMPILE CORES (above the plan): the library units' compiles wait for the box's cores, host first; the
    # GPU-target compile-only units below every check and test (nice 10). What is compiled is unchanged
    # THE ORDER OF WORK (tools/ops/compile_sched.py ONE TOTAL, audit w670a): 0 the host library, 1 the CPU check programs
    # (and the test slices beside them, served first through the scheduler's posted want), 2 the GPU-target libraries,
    # 3 the GPU-target fast check programs
    case "$name" in
        lib-cpu|libcore-cpu) cmd=(env "${LIB_SLOTS_ENV[@]}" MOJOLEARN_COMPILE_PRIORITY=0 "${cmd[@]}") ;;
        build-cpu) cmd=(env "${LIB_SLOTS_ENV[@]}" MOJOLEARN_COMPILE_PRIORITY=1 "${cmd[@]}") ;;
        fastlib-*) cmd=(nice -n 10 env "${LIB_SLOTS_ENV[@]}" MOJOLEARN_COMPILE_PRIORITY=2 "${cmd[@]}") ;;
        fastchecks-*) cmd=(nice -n 10 env "${LIB_SLOTS_ENV[@]}" MOJOLEARN_COMPILE_PRIORITY=3 "${cmd[@]}") ;;
    esac
    rm -f "$RES/rc/$name"
    (
        if [ -x /usr/bin/time ]; then /usr/bin/time -v -o "$RES/time/$name.txt" "${cmd[@]}"; else "${cmd[@]}"; fi
        echo $? > "$RES/rc/$name"
    ) > "$RES/logs/$name.log" 2>&1 < /dev/null 7>&- 8>&- 9>&- &   # never inherit the build lock or the ledger lock
    UNIT_PID=$!
}

# ---- the scheduler: tools/ops/box_mem_sched.sh (one ledger shared by every check job on this box; a unit that does
# not fit WAITS for memory, it never ends the job unrun) ----
. "$TOOLS/tools/ops/box_mem_sched.sh"
SCHED_HOME=$BASE; SCHED_TAG=$TAG; BUSY_FILE="$RES/busy_cores.txt"
# THE CORES OF A UNIT (box_mem_sched.sh header, lane w670; ONE TOTAL, audit w670a): the compiles holding one of the
# box's compile slots (the libraries' and the check programs', THE BOX'S COMPILE CORES above) are counted with the
# units' dealt cores, and the units waiting for cores post their need there
SCHED_SLOTS_DIR=$SLOTS_DIR; SCHED_BUSY_LOG="$RES/busy_reasons.tsv"
# THE UNITS' RECORDED SECONDS (box_mem_sched.sh BACKFILL, lane w670). peaks.tsv's rows are "class, kB, wall seconds,
# tasks, cores dealt" (below, after sched_loop; the first two columns are what they were, so every reader of them reads
# on). Per class, of its last three rows with seconds: the longest and the shortest seconds per task (a check slice's
# tasks are its checks; every other unit is one task). Read once here, one awk; restored to a new box with peaks.tsv
# by tools/cpu_central.sh up. A class with no such row has no recorded seconds: its units are never backfilled and
# a running one makes the ends unknown (the rule before)
declare -A UNIT_SECS_MAX=() UNIT_SECS_MIN=()
load_unit_seconds() {  # <peaks.tsv>: UNIT_SECS_MAX / UNIT_SECS_MIN per class (seconds per task, whole, at least 1)
    local c smax smin
    while IFS=$'\t' read -r c smax smin; do
        UNIT_SECS_MAX[$c]=$smax; UNIT_SECS_MIN[$c]=$smin
    done < <(awk -F'\t' '$3 ~ /^[0-9]+$/ && $4 ~ /^[0-9]+$/ && $4 > 0 {k = $1; n[k]++; v[k, n[k] % 3] = $3 / $4}
        END {for (k in n) {hi = 0; lo = -1
                 for (i = 0; i < 3; i++) if ((k, i) in v) {if (v[k, i] > hi) hi = v[k, i]; if (lo < 0 || v[k, i] < lo) lo = v[k, i]}
                 printf "%s\t%d\t%d\n", k, (hi < 1 ? 1 : hi + 0.999), (lo < 1 ? 1 : lo)}}' "$1" 2> /dev/null)
}
load_unit_seconds "$BASE/peaks.tsv"
sched_unit_seconds() {  # <name> <class>: SCHED_SECS (the longest recorded), SCHED_SECS_MIN (the shortest), or empty
    local t=()
    SCHED_SECS=''; SCHED_SECS_MIN=''
    [ -n "${UNIT_SECS_MAX[$2]:-}" ] || return 0
    case "$1" in
        shard-*) read -r -a t < "$RES/plan/$1.tasks" 2> /dev/null; [ ${#t[@]} -gt 0 ] || return 0 ;;
        *) t=(one) ;;
    esac
    SCHED_SECS=$(( ${UNIT_SECS_MAX[$2]} * ${#t[@]} )); SCHED_SECS_MIN=$(( ${UNIT_SECS_MIN[$2]:-${UNIT_SECS_MAX[$2]}} * ${#t[@]} ))
}
peaks_row() {  # <unit> <kB> <seconds>: the unit's row of the measured peaks (after sched_loop: THE UNITS' RECORDED
    # SECONDS), appended as it ends to this job's peaks.tsv and the box's; one row per finished unit
    local name=$1 kb=$2 secs=$3 tasks=1 class
    [[ "$kb" =~ ^[0-9]+$ ]] && [ "$kb" -gt 0 ] || return 0
    [[ "$secs" =~ ^[0-9]+$ ]] && [ "$secs" -gt 0 ] || secs=-
    case "$name" in shard-*) tasks=$(wc -w < "$RES/plan/$name.tasks" 2> /dev/null | tr -d ' '); [[ "$tasks" =~ ^[1-9][0-9]*$ ]] || secs=- ;; esac
    case "$name" in shard-*) class=check ;; tools) class=tool-test-file ;; fastlib-*) class=fastlib ;; fastchecks-*) class=fastchecks ;; *) class=$name ;; esac
    printf '%s\t%s\t%s\t%s\t%s\n' "$class" "$kb" "$secs" "${tasks:-1}" "$(cat "$RES/dealt/$name" 2> /dev/null || echo -)" >> "$RES/peaks.tsv"
    ( flock 9; tail -n 1 "$RES/peaks.tsv" >> "$BASE/peaks.tsv" ) 9> "$BASE/peaks.lock"
}
bytes_replan() {  # THE SECOND PLAN, BY THE BUILT LIBRARY'S BYTES (header): called once, when lib-cpu passed
    local before after
    [ -s "$LINK_LIB_DIR/built-bytes.json" ] || { say "no record of the built library's bytes ($LINK_LIB_DIR/built-bytes.json; logs/lib-cpu.log): every row is decided by its key"; return 0; }
    BUILT_BYTES="$LINK_LIB_DIR/built-bytes.json"   # (the update stores each really-run row's bytes key from it)
    cp "$BUILT_BYTES" "$EV/built-bytes.json" 2> /dev/null
    # nothing to decide: the first plan failed (every considered row runs), it carried nothing by order (--all), or it
    # left nothing to run
    [ "$PLAN_OK" = 1 ] && [ "${CPU_CHECK_ALL:-0}" != 1 ] || return 0
    before=$(( $(grep -c . "$EV/run-native.txt") + $(tr ',' '\n' < "$EV/run-adapters.txt" | grep -c .) + $(tr ',' '\n' < "$EV/run-units.txt" | grep -c -v -x -e none -e '') ))
    [ "$before" -gt 0 ] || return 0
    cp "$EV/plan.txt" "$EV/plan-by-keys.txt" 2> /dev/null; cp "$EV/carried.txt" "$EV/carried-by-keys.txt" 2> /dev/null
    if python3 tools/ops/verdict_table.py plan --keys "$EV/keys.tsv" --table "$TABLE" --out "$EV" --cores "$CORES" \
            --native "$RES/plan/planned.txt" --adapters "$PLAN_ADAPTERS" $([ "$TIER" = affected ] || echo --units all) \
            --results "$RES/native/results" --built-bytes "$BUILT_BYTES" > "$RES/logs/evidence-plan-bytes.log" 2>&1; then
        # a check leaves the run list only when both plans agree it does not run (the second can only carry more)
        grep -x -F -f "$EV/run-native.txt" "$RES/plan/run.txt" > "$RES/plan/run.txt.bytes"
        mv -f "$RES/plan/run.txt.bytes" "$RES/plan/run.txt"
        ADAPTERS_SEL=$(tr -d ' \n' < "$EV/run-adapters.txt")
        PLAN_UNITS=$(tr -d ' \n' < "$EV/run-units.txt")
        after=$(( $(grep -c . "$RES/plan/run.txt") + $(tr ',' '\n' <<< "$ADAPTERS_SEL" | grep -c .) + $(tr ',' '\n' <<< "$PLAN_UNITS" | grep -c -v -x -e none -e '') ))
        say "second plan, by the built library's bytes: $(( before - after )) of $before rows left the run lists ($(grep -m 1 '^EVIDENCE built bytes' "$RES/logs/evidence-plan-bytes.log" | cut -c1-200))"
        # a run list with no check left needs no link unit (an empty filter file is no filter)
        [ -s "$RES/plan/run.txt" ] || LINK_UNIT=""
    else
        cp "$EV/plan-by-keys.txt" "$EV/plan.txt" 2> /dev/null; cp "$EV/carried-by-keys.txt" "$EV/carried.txt" 2> /dev/null
        say "the second plan failed (logs/evidence-plan-bytes.log): the rows of the first plan run"
    fi
}
sched_on_done() {  # <name> <rc>: the check slices are queued first once the build passes and the link unit is done
    local name=$1 rc=$2 n s est i lines u built_units ad_n kb secs
    # what the unit was dealt and what it measured (THE CORES OF A UNIT; the rows peaks.tsv keeps below): one read of
    # its /usr/bin/time report, once per finished unit
    if [ -f "$RES/time/$name.txt" ]; then
        read -r kb secs < <(awk -F': ' '/Maximum resident set size/ {k = $2} /Elapsed \(wall clock\)/ {n = split($2, p, ":"); s = 0
            for (i = 1; i <= n; i++) s = s * 60 + p[i]; e = int(s + 0.5)} END {print k + 0, e + 0}' "$RES/time/$name.txt" 2> /dev/null)
        say "measured $name: $(cat "$RES/dealt/$name" 2> /dev/null || echo '?') core(s) dealt; largest process $(( ${kb:-0} / 1024 )) MB (one compiler's peak for a compile unit); ${secs:-?} s"
        peaks_row "$name" "${kb:-0}" "${secs:-0}"
    fi
    [ "$name" != adapters ] || capi_stop_tick end   # (THE C REPLAY'S STOP LINES AT ONCE: the last ones)
    if [ "$name" = lib-cpu ]; then
        # THE COMPILATION BOARD of this library build (tools/ops/compile_board.py, lane w57-board): one table per build,
        # read from the stage's own log, its /usr/bin/time report and the busy cores so far; stored with the job's
        # results (compile-board/). A record of the build, never a gate: it fails soft, and a stage that compiled
        # nothing (no library's key moved) writes none. Under a second, nothing compiled
        python3 "$TOOLS/tools/ops/compile_board.py" board --log "$RES/logs/lib-cpu.log" --job "$RES" --build "$LIB_STORE" \
            --reach tools/ops/core_reach_budget.tsv --sha "$SHA" --host "$(hostname), $CORES cores, $(( TOTAL_KB / GIB )) GiB" \
            --stage-end-s "$(( $(date +%s) - START ))" --out "$RES/compile-board" \
            > "$RES/logs/compile-board.log" 2>&1 || say "the compilation board was not written (logs/compile-board.log)"
        # THE UNIT LOGS (header): every unit this build compiled, passed or failed
        # (no unit compiled, every library's key held: nothing to keep. keep_unit_logs given no name copies every log
        # of the directory, and the store's logs dir also holds the logs of units earlier jobs built: audit w590a)
        built_units=$(lib_units_built | tr '\n' ' ')
        if [ -n "${built_units// /}" ]; then
            # shellcheck disable=SC2086
            keep_unit_logs "$LIB_STORE/logs" "$RES/lib/host-identical" $built_units
        fi
        say "unit logs: $(ls "$RES/lib/host-identical" 2> /dev/null | grep -c '\.log$') of this build's library units in lib/host-identical/"
        # STOPPED WHEN THE HOST LIBRARY IS RED: a red end with no unit's rc line (the build-written sources, the keys)
        # is red too (lib_red_scan end)
        [ "$rc" = 0 ] || lib_red_scan end "$rc"
        [ "$TIER" != compile ] || return 0
        # THE TIERS' LIBRARY is ready (or failed): the linked checks and the adapters follow it
        if [ "$rc" = 0 ]; then
            # THE SECOND PLAN (header): before the verify scope, the link unit and the adapters are decided below
            bytes_replan
            : > "$RES/plan/lib-planned"   # lib_ready: the checks that open the built units may be dealt from here on
            # the C runner's case scope (affected: the rebuilt units and the units reaching them; check_tiers.py cases)
            CASE_UNITS=$( { tr -d ' \n' < "$LINK_LIB_DIR/changed-units.txt"; } 2> /dev/null)
            # the verify lanes: affected and main the verify smoke's unit when its row runs (VERIFICATION IS RECORDED
            # ONCE, AT THE RELEASE); none: no lane (the refusals and the tamper check still run).
            # THE RELEASE'S VERIFY SCOPE (audit w99a-verify-release-only; audit w984a, 2026-12-28; verdict_table.py module
            # note). The stale units' lanes run strictly, each unit in a process of its own (VERIFY_EACH,
            # tools/ops/capi_smoke.sh), whose trace says which libraries they opened: a unit that is carried runs no lane.
            # (Until then one stale unit ran every lane of the 78.) When every unit is stale the whole run runs too: its
            # checks are of the whole report. When the plan carries every unit: no lane and no strict word, the carried
            # rows kept. A failed plan: the whole run alone
            if [ "$TIER" = release ]; then
                every=$(awk -F'\t' '$1 == "verify" && sub(/^cpu\//, "", $2) {print $2}' "$EV/keys.tsv" 2> /dev/null | LC_ALL=C sort | paste -sd, -)
                stale=$(tr ',' '\n' <<< "${PLAN_UNITS:-all}" | LC_ALL=C sort | paste -sd, -)
                case "$stale" in
                    none) VERIFY_UNITS=none; VERIFY_STRICT=""
                          say "release verify: every unit's row is carried: nothing to record (no lane, no strict word; the refusals and the tamper check still run)" ;;
                    all|"$every") VERIFY_UNITS=all; VERIFY_STRICT=1; VERIFY_ROWS=all
                       [ "$stale" = all ] || VERIFY_EACH=$stale
                       say "release verify: every unit's row is stale or missing: every lane runs strictly" ;;
                    *) VERIFY_UNITS=none; VERIFY_STRICT=1; VERIFY_EACH=$stale; VERIFY_ROWS=$stale
                       say "release verify: units $stale stale or missing: their lanes run strictly, a unit a process; every other unit's row is carried" ;;
                esac
            else
                VERIFY_UNITS=${PLAN_UNITS:-none}; VERIFY_STRICT=""; VERIFY_ROWS=$VERIFY_UNITS
            fi
            lines=()
            [ -z "$LINK_UNIT" ] || lines+=("$LINK_LINE")
            # (the adapters run every selected adapter at once, adapter_tests_job.sh; THE C REPLAY'S PARTS SIDE BY SIDE,
            # lane w679: the C runner's parts run as many processes at once as the unit is dealt, so the unit is `each=`
            # the box's cores over ONE part process's peak, AD_PEAK, and its dealt count reaches the runner as
            # CAPI_SMOKE_JOBS: it starts when one part fits and takes the cores the compiles leave)
            [ -z "$ADAPTERS_SEL" ] || lines+=("adapters	adapters	$AD_PEAK	each=$CORES")
            [ ${#lines[@]} -eq 0 ] || sched_front "${lines[@]}"
            say "library ready (libraries whose code changed against the evidence, and the units reaching them: ${CASE_UNITS:-?}): ${LINK_UNIT:-no linked checks}; adapters ${ADAPTERS_SEL:-none} with the verify lanes of units ${VERIFY_ROWS:-none}, the verify refusals and the tamper check"
        else
            say "the library did not build (rc $rc): the linked checks and the adapters are not run"
            mkdir -p "$RES/notrun"
            for u in $LINK_UNIT $([ -n "$ADAPTERS_SEL" ] && echo adapters); do
                echo "the library (unit lib-cpu) did not build (rc $rc; logs/lib-cpu.log)" > "$RES/notrun/$u"
            done
            [ -z "$LINK_UNIT" ] || echo 2 > "$RES/rc/$LINK_UNIT"
            name=$LINK_UNIT
        fi
        [ -n "$LINK_UNIT" ] && [ "$name" = "$LINK_UNIT" ] || return 0
    fi
    [ "$name" = build-cpu ] || [ "$name" = "$LINK_UNIT" ] || return 0
    # both programs' sets must exist before any slice runs (a linked check run early would read MISSING); a job with
    # nothing core-compiled to build (a tier whose run list holds linked checks only) has no build-cpu to wait for
    [ "$NEED_BUILD" = 0 ] || [ -f "$RES/rc/build-cpu" ] || return 0
    [ -z "$LINK_UNIT" ] || [ -f "$RES/rc/$LINK_UNIT" ] || { say "$name done; the check slices wait for $LINK_UNIT"; return 0; }
    rc=0; [ "$NEED_BUILD" = 0 ] || rc=$(cat "$RES/rc/build-cpu")
    if [ "$rc" = 0 ]; then
        # the checks not yet dealt (sched_on_tick dealt those built while the build ran) in one slice per core (each
        # slice runs its checks one by one, like a shard); a tier deals its run list (the planned checks whose verdicts
        # were not reused)
        local rest=() held=0
        mapfile -t rest < <(grep -v -x -F -f "$DEALT" "$RES/plan/run.txt" | grep .)
        if { [ -s "$READY_LIB" ] || [ -s "$SKIPPED_LIB" ]; } && ! lib_ready; then
            # THE UNIT FRONT FOR CHECKS: the built programs that open the units, with no library of this job to open
            # (lib-cpu or libcore-cpu failed): NOT RUN with that reason (no result row), never dealt to read red
            # (audit w46-build: the build's end dealt them with the rest). THE LIBRARY IS RED (lane w590): with them
            # the programs build-cpu did not compile because the library was red (SKIPPED_LIB), never dealt to read
            # "no binary" as failed
            { tr ' ' '\n' < "$READY_LIB"; cat "$SKIPPED_LIB"; } 2> /dev/null | grep . | sort -u > "$RES/plan/held-lib.txt"
            mapfile -t rest < <(printf '%s\n' ${rest[@]+"${rest[@]}"} | grep . | grep -v -x -F -f "$RES/plan/held-lib.txt")
            held=$(grep -c -x -F -f "$RES/plan/run.txt" "$RES/plan/held-lib.txt")
            echo "$held native checks not run: library red (they open the built units, or their import closure holds a module that did not compile in the library build; logs/${LINK_UNIT:-lib-cpu}.log, logs/lib-cpu.log)" > "$RES/notrun/front-units"
            say "$held checks are not run: library red (their programs need this job's library or hold a module that failed in it)"
        fi
        deal_slices "$CORES" ${rest[@]+"${rest[@]}"}
        say "build passed: ${#rest[@]} checks left in up to $CORES slices queued first ($(grep -c . "$DEALT") dealt in all, $SHARD_N slices)"
    else
        say "build failed (rc $rc): the planned checks not yet run are not run; the summary names the build's first error"
    fi
}
# THE CHECKS RUN AS THEIR PROGRAMS ARE BUILT (lane w32-tools-audit, 2026-12-12). Box job cpc1-0101 sat at 11 busy cores of
# 32 after the library units finished: the last check programs compiled one core each while every check already built
# waited for build-cpu to end ("nothing left to start"). tools/ops/native_testsuite.sh unit_ready appends the names of
# each program as it is built ($READY) and native_testsuite_groups.py compile keeps its running count ($CSTATE); each
# scheduler turn deals the newly built checks of the run list into new slices, as many as the cores the compiles and
# the slices already queued or running leave free (none free: they wait for the next turn). build-cpu's end deals the
# rest (sched_on_done), the linked checks once their unit is done too.
READY="$RES/native/logs/testsuite-ready-cpu.txt"; CSTATE="$RES/native/logs/testsuite-compile-state-cpu.txt"
DEALT="$RES/plan/dealt.txt"; : > "$DEALT"; SHARD_N=0; READY_SEEN=0
# THE UNIT FRONT FOR CHECKS (tools/ops/native_testsuite.sh unit_ready): a built program that opens the built unit
# libraries is listed in READY_LIB and dealt only once this job's library is there (lib_ready); the rest as before
READY_LIB="$RES/native/logs/testsuite-ready-lib-cpu.txt"; READY_LIB_SEEN=0
# the programs build-cpu did not compile because the library is red (native_testsuite.sh TS_SKIPPED_LIB)
SKIPPED_LIB="$RES/native/logs/testsuite-skipped-lib-cpu.txt"
lib_ready() {
    # lib-cpu passed; or libcore-cpu ended AND left the library (its link step ends rc 0 with red rows when the library
    # build failed: audit w46-build); or the library was there before the job
    # (and THE SECOND PLAN has run, sched_on_done: a check it carries by the built bytes must not be dealt before it)
    if [ "$LIB_QUEUED" = 1 ]; then [ "$(cat "$RES/rc/lib-cpu" 2> /dev/null)" = 0 ] && [ -f "$RES/plan/lib-planned" ]; return; fi
    [ "$LINK_UNIT" != libcore-cpu ] || [ -f "$RES/rc/libcore-cpu" ] || return 1
    [ -f "$LINK_LIB_DIR/libmojolearn_core.so" ] || [ -f "$LINK_LIB_DIR/libmojolearn_core.dylib" ]
}
deal_slices() {  # <slices> <name>...: the names dealt round robin into up to <slices> new slices, queued first
    local s=$1 i k n est t lines=(); shift
    [ $# -gt 0 ] && [ -z "$DISK_RED" ] || return 0   # (under the disk floor nothing more starts: FREE DISK)
    [ "$s" -le $# ] || s=$#
    [ "$s" -ge 1 ] || s=1
    est=$(peak_of check $(( 2 * GIB )))
    for (( i = 0; i < s; i++ )); do
        t=""; k=0
        for n in "$@"; do [ $(( k % s )) -ne "$i" ] || t+="$n "; k=$(( k + 1 )); done
        echo "$t" > "$RES/plan/shard-$SHARD_N.tasks"
        lines+=("shard-$SHARD_N	check	$est"); SHARD_N=$(( SHARD_N + 1 ))
    done
    printf '%s\n' "$@" >> "$DEALT"
    sched_front "${lines[@]}"
}
active_slices() {  # slices queued or running
    local n=0 l
    for l in ${QUEUE[@]+"${QUEUE[@]}"}; do case "$l" in shard-*) n=$(( n + 1 )) ;; esac; done
    for l in "${!SCHED_PID[@]}"; do case "$l" in shard-*) n=$(( n + 1 )) ;; esac; done
    echo "$n"
}
# THE CHECK PROGRAMS IN THE PLAN, AS THEIR PLANS ARE WRITTEN (audit w670a; tools/ops/compile_sched.py). Each program
# set's build writes its plan (native_testsuite.sh: logs/testsuite-plan-<column>.txt, the `group`, `single`, `cost` and
# `est` lines) minutes into the job; when a new one appears the job plans again: the library builds not finished yet
# (every unit counted, an upper bound), the program sets planned so far (a program the cache holds is counted too: an
# upper bound) and the tier's test seconds, on this box's cores in THE ORDER OF WORK, and raises its cap to that from
# now (the queue raises a cap, never lowers it). Round 6 kept its 178 minutes while its 65 programs needed hours. One
# Python run per new plan file (at most three a job); the PLAN lines, with THE BOXES, go to the log.
PROG_PLANS_SEEN=""; RECORDS_AT=$(date +%s)
replan_programs() {
    local f t got="" specs=() builds=() i cap need
    f="$RES/native/logs/testsuite-plan-cpu.txt"
    [ ! -s "$f" ] || { specs+=(--programs "host:$f"); got+=" host"; }
    for t in ${FAST_PROGS[@]+"${FAST_PROGS[@]}"}; do
        f="$RES/fast-checks/$t/logs/testsuite-plan-gpu.txt"
        [ ! -s "$f" ] || { specs+=(--programs "$t:$f"); got+=" $t"; }
    done
    [ -n "$got" ] && [ "$got" != "$PROG_PLANS_SEEN" ] || return 0
    PROG_PLANS_SEEN=$got
    for (( i = 0; i < ${#PLAN_BUILD_UNITS[@]}; i++ )); do
        [ -f "$RES/rc/${PLAN_BUILD_UNITS[$i]}" ] || builds+=("${PLAN_BUILDS[$(( 2 * i ))]}" "${PLAN_BUILDS[$(( 2 * i + 1 ))]}")
    done
    python3 tools/ops/compile_sched.py plan --cores "$CORES" ${builds[@]+"${builds[@]}"} --tests-s "$PLAN_TESTS_S" --staging-s 0 \
        "${PLAN_MEMORY[@]}" "${specs[@]}" ${PLAN_RECORD[@]+"${PLAN_RECORD[@]}"} --history "$BASE/compile_history.tsv" \
        --units-map tools/ops/capi_units.json > "$RES/logs/plan-programs.log" 2>&1 \
        || { say "the plan with the check programs failed (logs/plan-programs.log): the cap stays $CAP_WRITTEN min"; return 0; }
    grep '^PLAN ' "$RES/logs/plan-programs.log" | while IFS= read -r l; do say "replan:${got}: $l"; done
    cap=$(sed -n 's/^CAP \([0-9][0-9]*\)$/\1/p' "$RES/logs/plan-programs.log" | tail -n 1)
    [[ "${cap:-}" =~ ^[0-9]+$ ]] && [ -n "${GQ_JOB_DIR:-}" ] && [ -d "$GQ_JOB_DIR" ] || return 0
    need=$(( ( $(date +%s) - START ) / 60 + cap ))
    [ "$need" -gt "$CAP_WRITTEN" ] || return 0
    echo "$need" > "$GQ_JOB_DIR/cap_min"; CAP_WRITTEN=$need
    say "cap from the plan with the check programs (${got# }): $need min from the start$([ "$need" -le "${GQ_PLAN_MAX_CAP_MIN:-720}" ] || echo ", over the queue's plan_max_cap ${GQ_PLAN_MAX_CAP_MIN:-720} min: the job may be cut there; THE BOXES above say how many boxes to rent")"
}
# THE C REPLAY'S STOP LINES AT ONCE (lane w679; round 6: the estimator smoke's SIGSEGV was seen only in the adapters'
# log after the job). While the adapters unit runs (and once when it ends), every new CAPI_SMOKE_STOP line of its C log
# (tools/ops/capi_smoke.sh prints a failed part's last lines as the part ends) goes into this job's own log, the rest of
# the job going on. One grep of one log every scheduler turn, only while that unit runs
CAPI_STOP_SEEN=0
capi_stop_tick() {
    local log="$RES/adapters/logs/c.log" n
    [ -n "${SCHED_PID[adapters]:-}" ] || [ "${1:-}" = end ] || return 0
    [ -f "$log" ] || return 0
    n=$(grep -c -a '^CAPI_SMOKE_STOP: ' "$log" 2> /dev/null)
    [[ "$n" =~ ^[0-9]+$ ]] && [ "$n" -gt "$CAPI_STOP_SEEN" ] || return 0
    grep -a '^CAPI_SMOKE_STOP: ' "$log" | sed -n "$(( CAPI_STOP_SEEN + 1 )),${n}p" | cut -c1-300 \
        | while IFS= read -r l; do say "C REPLAY ${l}"; done
    CAPI_STOP_SEEN=$n
}
sched_on_tick() {
    disk_tick
    capi_stop_tick
    replan_programs
    # (WHAT A KILLED JOB KEEPS: the records into the results every ten minutes, for the periodic uploads)
    if [ $(( $(date +%s) - RECORDS_AT )) -ge 600 ]; then keep_records; RECORDS_AT=$(date +%s); fi
    [ -z "${SCHED_PID[lib-cpu]:-}" ] || lib_red_scan   # THE LIBRARY IS RED, as soon as a unit failed
    local total=0 total_lib=0 running=0 free names=()
    [ -s "$READY" ] && total=$(( $(wc -l < "$READY") ))   # arithmetic: a wc that pads its count still gives a bare number
    [ -s "$READY_LIB" ] && lib_ready && total_lib=$(( $(wc -l < "$READY_LIB") ))
    [ "$total" -gt "$READY_SEEN" ] || [ "$total_lib" -gt "$READY_LIB_SEEN" ] || return 0
    [ -f "$CSTATE" ] && [ -n "${SCHED_PID[build-cpu]:-}" ] && read -r _ running _ < "$CSTATE"
    [[ "$running" =~ ^[0-9]+$ ]] || running=0
    free=$(( CORES - running - $(active_slices) ))
    [ "$free" -gt 0 ] || return 0
    # (built, in the run list, and not dealt yet: the build's end may have dealt the rest already, sched_on_done)
    mapfile -t names < <({ [ "$total" -le "$READY_SEEN" ] || sed -n "$(( READY_SEEN + 1 )),${total}p" "$READY"
                           [ "$total_lib" -le "$READY_LIB_SEEN" ] || sed -n "$(( READY_LIB_SEEN + 1 )),${total_lib}p" "$READY_LIB"; } \
        | tr ' ' '\n' | grep . | grep -x -F -f "$RES/plan/run.txt" | grep -v -x -F -f "$DEALT")
    [ "$total" -le "$READY_SEEN" ] || READY_SEEN=$total
    [ "$total_lib" -le "$READY_LIB_SEEN" ] || READY_LIB_SEEN=$total_lib
    [ ${#names[@]} -gt 0 ] || return 0
    deal_slices "$free" "${names[@]}"
    say "${#names[@]} built checks dealt into $(( free < ${#names[@]} ? free : ${#names[@]} )) slices while $running compiles run"
}
sched_pending_note() {
    if [ -n "${SCHED_PID[build-cpu]:-}" ]; then echo "build-cpu compiles $(cat "$CSTATE" 2> /dev/null || echo '?'); each check is dealt when its program is built ($(grep -c . "$DEALT") dealt)"; fi
    if [ -n "$LINK_UNIT" ] && [ -n "${SCHED_PID[$LINK_UNIT]:-}" ]; then echo "the check slices also wait for $LINK_UNIT"; fi
    if [ -n "${SCHED_PID[lib-cpu]:-}" ]; then echo "the linked checks and the adapters are queued when lib-cpu is done"; fi
}
sched_pending_cause() {  # compile-memory when a program set still has compiles waiting (native_testsuite_groups.py compile
    # `running R done D of T`): asked only below 80 percent busy with no unit queued, when cores are free, so what those
    # compiles wait for is memory
    local f r d t
    for f in "$CSTATE" "$RES"/fast-checks/*/logs/testsuite-compile-state-gpu.txt; do
        [ -f "$f" ] && read -r _ r _ d _ t < "$f" || continue
        [[ "$r $d $t" =~ ^[0-9]+\ [0-9]+\ [0-9]+$ ]] || continue
        [ $(( t - r - d )) -le 0 ] || { echo compile-memory; return 0; }
    done
}
SAMPLER=$(busy_sampler "$BUSY_FILE" 60); UNITS_AT=$(( $(date +%s) - START ))
# the plan: every unit with its estimate (measured on this box, else the default) against the shared budget
sum=0
for line in ${QUEUE[@]+"${QUEUE[@]}"}; do
    IFS=$'\t' read -r name class est spec <<< "$line"; sum=$(( sum + est ))
    spec=${spec//	/ }
    say "plan unit $name: estimate $(sched_gib "$est") GiB$([[ " $spec " == *" each="* ]] && echo ' per job') ($(peak_src "$class")); cores: ${spec:-1}; recorded seconds: ${UNIT_SECS_MIN[$class]:-none}${UNIT_SECS_MAX[$class]:+ to ${UNIT_SECS_MAX[$class]}}"
done
say "PARALLEL PLAN: ${#QUEUE[@]} units now$([ "$DO_NATIVE" = 1 ] && echo " + check slices as their programs are built, on the cores the compiles leave"), estimates sum $(sched_gib "$sum") GiB;" \
    "memory budget $(sched_gib "$BUDGET_KB") GiB of $(sched_gib "$TOTAL_KB") shared by every job on the box; $CORES cores." \
    "Units start as memory and cores free (waiting, never skipped; a smaller unit backfills memory held for a waiting one only when it ends first: tools/ops/box_mem_sched.sh BACKFILL); busy cores of total every minute with each waiting unit's reason when below 80%"
sched_loop

# ---- THE PRE-FREEZE GPU PASS's LIBRARIES (CPU_CHECK_FAST_PASS=1; header, audit w503a) ----
# Per fast target, ONE directory of this box's bytes as the release ships them: the CPU column's library (lib-cpu's
# directory, copied) with the target's fast library added by tools/ops/unit_store.py build from the box's store (the
# fastlib-<target> unit put it there: every library a hit, nothing compiled; a miss is compiled HERE, never on a GPU
# box), packed as fast-checks/fast-lib-<target>.tar.gz. tools/ops/fast_pass.sh stages it and runs the pass beside exactly
# those bytes (MOJOLEARN_LIB_DIR, NC_LINK_BUILD_LIB=0), as tools/ops/capi_gpu_gate_job.sh runs beside the wheel's.
# The two targets side by side (two directories, two processes); after sched_loop, so every core the units held is free
# and the busy-core sampler still counts them. A target whose directory is not packed is a red compile row (the job was
# asked for the pass's inputs and does not have them).
FASTLIB_PACKED=(); FASTLIB_RED=()
if [ "$FAST_PASS" = 1 ] && [ "$TIER" != suite ] && [ ${#FAST_PROGS[@]} -gt 0 ]; then
    if [ "$(cat "$RES/rc/lib-cpu" 2> /dev/null)" != 0 ] || [ ! -f "$LINK_LIB_DIR/libmojolearn_core.so" ]; then
        for t in "${FAST_PROGS[@]}"; do
            FASTLIB_RED+=("$t: the CPU library (lib-cpu) is not green, so there is no library directory for the pass")
        done
    else
        fl_pids=()
        for t in "${FAST_PROGS[@]}"; do
            (
                d="$WT/build/fastpass-$t"; out="$RES/fast-checks/fast-lib-$t.tar.gz"
                rm -rf "$d" "$out" "$out.part"
                ulimit -s unlimited 2> /dev/null
                cp -a "$LINK_LIB_DIR" "$d" || { echo "fastlib-pack: the CPU library directory could not be copied"; exit 3; }
                python3 tools/ops/unit_store.py build --target "$t" --mode fast --out-dir "$d" --no-generate \
                    || { echo "fastlib-pack: unit_store.py build --target $t --mode fast failed"; exit 4; }
                for f in "libmojolearn_core_${t}_fast.so" libmojolearn_core.so; do
                    [ -f "$d/$f" ] || { echo "fastlib-pack: $f is not in the directory"; exit 5; }
                done
                # (the store keys files written beside the pack went with lane w506: no gate carries a row of the pass)
                { tar -C "$d" --exclude=./logs -czf "$out.part" . && mv -f "$out.part" "$out"; } \
                    || { rm -f "$out.part"; echo "fastlib-pack: the directory could not be packed"; exit 6; }
                rm -rf "$d"
                echo "fastlib-pack: packed $(du -h "$out" | cut -f1) ($out)"
            ) > "$RES/logs/fastlib-pack-$t.log" 2>&1 < /dev/null &
            fl_pids+=("$!")
        done
        i=0
        for t in "${FAST_PROGS[@]}"; do
            if wait "${fl_pids[$i]}"; then FASTLIB_PACKED+=("$t")
            else FASTLIB_RED+=("$t: $(grep -a -m 1 '^fastlib-pack: ' "$RES/logs/fastlib-pack-$t.log" | cut -c1-200) (logs/fastlib-pack-$t.log)"); fi
            i=$(( i + 1 ))
        done
    fi
fi
kill "$SAMPLER" 2> /dev/null
WALL=$(( $(date +%s) - START ))
BUSY=$(busy_of "$RES/busy_cores.txt")
# (lane w670: mean and minimum busy cores of total, the longest stretch below 80 percent and the cause its minute reports
# gave; tools/ops/box_mem_sched.sh sched_busy_report, read once here)
BUSY_REPORT=$(sched_busy_report "$RES/busy_cores.txt" "$RES/busy_reasons.tsv" "$CORES")
say "$BUSY_REPORT"
# (lane w873: the round's idle core minutes, summed by cause)
IDLE_REPORT=$(sched_idle_report "$RES/busy_reasons.tsv" "$CORES" "${UNITS_AT:-0}")
say "$IDLE_REPORT"

# ---- measured peaks for the next job on this box (largest process of each unit, kB) ----
# The peak is the LARGEST ONE PROCESS of the unit's tree (/usr/bin/time's maximum resident set size), never the sum: for
# a compile unit that is one compiler's peak (a linked compile for link-cpu, the largest program for build-cpu and
# fastchecks-<t>, whose own gates then reserve each program's measured peak), which carries to a box of another size
# as it is. THE UNITS' RECORDED SECONDS (lane w670; box_mem_sched.sh BACKFILL): each row also keeps the unit's wall
# seconds, its tasks (a check slice's checks; 1 for every other unit) and the cores it was dealt ("-" when unknown).
# WRITTEN AS EACH UNIT ENDS (audit w670a: peaks_row from sched_on_done, into $RES/peaks.tsv and the box's), so a job
# stopped at its cap keeps the rows of the units it finished (round 6: link-cpu's measured peak was never written, and
# the next box would have reserved its 32 x 3000 MB default again); nothing more here.
# the library units' compile history (THE MEASURED PEAKS OF THE LIBRARY UNITS ON A NEW BOX, above) and the record of
# the check programs' compiles (audit w670a: THE CHECK PROGRAMS' MEMORY ON A NEW BOX, and the program dealing that
# keeps their keys, native_testsuite_groups.py THE DEALING HOLDS) leave the box with the results, so
# `tools/cpu_central.sh up` brings them back to the next box (keep_records, the same on TERM)
keep_records
# THE STAGING THE PLAN COUNTS (above the plan): this job's measured staging of its library builds into
# $BASE/plan_staging_s ("<seconds before the plan> <seconds after it to the first compile>"), the longest of its builds:
# the store's keys and fetch (unit_store.py's summary line) and capi_split's prepare (its wall line). Written only when
# a library build said both; kept with the results so the next box's `up` can bring it back
post_s=0
for f in "$RES"/logs/lib-cpu.log "$RES"/logs/libcore-cpu.log "$RES"/logs/fastlib-*.log; do
    [ -f "$f" ] || continue
    kf=$(sed -n 's/^unit_store: .*: fetched [0-9]* ([0-9.]* MB, \([0-9]*\) s), .*; keys \([0-9]*\) s; total .*/\1 \2/p' "$f" | tail -n 1)
    pr=$(sed -n 's/^capi_split: wall=[0-9]*s prepare=\([0-9]*\)s .*/\1/p' "$f" | tail -n 1)
    [ -n "$kf" ] || continue
    s=$(( ${kf% *} + ${kf#* } + ${pr:-0} ))
    [ "$s" -le "$post_s" ] || post_s=$s
done
if [ "$post_s" -gt 0 ]; then
    echo "${PLAN_AT:-0} $post_s" > "$BASE/plan_staging_s"; cp "$BASE/plan_staging_s" "$RES/plan_staging_s"
    say "staging measured for the next plan: ${PLAN_AT:-0} s before the plan, $post_s s after it to the first compile ($BASE/plan_staging_s)"
fi

# ---- THE EVIDENCE TABLE's update: the rows this job really ran, nothing else; the last sha of every check not run ----
if [ "$TIER" != suite ] && [ "$TIER" != compile ]; then
    if [ -s "$EV/keys.tsv" ]; then
        # one job at a time updates the box's table; the job's copy (verdict-table/table/) goes to R2 with the results
        # (--built-bytes: each really-run row's built-bytes key, and the key of every row the built bytes keep brought
        # to this commit's; THE SECOND PLAN in the header)
        ( flock 9; python3 tools/ops/verdict_table.py update --table "$TABLE" --keys "$EV/keys.tsv" --run "$RES" \
              --sha "$SHA" --job "$TAG" --units "${VERIFY_ROWS:-none}" ${BUILT_BYTES:+--built-bytes "$EV/built-bytes.json"}
          rm -rf "$EV/table"; cp -R "$TABLE" "$EV/table" ) 9> "$TIERS/table.lock" > "$RES/logs/evidence-update.log" 2>&1
        say "$(grep -m 1 '^verdict_table update' "$RES/logs/evidence-update.log" || echo 'the evidence table was not updated (logs/evidence-update.log)')"
    fi
    # every check of the column this job did not really run: skipped by the selection, or carried by the table
    { cat "$RES/tiers/native-skipped.txt" 2> /dev/null; sed -n 's/^CARRIED native \([^ ]*\) .*/\1/p' "$EV/carried.txt" 2> /dev/null; } \
        | sort -u > "$RES/tiers/not-run.txt"
    python3 tools/ops/verdict_table.py last --table "$TABLE" --names "$RES/tiers/not-run.txt" \
        > "$RES/tiers/last.txt" 2>> "$RES/logs/evidence-update.log"
fi
# the adapters' part (a tier): adapters: N green: G red: R skipped: S, line 3 of adapters/SUMMARY.md
AT=""; AF=0; AN=0

# ---- verdicts, through the steps script's summary ----
# Three outcomes, never folded: PASSED, FAILED (it ran and failed; its first error is listed) and NOT RUN (it never ran
# or left no result: cannot fit, the build it needs failed, or the job was cut short; its reason is listed).
TOTAL=0; PASSED=0; FAILED=0; NOTRUN=0; PARTS=(); FIRST=(); NOTRUN_WHY=()
# Per-part counts for the three verdict lines (lane fx-box-tooltests, 2026-11-20): compile = build-cpu; native = the
# native checks; tools = the tool tests. A lane's compile result stays readable
# when only the tool tests are red. "" = the part is not in this suite.
CT=""; CF=0; CN=0; NT=""; NF=0; NN=0; TT=""; TF=0; TN=0
why_not_run() {  # <unit>: the reason a unit has no result
    if [ -s "$RES/notrun/$1" ]; then cat "$RES/notrun/$1"
    elif [ ! -f "$RES/rc/$1" ]; then echo "never started (the job ended or was cancelled first)"
    else echo "ran (rc $(cat "$RES/rc/$1")) but left no result"; fi
}
first_error() {  # <log> [<log>...]: the first error line, else the last two lines of the first log that exists
    local f l
    for f in "$@"; do [ -s "$f" ] || continue; l=$(grep -m 1 -iE 'error' "$f" | cut -c1-220); [ -z "$l" ] || { echo "$l"; return; }; done
    for f in "$@"; do [ -s "$f" ] || continue; tail -n 2 "$f" | tr '\n' ' ' | cut -c1-220; return; done
    echo "no log"
}
unit_error() {  # <unit> <log>...: the scheduler's reason for a unit it ended unstarted (rc 75: no build lock; rc 76: a
    # DEADLOCK, tools/ops/box_mem_sched.sh), else the first error of its logs
    local u=$1; shift
    if [ -s "$RES/notrun/$u" ]; then head -c 400 "$RES/notrun/$u"; else first_error "$@"; fi
}
if [ "$DO_NATIVE" = 1 ]; then
    cp "$RES/plan/planned.txt" "$RES/native/planned.txt"
    { echo "box: $(hostname), $CORES cores, $(( TOTAL_KB / GIB )) GiB; busy cores of $CORES: $BUSY"; } > "$RES/notes.txt"
    MERGED="$RES/native" SOURCE_SHA=$SHA SUMMARY_NOTES="$RES/notes.txt" bash "$STEPS" summary > "$RES/logs/native-summary.log" 2>&1
    mv -f SUMMARY.md REPORT.txt notes.txt "$RES/native/" 2> /dev/null
    planned=$(grep -c . "$RES/plan/planned.txt" 2> /dev/null || echo 0)
    brc=$(cat "$RES/rc/build-cpu" 2> /dev/null || echo none)
    # the build is a unit of its own: passed, failed (first error) or not run (a tier with every verdict reused builds
    # nothing: NEED_BUILD 0)
    if [ "$planned" -gt 0 ] && [ "$NEED_BUILD" = 1 ]; then
        TOTAL=$(( TOTAL + 1 )); CT=$(( ${CT:-0} + 1 ))
        case "$brc" in
            0) PASSED=$(( PASSED + 1 )) ;;
            none) NOTRUN=$(( NOTRUN + 1 )); CN=$(( CN + 1 )); NOTRUN_WHY+=("- build-cpu: $(why_not_run build-cpu)") ;;
            *) FAILED=$(( FAILED + 1 )); CF=$(( CF + 1 )); FIRST+=("- build-cpu (rc $brc): $(unit_error build-cpu "$RES/native/logs/build-cpu.log" "$RES/logs/build-cpu.log")") ;;
        esac
    fi
    # (the tiers' library, lib-cpu, is counted below for every tier: the compile tier runs no native check)
    # the link unit (QUEUE note) is a compile unit too: its own setup failure (each linked check's compile is its row)
    if [ "$planned" -gt 0 ] && [ -n "$LINK_UNIT" ]; then
        lrc=$(cat "$RES/rc/$LINK_UNIT" 2> /dev/null || echo none)
        TOTAL=$(( TOTAL + 1 )); CT=$(( ${CT:-0} + 1 ))
        case "$lrc" in
            0) PASSED=$(( PASSED + 1 )) ;;
            none) NOTRUN=$(( NOTRUN + 1 )); CN=$(( CN + 1 )); NOTRUN_WHY+=("- $LINK_UNIT: $(why_not_run "$LINK_UNIT")") ;;
            *) FAILED=$(( FAILED + 1 )); CF=$(( CF + 1 )); FIRST+=("- $LINK_UNIT (rc $lrc): $(unit_error "$LINK_UNIT" "$RES/native/logs/link-cpu.log" "$RES/logs/$LINK_UNIT.log")") ;;
        esac
    fi
    line=$(sed -n 3p "$RES/native/SUMMARY.md" 2> /dev/null)
    read -r n p f m < <(echo "$line" | sed -E 's/checks: ([0-9]+) +passed: ([0-9]+) +failed: ([0-9]+) +missing: ([0-9]+).*/\1 \2 \3 \4/')
    if [[ "${n:-}" =~ ^[0-9]+$ ]] && [[ "${m:-}" =~ ^[0-9]+$ ]]; then
        # a planned check without a result was not run (the build failed or was not run, or its slice never started)
        TOTAL=$(( TOTAL + n )); PASSED=$(( PASSED + p )); FAILED=$(( FAILED + f )); NOTRUN=$(( NOTRUN + m ))
        NT=$n; NF=$f; NN=$m
        PARTS+=("native checks: $n planned, $p passed, $f failed, $m not run")
        if [ "$m" -gt 0 ]; then
            if [ "$brc" != 0 ]; then
                NOTRUN_WHY+=("- $m native checks: build-cpu $([ "$brc" = none ] && echo 'was not run' || echo "failed (rc $brc)")")
                # (audit w590a: with build-cpu red too, the programs it left uncompiled because the library is red
                # were named only as the build's failure)
                [ ! -s "$SKIPPED_LIB" ] || NOTRUN_WHY+=("- of them $(grep -c . "$SKIPPED_LIB") not compiled: library red ($(head -n 1 "$LIB_RED_FILE" 2> /dev/null | cut -c1-200); native/logs/testsuite-skipped-lib-cpu.txt)")
            else
                for t in "$RES"/plan/shard-*.tasks; do
                    [ -f "$t" ] || continue; u=$(basename "$t" .tasks)
                    [ -f "$RES/rc/$u" ] || NOTRUN_WHY+=("- native $u ($(wc -w < "$t" | tr -d ' ') checks): $(why_not_run "$u")")
                done
                [ ! -s "$RES/notrun/front-units" ] || NOTRUN_WHY+=("- $(cat "$RES/notrun/front-units")")
                NOTRUN_WHY+=("- $m native checks have no result file or stopped on a full disk or for memory in total (native/REPORT.txt lists them)")
            fi
            # the DISK and OUT OF MEMORY rows (native_checks_report.py machine_stopped): named here, counted not run,
            # never failed
            disk_note=$(grep -m 1 '^- DISK: ' "$RES/native/SUMMARY.md" 2> /dev/null)
            [ -z "$disk_note" ] || NOTRUN_WHY+=("$disk_note")
            oom_note=$(grep -m 1 '^- OUT OF MEMORY: ' "$RES/native/SUMMARY.md" 2> /dev/null)
            [ -z "$oom_note" ] || NOTRUN_WHY+=("$oom_note")
        fi
    else
        TOTAL=$(( TOTAL + planned )); NOTRUN=$(( NOTRUN + planned )); NT=$planned; NN=$planned
        PARTS+=("native checks: $planned planned, no summary (logs/native-summary.log): counted not run")
        NOTRUN_WHY+=("- native checks: the summary step left no counts ($(first_error "$RES/logs/native-summary.log"))")
    fi
    while IFS= read -r g; do FIRST+=("- native $g"); done < <(grep '^## ' "$RES/native/REPORT.txt" 2> /dev/null | head -n 15 | cut -c4-240)
fi
# failed_unit_lines <build log> <unit logs dir, results-relative>: EVERY library unit the build log says did not compile,
# one line each with its first error and its log (THE UNIT LOGS). Before (lane w590), the summary named one error of
# one unit per library build: cpc1-0001 showed decomposition's and "link-cpu" while nine units had failed.
failed_unit_lines() {
    awk -v d="$2" '
        function noerr() { print "  - unit " u ": no error line in its log (lib/" d "/" u ".log)" }
        /^capi_split: [a-z0-9_]+ did not compile: / { if (want) noerr(); u = $2; want = 1; next }
        want && /^capi_split:   / { sub(/^capi_split:   /, ""); print "  - unit " u ": " substr($0, 1, 220) " (lib/" d "/" u ".log)"; want = 0; next }
        want { noerr(); want = 0 }
        END { if (want) noerr() }' "$1" 2> /dev/null
}
# the tiers' library (lib-cpu) is a compile unit, in every tier that queued it (the compile tier: the whole job)
if [ "$LIB_QUEUED" = 1 ]; then
    librc=$(cat "$RES/rc/lib-cpu" 2> /dev/null || echo none)
    TOTAL=$(( TOTAL + 1 )); CT=$(( ${CT:-0} + 1 ))
    case "$librc" in
        0) PASSED=$(( PASSED + 1 )) ;;
        none) NOTRUN=$(( NOTRUN + 1 )); CN=$(( CN + 1 )); NOTRUN_WHY+=("- lib-cpu: $(why_not_run lib-cpu)") ;;
        *) FAILED=$(( FAILED + 1 )); CF=$(( CF + 1 ))
           nfu=$(failed_unit_lines "$RES/logs/lib-cpu.log" host-identical | grep -c .)
           FIRST+=("- lib-cpu (rc $librc): $nfu library units did not compile; $(unit_error lib-cpu "$RES/logs/lib-cpu.log")")
           while IFS= read -r l; do FIRST+=("$l"); done < <(failed_unit_lines "$RES/logs/lib-cpu.log" host-identical) ;;
    esac
fi
# THE FAST LIBRARIES (header): one compile unit each, with how many of its libraries were copied and compiled
for t in ${FAST_LIBS[@]+"${FAST_LIBS[@]}"}; do
    u="fastlib-$t"; frc=$(cat "$RES/rc/$u" 2> /dev/null || echo none)
    TOTAL=$(( TOTAL + 1 )); CT=$(( ${CT:-0} + 1 ))
    case "$frc" in
        0) PASSED=$(( PASSED + 1 )) ;;
        none) NOTRUN=$(( NOTRUN + 1 )); CN=$(( CN + 1 )); NOTRUN_WHY+=("- $u: $(why_not_run "$u")") ;;
        *) FAILED=$(( FAILED + 1 )); CF=$(( CF + 1 )); FIRST+=("- $u (rc $frc): $(unit_error "$u" "$RES/logs/$u.log")")
           while IFS= read -r l; do FIRST+=("$l"); done < <(failed_unit_lines "$RES/logs/$u.log" "$t-fast") ;;
    esac
    PARTS+=("fast library $t: $(grep -a "^unit_store: $t fast: " "$RES/logs/$u.log" 2> /dev/null | tail -n 1 | cut -c1-240 || true)")
done
# THE FAST CHECKS' PROGRAMS (QUEUE note): one compile unit per target, red when a program of the cover does not compile
# (its first error named), with what tools/ops/fast_checks_build.sh says it reused or compiled; the sets and their
# digests leave the box with the results (fast-checks/, FAST-SHA256SUMS: what tools/ops/fast_pass.sh stages on a GPU)
if [ -n "$FAST_RED" ]; then
    TOTAL=$(( TOTAL + 1 )); FAILED=$(( FAILED + 1 )); CT=$(( ${CT:-0} + 1 )); CF=$(( CF + 1 ))
    FIRST+=("- fast check programs: $FAST_RED")
elif [ ${#FAST_PROGS[@]} -eq 0 ] && [ -n "$FAST_NOTE" ]; then
    PARTS+=("fast check programs: $FAST_NOTE")
fi
for t in ${FAST_PROGS[@]+"${FAST_PROGS[@]}"}; do
    u="fastchecks-$t"; frc=$(cat "$RES/rc/$u" 2> /dev/null || echo none)
    TOTAL=$(( TOTAL + 1 )); CT=$(( ${CT:-0} + 1 ))
    case "$frc" in
        0) PASSED=$(( PASSED + 1 )) ;;
        none) NOTRUN=$(( NOTRUN + 1 )); CN=$(( CN + 1 )); NOTRUN_WHY+=("- $u: $(why_not_run "$u")") ;;
        *) FAILED=$(( FAILED + 1 )); CF=$(( CF + 1 ))
           fwhy=$(grep -a -m 1 -e '^fast checks with no program' -e 'REFUSED' "$RES/logs/$u.log" 2> /dev/null | cut -c1-240)
           FIRST+=("- $u (rc $frc): ${fwhy:-$(unit_error "$u" "$RES/logs/$u.log")}")
           while IFS= read -r l; do FIRST+=("  - $l"); done < <(grep -a '^fast check [^ ]* (' "$RES/logs/$u.log" 2> /dev/null | head -n 10 | cut -c1-240) ;;
    esac
    PARTS+=("fast check programs $t: $(grep -a -m 1 "FAST CHECKS $t: " "$RES/logs/$u.log" 2> /dev/null | sed 's/^\[[^]]*\] //' | cut -c1-240)")
done
# THE PRE-FREEZE GPU PASS's LIBRARIES (after sched_loop): one compile row per target the job was asked to pack
for t in ${FASTLIB_PACKED[@]+"${FASTLIB_PACKED[@]}"}; do
    TOTAL=$(( TOTAL + 1 )); CT=$(( ${CT:-0} + 1 )); PASSED=$(( PASSED + 1 ))
    PARTS+=("fast pass library $t: $(grep -a -m 1 '^fastlib-pack: packed ' "$RES/logs/fastlib-pack-$t.log" 2> /dev/null | cut -c1-200)")
done
for l in ${FASTLIB_RED[@]+"${FASTLIB_RED[@]}"}; do
    TOTAL=$(( TOTAL + 1 )); CT=$(( ${CT:-0} + 1 )); FAILED=$(( FAILED + 1 )); CF=$(( CF + 1 ))
    FIRST+=("- fast pass library $l")
done
if [ ${#FAST_PROGS[@]} -gt 0 ]; then
    [ -z "$FAST_NOTE" ] || PARTS+=("fast check programs: $FAST_NOTE")
    # (the programs' packs and, for the pre-freeze GPU pass, the library directories' packs: fast_pass.sh checks both)
    ( cd "$RES/fast-checks" && ls fast-checks-*.tar.gz > /dev/null 2>&1 \
        && sha256sum $(ls fast-checks-*.tar.gz fast-lib-*.tar.gz 2> /dev/null) > FAST-SHA256SUMS ) \
        || PARTS+=("fast check programs: no set packed (no FAST-SHA256SUMS)")
    printf '%s\n' 'fast-checks/*.tar.gz' 'fast-checks/FAST-SHA256SUMS' 'fast-checks/fast-*.t*' 'fast-checks/*/results/*' \
        'fast-checks/*/logs/*' 'fast-checks/fast-lib-*.json' 'logs/fastlib-pack-*.log' >> "$RES/persist-keep.txt"
fi
if [ "$DO_TOOLS" = 1 ]; then
    tt=$(grep -m 1 '^TOOL-TESTS ' "$RES/logs/tools.log" 2> /dev/null)
    if [ -n "$tt" ]; then
        tp=$(echo "$tt" | sed -n 's/.*passed=\([0-9]*\).*/\1/p'); tf=$(echo "$tt" | sed -n 's/.* failed=\([0-9]*\).*/\1/p')
        te=$(echo "$tt" | sed -n 's/.*errors=\([0-9]*\).*/\1/p')
        tp=${tp:-0}; tf=${tf:-0}; te=${te:-0}
        TOTAL=$(( TOTAL + tp + tf + te )); PASSED=$(( PASSED + tp )); FAILED=$(( FAILED + tf + te ))
        TT=$(( tp + tf + te )); TF=$(( tf + te ))
        PARTS+=("tools: $tt")
        while IFS= read -r l; do FIRST+=("- tools $l"); done < <(grep -E '^  FAILED ' "$RES/logs/tools.log" | head -n 20 | sed 's/^  //' | cut -c1-240)
    elif [ -f "$RES/rc/tools" ] && [ ! -s "$RES/notrun/tools" ]; then
        TOTAL=$(( TOTAL + 1 )); FAILED=$(( FAILED + 1 )); TT=1; TF=1
        PARTS+=("tools: ran (rc $(cat "$RES/rc/tools")) with no TOOL-TESTS line: counted failed")
        FIRST+=("- tools (rc $(cat "$RES/rc/tools")): $(first_error "$RES/logs/tools.log")")
    else
        TOTAL=$(( TOTAL + 1 )); NOTRUN=$(( NOTRUN + 1 )); TT=1; TN=1
        PARTS+=("tools: not run")
        NOTRUN_WHY+=("- tools: $(why_not_run tools)")
    fi
fi
if [ -n "$ADAPTERS_SEL" ]; then
    # one row per selected adapter (tools/ops/adapter_tests_job.sh SUMMARY.md line 3; red = failed, the job's own
    # missing summary = every selected adapter not run)
    al=$(sed -n 3p "$RES/adapters/SUMMARY.md" 2> /dev/null)
    if [[ "$al" =~ ^adapters:\ ([0-9]+)\ green:\ ([0-9]+)\ red:\ ([0-9]+)\ skipped:\ ([0-9]+) ]]; then
        an=${BASH_REMATCH[1]}; ag=${BASH_REMATCH[2]}; ar=${BASH_REMATCH[3]}; as=${BASH_REMATCH[4]}
        TOTAL=$(( TOTAL + an )); PASSED=$(( PASSED + ag )); FAILED=$(( FAILED + ar )); NOTRUN=$(( NOTRUN + as ))
        AT=$an; AF=$ar; AN=$as
        PARTS+=("adapters ($ADAPTERS_SEL; verify lanes of units ${VERIFY_ROWS:-none} and the tamper check): $al")
        while IFS= read -r l; do FIRST+=("- adapter ${l#- }"); done < <(grep -E '^- [a-z]+: red' "$RES/adapters/SUMMARY.md" | cut -c1-240)
    else
        an=$(tr ',' '\n' <<< "$ADAPTERS_SEL" | grep -c .)
        TOTAL=$(( TOTAL + an )); NOTRUN=$(( NOTRUN + an )); AT=$an; AN=$an
        PARTS+=("adapters ($ADAPTERS_SEL): no summary: counted not run")
        NOTRUN_WHY+=("- adapters: $(why_not_run adapters)")
    fi
fi
# (the forms unit's verdict went with the unit, lane w131-tools-off-box: the forms run on the laptop, header)
grep -h '^TOOLS: ' "$RES/logs/tools.log" 2> /dev/null | head -n 1 | sed 's/^/- /' > "$RES/tool-notes.txt"
# (Removed 2026-12-12, lane w32-tools-audit: the carried red rows, counted failed and never rerun. A failed row is never
# carried now: it runs again in every job until it passes, tools/ops/verdict_table.py plan.)
# the free disk fell under the floor between stages (FREE DISK above): one red row, its units' reasons under "not run"
if [ -n "$DISK_RED" ]; then TOTAL=$(( TOTAL + 1 )); FAILED=$(( FAILED + 1 )); FIRST+=("- $DISK_RED"); fi
[ "$TIER" != compile ] || PARTS+=("native checks, adapters, verify smoke: not in this tier ($COMPILE_ONLY)")
if [ "$TIER" = affected ] && [ "$TOTAL" -eq 0 ]; then
    # the change reaches no check, no library unit and no adapter (tiers/selection.txt says why; a tooling-only change
    # lands here: its tests are the laptop's)
    RESULT="green"; EXIT=0; PARTS+=("affected: the change reaches nothing this tier runs (tiers/selection.txt)")
elif [ "$FAILED" -eq 0 ] && [ "$NOTRUN" -eq 0 ] && [ "$TOTAL" -gt 0 ]; then RESULT="green"; EXIT=0
elif [ "$FAILED" -gt 0 ]; then RESULT="red: $FAILED failed, $NOTRUN not run"; EXIT=1
elif [ "$TOTAL" -eq 0 ]; then RESULT="red: nothing was checked"; EXIT=3
else RESULT="red: $NOTRUN not run"; EXIT=3; fi
part_verdict() {  # <total or ""> <failed> <not run>: green | red: ... | not in this suite
    if [ -z "$1" ]; then echo "not in this suite"
    elif [ "$1" -eq 0 ]; then echo "red: nothing was checked"
    elif [ "$2" -gt 0 ]; then echo "red: $2 of $1 failed, $3 not run"
    elif [ "$3" -gt 0 ]; then echo "red: $3 of $1 not run"
    else echo "green ($1)"; fi
}
{
    echo "# CPU box checks ${SHA:0:10} suite $SUITE tier $TIER"
    echo
    echo "checks: $TOTAL  passed: $PASSED  failed: $FAILED  not run: $NOTRUN"
    echo "result: $RESULT"
    echo "verdict compile: $(part_verdict "$CT" "$CF" "$CN")"
    echo "verdict native: $(part_verdict "$NT" "$NF" "$NN")"
    if [ "$TIER" = suite ]; then echo "verdict tools: $(part_verdict "$TT" "$TF" "$TN")"
    else echo "verdict tools: $TOOLS_OFF_BOX"; fi
    echo "verdict adapters: $(part_verdict "$AT" "$AF" "$AN")"
    echo "verdict forms: $TOOLS_OFF_BOX (tools/ops/adapter_forms.sh)"
    echo
    for l in "${PARTS[@]}"; do echo "- $l"; done
    if [ "$TIER" != suite ] && [ "$TIER" != compile ]; then
        echo "- tier $TIER${SINCE:+ since ${SINCE:0:10}}: $(grep -m 1 '^native: ' "$RES/tiers/selection.txt" 2> /dev/null)"
        if [ -s "$EV/plan.txt" ]; then grep -h -E '^EVIDENCE (PLAN|tree-hash|built bytes)' "$EV/plan.txt" | sed 's/^/- /'
        else echo "- no evidence plan (logs/keys.log, logs/evidence-plan.log): every considered row ran"; fi
        echo "- $(grep -m 1 '^verdict_table update' "$RES/logs/evidence-update.log" 2> /dev/null || echo 'the evidence table was not updated')"
        echo "- library: the C runner's case scope (the libraries whose code changed against the evidence's library and the units reaching them)" \
             "$( { tr -d '\n' < "$LINK_LIB_DIR/changed-units.txt"; } 2> /dev/null || echo '-')"
        # (the braces: a missing file's redirect error went to the job log, cpc1-0001 line 1147; lane w590)
    fi
    cat "$RES/tool-notes.txt"
    echo "- busy cores of $CORES: $BUSY (sampled every 60 s); wall ${WALL}s"
    echo "- $BUSY_REPORT (busy_reasons.tsv: every minute report's busy cores and cause)"
    echo "- $IDLE_REPORT"
    echo "- disk: $(disk_free_gib) GiB free at the end; $(unit_store_note)"
    echo "- parallel plan: units admitted by memory (budget $(( BUDGET_KB / GIB )) GiB, 85% of the allocation's $(( TOTAL_KB / GIB )) GiB, one ledger shared by every job on the box; a unit waits for memory, never skipped; a smaller one backfills memory held for a waiting one only when it ends first) and by cores (each unit dealt its cores from the free ones, the library's compile slots counted: dealt/), estimates from measured peaks ($BASE/peaks.tsv; this job's in peaks.tsv)"
    # the CPU model beside the box (AGENTS.md part 3 "Times are compared only on the same box": the jobs' times are read
    # side by side; before, only tools/cpu_central.sh up's log named the model), and the RunPod flavor the box was rented
    # as (CPU_BOX_FLAVOR, passed by tools/cpu_central.sh check from the box's state: the picker falls back from cpu5m
    # to cpu3m when cpu5m has no capacity, and the two run the same job at different speeds)
    echo "- source $SHA; tools tree $(git -C "$TOOLS" rev-parse --short=10 HEAD 2> /dev/null); box $(hostname)," \
         "flavor ${CPU_BOX_FLAVOR:-unknown}, CPU" \
         "$(grep -m 1 '^model name' /proc/cpuinfo 2> /dev/null | cut -d: -f2 | sed 's/^ *//' || true)"
    echo
    echo "## first error per failed group"
    if [ ${#FIRST[@]} -eq 0 ]; then echo "none"; else for l in "${FIRST[@]}"; do echo "$l"; done; fi
    echo
    echo "## not run"
    if [ ${#NOTRUN_WHY[@]} -eq 0 ]; then echo "none"; else for l in "${NOTRUN_WHY[@]}"; do echo "$l"; done; fi
    # THE STAGES' TABLE (lane w679; tools/ops/compile_sched.py stages): each stage's expected end from this job's plans
    # (the library builds and the check programs: plan.log, plan-programs.log; the tests: the last evidence plan's
    # seconds) beside its actual end, the same table `compile_sched.py plan --explain` prints before a box is rented
    echo
    echo "## stages: expected and actual end, minutes after the job's start"
    ev_log="$RES/logs/evidence-plan-bytes.log"; [ -s "$ev_log" ] || ev_log="$RES/logs/evidence-plan.log"
    python3 "$TOOLS/tools/ops/compile_sched.py" stages --plan "$RES/logs/plan.log" --plan "$RES/logs/plan-programs.log" \
        --evidence "$ev_log" --rc-dir "$RES/rc" --start "$START" --plan-at "${PLAN_AT:-0}" 2>&1 \
        || echo "(the stages' table was not written)"
    echo "- the library step's own sub-steps: $(grep -a -m 1 '^check_tiers lib: TIMES ' "$RES/logs/lib-cpu.log" 2> /dev/null | cut -c1-300 || echo '-')"
    if [ -s "$RES/tiers/last.txt" ]; then
        # staleness made visible (Andrew, 2026-12-12): every check this job did not really run, with the sha it last
        # really ran at; the whole list in tiers/last.txt
        echo
        echo "## not run in this job: the sha each last really ran at"
        tail -n 1 "$RES/tiers/last.txt"
        grep '^LAST ' "$RES/tiers/last.txt" | head -n 40
    fi
} > "$RES/SUMMARY.md"
cat "$RES/SUMMARY.md"
# THE RELEASE RECORD on the box (one small file, a copy in the results for R2): a release run that left nothing unrun
# is the next affected run's <since>
if [ "$TIER" = release ] && [ "$NOTRUN" -eq 0 ] && [ "$TOTAL" -gt 0 ]; then
    python3 "$WT/tools/ops/check_tiers.py" --repo "$WT" since --store "$TIERS" --set "$SHA" --tier release > /dev/null \
        && cp "$TIERS/last-release.json" "$RES/tiers/last-release.json"
fi
# the adapters' logs are pinned whole (lane w49-adapters, 2026-12-12: job 0104 kept only box_persist's 200-line tail of
# each, so R's 930 failures and the C smoke's were unnamed; tools/ops/capi_release_build_job.sh pins the same paths)
printf '%s\n' 'tiers/*' 'verdict-table/*' 'adapters/SUMMARY.md' 'adapters/logs/*' >> "$RES/persist-keep.txt"
# THE UNIT LOGS (header) whole, and the library units' compile history (lane w590)
printf '%s\n' 'lib/*/*.log' 'compile_history.tsv' 'plan_staging_s' 'compile-costs.tsv' 'compile-costs.tsv.shapes' >> "$RES/persist-keep.txt"
# the minute records of busy cores and their causes, and each unit's dealt cores (lane w670: the summary's busy line)
printf '%s\n' 'busy_reasons.tsv' 'busy_cores.txt' 'dealt/*' 'peaks.tsv' >> "$RES/persist-keep.txt"
# the worktree goes (its results are in $RES); the shared repo and the measured peaks stay
cd / || true
( flock 9; git -C "$SRC" worktree remove --force "$WT" ) 9> "$BASE/src.lock" > /dev/null 2>&1 || true
exit "$EXIT"
