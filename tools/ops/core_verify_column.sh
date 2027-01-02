#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/core_verify_column.sh -- ONE DEVICE COLUMN OF THE CORE VERIFY (lane verify-in-core, 2026-12-08; Andrew:
# "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old Python-only
# code is not used"). The release's one verification is the core verify on each device: this runs it on one column's
# C library and writes its evidence. Nothing of the old Python package or its harness runs here.
#
#   tools/ops/core_verify_column.sh [--target host|metal|sm_80|sm_89|gfx942] [--mode identical|fast]
#                                   [--lib-dir DIR] [--models-dir DIR] [--slow MS] [--allow-owed]
#                                   [--units a,b] [--unit-timeout SECONDS] [--reuse-unchanged PRIOR]... [--workers N]
#                                   [--version-probe] [--installed]
#                                   [--poison-arm band|overread|no-band | --poison-lib-dir DIR [--poison-expect pass|fail]] OUT
# --installed (lane w520-c1, 2026-12-20: C1 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md): THE PUBLIC COMMAND IN
# PARTS. PYTHON is an installed package's interpreter (the verify smoke's venv) and every unit, and the tamper test, run
# `python -I -m mojolearn verify` of that INSTALLED package, as a user runs it: no PYTHONPATH, no MOJOLEARN_LIB_DIR,
# MOJOLEARN_LIB_NAME or MOJOLEARN_RUNTIME_LIB_DIR, so the package finds its own library, units and runtime (--lib-dir is
# that installed library, read for its keys and file). Without it the runner is this tree's adapter
# (python_capi/mojolearn_capi) over --lib-dir. The catalog, slow and poison steps read the tree's adapter either way.
# --version-probe (lane reuse-probe, 2026-12-11): THE VERSION PROBE after the units (below; tools/release_changed.py):
# each unit that ran is run again with only the version word changed, and version-probe.json says per lane whether
# its digest moved; the record carries it, and the decider takes a unit across a version only on that fact. The CPU
# column of a release passes it (tools/ops/capi_release_build_job.sh); it changes no verdict of the column
# --units a,b: verify only those units' lanes (each its own process; THE COLUMN IN PARTS below); default every unit
# --reuse-unchanged PRIOR: a unit UNCHANGED against PRIOR (an earlier run's OUT, or a record file of one:
# tools/release_changed.py decides it; repeatable, the first prior that qualifies is taken) is not run again, and of a unit
# that changed only the tests that can have changed are; without it every test of every unit runs (record all)
# --allow-owed: lanes with no recorded reference (exit 5, NO REFERENCE) do not fail the column: the CPU column's run
# that the references are then recorded from
# --poison-arm band|overread|no-band: THE MAMBA POISON CHECK (tools/mamba_poison_gate.sh, deleted in round 2 by f751762bc6,
# moved here; lane verify-in-core round 3, sub-lane S3). The poison build is a PATCH of the product (audit w1084da; it was
# four defines): this script applies it to a scratch worktree of HEAD (OUT/poison-tree, removed afterwards), builds the same
# column's and mode's library there with tools/ops/capi_build.sh into OUT/poison-lib (log poison-build.log) and runs the
# check on it. The build is one library compile, serial by nature (one compiler thread a library, AGENTS.md "Compiles").
#     band       src/mamba/sabotage/mamba_poison_band.patch: every Mamba scratch buffer filled with the canonical quiet NaN
#                and a NaN guard band past each one; the step expects every digest equal (--poison-expect pass)
#     overread   src/mamba/sabotage/mamba_poison_overread.patch: the same build with a planted read past a buffer's end; the
#                step passes only when a Mamba lane DIFFERS or is refused (--poison-expect fail)
#     no-band    src/mamba/sabotage/mamba_poison_overread_no_band.patch: the control, the planted read without the band:
#                --poison-expect pass, the band is what catches the read
# --poison-lib-dir DIR: the same check over a poison library built before (an earlier run's OUT/poison-lib, or by hand: the
# patch applied with `git apply --directory=src`, then tools/ops/capi_build.sh --target T --mode M --out-dir DIR).
# (mamba/impl/modeling/modeling_mamba.mojo THE GUARD BAND). Every Mamba lane of this column's run (each cell of
# core-verify.json whose lane names Mamba: the blocks, states, decode sessions, backward lanes and the G15 fixture and
# refusal lanes of core/schema/verify_lanes.d/G15.json) is run on that library and must give the clean library's digest
# (the core's own `verify --compare`): a kernel that reads a device element nobody wrote turns its digest into a NaN
# digest or trips the NaN-in-state refusal. The step refuses a poison library byte-equal to the clean one (the patch
# did not reach the build), as the old gate did.
# --poison-expect pass|fail: what the step expects of a --poison-lib-dir library (default pass; an arm states its own).
# (The old gate's other fault, the X_d read past the sequence, needs no poison build: autograd/sabotage/m2_xd_past_the_end.patch,
# a row of tools/identity_lanes/coverage_sabotage.tsv, as is the overread patch.)
#
# The library: DIR/lib<name>.<so|dylib> (default DIR build/capi, as tools/ops/capi_build.sh writes it), <name>
# mojolearn_core on the host column, mojolearn_core_<target>_<mode> on a GPU column (the capi_smoke.sh rule). The
# runner is the generated Python adapter over that library (python_capi/mojolearn_capi, from this tree; test tooling
# may drive the product through an adapter, AGENTS.md): it hands the core the request and writes what the core
# answers. Every lane, fixture, digest, comparison and verdict is the core's (core/core_verify.mojo,
# core/verify_documents.mojo).
#
# Writes under OUT:
#   core-verify.json    THE COLUMN: the core's evidence document (format mojolearn.core-verify-evidence.v1:
#                       provenance with the column, vendor and mode, one cell per lane with its outcome, digest,
#                       reference and wall time `ns`, the counts, the verdict, the exit code), MERGED from the units'
#                       documents by tools/ops/core_verify_merge.py (lane verify-parts; plus "units": each unit's exit,
#                       seconds and status)
#   core-verify.log     the core's printed report per unit (one line per lane that did not match, counts, time), then
#                       the merged counts and verdict
#   units/<unit>/       each unit's own run: core-verify.json, core-verify.log, rc, seconds, time.txt (peak memory),
#                       `reused` when taken from --reuse-unchanged, opened.json (the built libraries its lanes opened,
#                       with their bytes' digests: tools/release_changed.py WHAT THE LANES OPENED), parts.json (which
#                       process answered each test and what that one opened), carried.json (a unit run in part: the tests
#                       that kept a prior's verdict; its core-verify.json holds them all and says which under "tests");
#                       joined from its processes' own directories, parts/<k>/, which stay only when the unit failed
#   device, beside.json the GPU model and driver of this machine, and the digests of the libraries beside the column's
#                       (the CPU column's, which its device='cpu' lanes open): tools/release_changed.py invariant 8
#   unit-keys.json      each unit's reuse key: the library's own lib<name>.unit-keys.json (tools/ops/capi_build.sh wrote
#                       it with the library), kept only when its files' bytes match (the next run's --reuse-unchanged
#                       reads it), with each test's own key, read from the data this run reads; absent when the library has none, and then nothing of this run is reused later
#   reuse-plan.json     tools/release_changed.py's decision: every unit CHANGED (run) or UNCHANGED (taken, from which
#                       prior), with the reasons and the lanes; reuse-plan.log its printed lines
#   column.record.json.gz  this run as one record file (tools/release_changed.py pack): what a later run reuses from
#                       (with version-probe.json inside when the run probed)
#   version-probe.json  (--version-probe) THE VERSION PROBE's fact: per unit its key, source key and each lane free /
#                       bearing / unknown; probe/units/<unit>/ the probe's runs, probe/word the word, probe.log the lines;
#                       units/<unit>/version-fact.json a fact carried from the prior a unit was taken from
#   unit-mem.tsv        each unit's measured peak kB and seconds (commit as tools/ops/core_verify_unit_mem.tsv: the
#                       next runs' plan); busy_cores.txt the busy cores sampled while the units ran
#   tamper.log          `verify --tamper-test`: the core's own check that a moved input word moves the digest
#   catalog.log/.json   tools/ops/core_verify_catalog.py: every catalog model of float input the adapter ships (MNIST-12,
#                       MobileNet V3 Small) run by the
#                       core's models.verify_catalog_entry against its recorded digest
#   slow.log            tools/ops/verify_fixture_cost.py --times core-verify.json --slow [MS] (default the one budget,
#                       core/verify_documents.mojo VERIFY_TEST_BUDGET_NS: 10 s a test): every lane's measured time; a
#                       lane over the budget is an OVER BUDGET line, counted and printed, never a failure (shrink its
#                       fixture the same round, never drop the lane). The times FILE is not written here: it is read
#                       from core-verify.json after the run by a tool in no key (tools/ops/verify_times.py)
#   poison-lib/, poison-build.log  (--poison-arm) the poison library built from the patched tree, and its build's log
#   poison.json/.log    (the poison check) the Mamba lanes' evidence on the poison library
#   poison-compare.log  (the poison check) `verify --compare poison.json core-verify.json`: AGREE or DIFFER per lane
#   SUMMARY.txt         one line per step with its exit code, then `column rc=<n>`
# The last line of stdout: CORECOLUMN <name> verify_rc=<n> tamper_rc=<n> catalog_rc=<n> slow_lanes=<n|-> poison_rc=<n|->
# (poison_rc - : no poison check asked)
#
# Recording: the CPU column's core-verify.json is what `tools/ops/gen_verify_table.py --record` takes (references
# from the CPU column first, AGENTS.md "The CPU column is required"); every GPU column's run is then checked by the
# core against those references (MATCHED, or DIFFERS: a bug to fix in code). Two columns' documents are compared cell
# by cell by the core's own `python -m mojolearn_capi verify --compare A B`.
#
# Parallel plan: the column's verify runs as ONE PROCESS PER UNIT side by side (THE COLUMN IN PARTS below: workers
# from the cores and the measured memory per unit, each process's own lane pool over its share of the cores, the
# busy cores sampled); the later steps (tamper, catalog, slow, poison) are one process each after it, because they
# read the merged run's output. The poison step's lanes spread over the cores by the core verify itself.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SRC="$ROOT/src"  # the Mojo import root (2026-12-09): the generated verify tables are read from it
target=host
mode=identical
libdir="$ROOT/build/capi"
slow=""            # --slow MS: this run's budget in ms (default: the one budget, tools/ops/verify_times.py)
allow_owed=0
poison_dir=""
poison_patch=""     # --poison-arm: the patch of the poison build (header), "" when none is asked
poison_expect=pass
out=""
units_asked=""      # lane verify-parts: --units a,b (default: every unit)
unit_timeout=600    # --unit-timeout SECONDS: a unit still running then is stopped and reported failed (the longest took 18 s on an MI325X; 3600 let a hung unit hold a rented GPU for an hour, 2026-12-17)
reuse_priors=()     # --reuse-unchanged PRIOR (repeatable): take a unit UNCHANGED against a prior (tools/release_changed.py)
workers_asked=""    # --workers N: units at once (default: from the cores and the measured memory per unit)
version_probe=0     # --version-probe: THE VERSION PROBE after the units (below; the CPU column of a release)
inherit=0           # --inherit (lane w1473): a GPU column leaves out the tests whose bits follow from others' (tools/ops/verify_inherited.py); given only when Andrew says so
installed=0         # --installed: the units and the tamper test run the INSTALLED package's public command (header)
models_dir=""       # --models-dir DIR: the package's models directory (THE PACKAGED MODELS below; default the checkout's)
while [ $# -gt 0 ]; do
    case "$1" in
        --models-dir) models_dir=${2:?"--models-dir needs the package's models directory"}; shift 2 ;;
        --version-probe) version_probe=1; shift ;;
        --inherit) inherit=1; shift ;;
        --installed) installed=1; shift ;;
        --units) units_asked=${2:?--units needs a comma list of units}; shift 2 ;;
        --unit-timeout) unit_timeout=${2:?--unit-timeout needs seconds}; shift 2 ;;
        --reuse-unchanged) reuse_priors+=("${2:?--reuse-unchanged needs the OUT directory or record file of an earlier run}"); shift 2 ;;
        --workers) workers_asked=${2:?--workers needs a count}; shift 2 ;;
        --target) target=${2:?--target needs host, metal, sm_80, sm_89 or gfx942}; shift 2 ;;
        --mode) mode=${2:?--mode needs identical or fast}; shift 2 ;;
        --lib-dir) libdir=${2:?--lib-dir needs a directory}; shift 2 ;;
        --slow) slow=${2:?--slow needs milliseconds}; shift 2 ;;
        --allow-owed) allow_owed=1; shift ;;
        --poison-lib-dir) poison_dir=${2:?--poison-lib-dir needs a directory}; shift 2 ;;
        --poison-arm)
            case "${2:?--poison-arm needs band, overread or no-band}" in
                band) poison_patch=src/mamba/sabotage/mamba_poison_band.patch; poison_expect=pass ;;
                overread) poison_patch=src/mamba/sabotage/mamba_poison_overread.patch; poison_expect=fail ;;
                no-band) poison_patch=src/mamba/sabotage/mamba_poison_overread_no_band.patch; poison_expect=pass ;;
                *) echo "core_verify_column: --poison-arm is band, overread or no-band, got '$2'" >&2; exit 2 ;;
            esac
            shift 2 ;;
        --poison-expect)
            poison_expect=${2:?--poison-expect needs pass or fail}; shift 2
            case "$poison_expect" in pass|fail) ;; *) echo "core_verify_column: --poison-expect is pass or fail, got '$poison_expect'" >&2; exit 2 ;; esac ;;
        -*) echo "core_verify_column: unknown argument '$1'" >&2; exit 2 ;;
        *) out=$1; shift ;;
    esac
done
# audit verify-parts (2026-12-09): a count that is not a positive integer would make the throttle's test an error (every
# unit started at once) or divide the threads by zero: refused
[[ "$unit_timeout" =~ ^[1-9][0-9]*$ ]] || { echo "core_verify_column: --unit-timeout is a positive number of seconds, got '$unit_timeout'" >&2; exit 2; }
[ -z "$workers_asked" ] || [[ "$workers_asked" =~ ^[1-9][0-9]*$ ]] || { echo "core_verify_column: --workers is a positive count, got '$workers_asked'" >&2; exit 2; }
[ -n "$out" ] || { echo "usage: core_verify_column.sh [--target T] [--mode M] [--lib-dir DIR] [--models-dir DIR] [--slow MS] [--allow-owed] [--units a,b] [--unit-timeout S] [--reuse-unchanged PRIOR]... [--workers N] [--version-probe] [--inherit] [--installed] [--poison-arm band|overread|no-band | --poison-lib-dir DIR [--poison-expect pass|fail]] OUT" >&2; exit 2; }
[ -z "$poison_patch" ] || [ -z "$poison_dir" ] || { echo "core_verify_column: --poison-arm builds its own library: not with --poison-lib-dir" >&2; exit 2; }
for p in ${reuse_priors[@]+"${reuse_priors[@]}"}; do
    [ -d "$p" ] || [ -f "$p" ] || { echo "core_verify_column: --reuse-unchanged $p is neither a run's OUT directory nor a record file" >&2; exit 2; }
done
if [ "$target" = host ]; then
    name=mojolearn_core
else
    name=mojolearn_core_${target}_$mode
fi
case "$(uname -s)" in Darwin) ext=dylib ;; *) ext=so ;; esac
[ -f "$libdir/lib$name.$ext" ] || { echo "core_verify_column: $libdir/lib$name.$ext is missing (tools/ops/capi_build.sh --target $target --mode $mode)" >&2; exit 2; }
mkdir -p "$out"
out=$(cd "$out" && pwd)
PY=${PYTHON:-python3}
: > "$out/SUMMARY.txt"
run() {  # run <step> <log> <command...>: the command's output to <log>, its exit code on one SUMMARY line
    local step=$1 log=$2
    shift 2
    # (MOJOLEARN_RUNTIME_LIB_DIR, when the caller sets it, is inherited)
    ( cd "$out" && env PYTHONPATH="$ROOT/python_capi" MOJOLEARN_LIB_DIR="$libdir" MOJOLEARN_LIB_NAME="$name" \
        MOJOLEARN_MODELS_DIR="$MODELS_DIR" "$@" ) > "$out/$log" 2>&1
    local rc=$?
    echo "$step rc=$rc $log" >> "$out/SUMMARY.txt"
    return $rc
}
# THE PACKAGED MODELS (lane w526): the checkout's copy for a library of this tree (core/verify_scratch.mojo
# `verify_models_path`); an installed package reads its own (MOJOLEARN_MODELS_DIR unset below).
# --models-dir DIR (audit w525a): the models directory of the PACKAGE the library under test came from (the release's
# x86 CPU column: the core wheel's mojolearn/models, unpacked beside its lib/; the Arm CPU column: the installed
# package's models), so the three pretrained-network tests run on the shipped files on both CPU columns. EVERY file a
# verify test names as "{models_dir}/<file>" (src/core/schema/verify_lanes.d/*.json) must be in it, or the column FAILS
# here, before any unit runs (exit 2, naming the missing files): a missing models directory is never a skip.
MODELS_DIR=${models_dir:-"$ROOT/python_capi/mojolearn_capi/models"}
models_missing=""
for f in $(grep -ohE '\{models_dir\}/[A-Za-z0-9_.+-]+' "$SRC"/core/schema/verify_lanes.d/*.json 2>/dev/null \
           | sed 's|^{models_dir}/||' | sort -u); do
    [ -s "$MODELS_DIR/$f" ] || models_missing="$models_missing $f"
done
if [ -n "$models_missing" ]; then
    echo "core_verify_column: the models directory $MODELS_DIR lacks the packaged model file(s) the verify tests read:$models_missing (--models-dir: the package's own models directory; a missing file is a failure, never a skip)" >&2
    echo "models rc=2 missing:$models_missing in $MODELS_DIR" >> "$out/SUMMARY.txt"
    echo "column rc=2" >> "$out/SUMMARY.txt"
    exit 2
fi
echo "models: $MODELS_DIR" >> "$out/SUMMARY.txt"
# THE VERIFY RUNNER (--installed, header): the environment and the command every unit and the tamper test run with.
# This tree's adapter over --lib-dir, or the installed package's public command with nothing from the environment.
if [ "$installed" = 1 ]; then
    VERIFY_ENV=(env -u PYTHONPATH -u MOJOLEARN_LIB_DIR -u MOJOLEARN_LIB_NAME -u MOJOLEARN_RUNTIME_LIB_DIR
                -u MOJOLEARN_MODELS_DIR)
    VERIFY_CMD=("$PY" -I -m mojolearn verify)
else
    VERIFY_ENV=(env PYTHONPATH="$ROOT/python_capi" MOJOLEARN_LIB_DIR="$libdir" MOJOLEARN_LIB_NAME="$name"
                MOJOLEARN_MODELS_DIR="$MODELS_DIR")
    VERIFY_CMD=("$PY" -m mojolearn_capi verify)
fi
# THE TESTS' ENVIRONMENT HOLDS NO SWITCH OF THE CALLER'S (audit w1114a). The core reads some words of the environment once a
# process (core/env_switches.mojo, MOJOLEARN_NUMERIC_PROFILE), and one left set on a machine changed the answers of a column
# whose record says nothing of it, so a later run took them as those of the defaults. Every exported word of ours is
# taken out of the verify's processes and named in SUMMARY; the ones the column sets itself are given after, and the
# runtime's directory and the trace (which prints, and decides nothing) stay the caller's.
clear_words=(); cleared=""
for w in $(compgen -e | grep -E '^(MOJOLEARN|RF)_' | grep -v -x -E 'MOJOLEARN_(RUNTIME_LIB_DIR|VERIFY_TRACE)'); do
    clear_words+=(-u "$w"); cleared="$cleared $w"
done
VERIFY_ENV=(env ${clear_words[@]+"${clear_words[@]}"} "${VERIFY_ENV[@]:1}")
echo "taken out of the tests' environment:${cleared:- none}" >> "$out/SUMMARY.txt"
run_verify() {  # run_verify <step> <log> <verify args...>: as run, through THE VERIFY RUNNER
    local step=$1 log=$2
    shift 2
    ( cd "$out" && "${VERIFY_ENV[@]}" "${VERIFY_CMD[@]}" "$@" ) > "$out/$log" 2>&1
    local rc=$?
    echo "$step rc=$rc $log" >> "$out/SUMMARY.txt"
    return $rc
}
# ---- THE COLUMN IN PARTS (lane verify-parts, 2026-12-09; Andrew: "untangle verify ... so we can do it in parts")
# The core verify of this column runs ONE PROCESS PER UNIT (`verify --units <unit>`: the lanes of that unit's table,
# verify_table_<unit>.rows; the units are the verify index's tables, every lane in exactly one: tools/ops/verify_data.py),
# side by side, so a crash, a hang or a slow lane fails ITS unit and the others finish, and a fix in one family is
# re-verified with `--units <its unit>` in minutes. Each unit leaves OUT/units/<unit>/ (core-verify.json, its log, rc,
# seconds, time.txt); tools/ops/core_verify_merge.py writes the column's one core-verify.json and core-verify.log from
# them (the core's verdict rule over the summed counts; a failed unit is CANNOT RUN, never a pass).
# PARALLEL PLAN (AGENTS.md hard rules): units = the processes; workers P = min(units, cores, memory available / the
# largest unit's peak) with the peaks MEASURED per unit (tools/ops/core_verify_unit_mem.tsv, "unit<TAB>peak kB<TAB>
# seconds", written from a run's OUT/unit-mem.tsv; UNMEASURED_KB a unit until it is measured, and SUMMARY says so);
# the units start longest first; each process's own pool (MOJOLEARN_CPU_THREADS) is 2 x cores / P, at most the cores,
# so the tail of a long unit still fills the cores the finished ones left; busy cores of total are sampled
# (tools/ops/box_cores_lib.sh, Linux) into SUMMARY. A unit over --unit-timeout seconds is stopped and reported.
# --reuse-unchanged PRIOR (lane changed-only, 2026-12-10): tools/release_changed.py `plan` decides every unit before
# any runs (THE ONE DECISION; its module note lists the invariants): a unit is taken from a prior only when the
# keys capi_build.sh wrote beside the library are bound to the bytes under test, its key (tools/ops/capi_split.py
# keys: the code of its sources, the front's and the reached units', the bytes of its table and references, flags,
# toolchain, build steps and environment) equals the prior's, its library bytes (split: those its lanes opened when they
# ran, else its own and its reached units'; single: the whole library) are the prior's, on the same GPU model and driver,
# under the same harness and library form, and its prior run passed whole. A taken unit's
# directory says `reused`; the merge and the admission read its cells with the others. Anything unknown runs.
# Of a unit that is not taken only the tests that can have changed are run (lane w1114; THE TESTS OF A CHANGED UNIT below), and
# a unit's tests run as at most a few processes, by the other units their rows name (tools/ops/verify_parts.py THE PARTS).
UNMEASURED_KB=4194304
unit_mem_tsv="$ROOT/tools/ops/core_verify_unit_mem.tsv"
# lane w591: the units and their lane counts from the verify's data files (tools/ops/verify_data.py: the index beside
# the packaged models, python_capi/mojolearn_capi/models/verify_index.rows), read once here
units_all=$("$PY" "$ROOT/tools/ops/verify_data.py" units | tr '\n' ' ' | sed 's/ *$//')
[ -n "$units_all" ] || { echo "core_verify_column: the verify index names no units (run tools/ops/gen_verify_table.py)" >&2; exit 2; }
if [ -n "$units_asked" ]; then
    units_run=""
    for u in $(echo "$units_asked" | tr ',' ' '); do
        case " $units_all " in *" $u "*) units_run="$units_run $u" ;;
            *) echo "core_verify_column: no unit '$u' (the units: $units_all)" >&2; exit 2 ;; esac
    done
else
    units_run=$units_all
fi
lanes_of() { "$PY" "$ROOT/tools/ops/verify_data.py" lanes "$1" 2>/dev/null; }
est_kb() { local kb; kb=$(awk -F"\t" -v u="$1" '$1 == u && $2 ~ /^[0-9]+$/ {print $2}' "$unit_mem_tsv" 2>/dev/null | tail -n 1)
           [ -n "$kb" ] && echo "$kb" || echo "$UNMEASURED_KB"; }
est_s() { awk -F'\t' -v u="$1" '$1 == u && $3 ~ /^[0-9]+$/ {print $3}' "$unit_mem_tsv" 2>/dev/null | tail -n 1; }
# the units with lanes, longest first (measured seconds; an unmeasured unit by its lane count)
order=$(for u in $units_run; do n=$(lanes_of "$u"); [ "${n:-0}" -gt 0 ] || continue
            s=$(est_s "$u"); printf '%s\t%s\n' "${s:-$n}" "$u"; done | sort -t "$(printf '\t')" -k1,1nr | cut -f 2)
units_merged=$(echo $order)
[ -n "$units_merged" ] || { echo "core_verify_column: the units asked for hold no lane ($units_run)" >&2; exit 2; }
# THE REUSE DECISION (lane changed-only, 2026-12-10; was the keys check, the harness digest, the library-form line and a
# per-unit key compare written here, moved whole into tools/release_changed.py so that one function decides it for
# every caller). `plan` binds the keys capi_build.sh wrote beside the library (lib<name>.unit-keys.json) to the bytes
# under test (invariants 1 and 3), writes OUT/library-form (form, library, harness digest: invariant 6) and, only when
# bound, OUT/unit-keys.json (a run without them is never reused later), decides every unit against the priors and
# writes each UNCHANGED unit's prior record into OUT/units/<unit>/ (marked `reused`). Without --reuse-unchanged no
# unit is taken (invariant 7). A failure of the plan only turns reuse off: every unit then runs, whole, in one process.
# THE TESTS OF A CHANGED UNIT (lane w1114; the same module's note): `plan` also writes, for each unit that is not taken,
# units/<unit>/parts/<k>/tests, the tests of its process <k> (no such file: all of them), and units/<unit>/carried.json, the
# tests of it whose own data and libraries did not move, with their verdicts. Only the tests in the parts are run (`--units
# <unit> --lanes <tests>`, the core's own selection), and `verify_parts.py join` below makes the unit's one record of both.
mkdir -p "$out/units"
# (--models-dir: each test's key is of the data the run reads, whatever the build's keys file says: release_changed.py `data_now`.
# An installed package reads its own; one that does not say where they are has no data, so no test of it is carried)
plan_models=$MODELS_DIR
if [ "$installed" = 1 ] && [ -z "$models_dir" ]; then
    plan_models=$("$PY" -I -c 'import mojolearn, os; print(os.path.join(os.path.dirname(mojolearn.__file__), "models"))' 2> /dev/null)
    plan_models=${plan_models:-"$out/no-models"}
fi
plan_args=(--lib-dir "$libdir" --name "$name" --out "$out" --units "$units_merged" --models-dir "$plan_models")
[ "$allow_owed" = 1 ] && plan_args+=(--allow-owed)
# (lane w1473: what is left out is named in OUT/inherited.json, in the column's document and in its log, never as a test that ran; the
# admission lists it as inherited only where the tests it follows from matched on this very column. The CPU library leaves nothing out)
[ "$inherit" = 1 ] && plan_args+=(--inherit)
for p in ${reuse_priors[@]+"${reuse_priors[@]}"}; do plan_args+=(--prior "$p"); done
if ! "$PY" "$ROOT/tools/release_changed.py" plan "${plan_args[@]}" > "$out/reuse-plan.log" 2>&1; then
    echo "reuse plan failed (reuse-plan.log): every unit runs" >> "$out/SUMMARY.txt"
    for u in $units_merged; do rm -rf "$out/units/$u"; done
    rm -f "$out/unit-keys.json" "$out/inherited.json"
fi
echo "$(tail -n 1 "$out/reuse-plan.log" 2> /dev/null)" >> "$out/SUMMARY.txt"
# the processes to run, "<unit>/<k>", unit by unit in the order above (longest first)
runs=""
for u in $units_merged; do
    [ -f "$out/units/$u/reused" ] && continue
    [ -d "$out/units/$u/parts" ] || mkdir -p "$out/units/$u/parts/0"
    for p in "$out/units/$u/parts"/*; do runs="$runs $u/$(basename "$p")"; done
done
if [ -f "$ROOT/tools/ops/box_cores_lib.sh" ] && [ -r /proc/meminfo ]; then
    # shellcheck source=box_cores_lib.sh
    . "$ROOT/tools/ops/box_cores_lib.sh"
    cores=$(alloc_cores); mem_kb=$(alloc_mem_kb 2>/dev/null)
else
    cores=$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 1)
    mem_kb=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 4294967296) / 1024 / 2 ))  # macOS: half the memory
fi
# (audit w525a) a machine that runs nothing else (the Arm CPU column's GitHub runner, .github/workflows/cpu-column.yml)
# states the memory the column may use, read from its own memory (sysctl hw.memsize less 1 GiB for the system), in
# place of the laptop's half: MOJOLEARN_COLUMN_MEM_KB
[[ "${MOJOLEARN_COLUMN_MEM_KB:-}" =~ ^[1-9][0-9]*$ ]] && mem_kb=$MOJOLEARN_COLUMN_MEM_KB
[[ "${mem_kb:-}" =~ ^[0-9]+$ ]] || mem_kb=$UNMEASURED_KB
n_units=$(echo "$units_merged" | wc -w | tr -d ' ')
max_kb=0; unmeasured=""
for u in $units_merged; do k=$(est_kb "$u"); [ "$k" -gt "$max_kb" ] && max_kb=$k
    awk -F'\t' -v u="$u" '$1 == u && $2 ~ /^[0-9]+$/ {f=1} END {exit !f}' "$unit_mem_tsv" 2>/dev/null || unmeasured="$unmeasured $u"; done
n_runs=$(echo "$runs" | wc -w | tr -d ' ')
workers=$n_runs; [ "$workers" -ge 1 ] || workers=1
[ "$workers" -le "$cores" ] || workers=$cores
by_mem=$(( mem_kb / (max_kb > 0 ? max_kb : 1) )); [ "$by_mem" -ge 1 ] || by_mem=1
[ "$workers" -le "$by_mem" ] || workers=$by_mem
[ -z "$workers_asked" ] || workers=$workers_asked
threads=$(( (2 * cores + workers - 1) / workers )); [ "$threads" -le "$cores" ] || threads=$cores; [ "$threads" -ge 1 ] || threads=1
echo "parts plan: $n_units units with lanes, $n_runs processes, $workers at once ($cores cores, $(( mem_kb / 1048576 )) GiB available, largest unit $(( max_kb / 1048576 )) GiB${unmeasured:+, UNMEASURED:$unmeasured}), $threads threads each" >> "$out/SUMMARY.txt"
# audit verify-parts (2026-12-09): GNU timeout, or coreutils' gtimeout (macOS); with neither, SUMMARY says a stuck
# unit is not stopped (was: silently no timeout)
TIMEOUT=""
for t in timeout gtimeout; do
    if command -v "$t" > /dev/null 2>&1; then TIMEOUT="$t -k 30 $unit_timeout"; break; fi
done
# (2026-12-20) with neither (a Mac without coreutils), the deadline is still enforced: tools/ops/run_with_timeout.py,
# the same TERM, then KILL 30 s later, and the same exit code 124. Before, SUMMARY said "NOT enforced" and a unit
# that hung on the Mac GPU would have hung the release's Apple check.
if [ -z "$TIMEOUT" ]; then
    TIMEOUT="$PY $ROOT/tools/ops/run_with_timeout.py $unit_timeout 30 --"
    echo "parts plan: no GNU timeout or gtimeout here: --unit-timeout $unit_timeout is enforced by tools/ops/run_with_timeout.py" >> "$out/SUMMARY.txt"
fi
TIMEWRAP=""; /usr/bin/time -v true > /dev/null 2>&1 && TIMEWRAP=gnu
# WHAT THE LANES OPENED (tools/release_changed.py, module note): each process is run with the loader's own trace of
# the libraries it opens (a few lines per library, nothing per call; the verify's answer does not read it), into
# units/<unit>/parts/<k>/trace.*; `opened` below reads them into opened.json beside them, with which a later run compares only
# those libraries' bytes. No trace, or one that does not show the column's library: no record, and its tests are compared
# over every library the unit's lanes could reach. (macOS: DYLD_ words are given by `env`, a system program, to the ones after
# it; run_with_timeout.py and the interpreter are not system programs, so they pass them on)
trace_words() {  # trace_words <prefix>: `trace`, the loader's words
    trace=()
    case "$(uname -s)" in
        Linux) trace=(LD_DEBUG=files "LD_DEBUG_OUTPUT=$1") ;;
        Darwin) trace=(DYLD_PRINT_LIBRARIES=1 "DYLD_PRINT_TO_FILE=$1.0") ;;
    esac
}
run_part() {  # run_part <unit>/<k>: one process in the background, its directory OUT/units/<unit>/parts/<k>
    local u=${1%/*} d="$out/units/${1%/*}/parts/${1#*/}"
    (
        start=$(date +%s)
        wrap=(); [ "$TIMEWRAP" = gnu ] && wrap=(/usr/bin/time -v -o "$d/time.txt")
        trace_words "$d/trace"
        lanes=(); [ ! -s "$d/tests" ] || lanes=(--lanes "$(paste -s -d , "$d/tests")")
        # shellcheck disable=SC2086
        ( cd "$out" && "${VERIFY_ENV[@]}" ${trace[@]+"${trace[@]}"} MOJOLEARN_CPU_THREADS="$threads" $TIMEOUT ${wrap[@]+"${wrap[@]}"} \
              "${VERIFY_CMD[@]}" --units "$u" ${lanes[@]+"${lanes[@]}"} --json-out "$d/core-verify.json" ) \
            > "$d/core-verify.log" 2>&1 < /dev/null
        echo $? > "$d/rc"
        echo $(( $(date +%s) - start )) > "$d/seconds"
    ) &
}
busy_file="$out/busy_cores.txt"; sampler=""
if declare -F busy_sampler > /dev/null; then sampler=$(busy_sampler "$busy_file" 15); fi
for r in $runs; do
    while [ "$(jobs -rp | wc -l | tr -d ' ')" -ge "$workers" ]; do sleep 1; done
    run_part "$r"
done
wait
[ -z "$sampler" ] || kill "$sampler" 2>/dev/null
# (above trace_words; a failure leaves no record and changes no verdict)
"$PY" "$ROOT/tools/release_changed.py" opened "$out" --lib-dir "$libdir" 2>> "$out/reuse-plan.log" | tail -n 1 >> "$out/SUMMARY.txt"
rm -f "$out"/units/*/parts/*/trace.*
# each unit's one record from its processes and its carried tests (tools/ops/verify_parts.py THE JOIN); one that does not add
# up has no document and fails in the merge below
"$PY" "$ROOT/tools/ops/verify_parts.py" join "$out" > "$out/join.log" 2>&1
tail -n 1 "$out/join.log" >> "$out/SUMMARY.txt"
# each unit's measured peak and seconds, for the next run's plan (commit it as tools/ops/core_verify_unit_mem.tsv); a unit
# that ran in part measured only that part
for u in $units_merged; do
    { [ -f "$out/units/$u/reused" ] || [ -f "$out/units/$u/carried.json" ]; } && continue
    kb=$(awk -F': *' '/Maximum resident set size/ {print $2}' "$out/units/$u/time.txt" 2>/dev/null)
    printf '%s\t%s\t%s\n' "$u" "${kb:--}" "$(cat "$out/units/$u/seconds" 2>/dev/null || echo -)"
done > "$out/unit-mem.tsv"
"$PY" "$ROOT/tools/ops/core_verify_merge.py" "$out" $units_merged > "$out/merge.log" 2>&1
verify_rc=$?
for u in $units_merged; do
    echo "unit $u rc=$(cat "$out/units/$u/rc" 2>/dev/null || echo none) seconds=$(cat "$out/units/$u/seconds" 2>/dev/null || echo -)$([ -f "$out/units/$u/reused" ] && echo ' reused')" >> "$out/SUMMARY.txt"
done
echo "verify rc=$verify_rc core-verify.log (merged from $n_units units; busy cores $( [ -s "$busy_file" ] && busy_of "$busy_file" || echo 'not sampled') of $cores)" >> "$out/SUMMARY.txt"
# THE VERSION PROBE (--version-probe, the CPU column of a release; lane reuse-probe, 2026-12-11; tools/release_changed.py
# THE VERSION PROBE). Every unit that passed and carries no fact from its prior (`plan` wrote units/<unit>/version-fact.json
# for a unit taken with one: content probed once is never probed again) runs ONCE MORE on the same bytes with only the
# version word replaced (tools/ops/core_verify_probe.py: every number of the version moved, `+versionprobe` added:
# tools/release_changed.py probe_word), into probe/units/<unit>/; then
# `probe-fact` compares each lane's digest with this run's and writes version-probe.json (free / bearing / unknown per
# lane, per unit with its key), which the record below carries. PARALLEL PLAN: the probe's units are the same processes
# as the column's, side by side with the same workers and threads, busy cores sampled into busy_cores_probe.txt. A probe
# that fails or is refused changes no verdict of the column: its lanes are `unknown`, so CHANGED on the next version.
probe_summary=-
if [ "$version_probe" = 1 ]; then
    rm -rf "$out/probe"
    probe_units=$("$PY" "$ROOT/tools/release_changed.py" probe-plan "$out" 2> "$out/probe.log")
    word=$(cat "$out/probe/word" 2> /dev/null)
    run_probe_unit() {  # run_probe_unit <unit>: in the background, its directory under OUT/probe/units
        local u=$1 d="$out/probe/units/$1"
        mkdir -p "$d"
        (
            start=$(date +%s)
            # shellcheck disable=SC2086
            ( cd "$out" && env ${clear_words[@]+"${clear_words[@]}"} \
                  PYTHONPATH="$ROOT/python_capi" MOJOLEARN_LIB_DIR="$libdir" MOJOLEARN_LIB_NAME="$name" \
                  MOJOLEARN_CPU_THREADS="$threads" $TIMEOUT "$PY" "$ROOT/tools/ops/core_verify_probe.py" --word "$word" \
                  --units "$u" --json-out "$d/core-verify.json" ) > "$d/core-verify.log" 2>&1 < /dev/null
            echo $? > "$d/rc"
            echo $(( $(date +%s) - start )) > "$d/seconds"
        ) &
    }
    probe_busy="$out/busy_cores_probe.txt"; psampler=""
    if [ -n "$probe_units" ] && [ -n "$word" ]; then
        if declare -F busy_sampler > /dev/null; then psampler=$(busy_sampler "$probe_busy" 15); fi
        for u in $probe_units; do
            while [ "$(jobs -rp | wc -l | tr -d ' ')" -ge "$workers" ]; do sleep 1; done
            run_probe_unit "$u"
        done
        wait
        [ -z "$psampler" ] || kill "$psampler" 2> /dev/null
    fi
    "$PY" "$ROOT/tools/release_changed.py" probe-fact "$out" >> "$out/probe.log" 2>&1
    probe_summary=$(tail -n 1 "$out/probe.log" 2> /dev/null)
    echo "$probe_summary; probed $(echo $probe_units | wc -w | tr -d ' ') units (probe.log, probe/units; busy cores $( [ -s "$probe_busy" ] && busy_of "$probe_busy" || echo 'not sampled') of $cores)" >> "$out/SUMMARY.txt"
fi
# this run as one record file (lane changed-only): what a later run of this column reuses from (its passed units only,
# and its keys only when they were bound); a failure to pack changes no verdict
"$PY" "$ROOT/tools/release_changed.py" pack "$out" "$out/column.record.json.gz" > /dev/null 2>> "$out/reuse-plan.log" \
    || echo "record pack failed (reuse-plan.log): this run is not reusable later" >> "$out/SUMMARY.txt"
run_verify tamper tamper.log --tamper-test
tamper_rc=$?
# round 2: the shipped catalog models (mojolearn_capi/models/*.onnx, MNIST) run by the core's verify_catalog_entry
run catalog catalog.log "$PY" "$ROOT/tools/ops/core_verify_catalog.py" --out "$out/catalog.json"
catalog_rc=$?
# THE PER-LANE TIMES (audit changed-only, 2026-12-10; owner's rule "slow is not broken"): every lane's measured time is
# recorded (slow.log, every timed lane, slowest first) and the lanes over --slow MS are printed as SLOW lines and
# counted on the SUMMARY and CORECOLUMN lines (slow_lanes=<n>). A slow lane is NEVER a failure of the column: it was
# (slow_rc folded into the column's rc), which turned a correct but slow lane into a red release column, on the CPU
# column too once the release's CPU column became this script. A fixture over budget is shrunk in its own lane.
# Lane w644 (Andrew, 2026-12-23: "time verify runs"): the budget is the ONE copy (core/verify_documents.mojo
# VERIFY_TEST_BUDGET_NS, 10 s a test, read by tools/ops/verify_times.py; --slow MS overrides it for this run only; was
# this script's own 2000) and the lines over it read OVER BUDGET. Audit w644a: the times FILE is NOT written by this
# script: this file is in every column's carry key and in the harness digest of every unit record (tools/release_tool/
# base.py COLUMN_RUNNER, tools/release_changed.py HARNESS_FILES), so a change to how times are written would re-run
# every unit of every column. The times are a by-product of core-verify.json, read after the run: the release's record
# step writes core-verify/<column>.times.tsv from the column's document and the evidence table's write writes
# docs/tests/latest/verify-times.tsv (tools/ops/verdict_table.py through tools/ops/verify_times.py, in no key). (The
# lane's first form also ran verify_times.py into slow.log, which counted each OVER BUDGET test twice.)
slow_lanes=-
if [ -s "$out/core-verify.json" ]; then
    slow_flag=(--slow)
    [ -n "$slow" ] && slow_flag=(--slow "$slow")
    run slow slow.log "$PY" "$ROOT/tools/ops/verify_fixture_cost.py" --times "$out/core-verify.json" "${slow_flag[@]}" \
        --top 1000000
    slow_lanes=$(grep -c '^OVER BUDGET ' "$out/slow.log" 2> /dev/null || true)
    echo "tests over the budget (recorded, not a failure): ${slow_lanes:-0}; every test's time in slow.log" >> "$out/SUMMARY.txt"
fi
# THE POISON BUILD (--poison-arm; header): the arm's patch over a scratch worktree of HEAD (tools/ops/patched_tree.sh, the
# one copy of those steps), the library built there. A split library is built
# split, and every unit whose key the patch does not move is taken from --lib-dir (capi_split.py build --reuse-from), so only
# the units that hold Mamba code are compiled. A step that fails leaves no library, and the check below says so (rc 2: never a
# pass, never a caught over-read).
if [ -n "$poison_patch" ]; then
    # shellcheck source=patched_tree.sh
    . "$ROOT/tools/ops/patched_tree.sh"
    poison_dir="$out/poison-lib"
    poison_tree="$out/poison-tree"
    poison_form=()
    [ ! -f "$libdir/units.json" ] || poison_form=(--split --split-args "--reuse-from $(cd "$libdir" && pwd)")
    rm -rf "$poison_dir"; mkdir -p "$poison_dir"
    (
        patched_tree_make "$ROOT" "$poison_tree" "$poison_patch" || exit 1
        cd "$poison_tree" || exit 1
        pixi run --manifest-path "$ROOT/pixi.toml" bash tools/ops/capi_build.sh --target "$target" --mode "$mode" --no-generate \
            --out-dir "$poison_dir" ${poison_form[@]+"${poison_form[@]}"}
    ) > "$out/poison-build.log" 2>&1
    poison_build_rc=$?
    [ "$poison_build_rc" -eq 0 ] || rm -f "$poison_dir/lib$name.$ext"
    echo "poison-build rc=$poison_build_rc poison-build.log ($poison_patch)" >> "$out/SUMMARY.txt"
    patched_tree_remove "$ROOT" "$poison_tree" >> "$out/poison-build.log" 2>&1
fi
# THE MAMBA POISON CHECK (--poison-arm, --poison-lib-dir; header): the Mamba lanes of this run on the poison library, then the core's
# own comparison of their digests with this run's. A setup refusal (no library, a byte-equal library, no Mamba lane,
# a usage error) is rc 2: never a pass, and never a caught over-read under --poison-expect fail.
poison_rc=-
note() { echo "poison-check rc=$poison_rc $1" >> "$out/SUMMARY.txt"; }
poison_differs() {  # whether any library of the poison build (the front, or a unit of a split build) differs from the clean one's
    local f
    for f in "$poison_dir"/lib*."$ext"; do
        cmp -s "$f" "$libdir/$(basename "$f")" || return 0
    done
    return 1
}
if [ -n "$poison_dir" ]; then
    if [ ! -f "$poison_dir/lib$name.$ext" ]; then
        poison_rc=2; note "$poison_dir/lib$name.$ext is missing (--poison-arm builds it: poison-build.log; by hand: the header)"
    elif ! poison_differs; then
        poison_rc=2; note "the poison library is byte-equal to the clean one: the poison patch did not reach the build"
    elif [ ! -s "$out/core-verify.json" ]; then
        poison_rc=2; note "the column run wrote no core-verify.json: no clean digests to hold the poison run to"
    else
        # every lane of the clean run whose name names Mamba, once, comma-joined (the core verify's --lanes form)
        poison_lanes=$(grep -oE '"lane"[[:space:]]*:[[:space:]]*"[^"]*[Mm]amba[^"]*"' "$out/core-verify.json" \
                       | sed -E 's/^.*"([^"]*)"$/\1/' | sort -u | paste -sd, -)
        if [ -z "$poison_lanes" ]; then
            poison_rc=2; note "core-verify.json holds no Mamba lane"
        else
            run poison poison.log env MOJOLEARN_LIB_DIR="$poison_dir" "$PY" -m mojolearn_capi verify \
                --lanes "$poison_lanes" --json-out "$out/poison.json"
            prc=$?
            crc=2
            if [ -s "$out/poison.json" ]; then
                run poison-compare poison-compare.log "$PY" -m mojolearn_capi verify --compare "$out/poison.json" \
                    "$out/core-verify.json"
                crc=$?
            fi
            # the poison run's own verdict, as the column's: 0, or 5 (OWED) with --allow-owed
            if [ "$prc" -eq 0 ] || { [ "$prc" -eq 5 ] && [ "$allow_owed" = 1 ]; }; then run_ok=1; else run_ok=0; fi
            if [ "$poison_expect" = pass ]; then
                if [ "$run_ok" = 1 ] && [ "$crc" -eq 0 ]; then poison_rc=0; else poison_rc=1; fi
                note "expect pass: $(echo "$poison_lanes" | tr ',' '\n' | wc -l | tr -d ' ') Mamba lanes, poison run exit $prc, compare exit $crc"
            else
                # caught: a lane DIFFERS from its reference (1) or is refused (4: the NaN-in-state refusal), or its
                # digest differs from the clean run's (compare 1); a usage error or a missing document is not
                if [ "$prc" -eq 1 ] || [ "$prc" -eq 4 ] || [ "$crc" -eq 1 ]; then poison_rc=0; else poison_rc=1; fi
                note "expect fail (a sabotage arm): poison run exit $prc, compare exit $crc"
            fi
        fi
    fi
fi
rc=0
# the verify's exit codes (core/verify_documents.mojo): 0 VERIFIED, 1 MISMATCH, 2 usage, 3 refused (a fast library),
# 4 cannot run, 5 NO REFERENCE (lanes OWED). 5 passes only with --allow-owed: the CPU column's run before its record.
if [ "$verify_rc" -eq 5 ] && [ "$allow_owed" = 1 ]; then
    :
elif [ "$verify_rc" -ne 0 ]; then
    rc=1
fi
[ "$tamper_rc" -eq 0 ] || rc=1
[ "$catalog_rc" -eq 0 ] || rc=1
[ "$poison_rc" = - ] || [ "$poison_rc" -eq 0 ] || rc=1
echo "column rc=$rc" >> "$out/SUMMARY.txt"
tail -n 3 "$out/core-verify.log"
echo "CORECOLUMN $name verify_rc=$verify_rc tamper_rc=$tamper_rc catalog_rc=$catalog_rc slow_lanes=$slow_lanes poison_rc=$poison_rc"
exit $rc
