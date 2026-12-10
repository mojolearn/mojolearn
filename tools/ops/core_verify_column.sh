#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/core_verify_column.sh -- ONE DEVICE COLUMN OF THE CORE VERIFY (lane verify-in-core, 2026-12-08; Andrew:
# "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE"; AGENTS.md "The old Python-only
# code is not used"). The release's one verification is the core verify on each device: this runs it on one column's
# C library and writes its evidence. Nothing of the old Python package or its harness runs here.
#
#   tools/ops/core_verify_column.sh [--target host|metal|sm_80|sm_89|gfx942] [--mode identical|fast]
#                                   [--lib-dir DIR] [--slow MS] [--allow-owed]
#                                   [--units a,b] [--unit-timeout SECONDS] [--reuse-unchanged PRIOR_OUT] [--workers N]
#                                   [--poison-lib-dir DIR [--poison-expect pass|fail]] OUT
# --units a,b: verify only those units' lanes (each its own process; THE COLUMN IN PARTS below); default every unit
# --reuse-unchanged PRIOR_OUT: a unit whose reuse key equals PRIOR_OUT's and passed there is not run again (opt-in)
# --allow-owed: lanes with no recorded reference (exit 5, NO REFERENCE) do not fail the column: the CPU column's run
# that the references are then recorded from
# --poison-lib-dir DIR: THE MAMBA POISON CHECK (tools/mamba_poison_gate.sh, deleted in round 2 by f751762bc6, moved
# here; lane verify-in-core round 3, sub-lane S3). DIR holds the same column's and mode's library built with every
# Mamba scratch buffer filled with the canonical quiet NaN and a NaN guard band past each one:
#     tools/ops/capi_build.sh --target T --mode M --define MOJOLEARN_MAMBA_POISON=1 --out-dir DIR
# (mamba/impl/modeling/modeling_mamba.mojo THE GUARD BAND). Every Mamba lane of this column's run (each cell of
# core-verify.json whose lane names Mamba: the blocks, states, decode sessions, backward lanes and the G15 fixture and
# refusal lanes of core/schema/verify_lanes.d/G15.json) is run on that library and must give the clean library's digest
# (the core's own `verify --compare`): a kernel that reads a device element nobody wrote turns its digest into a NaN
# digest or trips the NaN-in-state refusal. The step refuses a poison library byte-equal to the clean one (the define
# did not reach the build), as the old gate did.
# --poison-expect fail: the old gate's sabotage arms, a poison library also built with -D MOJOLEARN_MAMBA_2712_UNBOUNDED=1
# (the X_d read past T restored) or -D MOJOLEARN_MAMBA_POISON_OVERREAD=1 (a planted read past a buffer's end): the step
# passes only when a Mamba lane DIFFERS or is refused. (-D MOJOLEARN_MAMBA_POISON_OVERREAD=1 with
# -D MOJOLEARN_MAMBA_POISON_NOBAND=1 is the control: --poison-expect pass, the band is what catches the read.)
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
#                       `reused` when taken from --reuse-unchanged
#   unit-keys.json      each unit's reuse key: the library's own lib<name>.unit-keys.json (tools/ops/capi_build.sh wrote
#                       it with the library), copied only when its files' bytes match (the next run's --reuse-unchanged
#                       reads it); absent when the library has none, and then nothing of this run is reused later
#   unit-mem.tsv        each unit's measured peak kB and seconds (commit as tools/ops/core_verify_unit_mem.tsv: the
#                       next runs' plan); busy_cores.txt the busy cores sampled while the units ran
#   tamper.log          `verify --tamper-test`: the core's own check that a moved input word moves the digest
#   catalog.log/.json   tools/ops/core_verify_catalog.py: every catalog model the adapter ships (MNIST) run by the
#                       core's models.verify_catalog_entry against its recorded digest
#   slow.log            tools/ops/verify_fixture_cost.py --times core-verify.json --slow MS (default 2000): a lane over
#                       the budget is a failing check (shrink its fixture, never drop the lane)
#   poison.json/.log    (--poison-lib-dir) the Mamba lanes' evidence on the poison library
#   poison-compare.log  (--poison-lib-dir) `verify --compare poison.json core-verify.json`: AGREE or DIFFER per lane
#   SUMMARY.txt         one line per step with its exit code, then `column rc=<n>`
# The last line of stdout: CORECOLUMN <name> verify_rc=<n> tamper_rc=<n> catalog_rc=<n> slow_rc=<n> poison_rc=<n|->
# (poison_rc - : no --poison-lib-dir given)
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
slow=2000
allow_owed=0
poison_dir=""
poison_expect=pass
out=""
units_asked=""      # lane verify-parts: --units a,b (default: every unit)
unit_timeout=3600   # --unit-timeout SECONDS: a unit still running then is stopped and reported failed
reuse_dir=""        # --reuse-unchanged PRIOR_OUT: reuse a passed unit whose key is unchanged (opt-in)
workers_asked=""    # --workers N: units at once (default: from the cores and the measured memory per unit)
while [ $# -gt 0 ]; do
    case "$1" in
        --units) units_asked=${2:?--units needs a comma list of units}; shift 2 ;;
        --unit-timeout) unit_timeout=${2:?--unit-timeout needs seconds}; shift 2 ;;
        --reuse-unchanged) reuse_dir=${2:?--reuse-unchanged needs the OUT directory of an earlier run}; shift 2 ;;
        --workers) workers_asked=${2:?--workers needs a count}; shift 2 ;;
        --target) target=${2:?--target needs host, metal, sm_80, sm_89 or gfx942}; shift 2 ;;
        --mode) mode=${2:?--mode needs identical or fast}; shift 2 ;;
        --lib-dir) libdir=${2:?--lib-dir needs a directory}; shift 2 ;;
        --slow) slow=${2:?--slow needs milliseconds}; shift 2 ;;
        --allow-owed) allow_owed=1; shift ;;
        --poison-lib-dir) poison_dir=${2:?--poison-lib-dir needs a directory}; shift 2 ;;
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
[ -n "$out" ] || { echo "usage: core_verify_column.sh [--target T] [--mode M] [--lib-dir DIR] [--slow MS] [--allow-owed] [--units a,b] [--unit-timeout S] [--reuse-unchanged PRIOR_OUT] [--workers N] [--poison-lib-dir DIR [--poison-expect pass|fail]] OUT" >&2; exit 2; }
[ -z "$reuse_dir" ] || [ -d "$reuse_dir" ] || { echo "core_verify_column: --reuse-unchanged $reuse_dir is not a directory" >&2; exit 2; }
[ -z "$reuse_dir" ] || reuse_dir=$(cd "$reuse_dir" && pwd)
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
    ( cd "$out" && env PYTHONPATH="$ROOT/python_capi" MOJOLEARN_LIB_DIR="$libdir" MOJOLEARN_LIB_NAME="$name" "$@" ) \
        > "$out/$log" 2>&1
    local rc=$?
    echo "$step rc=$rc $log" >> "$out/SUMMARY.txt"
    return $rc
}
# ---- THE COLUMN IN PARTS (lane verify-parts, 2026-12-09; Andrew: "untangle verify ... so we can do it in parts")
# The core verify of this column runs ONE PROCESS PER UNIT (`verify --units <unit>`: the lanes of that unit's table,
# core/verify_table_<unit>.mojo; the units are core/verify_table.mojo VERIFY_TABLE_UNITS, every lane in exactly one),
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
# --reuse-unchanged PRIOR: a unit whose key (tools/ops/capi_split.py keys: its source closure, the front's, its
# references, the flags, the toolchain pin, the post-compile build steps and environment, written with the library by
# capi_build.sh; raw bytes, so any edit moves it) equals PRIOR's, under the same harness and library form, and whose
# PRIOR run passed is reused without a run (opt-in,
# as every reuse: AGENTS.md "Reuse of old runs is opt-in"); its directory says `reused`.
UNMEASURED_KB=4194304
unit_mem_tsv="$ROOT/tools/ops/core_verify_unit_mem.tsv"
units_all=$(sed -n 's/^comptime VERIFY_TABLE_UNITS: StaticString = "\(.*\)"$/\1/p' "$SRC/core/verify_table.mojo" \
            | sed 's/\\n/ /g')
[ -n "$units_all" ] || { echo "core_verify_column: core/verify_table.mojo names no units (run tools/ops/gen_verify_table.py)" >&2; exit 2; }
if [ -n "$units_asked" ]; then
    units_run=""
    for u in $(echo "$units_asked" | tr ',' ' '); do
        case " $units_all " in *" $u "*) units_run="$units_run $u" ;;
            *) echo "core_verify_column: no unit '$u' (the units: $units_all)" >&2; exit 2 ;; esac
    done
else
    units_run=$units_all
fi
lanes_of() { sed -n "s/^comptime VERIFY_$(echo "$1" | tr 'a-z' 'A-Z')_LANE_COUNT = \([0-9]*\)$/\1/p" "$SRC/core/verify_table_$1.mojo" 2>/dev/null; }
est_kb() { local kb; kb=$(awk -F"\t" -v u="$1" '$1 == u && $2 ~ /^[0-9]+$/ {print $2}' "$unit_mem_tsv" 2>/dev/null | tail -n 1)
           [ -n "$kb" ] && echo "$kb" || echo "$UNMEASURED_KB"; }
est_s() { awk -F'\t' -v u="$1" '$1 == u && $3 ~ /^[0-9]+$/ {print $3}' "$unit_mem_tsv" 2>/dev/null | tail -n 1; }
# the units with lanes, longest first (measured seconds; an unmeasured unit by its lane count)
order=$(for u in $units_run; do n=$(lanes_of "$u"); [ "${n:-0}" -gt 0 ] || continue
            s=$(est_s "$u"); printf '%s\t%s\n' "${s:-$n}" "$u"; done | sort -t "$(printf '\t')" -k1,1nr | cut -f 2)
units_merged=$(echo $order)
[ -n "$units_merged" ] || { echo "core_verify_column: the units asked for hold no lane ($units_run)" >&2; exit 2; }
if [ -f "$ROOT/tools/ops/box_cores_lib.sh" ] && [ -r /proc/meminfo ]; then
    # shellcheck source=box_cores_lib.sh
    . "$ROOT/tools/ops/box_cores_lib.sh"
    cores=$(alloc_cores); mem_kb=$(alloc_mem_kb 2>/dev/null)
else
    cores=$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 1)
    mem_kb=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 4294967296) / 1024 / 2 ))  # macOS: half the memory
fi
[[ "${mem_kb:-}" =~ ^[0-9]+$ ]] || mem_kb=$UNMEASURED_KB
n_units=$(echo "$units_merged" | wc -w | tr -d ' ')
max_kb=0; unmeasured=""
for u in $units_merged; do k=$(est_kb "$u"); [ "$k" -gt "$max_kb" ] && max_kb=$k
    awk -F'\t' -v u="$u" '$1 == u && $2 ~ /^[0-9]+$/ {f=1} END {exit !f}' "$unit_mem_tsv" 2>/dev/null || unmeasured="$unmeasured $u"; done
workers=$n_units
[ "$workers" -le "$cores" ] || workers=$cores
by_mem=$(( mem_kb / (max_kb > 0 ? max_kb : 1) )); [ "$by_mem" -ge 1 ] || by_mem=1
[ "$workers" -le "$by_mem" ] || workers=$by_mem
[ -z "$workers_asked" ] || workers=$workers_asked
threads=$(( (2 * cores + workers - 1) / workers )); [ "$threads" -le "$cores" ] || threads=$cores; [ "$threads" -ge 1 ] || threads=1
echo "parts plan: $n_units units with lanes, $workers at once ($cores cores, $(( mem_kb / 1048576 )) GiB available, largest unit $(( max_kb / 1048576 )) GiB${unmeasured:+, UNMEASURED:$unmeasured}), $threads threads each" >> "$out/SUMMARY.txt"
# audit verify-parts (2026-12-09): GNU timeout, or coreutils' gtimeout (macOS); with neither, SUMMARY says a stuck
# unit is not stopped (was: silently no timeout)
TIMEOUT=""
for t in timeout gtimeout; do
    if command -v "$t" > /dev/null 2>&1; then TIMEOUT="$t -k 30 $unit_timeout"; break; fi
done
[ -n "$TIMEOUT" ] || echo "parts plan: no timeout command (GNU timeout or gtimeout): --unit-timeout $unit_timeout is NOT enforced" >> "$out/SUMMARY.txt"
TIMEWRAP=""; /usr/bin/time -v true > /dev/null 2>&1 && TIMEWRAP=gnu
# THE REUSE KEYS OF THE LIBRARY UNDER TEST (audit cicd-eval, 2026-12-10). Were: `capi_split.py keys` over THIS
# checkout, which need not be the tree, the flags or the defines the library in --lib-dir was built from, so a verdict
# could be recorded under a key that did not describe what ran. Now: the keys tools/ops/capi_build.sh wrote beside the
# library it built (lib<name>.unit-keys.json: its tree, its flags, its build environment), taken only when the files
# they name still have the bytes they were written for (the library, for the split form units.json and every unit
# library it lists, libMojolearnMath). Copied to OUT/unit-keys.json only then: a run without them is never reused
# later, and takes no reuse now. A failure only turns reuse off; it never changes what runs.
keys_ok=0
lib_keys="$libdir/lib$name.unit-keys.json"
if [ ! -s "$lib_keys" ]; then
    echo "reuse keys: none (no $lib_keys: a library built before capi_build.sh wrote keys, or a build of chosen units)" > "$out/unit-keys.log"
elif "$PY" - "$lib_keys" "$libdir" > "$out/unit-keys.log" 2>&1 <<'PY'
import hashlib
import json
import sys
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


doc = json.load(open(sys.argv[1]))
d = Path(sys.argv[2])
libs = doc.get("libraries") or {}
if not libs or not doc.get("units"):
    sys.exit("reuse keys: the keys file names no library or no unit")
for fname, want in sorted(libs.items()):
    if want == "-" or not (d / fname).is_file() or sha(d / fname) != want:
        sys.exit("reuse keys: %s in %s is not the file the keys were written for" % (fname, d))
    if fname == "units.json":
        for row in json.load(open(d / fname)).get("units", []):
            f = d / str(row.get("file", ""))
            if not row.get("sha256") or not f.is_file() or sha(f) != row["sha256"]:
                sys.exit("reuse keys: unit library %s is not the one units.json recorded" % f.name)
print("reuse keys: %s describes the library's bytes" % sys.argv[1])
PY
then
    cp "$lib_keys" "$out/unit-keys.json" && keys_ok=1
fi
# THE HARNESS beside the library (audit cicd-eval): the verify runner a unit runs through (python_capi/mojolearn_capi,
# the C library's loader and `verify --units`), the merge and this script. A verdict is reused only under the same
# harness: AGENTS.md "Verify once": a record is valid by "the compiled binaries the lanes load, the lane harness and
# the fixtures"
harness=$("$PY" - "$ROOT" <<'PY' 2> /dev/null
import hashlib
import sys
from pathlib import Path
r = Path(sys.argv[1])
files = sorted((r / "python_capi" / "mojolearn_capi").rglob("*.py"))
files += [r / "tools" / "ops" / "core_verify_merge.py", r / "tools" / "ops" / "core_verify_column.sh"]
h = hashlib.sha256()
for p in files:
    h.update(p.relative_to(r).as_posix().encode() + b"\0" + (hashlib.sha256(p.read_bytes()).digest() if p.is_file() else b"-"))
print(h.hexdigest())
PY
)
[ -n "$harness" ] || { keys_ok=0; echo "reuse keys: the harness digest failed: no reuse" >> "$out/unit-keys.log"; }
# THE LIBRARY'S FORM BESIDE THE KEYS (lane cicd-eval, 2026-12-10): the keys are source keys, and one source compiles to
# two libraries, the split one (units.json beside it: a unit's code in its own .so) and the single one (everything in
# one compile, inlined across families), whose bits need not agree before the verify says so; a verdict of one form is
# never reused for the other. Written always; reuse requires the prior run's line to be the same (a prior run without
# the file is not reused). Audit cicd-eval: the line also carries the harness digest (above), so a verdict is reused
# only under the same runner, merge and column script.
lib_form="single"; [ -f "$libdir/units.json" ] && lib_form="split"
lib_form="$lib_form $name harness=${harness:--}"
echo "$lib_form" > "$out/library-form"
key_of() { "$PY" -c 'import json,sys; print(((json.load(open(sys.argv[1])).get("units") or {}).get(sys.argv[2]) or {}).get("key",""))' "$1" "$2" 2>/dev/null; }
mkdir -p "$out/units"
run_unit() {  # run_unit <unit>: in the background, its directory under OUT/units
    local u=$1 d="$out/units/$1"
    rm -rf "$d"; mkdir -p "$d"
    if [ -n "$reuse_dir" ] && [ "$keys_ok" = 1 ] && [ -s "$reuse_dir/unit-keys.json" ] \
            && [ "$(cat "$reuse_dir/library-form" 2> /dev/null)" = "$lib_form" ]; then
        local now prior prc
        now=$(key_of "$out/unit-keys.json" "$u"); prior=$(key_of "$reuse_dir/unit-keys.json" "$u")
        prc=$(cat "$reuse_dir/units/$u/rc" 2>/dev/null)
        if [ -n "$now" ] && [ "$now" = "$prior" ] && [ -s "$reuse_dir/units/$u/core-verify.json" ] \
                && { [ "$prc" = 0 ] || { [ "$prc" = 5 ] && [ "$allow_owed" = 1 ]; }; }; then
            cp -p "$reuse_dir/units/$u/core-verify.json" "$reuse_dir/units/$u/core-verify.log" "$d/" 2>/dev/null
            echo "$prc" > "$d/rc"; echo 0 > "$d/seconds"; echo "$reuse_dir key $now" > "$d/reused"
            return
        fi
    fi
    (
        start=$(date +%s)
        wrap=(); [ "$TIMEWRAP" = gnu ] && wrap=(/usr/bin/time -v -o "$d/time.txt")
        # shellcheck disable=SC2086
        ( cd "$out" && env PYTHONPATH="$ROOT/python_capi" MOJOLEARN_LIB_DIR="$libdir" MOJOLEARN_LIB_NAME="$name" \
              MOJOLEARN_CPU_THREADS="$threads" $TIMEOUT ${wrap[@]+"${wrap[@]}"} "$PY" -m mojolearn_capi verify \
              --units "$u" --json-out "$d/core-verify.json" ) > "$d/core-verify.log" 2>&1 < /dev/null
        echo $? > "$d/rc"
        echo $(( $(date +%s) - start )) > "$d/seconds"
    ) &
}
busy_file="$out/busy_cores.txt"; sampler=""
if declare -F busy_sampler > /dev/null; then sampler=$(busy_sampler "$busy_file" 15); fi
for u in $units_merged; do
    while [ "$(jobs -rp | wc -l | tr -d ' ')" -ge "$workers" ]; do sleep 1; done
    run_unit "$u"
done
wait
[ -z "$sampler" ] || kill "$sampler" 2>/dev/null
# each unit's measured peak and seconds, for the next run's plan (commit it as tools/ops/core_verify_unit_mem.tsv)
for u in $units_merged; do
    [ -f "$out/units/$u/reused" ] && continue
    kb=$(awk -F': *' '/Maximum resident set size/ {print $2}' "$out/units/$u/time.txt" 2>/dev/null)
    printf '%s\t%s\t%s\n' "$u" "${kb:--}" "$(cat "$out/units/$u/seconds" 2>/dev/null || echo -)"
done > "$out/unit-mem.tsv"
"$PY" "$ROOT/tools/ops/core_verify_merge.py" "$out" $units_merged > "$out/merge.log" 2>&1
verify_rc=$?
for u in $units_merged; do
    echo "unit $u rc=$(cat "$out/units/$u/rc" 2>/dev/null || echo none) seconds=$(cat "$out/units/$u/seconds" 2>/dev/null || echo -)$([ -f "$out/units/$u/reused" ] && echo ' reused')" >> "$out/SUMMARY.txt"
done
echo "verify rc=$verify_rc core-verify.log (merged from $n_units units; busy cores $( [ -s "$busy_file" ] && busy_of "$busy_file" || echo 'not sampled') of $cores)" >> "$out/SUMMARY.txt"
run tamper tamper.log "$PY" -m mojolearn_capi verify --tamper-test
tamper_rc=$?
# round 2: the shipped catalog models (mojolearn_capi/models/*.onnx, MNIST) run by the core's verify_catalog_entry
run catalog catalog.log "$PY" "$ROOT/tools/ops/core_verify_catalog.py" --out "$out/catalog.json"
catalog_rc=$?
slow_rc=2
if [ -s "$out/core-verify.json" ]; then
    run slow slow.log "$PY" "$ROOT/tools/ops/verify_fixture_cost.py" --times "$out/core-verify.json" --slow "$slow"
    slow_rc=$?
    # the fixture flags (bit 1) are the static budget's, reported by the same tool; the column's check is bit 4
    slow_rc=$(( slow_rc & 4 ))
fi
# THE MAMBA POISON CHECK (--poison-lib-dir; header): the Mamba lanes of this run on the poison library, then the core's
# own comparison of their digests with this run's. A setup refusal (no library, a byte-equal library, no Mamba lane,
# a usage error) is rc 2: never a pass, and never a caught over-read under --poison-expect fail.
poison_rc=-
note() { echo "poison-check rc=$poison_rc $1" >> "$out/SUMMARY.txt"; }
if [ -n "$poison_dir" ]; then
    if [ ! -f "$poison_dir/lib$name.$ext" ]; then
        poison_rc=2; note "$poison_dir/lib$name.$ext is missing (tools/ops/capi_build.sh --target $target --mode $mode --define MOJOLEARN_MAMBA_POISON=1 --out-dir $poison_dir)"
    elif cmp -s "$poison_dir/lib$name.$ext" "$libdir/lib$name.$ext"; then
        poison_rc=2; note "the poison library is byte-equal to the clean one: -D MOJOLEARN_MAMBA_POISON=1 did not reach the build"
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
[ "$slow_rc" -eq 0 ] || rc=1
[ "$poison_rc" = - ] || [ "$poison_rc" -eq 0 ] || rc=1
echo "column rc=$rc" >> "$out/SUMMARY.txt"
tail -n 3 "$out/core-verify.log"
echo "CORECOLUMN $name verify_rc=$verify_rc tamper_rc=$tamper_rc catalog_rc=$catalog_rc slow_rc=$slow_rc poison_rc=$poison_rc"
exit $rc
