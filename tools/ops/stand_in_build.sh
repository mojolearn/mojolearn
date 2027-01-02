#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# stand_in_build.sh: build the forms test's stand-in library (the engine src/capi/tests/stand_in/stand_in.mojo with
# its generated words, tables and refusing exports: tools/ops/gen_stand_in.py) ALONE, as libmojolearn_core in a
# directory of its own (tools/ops/adapter_forms.sh loads it for all nine languages), and MEASURE it:
#   1. its import closure, by the same walk tools/ops/capi_build.sh stages with (tools/ops/stage.py
#      `sources`): every Mojo file it reads, with its line count, into $out_dir/closure.txt. Only those files are
#      staged, so a build that succeeds also proves the build read nothing else;
#   2. one `mojo build --emit shared-lib` of it with the host column's optimized flags (capi_build.sh --target host:
#      the CPU pin, -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1, the macOS floor), one unit, no GPU
#      target; wall time and peak memory from /usr/bin/time;
#   3. the library's size, its exported functions and the libraries it links (the Mojo runtime it needs);
#   4. with --round-trip, one round trip through the C functions from Python's ctypes (no adapter): the handshake,
#      stub.echo called with one array and one value, its RESULT read back and compared with stub_last_call, a refusal
#      read as text and as a RESULT, a construction and its free.
# Usage: bash tools/ops/stand_in_build.sh [--out-dir DIR] [--round-trip]   (default DIR build/stand_in)
# Compiler threads: MOJOLEARN_COMPILE_JOBS (default 1, as capi_build.sh: the laptop's one-compiler-worker rule and the
# -j all wrong-constants defect recorded there). On a rented host set it to the host's core count.
# Serial by nature: one compile of one unit. Writes only under DIR.
set -uo pipefail
cd "$(dirname "$0")/../.."
out_dir=build/stand_in
round_trip=0
while [ $# -gt 0 ]; do
    case "$1" in
        --out-dir) out_dir=${2:?--out-dir needs a directory}; shift 2 ;;
        --round-trip) round_trip=1; shift ;;
        *) echo "stand_in_build: unknown argument '$1' ([--out-dir DIR] [--round-trip])" >&2; exit 2 ;;
    esac
done
engine=capi/tests/stand_in/stand_in.mojo
# the library root: the engine with its generated words, tables and refusing exports (tools/ops/gen_stand_in.py),
# written into the staging directory only (step 1)
root=capi/tests/stand_in/stand_in_lib.mojo
case "$(uname -s)" in Darwin) ext=dylib; plat=darwin ;; *) ext=so; plat=linux ;; esac
# the host column's flags, as tools/ops/capi_build.sh --target host writes them
flags="-D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1"
case "$(uname -s)/$(uname -m)" in
    Darwin/*) flags="--target-cpu apple-m1 $flags" ;;
    Linux/x86_64) flags="--target-cpu ${MOJOLEARN_LINUX_CPU:-x86-64-v3} --target-features ${MOJOLEARN_LINUX_CPU_FEATURES:-+avx,+avx2,+bmi,+bmi2,+cx16,+f16c,+fma,+lzcnt,+movbe,+popcnt,+sahf,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave} $flags" ;;
esac
if [ "$plat" = darwin ]; then
    unset MACOSX_DEPLOYMENT_TARGET
    flags="$flags -Xlinker -platform_version -Xlinker macos -Xlinker 11.0 -Xlinker $(xcrun --sdk macosx --show-sdk-version)"
fi
jobs=${MOJOLEARN_COMPILE_JOBS:-1}
mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)
out="$out_dir/libmojolearn_core.$ext"
log="$out_dir/build.log"
rm -f "$out" "$log"
stage_dir=$(mktemp -d)
trap 'rm -rf "$stage_dir"' EXIT

# 0. the inputs: the expected calls current with the schema, the fixture and the engine valid against the header
python3 tools/ops/gen_expected_calls.py --check || { echo "stand_in_build: FAIL: run python3 tools/ops/gen_expected_calls.py"; exit 1; }
python3 tools/ops/gen_stand_in.py --check || { echo "stand_in_build: FAIL: the stand-in's inputs (above)"; exit 1; }

# 1. the closure (capi/ is the root's own tree here, as in capi_build.sh: it may import capi/ and core/, no adapter)
python3 - "$stage_dir" "$engine" "$out_dir/closure.txt" <<'PY' || { echo "stand_in_build: FAIL: the import walk refused (see above)"; exit 1; }
import shutil
import sys
from pathlib import Path
sys.path.insert(0, "tools/ops")
import stage  # noqa: E402

root = Path("src").resolve()
dest = Path(sys.argv[1])
repo = root.parent
paths = stage.sources(root, [sys.argv[2]], adapter_tops=set(stage.ADAPTER_TOPS) - {"capi"}, also=(repo,))
rows = []
for p in paths:
    rel = stage.rel_of(p, (root, repo))
    (dest / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dest / rel)
    rows.append((len(p.read_text().splitlines()), str(rel)))
rows.sort()
with open(sys.argv[3], "w") as fh:
    for n, rel in rows:
        fh.write("%6d %s\n" % (n, rel))
    fh.write("%6d total (%d files)\n" % (sum(n for n, _ in rows), len(rows)))
print("stand_in_build: closure %d files, %d lines -> %s" % (len(rows), sum(n for n, _ in rows), sys.argv[3]))
PY
python3 tools/ops/gen_stand_in.py --out "$stage_dir/$root" || { echo "stand_in_build: FAIL: the generated root"; exit 1; }
cp "$stage_dir/$root" "$out_dir/stand_in_lib.mojo"  # (kept beside the build for reading a compile error's line)

# 2. the build, timed (wall seconds and peak resident memory of the compiler)
case "$plat" in
    darwin) timer="/usr/bin/time -lp" ;;
    *) timer="/usr/bin/time -v" ;;
esac
echo "stand_in_build: host identical -> $out (flags: $flags; 1 unit, $jobs compiler thread(s))"
start=$(date +%s)
# $4 (the flags) and $6 (the timer) are word-split on purpose (bash)
pixi run bash -c 'cd "$1" && $6 mojo build -j "$5" --emit shared-lib $4 -I . -o "$2" "$3"' \
    _ "$stage_dir" "$out" "$root" "$flags" "$jobs" "$timer" > "$log" 2>&1
rc=$?
end=$(date +%s)
echo "stand_in_build: build rc=$rc, $((end - start)) s including the pixi activation; full log $log"
if [ "$rc" != 0 ]; then
    grep -m 5 -B 2 -A 8 'error' "$log"
    echo "stand_in_build: FAIL: $root did not build (exit $rc)"
    exit 1
fi
[ -s "$out" ] || { echo "stand_in_build: FAIL: the compiler exited 0 and wrote no library at $out"; exit 1; }
case "$plat" in
    darwin)
        real=$(awk '$1 == "real" {print $2}' "$log" | tail -n 1)
        peak=$(awk '/maximum resident set size/ {printf "%.0f MB", $1 / 1048576}' "$log" | tail -n 1) ;;
    *)
        real=$(awk -F': ' '/Elapsed \(wall clock\) time/ {print $2}' "$log" | tail -n 1)
        peak=$(awk -F': ' '/Maximum resident set size/ {printf "%.0f MB", $2 / 1024}' "$log" | tail -n 1) ;;
esac
echo "stand_in_build: compile wall time ${real:-unknown} (the compiler alone); peak memory ${peak:-not reported}"

# 3. the library
bytes=$(wc -c < "$out" | tr -d ' ')
echo "stand_in_build: library $out, $bytes bytes ($((bytes / 1024)) KiB)"
case "$plat" in
    darwin) nm -gU "$out" | awk '{print $NF}' | sed 's/^_//' | grep -E '^(mojolearn_|stub_)' | sort -u > "$out_dir/exports.txt"
            otool -L "$out" | tail -n +2 > "$out_dir/links.txt" ;;
    *) nm -D --defined-only "$out" | awk '{print $NF}' | grep -E '^(mojolearn_|stub_)' | sort -u > "$out_dir/exports.txt"
       ldd "$out" > "$out_dir/links.txt" 2>&1 ;;
esac
echo "stand_in_build: $(wc -l < "$out_dir/exports.txt" | tr -d ' ') exported functions -> $out_dir/exports.txt; linked libraries -> $out_dir/links.txt"
tail -n 1 "$out_dir/closure.txt"

# 4. one round trip through the C functions (ctypes; the pixi environment holds the Mojo runtime the library links)
if [ "$round_trip" = 1 ]; then
    pixi run python3 - "$out" <<'PY' > "$out_dir/round_trip.log" 2>&1
import ctypes as C
import sys

lib = C.CDLL(sys.argv[1])
I, P = C.c_int64, C.c_void_p


def fn(name, *argtypes):
    f = getattr(lib, name)
    f.argtypes = list(argtypes)
    f.restype = I
    return f


def text(f, *head):
    n = I()
    assert f(*head, None, 0, C.byref(n)) == 0
    buf = C.create_string_buffer(n.value + 1)
    assert f(*head, buf, n.value + 1, C.byref(n)) == 0
    return buf.raw[:n.value].decode()


assert fn("mojolearn_core_abi_version")() == 17  # capi/capi_abi.mojo CAPI_ABI_VERSION (17: lanes w701a, w711)
assert fn("mojolearn_core_schema_hash")() > 0
assert text(fn("mojolearn_core_version", P, I, P)) == "0.0.0+stub"
fid = I()
assert fn("mojolearn_function_find", C.c_char_p, P)(b"stub.echo", C.byref(fid)) == 0
a = (C.c_double * 3)(1.0, 2.0, 3.0)
shape = (I * 1)(3)
call = fn("mojolearn_function_call", I, I, P, P, P, P, P, P, P, I, P, P, P, P, P, I, P, P, P, P, P, I, P)
res = I()
rc = call(fid, 1, (C.c_char_p * 1)(b"alpha"), (I * 1)(1), (C.c_double * 1)(0.5), None, None, None, None,
          1, (C.c_char_p * 1)(b"a"), (P * 1)(C.cast(a, P)), (I * 1)(1), (P * 1)(C.cast(shape, P)), (I * 1)(1),
          0, None, None, None, None, None, 0, C.byref(res))
assert rc == 0 and res.value != 0, rc
get = fn("mojolearn_result_get", I, C.c_char_p, P, I, I, P, P, P)
rows, cols, dt = I(), I(), I()
assert get(res, b"call", None, 0, -1, C.byref(rows), C.byref(cols), C.byref(dt)) == 0 and dt.value == 5
buf = C.create_string_buffer(cols.value)
assert get(res, b"call", buf, cols.value, -1, None, None, None) == 0
record = buf.raw.split(b"\0")[0].decode()
last = text(fn("stub_last_call", P, I, P))
assert record == last, (record, last)
assert "array a dtype=F64 layout=C rank=1 shape=3 sum=6 first=1\n" in record, record
assert "value alpha kind=FLOAT number=0.5 bits=3fe0000000000000\n" in record, record
count = I()
assert fn("mojolearn_result_count", I, P)(res, C.byref(count)) == 0 and count.value == 1
assert fn("mojolearn_result_free", I)(res) == 0
assert fn("mojolearn_function_find", C.c_char_p, P)(b"nope", C.byref(fid)) == 1
n = fn("mojolearn_core_last_error", P, I)(None, 0)
err = C.create_string_buffer(n + 1)
fn("mojolearn_core_last_error", P, I)(err, n + 1)
assert err.value.startswith(b"NotImplementedError: "), err.value
eres = I()
assert fn("mojolearn_core_last_error_result", P)(C.byref(eres)) == 0 and eres.value != 0
assert get(eres, b"kind", None, 0, -1, None, C.byref(cols), None) == 0
kb = C.create_string_buffer(cols.value)
assert get(eres, b"kind", kb, cols.value, -1, None, None, None) == 0 and kb.value == b"NotImplementedError", kb.value
assert fn("mojolearn_result_free", I)(eres) == 0
fam, st = I(), I()
new = fn("mojolearn_estimator_new_named", C.c_char_p, I, P, P, P, P, P, P, P, P)
assert new(b"Ridge", 1, (C.c_char_p * 1)(b"alpha"), (I * 1)(1), (C.c_double * 1)(2.0), None, None, None,
           C.byref(fam), C.byref(st)) == 0 and st.value > 0
assert text(fn("stub_last_call", P, I, P)) == "construct Ridge\nvalue alpha kind=FLOAT number=2 bits=4000000000000000\n"
assert fn("stub_live_states")() == 1
assert fn("mojolearn_member_free", I, I)(fam, st) == 0 and fn("stub_live_states")() == 0
assert fn("mojolearn_member_free", I, I)(fam, st) == 0 and fn("stub_double_frees")() == 1
print("round trip: PASS (handshake, stub.echo record and RESULT, refusal text and RESULT, construct and free)")
PY
    rt=$?
    tail -n 3 "$out_dir/round_trip.log"
    [ "$rt" = 0 ] || { echo "stand_in_build: FAIL: the round trip (rc=$rt; $out_dir/round_trip.log)"; exit 1; }
fi
echo "stand_in_build: PASS"
