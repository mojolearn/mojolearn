#!/usr/bin/env bash
# auditwheel show + repair, then twine check, on the packed Linux wheel.
# RUNS ON THE MAC, inside docker, `--cpus 2`, ONE container at a time, on a
# FINISHED wheel. Nothing here compiles or fits.
#
#   bash bindings/linux/audit.sh bindings/dist/mojolearn-X.Y.Z-py3-none-linux_x86_64.whl \
#        bench/results/wheels/<stamp>-nvidia/sets/cuda/manifest.json \
#        bench/results/wheels/<stamp>-amd/sets/hip/manifest.json
#
# Leaves beside the wheel, under bindings/dist/audit/:
#   show.txt           `auditwheel show` verbatim: THE ARTIFACT (gate c). It
#                      names the manylinux level the wheel actually meets and
#                      every external library it found.
#   repair.txt         `auditwheel repair` verbatim
#   repaired/          the retagged wheel, the one that goes to TestPyPI
#   twine.txt          `twine check` on the repaired wheel
#
# THE TAG IS WHATEVER `show` MEASURED. pack_wheel.py wrote linux_x86_64 on
# purpose (PyPI refuses it), and `--plat` below is read out of show.txt, not
# typed. If the MAX runtime needs a glibc newer than 2.28, the tag says so
# and docs/LINUX_WHEEL.md is corrected to the measured level, not the other
# way round.
#
# --exclude, TWICE OVER. Driver-side libraries (libcuda.so.1, libamdhip64,
# libhsa-runtime64, ...) are read from the manifests' driver_libs_not_staged
# and excluded: they belong to the user's driver and must not be bundled.
# The STAGED MAX libraries are ALSO excluded by name, because auditwheel
# repair otherwise copies every library it can resolve into mojolearn.libs/
# with a hashed name, which would ship the closure twice; the closure is
# already in the wheel with RUNPATHs that resolve it (stage_libs.py).
# Whether auditwheel honors that for libraries resolved through $ORIGIN is
# one of the assumptions this file makes unrun: read repair.txt and the
# repaired wheel's listing (`unzip -l`) for a mojolearn.libs/ directory.
#
# THE SPLIT LINUX PACKAGES (bindings/mojolearn/gpu_plugins.py): run it ONCE PER
# WHEEL, the core `mojolearn_core-*`, each plugin `mojolearn_nvidia-*` /
# `mojolearn_amd-*` and the file-free `mojolearn-*` (an aggregate), all into the same audit/ directory (repaired/ then holds
# the whole set). The logs of the core (and of the combined wheel) keep their
# names, show.txt, repair.txt, twine.txt; a plugin's are show-<dist>.txt,
# repair-<dist>.txt and twine-<dist>.txt. A PLUGIN'S RUNTIME LIVES IN THE
# CORE: its bindings' DT_NEEDED MAX libraries resolve through RUNPATH to
# mojolearn/.libs/, which only the core ships, so inside the plugin alone
# auditwheel cannot locate them and `repair` would refuse. They are excluded
# by name: every file under the core's mojolearn/.libs/ is added to the
# --exclude list, read from the core wheel of the same version BESIDE the
# plugin (the packer writes the set into one directory); a plugin with no core
# beside it is refused. And any top-level <name>.libs/ directory in a repaired
# wheel (mojolearn.libs/, mojolearn_nvidia.libs/, ...) means auditwheel grafted
# a copy of something the closure already carries, which fails the run.
#
# THE MERGED BINDINGS (bindings/linux/merged_layout.py): a set directory may
# ship one merged native file per group plus its index _mojolearn_merged.json
# instead of one .so per binding. The loader trusts the index to say which
# file holds which module, so after the repair every index of the input wheel
# must be in the repaired wheel byte for byte, be listed in its RECORD, and
# every file it names must sit beside it; anything else fails the run. A
# wheel with no index is the per-binding layout and is reported as such.
set -euo pipefail
WHL="${1:?wheel}"; shift
[ $# -ge 1 ] || { echo "give every set's manifest.json"; exit 2; }
IMAGE="${MOJOLEARN_AUDIT_IMAGE:-quay.io/pypa/manylinux_2_28_x86_64}"
OUT="$(cd "$(dirname "$WHL")" && pwd)/audit"; mkdir -p "$OUT/repaired"
WHLABS="$(cd "$(dirname "$WHL")" && pwd)/$(basename "$WHL")"

BASE=$(basename "$WHL")
DIST=${BASE%%-*}
case "$DIST" in
  mojolearn_core) SUFFIX="" ;;
  mojolearn) SUFFIX="-mojolearn" ;;
  mojolearn_nvidia|mojolearn_nvidia_ptx|mojolearn_amd|mojolearn_nvidia_sm89|mojolearn_nvidia_sm90|mojolearn_amd_gfx942) SUFFIX="-$DIST" ;;
  *) echo "not a mojolearn wheel: $BASE"; exit 2 ;;
esac

# Aggregate wheels carry only metadata, so there is no ELF for auditwheel.
# Check their ownership/dependencies with the same registry as the packer.
AGGREGATE=$(python3 - "$WHLABS" <<'PYAGG'
import json, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    markers = [n for n in z.namelist() if n.endswith('.dist-info/gpu_plugin.json')]
    print(int(len(markers) == 1 and json.loads(z.read(markers[0])).get('role') == 'aggregate'))
PYAGG
)
if [ "$AGGREGATE" = 1 ]; then
  ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
  python3 "$ROOT/tools/wheel_api_audit.py" --split "$WHLABS" > "$OUT/show$SUFFIX.txt"
  cp "$WHLABS" "$OUT/repaired/$BASE"
  docker run --rm --cpus 2 --platform linux/amd64 -v "$OUT/repaired:/r:ro" python:3.12-slim \
    sh -c "pip install -q twine >/dev/null 2>&1 && twine check /r/$BASE" 2>&1 | tee "$OUT/twine$SUFFIX.txt"
  exit 0
fi

EXCL=""
if [ -n "$SUFFIX" ]; then
  VER=$(printf '%s' "$BASE" | cut -d- -f2)
  CORE=$(ls -1 "$(dirname "$WHLABS")"/mojolearn_core-"$VER"-*.whl 2>/dev/null | head -1 || true)
  [ -n "$CORE" ] || { echo "$BASE is a split plugin: its runtime is the core's mojolearn/.libs/, and no mojolearn_core-$VER-*.whl sits beside it to name them"; exit 2; }
  for lib in $(python3 -c 'import sys,zipfile; print(" ".join(sorted({n.rsplit("/",1)[-1] for n in zipfile.ZipFile(sys.argv[1]).namelist() if n.startswith("mojolearn/.libs/") and not n.endswith("/")})))' "$CORE"); do
    case " $EXCL " in *" $lib "*) ;; *) EXCL="$EXCL $lib" ;; esac
  done
  [ -n "$EXCL" ] || { echo "the core beside $BASE ($(basename "$CORE")) ships no mojolearn/.libs/"; exit 2; }
  echo "plugin: the core's runtime ($(basename "$CORE")) is excluded by name"
fi
for m in "$@"; do
  # (framework_libs_not_staged and adapters: read when an older manifest names them; the framework adapters
  # were removed on 2026-11-30, docs/TOMBSTONES.md)
  for lib in $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(" ".join(d["driver_libs_not_staged"] + [s["name"] for s in d["staged_libs"]] + d.get("framework_libs_not_staged", []) + (["libmojolearn_adapter.so"] if d.get("adapters") else [])))' "$m"); do
    case " $EXCL " in *" $lib "*) ;; *) EXCL="$EXCL $lib" ;; esac
  done
done
EXARGS=""; for l in $EXCL; do EXARGS="$EXARGS --exclude $l"; done
echo "excluding: $EXCL"

docker run --rm --cpus 2 --platform linux/amd64 \
  -v "$WHLABS:/w/$(basename "$WHL"):ro" -v "$OUT:/out" "$IMAGE" \
  sh -c "auditwheel show /w/$(basename "$WHL")" 2>&1 | tee "$OUT/show$SUFFIX.txt"
PLAT=$(grep -oE 'manylinux_[0-9]+_[0-9]+_x86_64' "$OUT/show$SUFFIX.txt" | sort -u | tail -1 || true)
[ -n "$PLAT" ] || { echo "auditwheel show named no manylinux tag; read $OUT/show$SUFFIX.txt"; exit 1; }
echo "measured platform tag: $PLAT"
# ONE TAG FOR THE SPLIT SET (0.8.21, 2026-09-26). A plugin carries only GPU
# sets, which need an older glibc than the core's host bindings: auditwheel
# measured manylinux_2_34 for both plugins and, asked for 2_35, wrote BOTH tags
# (`...manylinux_2_34_x86_64.manylinux_2_35_x86_64`), and split_audit refused
# the set. A plugin cannot run without the core, so it takes the core's tag
# (read from the core wheel beside it), and every repair is --only-plat: the
# tag written is exactly the one asked for.
if [ -n "$SUFFIX" ]; then
  CPLAT=$(basename "$CORE" .whl | awk -F- '{print $NF}')
  case "$CPLAT" in manylinux_*_x86_64) ;; *) echo "the core $(basename "$CORE") carries no single manylinux tag ($CPLAT)"; exit 1 ;; esac
  echo "plugin: the core's platform tag $CPLAT (measured $PLAT)"
  PLAT=$CPLAT
fi

docker run --rm --cpus 2 --platform linux/amd64 \
  -v "$WHLABS:/w/$(basename "$WHL"):ro" -v "$OUT:/out" "$IMAGE" \
  sh -c "auditwheel repair --only-plat --plat $PLAT $EXARGS -w /out/repaired /w/$(basename "$WHL")" 2>&1 | tee "$OUT/repair$SUFFIX.txt"
ls -la "$OUT/repaired"
set -- "$OUT"/repaired/"$DIST"-*.whl
[ -f "$1" ] || { echo "auditwheel repair left no $DIST wheel in $OUT/repaired; read $OUT/repair$SUFFIX.txt"; exit 1; }
# `grep -c` EXITS 1 WHEN THE COUNT IS 0, and 0 is the wanted answer. Under
# `set -euo pipefail` this line killed the script on success, right before
# `twine check`, and left no twine.txt behind while the run still looked
# clean because the caller was reading a pipeline's exit code. Counted with
# `|| true` and asserted separately, so a NON-zero count is the failure it
# should always have been rather than a line of output nobody read.
for r in "$@"; do
  n=$(unzip -Z1 "$r" | grep -cE '^[^/]+\.libs/' || true)
  echo "top-level *.libs entries (want 0): $n   $(basename "$r")"
  [ "$n" = 0 ] || { echo "auditwheel repair grafted libraries into a top-level *.libs/ directory (a second copy of the staged closure); the --exclude list is incomplete"; exit 1; }
done
python3 - "$WHLABS" "$@" <<'PYIDX'
import json, sys, zipfile
INDEX = "_mojolearn_merged.json"
src, repaired = sys.argv[1], sys.argv[2:]
with zipfile.ZipFile(src) as z:
    want = {n: z.read(n) for n in z.namelist() if n.rsplit("/", 1)[-1] == INDEX}
if not want:
    print("binding layout: per-binding (no merged index in the wheel)")
    sys.exit(0)
bad = []
for r in repaired:
    with zipfile.ZipFile(r) as z:
        names = set(z.namelist())
        records = [n for n in names if n.endswith(".dist-info/RECORD")]
        listed = {line.split(",", 1)[0] for rec in records for line in z.read(rec).decode().splitlines()}
        for n, data in sorted(want.items()):
            if n not in names:
                bad.append(f"{r}: {n} is gone after the repair")
                continue
            if z.read(n) != data:
                bad.append(f"{r}: {n} changed in the repair")
            if n not in listed:
                bad.append(f"{r}: {n} is not in the RECORD")
            base = n.rsplit("/", 1)[0] + "/"
            for f in sorted(json.loads(data).get("files", {})):
                if base + f not in names:
                    bad.append(f"{r}: {base + f}, named by {n}, is not in the wheel")
for b in bad:
    print(b)
if bad:
    print("the repaired wheel does not carry the merged indexes the loader needs")
    sys.exit(1)
print(f"binding layout: merged, {len(want)} index(es) kept, in the RECORD, every named file beside it")
PYIDX

docker run --rm --cpus 2 --platform linux/amd64 -v "$OUT/repaired:/r:ro" python:3.12-slim \
  sh -c "pip install -q twine >/dev/null 2>&1 && twine check /r/$DIST-*.whl" 2>&1 | tee "$OUT/twine$SUFFIX.txt"
