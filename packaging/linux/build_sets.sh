#!/usr/bin/env bash
# Build ONE vendor's three binary sets on the box that has that vendor's GPU,
# stage the MAX runtime libraries beside them, read the vendor back out of
# every binary, and record every size. RUNS ON A RENTED BOX, never on the Mac.
#
#   bash packaging/linux/build_sets.sh <dest-dir>
#
# Output, under <dest-dir>:
#   sets/<vendor>/_mojolearn*.so                 the FAST set
#   sets/<vendor>/identical/_mojolearn*.so       the IDENTICAL set
#     (merged layout, the default: _mojolearn_native.so + _mojolearn_merged.json
#      per tier and _mojolearn_native_host.so + its index in host/; see
#      MERGED BINDINGS below)
#   sets/<vendor>/.libs/*.so                     the MAX runtime closure
#   sets/<vendor>/manifest.json                  sizes, hashes, read-backs
#   sets/<vendor>.tar.gz                         the same, for the fetch
#   build_logs/<tier>_<binding>.log              one per build (merged: <tier>_merged.log)
#   SIZES.txt                                    the numbers, human readable
#
# <vendor> is NOT an argument. It is READ BACK from the first binary built,
# through the same `mojolearn_vendor()` export the selector checks, and every
# other binary must agree. A box whose binaries answer `none` (no accelerator
# target) or disagree with each other fails this script rather than producing
# a set under a label somebody typed.
#
# MOJOLEARN_BUILD_JOBS extension builds run at a time (default 4; DEVIATION
# 2501). Concurrent compilers once multiplied worker counts and memory
# pressure, so the caps are per build, not per box: every build keeps two
# compiler workers and one BLAS/OpenMP thread, and the affinity is 2 x jobs
# CPUs out of the inherited set (never widened beyond it). Each build writes
# its own log; a failure names the script and its first error as before.
# A partial timed-out build is retained as partial, never release-qualified.
#
# THE BUILD SCRIPTS ARE THE EXISTING ONES. bindings/build_*.sh already know
# the tier define and the tier directory; this file runs them with the gates
# off (the gates import the whole package, which does not exist on a fresh
# box) exactly as tools/e1_bootstrap.sh phase 9 does, then MOVES the outputs
# out of python/mojolearn/ into the set directory so the checkout is left
# flat and clean for anything else the leg runs afterwards.
set -uo pipefail

DEST="${1:?dest dir}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
# native (cubin) or ptx (the PTX slot, cuda/sm_80; Andrew 2026-10-10: PTX is a
# normal target; no flag). Native builds retain every cubin gate.
CUDA_CODE_FORMAT="${MOJOLEARN_CUDA_CODE_FORMAT:-native}"
python3 "$REPO/packaging/linux/ptx_baseline.py" validate-config \
  --code-format "$CUDA_CODE_FORMAT" --arch "${MOJOLEARN_GPU_ARCHS:-}" || exit 2
mkdir -p "$DEST/build_logs" "$DEST/sets"
# AMD IDENTICAL machine-code audit needs an LLVM disassembler that knows amdgcn
# (packaging/linux/hip_contract.py). Checked BEFORE compiling, so a box without
# one fails in seconds rather than after the build.
if [[ "${MOJOLEARN_GPU_ARCHS:-}" == gfx* ]] && ! python3 "$REPO/packaging/linux/hip_contract.py" find-disassembler > /dev/null; then
  { sudo -n apt-get install -y -qq llvm-18 > /dev/null 2>&1 || apt-get install -y -qq llvm-18 > /dev/null 2>&1; } || true
  python3 "$REPO/packaging/linux/hip_contract.py" find-disassembler > /dev/null \
    || { echo 'REFUSING: no llvm-objdump with the amdgcn target for the AMD IDENTICAL audit (set MOJOLEARN_LLVM_OBJDUMP)' >&2; exit 2; }
fi
PIXI_ENV="${MOJOLEARN_BUILD_PIXI_ENV:-gbmbench}"
JOBS="${MOJOLEARN_BUILD_JOBS:-4}"
# 1..128: a sanity range, not a sizing cap (tools/build_sizing.py MAX_JOBS; a rented
# box runs every core, Andrew 2026-11-05).
[[ "$JOBS" =~ ^[1-9][0-9]{0,2}$ && "$JOBS" -le 128 ]] || { echo 'MOJOLEARN_BUILD_JOBS must be 1..128' >&2; exit 2; }
export MOJOLEARN_COMPILE_JOBS=2 MAX_JOBS=2 CMAKE_BUILD_PARALLEL_LEVEL=2
# AMD GPU COMPILER WORKERS ARE A CHOICE, NOT A FIXED ONE (lane/amd-compile-speed,
# 2026-10-20). History: the Mojo compiler's gfx942 output varies run to run with
# a cold cache, a few register numbers or two swapped instructions inside some
# embedded AMDGPU code objects (gemm_identical, holtwinters). Measured at
# d181d9792 on RunPod CPU pods, the Mojo cache wiped before every build:
#   build_mixture.sh -j 2: 3 distinct binaries in 5 builds; -j 1: 1 in 5
#   build_tsa.sh     -j 2: 2 in 4;  -j 1: 2 in 12 (8 of one, 4 of the other)
# so -j 1 narrows the BYTE variance and does not remove it; it was never the
# thing that made a release reproducible. Two things are: the release contract
# is the OUTPUT digest (same bits on Apple, NVIDIA and AMD, decided on the
# hardware by tools/identity_break.py), and a released AMD binary's bytes are
# frozen by the binding cache (tools/bincache.py, keyed on the worker count)
# and by release reuse (tools/release_reuse.py packs the published bytes and
# notes a gfx942 rebuild that differs, with its canonical class from
# tools/compare_gpu_builds.py). No gate compares two independent AMD GPU
# builds' raw bytes. With merged bindings one tier is ONE compile, so -j 1 made
# the whole AMD set one serial compile.
#
# THE BOX RUN THAT DECIDES THE DEFAULT: tools/amd_compile_variance.sh on the
# MI325X (cold cache; mixture -j 1 x2 and -j 8 x3; merged identical tier -j 1
# vs -j 8), source 6bf016f25eabf29f44e2cfed160d0d62151ce31a, Mojo 1.0.0 ed45d567:
#   build means       -j 1: 69.9 s (n=2); -j 8: 38.0 s (n=3), cold caches
#   distinct bytes    -j 1: 1/2; -j 8: 1/3; cross-worker class REORDERED
#   gmm digests       f71678fdc3973528:18cells for all five builds, RESULTS-EQUAL
#   variance source   packaging; 137 kernel digests and code-object sets equal
#   merged tier       -j 1 crashed (rc=139) at 515.196 s; -j 8 built in 794.290 s
#                     (one build). No merged j1/j8 equivalence or speed ratio
#                     is established by the empty 0-of-0 canonical comparison.
# Evidence: bench/results/amd_compile_variance/2026-10-20/summary.json.
# The supported default follows the successful eight-worker build and the
# repeated GMM result comparison; other estimator results remain outside that
# experiment's scope. MOJOLEARN_AMD_COMPILE_JOBS=1 keeps the old
# one-worker path selectable for the A/B; tools/release_reuse.py reads this
# line and the same variable, so a release's identity names the worker count.
# NVIDIA sets and the host bindings (CPU codegen) keep two workers: every pair
# of cold builds compared matched (the H100 and L40S legs against the CPU box
# at d181d9792, two cold CPU boxes at 4756f57a9: 264 of 264 NVIDIA binaries,
# the host bindings on every box). The host bindings in an AMD set also keep
# two, so they stay byte-identical to the NVIDIA sets' copies (pack_wheel.py
# compares them).
AMD_COMPILE_JOBS_DEFAULT=8
GPU_COMPILE_JOBS=2
# (an if and no nested ${..:-$X}, not a case: tools/release_reuse.py shell_view
# models neither and would then see every later list line whole)
if [[ "${MOJOLEARN_GPU_ARCHS:-}" == gfx* ]]; then
  GPU_COMPILE_JOBS="${MOJOLEARN_AMD_COMPILE_JOBS:-}"
  [[ -n "$GPU_COMPILE_JOBS" ]] || GPU_COMPILE_JOBS=$AMD_COMPILE_JOBS_DEFAULT
fi
[[ "$GPU_COMPILE_JOBS" =~ ^[1-9][0-9]?$ && "$GPU_COMPILE_JOBS" -le 32 ]] \
  || { echo 'MOJOLEARN_AMD_COMPILE_JOBS must be 1..32' >&2; exit 2; }
# The CPU cap covers the widest compile: JOBS scripts at once, each with up to
# max(2, GPU_COMPILE_JOBS) compiler workers (still never beyond the inherited set).
CORES_PER_JOB=$(( GPU_COMPILE_JOBS > 2 ? GPU_COMPILE_JOBS : 2 ))
BUILD_CORES=$((CORES_PER_JOB * JOBS))
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ "$(uname -s)" != Linux ]]; then
    echo 'Linux vendor builds must run on the remote Linux GPU host' >&2
    exit 2
fi
command -v taskset >/dev/null || { echo 'taskset required for CPU cap' >&2; exit 2; }
BUILD_CPUS=$(python3 -c 'import os, sys; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:int(sys.argv[1])])))' "$BUILD_CORES") || exit 2
[[ -n "$BUILD_CPUS" ]] || { echo 'Empty CPU affinity' >&2; exit 2; }
taskset -pc "$BUILD_CPUS" $$ || exit 2
# ONE BINDING, BOUNDED (packaging/linux/binding_timeout.sh, 2026-09-25): a
# build past RELEASE_BINDING_TIMEOUT_SECONDS (default 1200) is stopped and
# named as a FINDING while the rest of the pool carries on.
. "$REPO/packaging/linux/binding_timeout.sh"
BINDING_TIMEOUT=$(binding_timeout_seconds) || exit 2
python3 -c 'import os, sys; assert 1 <= len(os.sched_getaffinity(0)) <= int(sys.argv[1]), "build affinity exceeds max(2, gpu compile workers) x jobs"' "$BUILD_CORES" || exit 2
TIERS="${MOJOLEARN_BUILD_TIERS:-fast identical}"
# THE TWO LISTS BELOW ARE THE LINUX WHEEL'S CONTENTS AND THEY GO STALE
# SILENTLY. A binding missing from them is not a build error -- it is a wheel
# that ships without that extension and imports fine until the user touches
# the missing surface. Fifteen bindings as of 2026-09-02: `build_mamba.sh`
# (fourteenth) and `build_transformer.sh` (fifteenth) were added here the day
# the macOS release script was found to have the same gap, one commit after
# both of those scripts turned out to be non-executable. When a binding is
# added, THREE lists move together: this one, EXT_NAMES below, and
# `packaging/macos/build_release_wheel.sh`'s pair.
SCRIPTS="${MOJOLEARN_BUILD_SCRIPTS:-build_gbdt.sh build_rf.sh build_trees.sh}"
EXT_NAMES="_mojolearn_gbdt _mojolearn_rf _mojolearn_trees"

# ONE TIER RULE (DEVIATION 2490, 2026-09-10): the three TREE lanes above
# build in every tier TIERS names. EVERY OTHER BINDING is identical only and
# lives in the two lists below, built and gated for the identical tier alone
# the way the byte LM always was. Cross-vendor bitwise identity is the
# product; a fast tier ships only where it has a measured win over the
# opponent's own CPU, and outside trees it has none (the reasoning and the
# M4 numbers are on `_TIERED` in python/mojolearn/_backend.py). The
# identical-only build scripts exit 2 on any other MOJOLEARN_NUMERIC_MODE.
# Before this the split was neural-only (three lanes, 2026-09-10 morning);
# the reason for THOSE was different (their fused kernels were gated on the
# identical contract, so the lower tiers were slower) and no longer matters.
# CLASSICAL ML (2026-09-25): fast and identical.
FAST_CLASSICAL_SCRIPTS="build.sh build_estimators.sh build_decomp.sh build_density.sh build_svm.sh build_iforest.sh build_dart.sh build_solver.sh build_linkage.sh build_metrics.sh build_spectral.sh build_umap.sh build_score.sh build_preprocessing.sh build_tsa.sh build_linalg.sh build_arima.sh build_gp.sh build_kernel_methods.sh build_mixture.sh build_hdbscan.sh build_resample.sh build_ivf.sh build_training.sh build_mamba.sh build_transformer.sh build_embedding.sh build_pkpd.sh"
FAST_CLASSICAL_NAMES="_mojolearn _mojolearn_estimators _mojolearn_decomp _mojolearn_density _mojolearn_svm _mojolearn_iforest _mojolearn_dart _mojolearn_solver _mojolearn_linkage _mojolearn_metrics _mojolearn_spectral _mojolearn_umap _mojolearn_score _mojolearn_preprocessing _mojolearn_tsa _mojolearn_linalg _mojolearn_arima _mojolearn_gp _mojolearn_kernel_methods _mojolearn_mixture _mojolearn_hdbscan _mojolearn_resample _mojolearn_ivf _mojolearn_training _mojolearn_mamba _mojolearn_transformer _mojolearn_embedding _mojolearn_pkpd"
# THE NEURAL BLOCKS (training, mamba, transformer, embedding) moved to the
# FAST_CLASSICAL lists above on 2026-09-27 (lane neural): fast and identical.
# The two lists below are empty until an expansion lane
# declares an identical-only binding.
# lane nlme-1 (2026-11-29): NonlinearMixedEffects builds IDENTICAL only; lane nlme-light-1: its four units
# (the door and base unit, then the MK3 Laplace, MKX and MKX Laplace units; nlme/unit_abi.mojo).
IDENTICAL_ONLY_SCRIPTS="build_nlme.sh build_nlme_three_laplace.sh build_nlme_ext.sh build_nlme_ext_laplace.sh"
IDENTICAL_ONLY_NAMES="_mojolearn_nlme _mojolearn_nlme_three_laplace _mojolearn_nlme_ext _mojolearn_nlme_ext_laplace"
# THE EXPANSION LANES' GPU BINDINGS (lane/algos-prep, 2026-09-27), read from
# the per-lane fragments python/mojolearn/host_surface.py merges; empty until
# a lane declares one, and then appended to the four lists above. Never spell
# an expansion binding in them: packaging/check_ext_lists.py holds this file
# to the manifest by the token below.
_xs=$(python3 python/mojolearn/host_surface.py --expansion-gpu-scripts classical) || exit 2
_xn=$(python3 python/mojolearn/host_surface.py --expansion-gpu-bindings classical) || exit 2
FAST_CLASSICAL_SCRIPTS="$FAST_CLASSICAL_SCRIPTS${_xs:+ $_xs}"
FAST_CLASSICAL_NAMES="$FAST_CLASSICAL_NAMES${_xn:+ $_xn}"
_xs=$(python3 python/mojolearn/host_surface.py --expansion-gpu-scripts identical-only) || exit 2
_xn=$(python3 python/mojolearn/host_surface.py --expansion-gpu-bindings identical-only) || exit 2
IDENTICAL_ONLY_SCRIPTS="$IDENTICAL_ONLY_SCRIPTS${_xs:+ $_xs}"
IDENTICAL_ONLY_NAMES="$IDENTICAL_ONLY_NAMES${_xn:+ $_xn}"
PACKAGE_BYTE_LM=${MOJOLEARN_PACKAGE_BYTE_LM:-0}
case "$PACKAGE_BYTE_LM" in 0|1) ;; *) echo 'MOJOLEARN_PACKAGE_BYTE_LM must be 0 or 1' >&2; exit 2 ;; esac
unset MOJOLEARN_BYTE_LM_OUTDIR
# MERGED BINDINGS (lane merged-bindings, 2026-10-20). MOJOLEARN_MERGED_BINDINGS=1
# (the default) builds each tier, and the host set, as one merged native file
# per group of bindings/merged_groups.json (bindings/merged_build.sh), so the
# code a group's bindings share is compiled and shipped once: <dir>/<stem>.so
# exports every member's PyInit and <dir>/_mojolearn_merged.json names the
# members python/mojolearn/_merged.py loads from it. MOJOLEARN_MERGED_BINDINGS=0
# is the per-binding layout exactly as before (one script, one .so per binding),
# kept for the size A/B and for bisecting. Every check below covers every
# MEMBER in either layout: the vendor and architecture read-back load or read
# each member from the file that serves it (packaging/linux/merged_layout.py).
MERGED=$(python3 packaging/linux/merged_layout.py enabled) || exit 2
ML="python3 packaging/linux/merged_layout.py"  # relative: this block is also evaluated by tools/release_github_build.py plan, which defines no REPO
tier_names() {
  printf '%s' "$EXT_NAMES"
  if [[ "$1" = identical ]]; then printf ' %s' "$IDENTICAL_ONLY_NAMES"; fi
  if [[ "$1" = identical || "$1" = fast ]]; then printf ' %s' "$FAST_CLASSICAL_NAMES"; fi
  if [[ "$PACKAGE_BYTE_LM" = 1 && "$1" = identical ]]; then printf ' _mojolearn_byte_lm'; fi
  printf '\n'
}
tier_scripts() {
  printf '%s' "$SCRIPTS"
  if [[ "$1" = identical ]]; then printf ' %s' "$IDENTICAL_ONLY_SCRIPTS"; fi
  if [[ "$1" = identical || "$1" = fast ]]; then printf ' %s' "$FAST_CLASSICAL_SCRIPTS"; fi
  if [[ "$PACKAGE_BYTE_LM" = 1 && "$1" = identical ]]; then printf ' build_byte_lm.sh'; fi
  # THE HOST (CPU) BINDINGS ARE BUILT HERE, in the identical tier's pass,
  # because identical is the only tier they support. They appear in
  # tier_SCRIPTS and deliberately NOT in tier_NAMES: tier_names drives the
  # per-tier read-back loop and the staging move, and these binaries are
  # neither tier members nor vendor members -- each answers 'cpu', carries
  # no GPU code, and is staged once beside the tiers in <set>/host/.
  #
  # Omitting this line is what failed the first 0.8.4 gfx942 leg: everything
  # downstream (read-back, arch read-back, staging, the build-provenance
  # host_extension accounting) was in place around a build that never ran, so
  # the leg reached its own assertion with nothing to count and refused.
  if [[ "$PACKAGE_BYTE_LM" = 1 && "$1" = identical ]]; then
    for f in $HOST_FAMILIES; do printf ' build_%s_host.sh' "$f"; done
  fi
  printf '\n'
}
# THE HOST BINDINGS ARE NOT TIER MEMBERS AND NOT VENDOR MEMBERS. Each has
# no GPU code, answers 'cpu' when asked its vendor, and the runtime loads it
# from <package>/host/ (by path, or through _backend.load_host_module) rather
# than through _backend.binding(), so they belong in neither tier_names nor
# the per-vendor directories. They are carried once, beside them, and every
# check below that assumes "vendor binary in a tier" is given an explicit
# exception rather than being loosened for everything.
#
# WHICH FAMILIES is not written here. Since 0.8.6 (the packaging lane,
# 2026-09-14) every host family the manifest declares ships in the wheel, and
# the list is READ from python/mojolearn/host_surface.py, the one declaration
# of the CPU surface; packaging/check_ext_lists.py fails this file if it ever
# carries a host list of its own. Until 0.8.5 the byte LM's was the only one.
HOST_FAMILIES=$(python3 python/mojolearn/host_surface.py --wheel-families) || exit 2
HOST_NAMES=$(python3 python/mojolearn/host_surface.py --wheel-bindings) || exit 2
[[ -n "$HOST_FAMILIES" && -n "$HOST_NAMES" ]] || { echo 'the manifest names no wheel host family' >&2; exit 2; }
host_so() { printf 'python/mojolearn/host/%s.so' "$1"; }
tier_dir() { case "$1" in fast) printf 'python/mojolearn' ;; *) printf 'python/mojolearn/%s' "$1" ;; esac; }
# The file a member loads from: its own .so (per-binding) or the merged file
# the directory's index names (merged); the loader's rule, read here.
member_so() { $ML member "$1" "$2"; }
# The merged-layout checks live below the SCRIPTS..host_so() block: that block is
# evaluated by the release planner with MOJOLEARN_* unset to list the scripts.
if [[ "$MERGED" = 1 ]]; then
  # merged_build.sh compiles one --target-accelerator for every member, so a
  # Linux GPU set must name it; the per-binding scripts that read it from the
  # box GPU when unset have no merged equivalent.
  [[ -n "${MOJOLEARN_GPU_ARCHS:-}" ]] || { echo 'MOJOLEARN_MERGED_BINDINGS=1 needs one explicit MOJOLEARN_GPU_ARCHS (or MOJOLEARN_MERGED_BINDINGS=0)' >&2; exit 2; }
  [[ -z "${MOJOLEARN_BUILD_SCRIPTS:-}" ]] || { echo 'MOJOLEARN_BUILD_SCRIPTS selects per-binding scripts; set MOJOLEARN_MERGED_BINDINGS=0 with it' >&2; exit 2; }
fi
say() { echo "[$(date +%T) build_sets] $*"; }

say "repo $REPO, dest $DEST, tiers: $TIERS, jobs: $JOBS, gpu compile workers: $GPU_COMPILE_JOBS, per-binding bound: ${BINDING_TIMEOUT}s"
say "pixi env: $PIXI_ENV"
if [[ "$MERGED" = 1 ]]; then
  BINDING_TIMEOUT_MERGED=$(merged_timeout_seconds) || exit 2
  say "binding layout: merged (one compile per merged group, bound ${BINDING_TIMEOUT_MERGED}s)"
  # THE MANIFEST MUST BE THE PACKER'S LIST. bindings/merged_groups.json decides
  # what the merged files hold; tier_names / HOST_NAMES decide what the wheel
  # must serve. A binding in one and not the other would build a set that
  # loads fine until someone touches the missing module, so refuse it here.
  for t in $TIERS; do
    python3 tools/merged_bindings.py check --dir "$t" --platform linux --byte-lm "$PACKAGE_BYTE_LM" \
      --expect "$(tier_names "$t")" || exit 2
  done
  if [[ "$PACKAGE_BYTE_LM" = 1 ]]; then
    python3 tools/merged_bindings.py check --dir host --platform linux --byte-lm "$PACKAGE_BYTE_LM" \
      --expect "$HOST_NAMES" || exit 2
  fi
  # The cache key (tools/bincache.py closure-v2) keys each group's own import
  # closure, members and root text; this digest is exported for the records
  # only and is not a key field any more (NON_BUILD_ENV_V2). Under the v1 rule
  # (MOJOLEARN_BINCACHE_SOURCE=tree) it still keys the manifest and generator.
  MERGED_KEY=$(cat bindings/merged_groups.json tools/merged_bindings.py | sha256sum | cut -c1-64)
else
  say "binding layout: per-binding (MOJOLEARN_MERGED_BINDINGS=0)"
fi
export PATH="$HOME/.pixi/bin:$PATH"
command -v pixi >/dev/null || { say "no pixi on PATH"; exit 2; }

# THE FRAMEWORK ADAPTERS (packaging/adapters/build.sh, 2026-10-24). Every
# native architecture set also builds the optional MAX adapter: the native
# adapter library (adapters/native/c_api.mojo, the IDENTICAL tier's flags and
# this set's one target) and the MAX custom-operation package. (The Torch
# registration and its Torch wheel fetch were removed with torch.ops.mojolearn.train
# on 2026-11-30, docs/TOMBSTONES.md.) They are ONE more pool job (it runs beside the tier compiles under
# the merged bound), move into <set>/_adapters/ with the tiers, take the
# IDENTICAL PTX/machine-code passes on CUDA, are staged by stage_libs.py and
# get their shipped digests in <set>/_adapters/adapters.json
# (packaging/adapters/manifest.py finalize). A failure fails the leg like a
# binding's. MOJOLEARN_RELEASE_ADAPTERS=0 builds none (the wheel then ships
# none; pack_wheel.py's release profiles require them unless it is 0 there
# too). The PTX slot (cuda/sm_80) ships no adapters.
ADAPTERS=${MOJOLEARN_RELEASE_ADAPTERS:-1}
case "$ADAPTERS" in 0|1) ;; *) echo 'MOJOLEARN_RELEASE_ADAPTERS must be 0 or 1' >&2; exit 2 ;; esac
ADAPTER_VENDOR=""
ADAPTER_OUT="$DEST/adapters"
if [[ "$ADAPTERS" = 1 ]]; then
  if [[ "$CUDA_CODE_FORMAT" = ptx ]]; then
    ADAPTERS=0; say "framework adapters: none for the PTX slot"
  elif [[ " $TIERS " != *" identical "* ]]; then
    ADAPTERS=0; say "framework adapters: none (the identical tier is not built here)"
  else
    case "${MOJOLEARN_GPU_ARCHS:-}" in
      sm_*) ADAPTER_VENDOR=cuda ;;
      gfx*) ADAPTER_VENDOR=hip ;;
      *) echo 'the framework adapters need one explicit MOJOLEARN_GPU_ARCHS (or MOJOLEARN_RELEASE_ADAPTERS=0)' >&2; exit 2 ;;
    esac
    ADAPTER_TIMEOUT=$(merged_timeout_seconds) || exit 2
    rm -rf "$ADAPTER_OUT" "$DEST/build_logs/adapters"
    say "framework adapters: $ADAPTER_VENDOR/$MOJOLEARN_GPU_ARCHS (bound ${ADAPTER_TIMEOUT}s)"
  fi
else
  say "framework adapters: off (MOJOLEARN_RELEASE_ADAPTERS=0)"
fi

# A clean slate: a stale .so from another leg's build in python/mojolearn/
# would be moved into the set as if it were this build's. The macOS release
# script refuses stale files by mtime; here they are removed first.
for t in $TIERS; do
  case "$t" in fast) d=python/mojolearn ;; *) d=python/mojolearn/$t ;; esac
  rm -f "$d"/_mojolearn*.so "$d"/_mojolearn_merged.json
done
# The host bindings sit BESIDE the tiers, so the loop above never reaches
# them, and bindings/build_host_family.sh REFUSES to overwrite an existing
# output rather than silently replacing it. A leftover from an earlier leg
# would therefore fail this build instead of being reused.
for n in $HOST_NAMES; do rm -f "$(host_so "$n")"; done
# and the merged host file(s) and index, whichever layout ran last here
for f in $(python3 tools/merged_bindings.py plan --dir host --platform linux --byte-lm 1 | awk '{print $1}'); do
  rm -f "python/mojolearn/host/$f.so"
done
rm -f python/mojolearn/host/_mojolearn_merged.json

# ---------------------------------------------------------------- the cache
# THE BINDING CACHE (tools/bincache.py, 2026-09-22). ON only where a runner
# staged a URL map on this box (tools/release_linux_build.sh through
# tools/runpod_cpu_leg.sh --release-bincache) and MOJOLEARN_BINCACHE is not 0;
# everywhere else, the GPU legs included, every build below is the plain
# `pixi run bash bindings/<script>` it always was. Each build DECLARES its one
# output (several builds share this tree at once), a hit is placed only after
# the archive's key, fields and every file's sha256 verify, and the host
# bindings built for one set are served to the next set from a box-local hot
# directory. $DEST/bincache/ records every build's outcome and key, and every
# hit's origin commit; build-provenance.json carries it per binary.
BINCACHE_MAP=${MOJOLEARN_BINCACHE_MAP:-/root/.mojolearn_bincache/urls.tsv}
USE_BINCACHE=0
if [[ "${MOJOLEARN_BINCACHE:-}" != 0 && -f "$BINCACHE_MAP" ]]; then USE_BINCACHE=1; fi
say "binding cache: $([[ $USE_BINCACHE = 1 ]] && echo "ON ($BINCACHE_MAP)" || echo off)"
declared_output() {   # tier script [group] -> the .so it writes, repo-relative (merged: the group's file)
  local tier="$1" s="$2" group="${3:-}" name dir
  if [[ "$s" = merged_build.sh ]]; then
    # ONE merged file per build: several groups of one directory build at once
    # (each its own pool job, its own GitHub shard), so the shared index is NOT
    # a declared output: an archived index would hold only the groups that had
    # finished when it was taken. reindex_merged() writes it after the pool.
    dir=$(tier_dir "$tier")
    [[ "$tier" = host ]] && dir=python/mojolearn/host
    printf '%s/%s.so' "$dir" "$group"
    return
  fi
  if [[ "$s" = build_*_host.sh ]]; then
    name="${s#build_}"; name="${name%.sh}"
    printf 'python/mojolearn/host/_mojolearn_%s.so' "$name"; return
  fi
  if [[ "$s" = build.sh ]]; then name=_mojolearn; else name="${s#build_}"; name="_mojolearn_${name%.sh}"; fi
  case "$tier" in fast) dir=python/mojolearn ;; *) dir=python/mojolearn/$tier ;; esac
  printf '%s/%s.so' "$dir" "$name"
}
run_binding() {   # tier script[:group] env-prefix...: the build, through the cache when it is on
  local tier="$1" s="$2" outputs args="" group=""
  shift 2
  if [[ "$s" = merged_build.sh:* ]]; then group=${s#merged_build.sh:}; s=merged_build.sh; fi
  outputs=$(declared_output "$tier" "$s" "$group")
  case "$s" in
    # A fixed root path: the compiler embeds the root .mojo path in the image, so
    # a mktemp root made every leg's host bindings differ by 40 bytes (0.8.63).
    merged_build.sh) args="$([[ "$tier" = host ]] && echo host || echo gpu) --group $group --rootdir /tmp/mojolearn-merged-roots/$tier" ;;
  esac
  if [[ "$USE_BINCACHE" = 1 ]]; then
    # shellcheck disable=SC2086  # $args is one word or empty
    "$@" MOJOLEARN_BINCACHE_MAP="$BINCACHE_MAP" MOJOLEARN_BINCACHE_OUT="$DEST/bincache" \
      MOJOLEARN_BINCACHE_HOT_DIR="${MOJOLEARN_BINCACHE_HOT_DIR:-/root/.mojolearn_bincache/hot}" \
      MOJOLEARN_BINCACHE_SHELL=bash MOJOLEARN_BINCACHE_OUTPUTS="$outputs" \
      pixi run -e "$PIXI_ENV" python3 tools/bincache.py build "bindings/$s" $args
  else
    # shellcheck disable=SC2086
    "$@" pixi run -e "$PIXI_ENV" bash "bindings/$s" $args
  fi
}

# ---------------------------------------------------------------- builds
build_one() {
  local tier="$1" s="$2" job="$2" group=""
  # a merged pool job is "merged_build.sh:<stem>": one group of the directory
  if [[ "$s" = merged_build.sh:* ]]; then group=${s#merged_build.sh:}; s=merged_build.sh; fi
  local log="$DEST/build_logs/${tier}_${s%.sh}.log"
  [[ "$s" = merged_build.sh ]] && log="$DEST/build_logs/${tier}_merged_${group}.log"
  [[ "$s" = adapters ]] && log="$DEST/build_logs/adapters.log"
  local bound="$BINDING_TIMEOUT"
  [[ "$s" = merged_build.sh ]] && bound="$BINDING_TIMEOUT_MERGED"
  [[ "$s" = adapters ]] && bound="$ADAPTER_TIMEOUT"
  local rc=0
  { echo "start $(date -u +%FT%TZ)"; } > "$log"
  if [[ "$s" = adapters ]]; then
    # THE FRAMEWORK ADAPTERS: the GPU tiers' compiler workers and column (the
    # leg exports MOJOLEARN_TARGET_COLUMN), the identical define (build.sh).
    MOJOLEARN_COMPILE_JOBS=$GPU_COMPILE_JOBS MOJOLEARN_BUILD_PIXI_ENV="$PIXI_ENV" \
      with_binding_timeout "$bound" "$log" \
      bash packaging/adapters/build.sh "$ADAPTER_OUT" "$DEST/build_logs/adapters" "$ADAPTER_VENDOR" "$MOJOLEARN_GPU_ARCHS" \
      || rc=$?
  elif [[ "$s" = merged_build.sh ]]; then
    # What this compile is expected to need, so a box log says what it tried:
    # the planning peak of this group (tools/release_github_build.py
    # UNIT_PEAK_GIB, per group since the 0.8.59 split).
    local cj=$GPU_COMPILE_JOBS
    if [[ "$tier" = host ]]; then cj=2; fi
    say "merged $tier build of $group: MOJOLEARN_COMPILE_JOBS=$cj, bound ${bound}s"
    # ONE MERGED COMPILE PER GROUP, under its own larger bound. Same
    # environment as the per-binding builds of that set: GPU tiers keep the
    # vendor's GPU_COMPILE_JOBS (AMD: MOJOLEARN_AMD_COMPILE_JOBS, see the top), the host set
    # two workers, the CPU column and no accelerator target, exactly as the
    # host branch below.
    if [[ "$tier" = host ]]; then
      MOJOLEARN_NUMERIC_MODE=identical MOJOLEARN_SKIP_BUILD_GATE=1 MOJOLEARN_TARGET_COLUMN=cpu MOJOLEARN_COMPILE_JOBS=2 \
        MOJOLEARN_PACKAGE_BYTE_LM="$PACKAGE_BYTE_LM" MOJOLEARN_MERGED_KEY="$MERGED_KEY" \
        with_binding_timeout "$BINDING_TIMEOUT_MERGED" "$log" \
        run_binding host "$job" env -u MOJOLEARN_GPU_ARCHS -u MOJOLEARN_HOST_OUTDIR || rc=$?
    else
      MOJOLEARN_NUMERIC_MODE=$tier MOJOLEARN_SKIP_BUILD_GATE=1 MOJOLEARN_COMPILE_JOBS=$GPU_COMPILE_JOBS \
        MOJOLEARN_PACKAGE_BYTE_LM="$PACKAGE_BYTE_LM" MOJOLEARN_MERGED_KEY="$MERGED_KEY" \
        with_binding_timeout "$BINDING_TIMEOUT_MERGED" "$log" run_binding "$tier" "$job" env || rc=$?
    fi
  elif [[ "$s" = build_*_host.sh ]]; then
    # A HOST BUILD MUST NOT SEE AN ACCELERATOR TARGET. Every release leg
    # exports MOJOLEARN_GPU_ARCHS (gfx942, sm_89, sm_90a) and a host binding
    # has no device code, so bindings/build_host_family.sh refuses that
    # variable BY NAME on Linux. Its output directories (the family's own and
    # the shared MOJOLEARN_HOST_OUTDIR) are unset for the same reason the
    # byte LM build unsets its own, so the binary lands at
    # python/mojolearn/host/ where the staging move below looks for it.
    # It compiles the CPU column (COLUMN_CPU, the CPU training lane
    # 2026-09-13) and refuses any other MOJOLEARN_TARGET_COLUMN by name, while
    # tools/release061_remote_build.sh exports the leg's GPU column to every
    # build; the 0.8.5 H100 leg failed here with "MOJOLEARN_TARGET_COLUMN=
    # nvidia is refused", so the column is pinned to cpu for every host build.
    local fam="${s#build_}"; fam="${fam%_host.sh}"
    local FAM; FAM=$(printf '%s' "$fam" | tr 'a-z' 'A-Z')
    MOJOLEARN_NUMERIC_MODE=$tier MOJOLEARN_SKIP_BUILD_GATE=1 MOJOLEARN_TARGET_COLUMN=cpu MOJOLEARN_COMPILE_JOBS=2 \
      with_binding_timeout "$BINDING_TIMEOUT" "$log" \
      run_binding "$tier" "$s" env -u MOJOLEARN_GPU_ARCHS -u MOJOLEARN_HOST_OUTDIR -u "MOJOLEARN_${FAM}_HOST_OUTDIR" \
      || rc=$?
  else
    MOJOLEARN_NUMERIC_MODE=$tier MOJOLEARN_SKIP_BUILD_GATE=1 MOJOLEARN_COMPILE_JOBS=$GPU_COMPILE_JOBS \
      with_binding_timeout "$BINDING_TIMEOUT" "$log" run_binding "$tier" "$s" env || rc=$?
  fi
  if [[ "$rc" = 0 ]]; then
    echo "end $(date -u +%FT%TZ) OK" >> "$log"
    say "built $tier bindings/$s${group:+ $group}"
  else
    echo "end $(date -u +%FT%TZ) FAILED" >> "$log"
    if [[ "$rc" = 124 ]]; then
      say "FINDING: $tier bindings/$s${group:+ $group} TIMED OUT after ${bound}s (RELEASE_BINDING_TIMEOUT_SECONDS, merged: RELEASE_MERGED_TIMEOUT_SECONDS); log $log"
      return 1
    fi
    if [[ "$rc" = 125 ]]; then
      say "FINDING: $tier bindings/$s${group:+ $group} STALLED: $(grep -m1 '^STALLED: ' "$log" | cut -c10-200); log $log"
      return 1
    fi
    say "FINDING: $tier bindings/$s${group:+ $group} did not build; first error:"
    grep -m2 -E 'error:|constraint failed|REFUSED' "$log" | cut -c1-200 | sed 's/^/      /'
    return 1
  fi
}

# The pool: every (tier, script) pair is one background build; at most JOBS
# run at once. Each build has its own output directory (python/mojolearn or
# python/mojolearn/<tier>) and its own mktemp scratch, so the pairs are
# independent. The identical tier is queued first because it holds the most
# scripts; the tail of the schedule is then the shortest.
T0=$(date +%s)
BUILD_RC=0
ordered_tiers=""
for tier in $TIERS; do [[ "$tier" = identical ]] && ordered_tiers="identical"; done
for tier in $TIERS; do [[ "$tier" = identical ]] || ordered_tiers="$ordered_tiers $tier"; done
running=0
pool_jobs() {   # tier -> "tier:script" per build of that tier (merged: "tier:merged_build.sh:<group>")
  if [[ "$MERGED" = 1 ]]; then
    # ONE JOB PER MERGED GROUP (0.8.59): each group of bindings/merged_groups.json
    # is one compile, so the groups of a directory build side by side here and
    # as separate GitHub shards (tools/release_github_build.py plan); the host
    # groups ride the identical pass. Evaluated by that planner too, so it
    # reads the plan itself.
    local d
    for d in "$1" $([[ "$PACKAGE_BYTE_LM" = 1 && "$1" = identical ]] && echo host); do
      python3 tools/merged_bindings.py plan --dir "$d" --platform linux --byte-lm "$PACKAGE_BYTE_LM" \
        | awk -v d="$d" '{printf "%s:merged_build.sh:%s\n", d, $1}'
    done
  else
    for s in $(tier_scripts "$1"); do printf '%s:%s\n' "$1" "$s"; done
  fi
  if [[ "$ADAPTERS" = 1 && "$1" = identical ]]; then printf 'adapters:adapters\n'; fi
}
for tier in $ordered_tiers; do
  for job in $(pool_jobs "$tier"); do
    build_one "${job%%:*}" "${job#*:}" &
    running=$((running + 1))
    if (( running >= JOBS )); then
      wait -n || BUILD_RC=1
      running=$((running - 1))
    fi
  done
done
while (( running > 0 )); do
  wait -n || BUILD_RC=1
  running=$((running - 1))
done
say "builds finished in $(( $(date +%s) - T0 ))s (rc=$BUILD_RC, jobs=$JOBS, cpus=$BUILD_CPUS)"
# THE MERGED INDEX, WRITTEN ONCE FROM THE PLAN. Each group's build indexes its
# own file, but a cache hit places only the file (declared_output), so the
# index of every merged directory is rebuilt here from the plan's files that
# exist. A group that failed is left out and the layout check below names it.
reindex_merged() {   # dir-key outdir
  local stem _cls members
  rm -f "$2/_mojolearn_merged.json"
  while read -r stem _cls members; do
    [[ -f "$2/$stem.so" ]] || continue
    python3 tools/merged_bindings.py index --outdir "$2" --stem "$stem" --members "$members" > /dev/null || return 1
  done < <(python3 tools/merged_bindings.py plan --dir "$1" --platform linux --byte-lm "$PACKAGE_BYTE_LM")
}
if [[ "$MERGED" = 1 ]]; then
  for t in $TIERS; do reindex_merged "$t" "$(tier_dir "$t")" || BUILD_RC=1; done
  if [[ "$PACKAGE_BYTE_LM" = 1 ]]; then reindex_merged host python/mojolearn/host || BUILD_RC=1; fi
fi

# ---------------------------------------------------------------- read-back
# THE VENDOR COMES OUT OF THE BINARY. A bare ExtensionFileLoader import, no
# package, no GPU: `<prefix>_vendor()` is a folded constant and PyInit never
# opens a device. Every binary is asked; they must all agree.
# THE LAYOUT FIRST. Each tier directory (and host/) must serve exactly its
# bindings in ONE layout: per-binding files, or the merged files its index
# names, the index equal to the bindings/merged_groups.json plan, and no
# member's own file beside them (it would shadow the merged one). A failure is
# a FINDING and fails the leg; the rows below still record what each member
# answers so the evidence names the culprit.
for t in $TIERS; do
  d=$(tier_dir "$t")
  if [[ "$MERGED" = 1 ]]; then
    $ML check "$d" --names "$(tier_names "$t")" --plan "$t" --byte-lm "$PACKAGE_BYTE_LM" \
      || { say "FINDING: the $t merged set does not serve its bindings (above)"; BUILD_RC=1; }
  else
    # per-binding: recorded only; the rows below refuse a missing member as before
    $ML check "$d" --names "$(tier_names "$t")" || say "note: the $t per-binding set differs from its bindings (above)"
  fi
done
if [[ "$PACKAGE_BYTE_LM" = 1 ]]; then
  if [[ "$MERGED" = 1 ]]; then
    $ML check python/mojolearn/host --glob '_mojolearn_*_host.so' --names "$HOST_NAMES" --plan host --byte-lm 1 \
      || { say "FINDING: the merged host set does not serve its bindings (above)"; BUILD_RC=1; }
  else
    $ML check python/mojolearn/host --glob '_mojolearn_*_host.so' --names "$HOST_NAMES" \
      || say "note: the host per-binding set differs from its bindings (above)"
  fi
fi
# THE MERGED FILE ITSELF ANSWERS TOO: loaded by its own stem it names its
# members (merged_members()), which must equal its index row. One line per
# merged file in merged_readback.txt (readback.txt stays one row per member).
MERGED_READBACK="$DEST/merged_readback.txt"
: > "$MERGED_READBACK"
if [[ "$MERGED" = 1 ]]; then
  merged_dirs=""
  for t in $TIERS; do merged_dirs="$merged_dirs $t:$(tier_dir "$t")"; done
  [[ "$PACKAGE_BYTE_LM" = 1 ]] && merged_dirs="$merged_dirs host:python/mojolearn/host"
  for td in $merged_dirs; do
    t=${td%%:*}; d=${td#*:}
    [[ -f "$d/_mojolearn_merged.json" ]] || { echo "$t - NO-INDEX" >> "$MERGED_READBACK"; continue; }
    pixi run -e "$PIXI_ENV" python3 - "$d" "$t" >> "$MERGED_READBACK" 2>&1 <<'PY'
import importlib.machinery, importlib.util, json, os, sys
d, t = sys.argv[1], sys.argv[2]
for f, members in sorted(json.load(open(os.path.join(d, "_mojolearn_merged.json")))["files"].items()):
    stem = f[:-3]
    so = os.path.join(d, f)
    try:
        loader = importlib.machinery.ExtensionFileLoader(stem, so)
        m = importlib.util.module_from_spec(importlib.util.spec_from_loader(stem, loader, origin=so))
        loader.exec_module(m)
        got = str(m.merged_members()).split(",")
        print(t, stem, "OK" if got == members else "DIFFERS", len(members))
    except Exception as exc:  # recorded, then refused below
        print(t, stem, "LOAD-FAILED", type(exc).__name__)
PY
  done
  sed 's/^/    merged: /' "$MERGED_READBACK"
  if awk '$3!="OK"{bad=1} END{exit !bad}' "$MERGED_READBACK"; then
    say "FINDING: a merged file does not name the members its index lists (merged_readback.txt)"; BUILD_RC=1
  fi
fi

READBACK="$DEST/readback.txt"
: > "$READBACK"
for t in $TIERS; do
  d=$(tier_dir "$t")
  for n in $(tier_names "$t"); do
    so=$(member_so "$d" "$n")
    [ -f "$so" ] || { echo "$t $n MISSING" >> "$READBACK"; continue; }
    v=$(pixi run -e "$PIXI_ENV" python3 - "$so" "$n" "$REPO" <<'PY' 2>&1 | tail -1
import importlib.machinery, importlib.util, os, sys
# The bindings read their fixed module connections from `mojolearn._native_loaded_modules`, the
# import-time registry `import mojolearn` loads before any binding (bindings/native_loaded_module_door.mojo).
# This read-back imports ONE binary standalone, so it loads that registry the same way first; without
# it the host tokenizer member's transport_initialize refused on 2026-10-24 (import-time module connections).
_reg = "mojolearn._native_loaded_modules"
if _reg not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_reg, os.path.join(sys.argv[3], "python", "mojolearn", "_native_loaded_modules.py"))
    _mod = importlib.util.module_from_spec(_spec); sys.modules[_reg] = _mod; _spec.loader.exec_module(_mod)
so, name = sys.argv[1], sys.argv[2]
fn = "mojolearn_vendor" if name == "_mojolearn" else name[len("_mojolearn_"):] + "_vendor"
loader = importlib.machinery.ExtensionFileLoader(name, so)
spec = importlib.util.spec_from_loader(name, loader, origin=so)
m = importlib.util.module_from_spec(spec)
loader.exec_module(m)
f = getattr(m, fn, None)
if name == '_mojolearn_byte_lm':
    assert m.byte_lm_numeric_mode() == 1, 'Byte LM must be IDENTICAL'
    # Base profile plus this binary's arithmetic tags (an arm define such as MOJOLEARN_GEMM_FAST_LEAF512 adds
    # `-gemm-leaf512`); the runtime admits exactly that (packaging/byte_lm_profile.py).
    _ps = importlib.util.spec_from_file_location("_byte_lm_profile", os.path.join(sys.argv[3], "packaging", "byte_lm_profile.py"))
    _pm = importlib.util.module_from_spec(_ps); _ps.loader.exec_module(_pm)
    _pm.check(m.byte_lm_profile())
print("NO-READBACK" if f is None else str(f()))
PY
)
    echo "$t $n $v" >> "$READBACK"
  done
done
# Every host binding is asked the same question by the same mechanism, and
# each must answer 'cpu'. A GPU vendor here would mean the CPU-only build
# picked up an accelerator target, which is the one way such a binary could
# be wrong in a way that still loads. The read-back trio is the manifest's
# (`<prefix>_numeric_mode` 1, `<prefix>_vendor` cpu, `<prefix>_column` cpu);
# the column is the build-time witness that the binding compiled as the
# kernel matrix's CPU column and never as the leg's GPU column.
if [[ "$PACKAGE_BYTE_LM" = 1 ]]; then
  for n in $HOST_NAMES; do
    so=$(member_so python/mojolearn/host "$n")
    if [[ -f "$so" ]]; then
      hv=$(pixi run -e "$PIXI_ENV" python3 - "$so" "$n" "$REPO" <<'PY' 2>&1 | tail -1
import importlib.machinery, importlib.util, os, sys
# The bindings read their fixed module connections from `mojolearn._native_loaded_modules`, the
# import-time registry `import mojolearn` loads before any binding (bindings/native_loaded_module_door.mojo).
# This read-back imports ONE binary standalone, so it loads that registry the same way first; without
# it the host tokenizer member's transport_initialize refused on 2026-10-24 (import-time module connections).
_reg = "mojolearn._native_loaded_modules"
if _reg not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_reg, os.path.join(sys.argv[3], "python", "mojolearn", "_native_loaded_modules.py"))
    _mod = importlib.util.module_from_spec(_spec); sys.modules[_reg] = _mod; _spec.loader.exec_module(_mod)
so, name = sys.argv[1], sys.argv[2]
prefix = name[len("_mojolearn_"):]
loader = importlib.machinery.ExtensionFileLoader(name, so)
spec = importlib.util.spec_from_loader(name, loader, origin=so)
m = importlib.util.module_from_spec(spec)
loader.exec_module(m)
assert getattr(m, prefix + "_numeric_mode")() == 1, name + ' must be IDENTICAL'
assert str(getattr(m, prefix + "_column")()) == 'cpu', name + ' must compile as the CPU column'
print(str(getattr(m, prefix + "_vendor")()))
PY
)
      echo "host $n $hv" >> "$READBACK"
    else
      echo "host $n MISSING" >> "$READBACK"
    fi
  done
fi
say "vendor read-back per binary:"
sed 's/^/    /' "$READBACK"

# ------------------------------------------------- ARCHITECTURE READ-BACK
# WHICH GPU ARCHITECTURES ARE ACTUALLY IN THESE BINARIES.
#
# The vendor read-back above proves a binary was compiled FOR NVIDIA. It says
# nothing about WHICH NVIDIA, and on 2026-08-30 that gap shipped: a set built
# on an H100 carried `sm_90a` and nothing else, installed cleanly on an A40,
# and then failed 27 of 29 lanes with CUDA_ERROR_NO_BINARY_FOR_GPU. Nothing
# in this script noticed, because every check it had was green.
#
# The architectures are read straight out of the binary with `strings`, which
# needs no CUDA or ROCm tool and works for both vendors. An EMPTY answer is
# the loudest result of the three: it means the binary has no device code at
# all, which is exactly what `--target-accelerator` does on Metal (measured
# 2026-08-21) and what MOJOLEARN_GPU_ARCHS might therefore do here.
ARCHBACK="$DEST/arch_readback.txt"
: > "$ARCHBACK"
arch_of_raw() {
  { strings -a "$1" 2>/dev/null || tr -c '[:print:]' '\n' < "$1"; } \
    | grep -oE '\b(sm_[0-9]+[a-z]*|compute_[0-9]+[a-z]*|gfx[0-9a-f]+)\b' \
    | sort -u | tr '\n' ',' | sed 's/,$//'
}
# A merged file serves every member of its directory, so its architectures are
# read once and recorded on every member's row (each member's device code is
# in that file). An own file is read as before.
declare -A ARCH_CACHE=()
arch_of() {
  if [[ -z "${ARCH_CACHE[$1]+x}" ]]; then ARCH_CACHE[$1]=$(arch_of_raw "$1"); fi
  printf '%s' "${ARCH_CACHE[$1]}"
}
for t in $TIERS; do
  d=$(tier_dir "$t")
  for n in $(tier_names "$t"); do
    so=$(member_so "$d" "$n")
    [ -f "$so" ] || { echo "$t $n MISSING" >> "$ARCHBACK"; continue; }
    a=$(arch_of "$so")
    if [[ -z "$a" ]]; then
      a=$(python3 "$REPO/packaging/linux/device_glue.py" classify "$t" "$n" "$so")
    fi
    echo "$t $n $a" >> "$ARCHBACK"
  done
done
# NONE IS THE CORRECT ANSWER FOR A HOST BINDING, and the only one. Every
# check below reads $3, and an empty architecture is refused there by design
# because for a GPU binary it means the device code was suppressed. A host
# binary has no device code to suppress, so it is recorded with a value that
# says so in words and is excluded from the architecture agreement checks by
# name rather than by being allowed to look like a GPU set.
if [[ "$PACKAGE_BYTE_LM" = 1 ]]; then
  for n in $HOST_NAMES; do
    so=$(member_so python/mojolearn/host "$n")
    if [[ -f "$so" ]]; then
      ha=$(arch_of "$so")
      if [[ -n "$ha" ]]; then
        say "REFUSING: the host binding $n names GPU architectures ($ha)."
        say "  It is built with no accelerator target, so device code in it means"
        say "  MOJOLEARN_GPU_ARCHS reached a build that must never see it."
        exit 4
      fi
      echo "host $n NONE-BY-DESIGN" >> "$ARCHBACK"
    else
      echo "host $n MISSING" >> "$ARCHBACK"
    fi
  done
fi
python3 "$REPO/packaging/linux/device_glue.py" validate "$ARCHBACK" || exit 4
say "GPU architectures embedded, per binary:"
awk '{print $3}' "$ARCHBACK" | sort | uniq -c | sort -rn | sed 's/^/    /'
ARCH_SET=$(awk '$1!="host" && $3!="MISSING" && $3!="NONE-DELEGATED"{print $3}' "$ARCHBACK" | sort -u | tr '\n' ' ')
if awk '$3=="NONE"{found=1} END{exit !found}' "$ARCHBACK"; then
  say "REFUSING: at least one binary names NO GPU architecture, so it carries"
  say "  no device code. If MOJOLEARN_GPU_ARCHS is set, this is the Metal"
  say "  behaviour reproducing on this vendor: passing --target-accelerator"
  say "  suppressed ahead-of-time compilation. Unset it and rebuild."
  awk '$3=="NONE"{print "    " $1 " " $2}' "$ARCHBACK" | head -5
  exit 4
fi
say "architecture set: $ARCH_SET"


# ONE ARCHITECTURE PER SET, AND TYPED MUST EQUAL BUILT. Two findings of
# 2026-08-30 meet here. (1) `--target-accelerator` takes EXACTLY ONE
# architecture -- the comma list parses and the compiler rejects it -- so a
# set is one architecture by construction and a mixed read-back means some
# builds and not others received the flag. (2) That mix actually happened:
# only bindings/build.sh read MOJOLEARN_GPU_ARCHS until 2026-08-30, so an
# sm_80-asking leg on an A40 got twenty-seven sm_86 binaries from the nine
# scripts that never saw the flag. The read-back, not the flag, names the
# set's directory.
N_ARCH=$(awk '$1!="host" && $3!="MISSING" && $3!="NONE-DELEGATED"{print $3}' "$ARCHBACK" | sort -u | wc -l | tr -d ' ')
if [ "$N_ARCH" != 1 ]; then
  say "REFUSING: the binaries do not agree on ONE architecture: $ARCH_SET"
  say "  A set is one architecture. A mixed read-back means some builds"
  say "  received --target-accelerator and others did not; per-binary:"
  awk '{print "    " $1 " " $2 " " $3}' "$ARCHBACK" | head -8
  exit 5
fi
ARCH=$(awk '$1!="host" && $3!="MISSING" && $3!="NONE-DELEGATED"{print $3}' "$ARCHBACK" | sort -u)
case "$ARCH" in
  *,*)
    say "REFUSING: a single binary names several architectures ($ARCH);"
    say "  no measured build has ever produced that, so this read-back is"
    say "  telling us something new. Read arch_readback.txt before trusting it."
    exit 5 ;;
esac
if [ -n "${MOJOLEARN_GPU_ARCHS:-}" ] && [ "$ARCH" != "$MOJOLEARN_GPU_ARCHS" ]; then
  say "REFUSING: MOJOLEARN_GPU_ARCHS=$MOJOLEARN_GPU_ARCHS was asked for but"
  say "  every binary carries $ARCH. A set must never ship under an"
  say "  architecture it was not verified to carry."
  exit 5
fi
say "architecture: $ARCH (requested: ${MOJOLEARN_GPU_ARCHS:-the box GPU itself})"
# THE HOST ROW IS EXCLUDED HERE TOO, and for the same reason as the
# architecture checks above: it answers 'cpu', which is not a GPU API, so a
# set carrying it would read as two vendors and be refused as a mixed build.
# Every check that reduces a read-back file to one value must skip $1=="host";
# the ones that merely PRINT the file (the per-binary summaries) must not, or
# the evidence stops showing the binary it is evidence for.
VENDORS=$(awk '$1!="host" && $3!="MISSING"{print $3}' "$READBACK" | sort -u | tr '\n' ' ')
VENDOR=$(echo "$VENDORS" | awk '{print $1}')
case "$VENDORS" in
  "cuda "|"hip "|"metal ") ;;
  *)
    say "REFUSING: the built binaries do not agree on ONE vendor: '$VENDORS'"
    say "  (a binary that answers 'none' had no accelerator target; one that"
    say "   answers NO-READBACK predates checks/vendor.mojo; anything that"
    say "   looks like a Python traceback is a load failure, read it above)"
    exit 3 ;;
esac
say "vendor: $VENDOR"
if [[ "$CUDA_CODE_FORMAT" = ptx && ( "$VENDOR" != cuda || "$ARCH" != sm_80 ) ]]; then
  say "REFUSING: the PTX set requires read-back cuda/sm_80"; exit 5
fi

# ---------------------------------------------------------------- move
# THE ARCHITECTURE IS A DIRECTORY LEVEL, named by the read-back and never
# typed: sets/<vendor>/<arch>/{,identical}. The selector and
# pack_wheel.py mirror this layout (docs/LINUX_WHEEL.md).
SET="$DEST/sets/$VENDOR/$ARCH"
rm -rf "$DEST/sets/$VENDOR"; mkdir -p "$SET/identical"
# Merged: every merged file the index names AND the index move together (the
# loader needs the index to find the members); per-binding: one file each.
move_dir() {   # src dst names...: move what src ships for these bindings
  local src="$1" dst="$2"; shift 2
  if [[ -f "$src/_mojolearn_merged.json" ]]; then
    local f
    for f in $(python3 -c 'import json,sys; print(" ".join(sorted(json.load(open(sys.argv[1]))["files"])))' "$src/_mojolearn_merged.json"); do
      [ -f "$src/$f" ] && mv "$src/$f" "$dst/$f"
    done
    mv "$src/_mojolearn_merged.json" "$dst/_mojolearn_merged.json"
  else
    local n
    for n in "$@"; do [ -f "$src/$n.so" ] && mv "$src/$n.so" "$dst/$n.so"; done
  fi
  return 0
}
for t in $TIERS; do
  case "$t" in fast) dst="$SET" ;; *) dst="$SET/$t" ;; esac
  # shellcheck disable=SC2046
  move_dir "$(tier_dir "$t")" "$dst" $(tier_names "$t")
done
# host/ sits beside the tiers, not inside one, mirroring where the runtime
# looks for them in an installed package.
if [[ "$PACKAGE_BYTE_LM" = 1 ]]; then
  mkdir -p "$SET/host"
  # shellcheck disable=SC2086
  move_dir python/mojolearn/host "$SET/host" $HOST_NAMES
fi
# The framework adapters sit beside the tiers too, one level down like a tier.
ADAPTER_SO=""
if [[ "$ADAPTERS" = 1 ]]; then
  if [[ -f "$ADAPTER_OUT/adapters-build.json" ]]; then
    mv "$ADAPTER_OUT" "$SET/_adapters"
    ADAPTER_SO="$SET/_adapters/libmojolearn_adapter.so"
  else
    say "FINDING: the framework adapters were not built (build_logs/adapters.log)"; BUILD_RC=1
  fi
fi
cp "$MERGED_READBACK" "$SET/merged_readback.txt"
cp "$READBACK" "$SET/readback.txt"
cp "$ARCHBACK" "$SET/arch_readback.txt"

# ------------------------------------------- IDENTICAL PTX, ROUNDING PINNED
# The CUDA sets ship PTX only and the driver JIT compiles it with fmad on, so
# a plain `mul.f32` feeding a plain `add.f32` may become one FFMA on the
# user's box. packaging/linux/ptx_contract.py gives every plain float
# mul/add/sub in the IDENTICAL set its `.rn` spelling, in place and
# length-preserving, which ptxas never contracts; the wheel audit
# (packaging/portable_math/wheel.py) refuses a set that still carries one.
# HERE, before the manifest hashes the set, so every recorded sha256 (the
# manifest, LINUX_PAYLOAD.json, release_reuse) is of the shipped bytes.
if [[ "$VENDOR" = cuda ]] && ls "$SET"/identical/*.so > /dev/null 2>&1; then
  python3 "$REPO/packaging/linux/ptx_contract.py" patch "$SET"/identical/*.so $ADAPTER_SO > "$DEST/ptx_rn.jsonl" \
    || { say "REFUSING: the IDENTICAL PTX .rn pass failed (read $DEST/ptx_rn.jsonl)"; exit 5; }
  if ! python3 "$REPO/packaging/linux/ptx_contract.py" audit "$SET"/identical/*.so $ADAPTER_SO > "$DEST/ptx_audit.jsonl"; then
    # Two refusals, each printed with its rows (2026-11-20: an approximate-instruction refusal printed the
    # rounding-modifier sentence and no row, because only plain_float_ops was read).
    say "REFUSING: IDENTICAL PTX carries a float op without a rounding modifier, or an approximate instruction outside APPROX_ALLOW (packaging/linux/ptx_contract.py):"
    grep -v '"plain_float_ops": 0' "$DEST/ptx_audit.jsonl" | head -5 | cut -c1-240 | sed 's/^/    plain: /' || true
    grep -v '"approx_refused": \[\]' "$DEST/ptx_audit.jsonl" | head -5 \
      | python3 -c 'import json,sys; [print("    approx:", json.loads(l)["file"].rsplit("/",1)[-1], json.loads(l)["approx_refused"][:5]) for l in sys.stdin]' || true
    exit 5
  fi
  say "IDENTICAL PTX: $(python3 -c 'import json,sys; print(sum(json.loads(l)["rewritten"] for l in open(sys.argv[1])))' "$DEST/ptx_rn.jsonl") float ops given .rn"

  # ----------------------------------- IDENTICAL MACHINE CODE, NO DRIVER JIT
  # The .rn PTX above is still compiled by the USER's driver (the Mojo runtime
  # hands the embedded bytes to cuModuleLoadDataEx). packaging/linux/cubin_contract.py
  # compiles every module HERE with a pinned ptxas, contraction off, and
  # writes a compressed fatbin over the PTX in place (or, for a tiny
  # module whose fatbin is longer than its PTX, into freed padding with its
  # RIP-relative lea references repointed; objdump cross-checks each); the
  # driver then only loads it.
  # THE TOOLKIT IS 12.5, ON PURPOSE: the oldest ptxas that accepts our PTX
  # (sm_90a is PTX ISA 8.5). A CUDA 13 cubin (ELF ABI 8) and a zstd fatbin load
  # only on a 580+ driver; 12.5 cubins with LZ4 compression load on the same
  # drivers the PTX wheel does (measured on driver 570, 2026-09-26), so the driver floor does not rise.
  # ptxas and fatbinary come from NVIDIA's cuda_nvcc redist archive, pinned by
  # sha256 (the pip wheel nvidia-cuda-nvcc-cu12 carries no fatbinary).
  if [[ "$CUDA_CODE_FORMAT" = native ]]; then
  CUDA_TOOLS_VERSION=12.5.82
  CUDA_TOOLS_SHA256=ded05fe3c8d075c6c1bf892005d3c50bde3eceaa049b879fcdff6158e068e3be
  CUDA_TOOLS_URL="https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-$CUDA_TOOLS_VERSION-archive.tar.xz"
  CUDA_TOOLS="${MOJOLEARN_CUDA_TOOLS_DIR:-$DEST/cuda-tools-$CUDA_TOOLS_VERSION}"
  if [[ ! -x "$CUDA_TOOLS/bin/ptxas" || ! -x "$CUDA_TOOLS/bin/fatbinary" ]]; then
    mkdir -p "$CUDA_TOOLS"
    curl -fsSL --retry 3 -o "$CUDA_TOOLS/nvcc.tar.xz" "$CUDA_TOOLS_URL" \
      || { say "REFUSING: could not download the pinned CUDA tools ($CUDA_TOOLS_URL)"; exit 5; }
    echo "$CUDA_TOOLS_SHA256  $CUDA_TOOLS/nvcc.tar.xz" | sha256sum -c --quiet \
      || { say "REFUSING: $CUDA_TOOLS_URL does not have the pinned sha256"; exit 5; }
    tar -xJf "$CUDA_TOOLS/nvcc.tar.xz" -C "$CUDA_TOOLS" --strip-components=1 --wildcards '*/bin/ptxas' '*/bin/fatbinary' \
      || { say "REFUSING: the CUDA tools archive has no bin/ptxas + bin/fatbinary"; exit 5; }
    rm -f "$CUDA_TOOLS/nvcc.tar.xz"
  fi
  PTXAS="$CUDA_TOOLS/bin/ptxas"; FATBINARY="$CUDA_TOOLS/bin/fatbinary"
  if ! "$PTXAS" --version 2>/dev/null | grep -q "V$CUDA_TOOLS_VERSION"; then
    say "REFUSING: $PTXAS is not ptxas V$CUDA_TOOLS_VERSION"; exit 5
  fi
  if ! python3 "$REPO/packaging/linux/cubin_contract.py" patch --arch "$ARCH" --ptxas "$PTXAS" --fatbinary "$FATBINARY" \
      --diagnostics-dir "$DEST/cubin-failures" \
      "$SET"/identical/*.so $ADAPTER_SO > "$DEST/cubin.jsonl"; then
    say "REFUSING: an IDENTICAL module could not be given its fatbin (\"unplaced\" in $DEST/cubin.jsonl)"
    exit 5
  fi
  if ! python3 "$REPO/packaging/linux/cubin_contract.py" audit --arch "$ARCH" "$SET"/identical/*.so $ADAPTER_SO > "$DEST/cubin_audit.jsonl"; then
    say "REFUSING: IDENTICAL CUDA binaries the driver would still JIT:"
    grep '"errors": \[".' "$DEST/cubin_audit.jsonl" | head -5 | cut -c1-240 | sed 's/^/    /'
    exit 5
  fi
  say "IDENTICAL machine code: $(python3 -c 'import json,sys; r=[json.loads(l) for l in open(sys.argv[1])][1:]; print(sum(x["in_place"] for x in r), "modules fatbin in place,", sum(x["moved"] for x in r), "moved (lea repointed), ptxas --fmad=false")' "$DEST/cubin.jsonl")"
  fi # native cubin conversion; the PTX set retains the rounding-pinned PTX
fi

# ------------------------------------------- AMD IDENTICAL, NO APPROXIMATE OPS
# packaging/linux/hip_contract.py: no V_SQRT/V_RSQ/V_EXP/V_LOG/V_SIN/V_COS or bare
# V_RCP_F32 in an IDENTICAL kernel (their results are AMD's own); the PTX half is
# ptx_contract.py's audit above. Every code object disassembled, all cores.
if [[ "$VENDOR" = hip ]] && ls "$SET"/identical/*.so > /dev/null 2>&1; then
  if ! python3 "$REPO/packaging/linux/hip_contract.py" audit --mcpu "$ARCH" "$SET"/identical/*.so > "$DEST/hip_audit.jsonl"; then
    say "REFUSING: IDENTICAL AMD kernels carry an approximate instruction (read $DEST/hip_audit.jsonl):"
    grep -v '"refused": \[\]' "$DEST/hip_audit.jsonl" | head -5 | cut -c1-240 | sed 's/^/    /'
    exit 5
  fi
  say "IDENTICAL AMD machine code: no approximate instruction"
fi

# ------------------------------------------------- CPU ISA BASELINE
# RUNS AFTER THE MOVE, not before it. Placed before it, this block named
# $SET sixty lines before that variable was assigned, and `set -u` ended
# the leg one line after a clean read-back with
#     build_sets.sh: line 180: SET: unbound variable
# on the first AMD rebuild for 0.3.1. A gate's first real run is exactly
# where that class of mistake surfaces, which is an argument for running
# it rather than reading it.
# THE HOST CPU IS A TARGET TOO, and until 2026-08-30 nothing here checked it.
# `mojo build` defaults --target-cpu to the chip that ran the compiler, so the
# 0.3.0 Linux wheel shipped with AVX-512 in its host code and died with SIGILL
# on the first box whose CPU lacked it, an AMD EPYC 7773X. Every one of the
# thirty binaries carried it, unguarded: our extensions contain no `cpuid` at
# all. macOS had pinned a CPU and gated the result since 0.1.0; Linux had
# neither. The build scripts now pin x86-64-v3 and this refuses the set if
# anything above that baseline survives.
if command -v objdump >/dev/null 2>&1; then
  if ! pixi run -e "$PIXI_ENV" python3 "$REPO/packaging/linux/isa_baseline_linux.py" \
        "$SET" --json "$DEST/isa_baseline.json" > "$DEST/isa_baseline.txt" 2>&1; then
    say "REFUSING: this set is above the x86-64-v3 CPU baseline."
    grep -E "^  FAIL|first at|REFUSING|binaries," "$DEST/isa_baseline.txt" | head -12 | sed 's/^/    /'
    exit 5
  fi
  say "CPU ISA baseline: clean at x86-64-v3 ($(grep -c '^  ok' "$DEST/isa_baseline.txt") binaries)"
else
  say "FINDING: no objdump on this box, the CPU ISA baseline was NOT checked."
  echo "objdump absent; baseline NOT checked" > "$DEST/isa_baseline.txt"
fi


# ---------------------------------------------------------------- stage
# PATCHELF, FOUR WAYS, BECAUSE ONE WAY LOST A WHOLE AMD LEASE.
#
# 2026-08-30: the first end-to-end AMD leg built all thirty extensions in
# 174 s, read `hip` back from every one of them, and then died here, because
# this block had exactly one strategy and the DigitalOcean gpu-mi325x1 image
# does not ship `ensurepip`:
#
#   The virtual environment was not created successfully because ensurepip
#   is not available. On Debian/Ubuntu systems, you need to install the
#   python3-venv package
#
# Thirty good binaries were thrown away for a missing apt package. The
# routes below are tried in order and every outcome is recorded, so a
# failure names what was attempted rather than just what was missing.
TOOLS="$DEST/tools-venv"
PELOG="$DEST/build_logs/tools_venv.log"
: > "$PELOG"
PATCHELF=""

# 1. Already on the box. Costs nothing to ask first.
if command -v patchelf > /dev/null 2>&1; then
  PATCHELF="$(command -v patchelf)"
  echo "route 1: patchelf already on PATH at $PATCHELF" >> "$PELOG"
fi

# 2. The pixi environment's own interpreter. It HAS pip and needs no
#    ensurepip, which is exactly what the image was missing.
if [ -z "$PATCHELF" ]; then
  echo "route 2: pip install patchelf into the pixi env ($PIXI_ENV)" >> "$PELOG"
  if pixi run -e "$PIXI_ENV" python3 -m pip install -q patchelf >> "$PELOG" 2>&1; then
    CAND="$(pixi run -e "$PIXI_ENV" python3 -c \
      'import shutil,sys; print(shutil.which("patchelf") or "")' 2>> "$PELOG" | tail -1)"
    [ -n "$CAND" ] && [ -x "$CAND" ] && PATCHELF="$CAND"
    if [ -z "$PATCHELF" ]; then
      CAND="$(pixi run -e "$PIXI_ENV" python3 -c \
        'import os,sys; print(os.path.join(sys.prefix,"bin","patchelf"))' 2>> "$PELOG" | tail -1)"
      [ -x "$CAND" ] && PATCHELF="$CAND"
    fi
  fi
  [ -n "$PATCHELF" ] && echo "route 2 gave $PATCHELF" >> "$PELOG"
fi

# 3. A throwaway venv, the original route. Works wherever ensurepip exists.
if [ -z "$PATCHELF" ]; then
  echo "route 3: throwaway venv at $TOOLS" >> "$PELOG"
  if python3 -m venv "$TOOLS" >> "$PELOG" 2>&1 \
     && "$TOOLS/bin/pip" install -q patchelf >> "$PELOG" 2>&1; then
    [ -x "$TOOLS/bin/patchelf" ] && PATCHELF="$TOOLS/bin/patchelf"
  fi
  [ -n "$PATCHELF" ] && echo "route 3 gave $PATCHELF" >> "$PELOG"
fi

# 4. The distribution's own package. Last because it is the least pinned,
#    and it is the one that would have saved the 2026-08-30 lease.
if [ -z "$PATCHELF" ] && command -v apt-get > /dev/null 2>&1; then
  echo "route 4: apt-get install patchelf" >> "$PELOG"
  ( apt-get update -qq && apt-get install -y -qq patchelf ) >> "$PELOG" 2>&1
  command -v patchelf > /dev/null 2>&1 && PATCHELF="$(command -v patchelf)"
  [ -n "$PATCHELF" ] && echo "route 4 gave $PATCHELF" >> "$PELOG"
fi

if [ -z "$PATCHELF" ]; then
  say "NO PATCHELF. All four routes failed; the thirty binaries ARE built"
  say "  and readback.txt is valid, but nothing is staged. Routes tried:"
  say "  1 PATH, 2 pixi env pip, 3 throwaway venv, 4 apt-get."
  say "  Full transcript: build_logs/$(basename "$PELOG")"
  exit 4
fi
say "patchelf: $PATCHELF"
ENV_LIB="$(pixi run -e "$PIXI_ENV" python3 -c 'import sys,os; print(os.path.join(sys.prefix,"lib"))' | tail -1)"
say "pixi env lib: $ENV_LIB"
pixi run -e pkg python packaging/linux/stage_libs.py --set "$SET" --env-lib "$ENV_LIB" --codec-lib "$REPO/.pixi/envs/pkg/lib" \
  --manifest "$SET/manifest.json" --patchelf "$PATCHELF" \
  2>&1 | tee "$DEST/build_logs/stage.log"
STAGE_RC=${PIPESTATUS[0]}
if [[ "$STAGE_RC" = 0 && "$PACKAGE_BYTE_LM" = 1 ]] && $ML members "$SET/identical" | grep -qx _mojolearn_byte_lm; then
  python3 - "$SET/manifest.json" <<'PYBYTE'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
record = json.loads(path.read_text())
record.setdefault('optional_native', {})['_mojolearn_byte_lm'] = dict(
    included=True, supported_modes=['identical'], unsupported_modes=['fast'],
    profile='mojolearn.byte-lm.b2-l32-d32-h4-kv2-ff64-v256-blocks2.fp32.v1')
path.write_text(json.dumps(record, indent=2) + '\n')
PYBYTE
  [[ $? = 0 ]] || STAGE_RC=1
fi
# THE ADAPTERS' SHIPPED DIGESTS, after stage_libs rewrote their RUNPATHs (and,
# on CUDA, the PTX/machine-code passes above rewrote the library): the bytes
# the wheel carries are the bytes adapters.json names.
if [[ "$STAGE_RC" = 0 && -d "$SET/_adapters" ]]; then
  python3 "$REPO/packaging/adapters/manifest.py" finalize "$SET/_adapters" \
    || { say "FINDING: the framework adapters' manifest could not be finalized"; STAGE_RC=1; }
fi

# ---------------------------------------------------------------- sizes
# Audit FINAL bytes after stage_libs has patched ELF RUNPATHs. No format report
# constitutes IDENTICAL qualification; existing native wheel gates remain strict.
if [[ "$CUDA_CODE_FORMAT" = ptx ]]; then
  MOJO_VERSION=$(pixi run -e "$PIXI_ENV" mojo --version) || exit 5
  python3 "$REPO/packaging/linux/ptx_baseline.py" audit "$SET" --repo "$REPO" \
    --mojo-version "$MOJO_VERSION" --output "$SET/PTX_BASELINE.json" || exit 5
  say "PTX set: manifest written; identity is its reference-table column (docs/NVIDIA_PTX_IDENTITY.md)"
fi

( cd "$DEST/sets" && tar czf "$VENDOR.tar.gz" "$VENDOR" )
{
  echo "vendor=$VENDOR"
  echo "arch=$ARCH"
  echo "gpu_archs_requested=${MOJOLEARN_GPU_ARCHS:-}"
  echo "build_rc=$BUILD_RC stage_rc=$STAGE_RC"
  echo "build_seconds=$(( $(date +%s) - T0 ))"
  for t in $TIERS; do
    case "$t" in fast) d="$SET" ;; *) d="$SET/$t" ;; esac
    echo "set_${t}_count=$(ls "$d"/_mojolearn*.so 2>/dev/null | wc -l | tr -d ' ')"
    echo "set_${t}_members=$($ML members "$d" 2>/dev/null | grep -c .)"
    echo "set_${t}_bytes=$(cat "$d"/_mojolearn*.so 2>/dev/null | wc -c | tr -d ' ')"
  done
  if [[ -d "$SET/host" ]]; then
    echo "set_host_count=$(ls "$SET"/host/_mojolearn*.so 2>/dev/null | wc -l | tr -d ' ')"
    echo "set_host_members=$($ML members "$SET/host" 2>/dev/null | grep -c .)"
    echo "set_host_bytes=$(cat "$SET"/host/_mojolearn*.so 2>/dev/null | wc -c | tr -d ' ')"
  fi
  echo "binding_layout=$([[ "$MERGED" = 1 ]] && echo merged || echo per-binding)"
  echo "adapters_bytes=$(cat "$SET"/_adapters/*.so "$SET"/_adapters/*.mojoc 2>/dev/null | wc -c | tr -d ' ')"
  echo "runtime_libs_bytes=$(cat "$SET"/.libs/* 2>/dev/null | wc -c | tr -d ' ')"
  echo "runtime_libs=$(ls "$SET"/.libs 2>/dev/null | tr '\n' ' ')"
  echo "driver_libs_not_staged=$(python3 -c 'import json,sys; print(" ".join(json.load(open(sys.argv[1]))["driver_libs_not_staged"]))' "$SET/manifest.json" 2>/dev/null)"
  echo "set_tar_gz_bytes=$(wc -c < "$DEST/sets/$VENDOR.tar.gz" | tr -d ' ')"
} | tee "$DEST/SIZES.txt"
[ "$BUILD_RC" = 0 ] && [ "$STAGE_RC" = 0 ]
