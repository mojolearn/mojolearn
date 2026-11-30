#!/bin/sh
# Build the macOS arm64 wheel: ten extensions per numeric tier, staged MAX
# runtime, re-signed, packed.
#
# WHY STAGING IS NOT OPTIONAL. `otool -L` on the freshly built extension shows
#
#     @rpath/libKGENCompilerRTShared.dylib
#     @rpath/libAsyncRTMojoBindings.dylib
#
# Those live in the pixi environment. A wheel that ships without them imports
# fine on THIS machine, where the rpath still resolves, and fails on every
# other with a dyld error naming a path the user has never heard of. That is
# the worst kind of packaging bug: invisible to the person who built it.
#
# So they are copied next to the extension, the rpath is repointed at
# @loader_path/.dylibs, and the result is re-signed -- macOS invalidates the
# signature the moment install_name_tool rewrites a load command, and an
# unsigned dylib is killed on load on Apple silicon rather than merely warned
# about.
set -eu

BUILD_ONLY=0
if [ "${1:-}" = --build-only ]; then
    BUILD_ONLY=1
    shift
fi
[ "$#" -eq 0 ] || { echo "usage: $0 [--build-only]" >&2; exit 2; }

here=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
cd "$here"

ENV_LIB="$here/.pixi/envs/default/lib"
PKG="$here/python/mojolearn"
DYLIBS="$PKG/.dylibs"
STAMP=$(mktemp "${TMPDIR:-/tmp}/mojolearn-release-stamp.XXXXXX")
# The identity payload copied into $PKG below (tools/generated_wheel_members.py
# lists the Python ones) exists only to be packed: remove it on every exit, so
# a build never leaves generated members in the source checkout for a later
# source/wheel check to mistake for package source.
remove_generated_members() {
    rm -f "$PKG/_identity_trace_diff.py" "$PKG/_identity_break.py" "$PKG"/_identity_lane_*.py
    rm -rf "$PKG/identity_columns"
}
trap 'rm -f "$STAMP"; remove_generated_members' EXIT INT TERM

# Refreshed every build. These are COPIES of the repository root's files, and
# a stale copy in a published wheel is a wrong LICENSE or a wrong README on
# PyPI. python/.gitignore keeps them out of the checkout.
cp "$here/LICENSE" "$here/NOTICE" "$here/README.md" "$here/python/"
# CITATION.cff goes INSIDE the package, not beside pyproject.toml: it is
# shipped as package data so `pip install` carries the machine-readable
# citation. Attribution that lives only in the git repository does not
# travel with the artifact, and the third way people acquire this library
# is neither a clone nor a pip install but a copied file.
cp "$here/CITATION.cff" "$here/python/mojolearn/"

# EVERY EXTENSION IN THE WHEEL IS BUILT HERE. `pyproject.toml`'s
# package-data globs `*.so`, so an extension that is NOT built here is not
# absent from the wheel -- it is shipped STALE, whatever happens to be sitting
# in the working tree from an earlier build. That is how `_mojolearn.so` came
# to ship an artifact predating `eval_x`/`eval_y`, where every `fit` raised
# "takes 6 positional arguments but 8 were given", and how
# `_mojolearn_estimators.so` shipped as a ZERO-KERNEL artifact on 2026-08-22
# while this file said "every extension" and built two of three.
#
# AS OF 2026-08-24 THE LIST IS TEN EXTENSIONS IN TWO NUMERIC MODES. The
# FAST set lands at python/mojolearn/*.so and the IDENTICAL set at
# python/mojolearn/identical/*.so; python/mojolearn/_backend.py loads the
# identical set when MOJOLEARN_NUMERIC_MODE=identical is set at import
# (checks/numerics.mojo reads the build define). Both sets ship in ONE
# wheel. The list below is THE list: bindings/build_*.sh that is not named
# here does not ship, and a name here with no script fails the build.
# 2026-08-24: five bindings were added at once (svm/isolation-forest,
# solver/hierarchy, metrics/spectral, holtwinters/tsa, and the linalg GEMM
# surface). They are listed here because a build script that is not named
# here does not ship, and python/mojolearn/_backend.py now knows all eleven.
# 2026-09-01: `_mojolearn_gp` (gaussian_process) joined as the THIRTEENTH,
# the day the estimator left `_NOT_YET` (commit 22a5b550), added to BOTH
# lists below the same day its binding was written.
# 2026-09-02: `_mojolearn_mamba` (FOURTEENTH) and `_mojolearn_transformer`
# (FIFTEENTH) added to BOTH lists. The mamba pair was FOUND MISSING while
# the transformer binding was being written ([[fix-docs-on-discovery]]):
# it had shipped a Python surface on 2026-09-01 with these two lists never
# updated, which is exactly the ships-STALE failure the paragraph above
# describes -- a release cut in between would have carried the mamba
# classes and no binary, or a stale one. The transformer binding COMPILED
# FOR THE FIRST TIME 2026-09-02, on the M4 and on APPLE ONLY -- no NVIDIA
# or AMD box has built it -- and its Python surface gate
# (python/mojolearn/tests/test_transformer_surface.py) is green in all
# three tiers on that one box (transformer/README.md's PyPI-surface
# ledger). Listing it here means a release build ships it fresh or fails
# loudly, never silently omits it.
#
# DELIBERATELY NOT MIRRORED IN tools/e1_bootstrap.sh, AND THAT ASYMMETRY IS
# THE POINT. That script builds bindings on a RENTED GPU under a work bound.
# Phase 8 drives every lane gate through `mojo run` on the lane's own driver,
# not through a Python binding, so the five new extensions buy a leg nothing
# and would roughly double its binding-build time. A leg that spends its
# lease compiling and comes home with an empty lanes/ has bought nothing at
# all. Add a binding there only when a phase actually imports it.
BUILD_SCRIPTS="build_gbdt.sh build_rf.sh build_trees.sh"
EXT_NAMES="_mojolearn_gbdt _mojolearn_rf _mojolearn_trees"

# ONE TIER RULE (DEVIATION 2490, 2026-09-10): the three TREE lanes above
# build in every tier MODES names. EVERY OTHER BINDING is identical only and
# lives in the two lists below, built and gated for the identical tier alone
# the way the byte LM always was. Cross-vendor bitwise identity is the
# product; a fast tier ships only where it has a measured win over the
# opponent's own CPU, and outside trees it has none (the reasoning and the
# M4 numbers are on `_TIERED` in python/mojolearn/_backend.py). The
# identical-only build scripts exit 2 on any other MOJOLEARN_NUMERIC_MODE.
# Before this the split was neural-only (three lanes, 2026-09-10 morning);
# the reason for THOSE was different (their fused kernels were gated on the
# identical contract, so the lower tiers were slower) and no longer matters.
# CLASSICAL ML (2026-09-25): fast and identical. They
# build in the identical tier and, when MODES names it, the fast tier.
FAST_CLASSICAL_SCRIPTS="build.sh build_estimators.sh build_decomp.sh build_density.sh build_svm.sh build_iforest.sh build_dart.sh build_solver.sh build_linkage.sh build_metrics.sh build_spectral.sh build_umap.sh build_score.sh build_preprocessing.sh build_tsa.sh build_linalg.sh build_arima.sh build_gp.sh build_kernel_methods.sh build_mixture.sh build_hdbscan.sh build_resample.sh build_ivf.sh build_training.sh build_mamba.sh build_transformer.sh build_embedding.sh"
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
# THE RELEASE PROFILE IS THE DEFAULT (2026-09-22). Until 0.8.14 this read
# ${MOJOLEARN_PACKAGE_BYTE_LM:-0}: only release-provenance.yml set it to 1, so
# the checklist's local command built a wheel with ZERO host bindings and the
# smoke failed on `host/_mojolearn_neural_host.so is not built`. A published
# wheel always carries the byte LM and every host binding, so 1 is the
# default; MOJOLEARN_PACKAGE_BYTE_LM=0 remains an explicit opt-out for a
# legacy or bisect build. It is exported so verify_wheel.sh (run at the end)
# checks the same profile this script built.
PACKAGE_BYTE_LM=${MOJOLEARN_PACKAGE_BYTE_LM:-1}
case "$PACKAGE_BYTE_LM" in 0|1) ;; *) echo 'MOJOLEARN_PACKAGE_BYTE_LM must be 0 or 1' >&2; exit 2 ;; esac
export MOJOLEARN_PACKAGE_BYTE_LM="$PACKAGE_BYTE_LM"
echo "== byte LM and host bindings: MOJOLEARN_PACKAGE_BYTE_LM=$PACKAGE_BYTE_LM"
unset MOJOLEARN_BYTE_LM_OUTDIR
# THE HOST (CPU) BINDINGS, one per family, under python/mojolearn/host/.
# Since 0.8.6 (the packaging lane, 2026-09-14) every host family the manifest
# declares ships in the wheel, and WHICH families is READ from
# python/mojolearn/host_surface.py rather than written here;
# packaging/check_ext_lists.py fails this file if it ever carries a host list
# of its own. Until 0.8.5 the byte LM's was the only one, named by hand in
# four places. They build with the release profile (PACKAGE_BYTE_LM=1), in
# the identical tier alone, with no accelerator target, pinned to the CPU
# column, and each is read back below.
HOST_FAMILIES=$(python3 python/mojolearn/host_surface.py --wheel-families) || exit 2
HOST_NAMES=$(python3 python/mojolearn/host_surface.py --wheel-bindings) || exit 2
[ -n "$HOST_FAMILIES" ] && [ -n "$HOST_NAMES" ] || { echo 'the manifest names no wheel host family' >&2; exit 2; }
if [ "$PACKAGE_BYTE_LM" = 1 ]; then
    # bindings/build_host_family.sh refuses an existing output rather than
    # overwriting it, so a host .so left by an earlier local build fails the
    # build instead of being reused; remove them first, as build_sets.sh does.
    for n in $HOST_NAMES; do rm -f "$PKG/host/$n.so"; done
    # bindings/build_byte_lm.sh refuses the same way ("byte LM: output already
    # exists"), and on 2026-09-21 a byte LM left by an earlier local build
    # failed the 0.8.12 wheel build 13 minutes in. It is rebuilt below like
    # every other extension, so the stale copy goes first; the refusal inside
    # build_byte_lm.sh stays, for anyone running it by hand. A CI checkout
    # never has the file.
    rm -f "$PKG/_mojolearn_byte_lm.so" "$PKG/identical/_mojolearn_byte_lm.so"
fi

# THE PER-SCRIPT GATES ARE OFF HERE, AND THE REASON IS A CLEAN CHECKOUT.
# Each bindings/build_*.sh ends by copying python/mojolearn/ aside and
# importing the package to fit on the binary it just built. The package
# __init__ imports EVERY binding, so that gate needs all five extensions to
# exist already; in the shared working tree they always did, and in a clean
# checkout of a tag (the only honest place to build a release from) the
# first gate fails on the fourth missing .so before anything runs. Found
# 2026-08-23 on the first clean-tree build. So this script builds all
# fifteen binaries gate-off (it said "eleven" until 2026-09-01 and
# "thirteen" until 2026-09-02, in each case some bindings after that count
# was true) and then runs THE release gate,
# verify_wheel.sh, which
# installs the finished wheel into a clean venv under every claimed
# interpreter and fits every estimator family in EVERY SHIPPED numeric mode
# (three since 2026-08-29; this line said BOTH when there were two). That
# is strictly more than the per-script gates check, and it runs on the
# artifact that ships rather than on a copy of the tree.
#
# THE TWO LISTS ABOVE ARE NOT THE SAME LIST AND BOTH MUST NAME EVERY
# EXTENSION. BUILD_SCRIPTS is what runs; EXT_NAMES is what is then CHECKED
# for existence and for being newer than this script's start. An extension
# built but not named in EXT_NAMES ships STALE rather than absent, silently,
# which is how `_mojolearn.so` once shipped predating eval_x/eval_y.
# THE TIERS THIS WHEEL CARRIES. `fast` lives at python/mojolearn/*.so and
# every other tier one directory down under its own name, which is the layout
# python/mojolearn/_backend.py loads from.
#
# To cut a one-tier wheel (a hotfix, a bisect), name the tier:
#     MOJOLEARN_RELEASE_MODES="identical" ./packaging/macos/build_release_wheel.sh
# and keep verify_wheel.sh's copy of the variable set the same for one release
# or the verifier fails the wheel for lacking a tier it was never asked to
# build. pyproject.toml's package-data glob carries both directories.
MODES=$(python3 tools/release_modes.py) || exit 2
export MOJOLEARN_RELEASE_MODES="$MODES"
echo "== numeric tiers in this wheel: $MODES"
# Refuse an old unselected tier before spending time compiling. Keep its
# artifacts intact; use a clean source checkout for this release selection.
for _tier in fast identical; do
    case " $MODES " in *" $_tier "*) continue ;; esac
    _dir="$PKG/$_tier"; [ "$_tier" != fast ] || _dir="$PKG"
    for _old in "$_dir"/_mojolearn*.so; do
        if [ -e "$_old" ] || [ -L "$_old" ]; then
            echo "unselected $_tier artifact $_old; use a clean release source checkout" >&2
            exit 2
        fi
    done
done
if [ "$PACKAGE_BYTE_LM" = 1 ]; then
    case " $MODES " in *' identical '*) ;; *) echo 'Byte LM requires the identical tier' >&2; exit 2 ;; esac
fi
if [ "$PACKAGE_BYTE_LM" = 0 ]; then
    for byte_path in "$PKG/_mojolearn_byte_lm.so" "$PKG/identical/_mojolearn_byte_lm.so"; do
        [ ! -e "$byte_path" ] && [ ! -L "$byte_path" ] || {
            echo 'Legacy build refuses an unrequested byte LM binary' >&2; exit 2;
        }
    done
fi

# DEVIATION 2501: the builds run MOJOLEARN_BUILD_JOBS at a time through
# xargs -P; each (mode, script) pair writes its own log, printed in full when
# it finishes so the transcript reads as before. Every pair has its own output
# directory and mktemp scratch, so the pairs are independent. The identical
# tier is listed first because it holds the most scripts, and the pairs are
# then queued heaviest first (ordered_pairs below). Any failure fails the
# build after the running pairs finish (xargs exits 123).
#
# THE DEFAULT IS FOUR BUILDS OF ONE COMPILER WORKER (2026-09-21, measured).
# The 0.8.13 macOS build with an empty compile cache ran 2666 s. It compiled
# one extension at a time with one worker: it ran under `tools/mac_slot.py
# run`, which pins MOJOLEARN_BUILD_JOBS=1 and MOJOLEARN_COMPILE_JOBS=1 and
# overrides whatever this script defaults to (the log's third line says
# "1 at a time"). The 61 per-extension compile times (build_seconds in the
# local cache's manifests) sum to 2371 s, the longest is the identical mamba
# binding at 322.5 s, and the remaining 295 s are staging, packing, the audit
# and the five interpreter runs. The 0.8.12 build (908 s,
# ~/mojolearn-evidence/releases/0.8.12/mac-build-r5.log) was ALSO one at a
# time with one worker, so its 16 minutes were not a parallel default: its
# compiles were faster on that run, not more of them at once.
#
# Scheduling those 61 measured times on P single-worker builds, heaviest
# first (the order below), gives a compile wall of 1186 s at P=2, 792 s at
# 3, 595 s at 4 and 476 s at 5; with the 295 s around it, P=4 is about 890 s
# (15 minutes) cold, where the 2 x 2 default of 63089d263 would have been
# about 25 minutes even at full speed. Four workers stay inside the Apple
# release budget of five cores (2026-09-21; the M4 has 4P + 6E cores
# and 16 GB), and at about 1.2 GB peak per mojo compile they need about
# 5 GB. One worker each, not two: the measurements are all at one worker, and
# 4 x 2 would be eight compiler threads on a five core budget.
#
# UNDER mac_slot, pass --slots 4: it then holds four of the five Mac slots
# and hands the build MOJOLEARN_BUILD_JOBS=4 (compiler workers stay 1):
#
#     python3 tools/mac_slot.py --slots 4 run -- ./packaging/macos/build_release_wheel.sh
#
# Without --slots, mac_slot still pins one build at a time.
#
# THE LOCAL COMPILE CACHE. With MOJOLEARN_BINCACHE_DIR set every pair runs
# through `tools/bincache.py build`, keyed on the binding's import closure,
# every build script, pixi.lock, the Mojo and Xcode toolchains, the mode, the
# environment and the checkout path, with the one .so it writes DECLARED
# (the pairs share a tree, so outputs are never inferred). An unchanged
# binding is placed from the cache, verified byte for byte against the
# archive's manifest, and every gate below runs on it exactly as on a fresh
# build. Unset, nothing changes. The header of tools/bincache.py has the key.
BUILD_JOBS="${MOJOLEARN_BUILD_JOBS:-4}"
# One compiler worker per build unless the caller says otherwise (the
# bindings/build_*.sh default is 2); see the measurement above.
export MOJOLEARN_COMPILE_JOBS="${MOJOLEARN_COMPILE_JOBS:-1}"
# REUSED BINDINGS (2026-09-23, tools/release_reuse.py). With
# MOJOLEARN_REUSE_PLAN set to a macos-plan.json and MOJOLEARN_REUSE_DIR to the
# directory it was extracted into, a pair whose output the plan names is not
# compiled: the published wheel's bytes for it (already staged and signed by
# the release that shipped them, extracted and verified against that wheel's
# RECORD by tools/release.py) are copied into the package tree, verified
# again against the plan's sha256, and stamped like a fresh build. The
# stager then leaves those files untouched (MOJOLEARN_STAGE_SKIP), and the
# gate after staging requires each one to still carry the plan's sha256, so a
# reused binding is the published one or the build fails. Every other gate
# (readbacks, floor, ISA, GPU code, verify_wheel.sh) runs on them unchanged.
REUSE_PLAN="${MOJOLEARN_REUSE_PLAN:-}"
REUSE_DIR="${MOJOLEARN_REUSE_DIR:-}"
if [ -n "$REUSE_PLAN" ]; then
    [ -f "$REUSE_PLAN" ] && [ -d "$REUSE_DIR" ] || { echo "MOJOLEARN_REUSE_PLAN=$REUSE_PLAN needs the file and MOJOLEARN_REUSE_DIR=$REUSE_DIR the directory" >&2; exit 2; }
    echo "== reused bindings: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(len(d["files"]), "from", d["from_release"]["version"], d["from_release"]["wheel"])' "$REUSE_PLAN")"
fi
export MOJOLEARN_REUSE_PLAN="$REUSE_PLAN" MOJOLEARN_REUSE_DIR="$REUSE_DIR"
# The plan's sha256 for one output path, empty when the plan does not reuse it.
reused_sha() {
    [ -n "$REUSE_PLAN" ] || return 0
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["files"].get(sys.argv[2], {}).get("sha256", ""))' "$REUSE_PLAN" "$1"
}
# MERGED BINDINGS (lane/merged-bindings, 2026-10-20). Every binding compiled
# on its own embeds the code it shares with the others again (the sequence
# ops, linalg, common kernels, the Mojo stdlib): on the 0.8.55 wheel 60% of
# the embedded Metal libraries and 38% of the host code were repeats, and the
# wheel was 97 MiB against PyPI's 100 MiB file limit. With
# MOJOLEARN_MERGED_BINDINGS=1 (the default) each directory set ships the
# merged files bindings/merged_groups.json plans (`python3
# tools/merged_bindings.py plan --dir fast|identical|host --platform darwin`),
# built by bindings/merged_build.sh, plus the index _mojolearn_merged.json the
# loader (python/mojolearn/_merged.py) reads to load each member, under its own
# module name, from the merged file. Same code, same defines, same flags per
# member (merged_build.sh's header). MOJOLEARN_MERGED_BINDINGS=0 packs the
# per-binding layout exactly as before, for an A/B of size and for bisecting.
MERGED="${MOJOLEARN_MERGED_BINDINGS:-1}"
case "$MERGED" in 0|1) ;; *) echo 'MOJOLEARN_MERGED_BINDINGS must be 0 or 1' >&2; exit 2 ;; esac
export MOJOLEARN_MERGED_BINDINGS="$MERGED"
MERGED_INDEX=_mojolearn_merged.json
# A stale index would ship (package-data globs it) and send the loader to a
# file this build did not make, so every index is rebuilt or removed.
rm -f "$PKG/$MERGED_INDEX" "$PKG/identical/$MERGED_INDEX" "$PKG/host/$MERGED_INDEX"
# The directories a merged build fills, in MODES order, then host/ when the
# release profile carries the host bindings.
merged_dirs() {
    for mode in $MODES; do printf '%s\n' "$mode"; done
    if [ "$PACKAGE_BYTE_LM" = 1 ]; then printf 'host\n'; fi
}
# Package path of a merged directory set.
merged_pkgdir() {
    case "$1" in fast) printf '%s' "$PKG" ;; *) printf '%s' "$PKG/$1" ;; esac
}
merged_plan() {
    python3 tools/merged_bindings.py plan --dir "$1" --platform darwin --byte-lm "$PACKAGE_BYTE_LM"
}
if [ "$MERGED" = 1 ]; then
    echo "== merged bindings: one native file per group of bindings/merged_groups.json (MOJOLEARN_MERGED_BINDINGS=0 packs one file per binding)"
    # REUSE IS PER BINDING. tools/release_reuse.py decides and extracts one
    # published file per binding, keyed on that binding build script; a merged
    # file is one compile of every member, so it could be reused only when the
    # published wheel holds the same merged file and every member identity
    # matches, which the plan does not record. Refused rather than guessed.
    if [ -n "$REUSE_PLAN" ]; then
        echo "MOJOLEARN_REUSE_PLAN is set, and reused bindings are per-binding files: a merged build compiles" >&2
        echo "  every member at once. Unset MOJOLEARN_REUSE_PLAN, or pack the per-binding layout with" >&2
        echo "  MOJOLEARN_MERGED_BINDINGS=0." >&2
        exit 2
    fi
    # THE MANIFEST MUST NAME EXACTLY THE PACKER LISTS, per directory: a member
    # the manifest lacks would ship absent, one it adds would ship ungated.
    _byte=""; [ "$PACKAGE_BYTE_LM" = 1 ] && _byte=_mojolearn_byte_lm
    for _d in $(merged_dirs); do
        case "$_d" in
            fast) _expect="$EXT_NAMES $FAST_CLASSICAL_NAMES $_byte" ;;
            identical) _expect="$EXT_NAMES $IDENTICAL_ONLY_NAMES $FAST_CLASSICAL_NAMES $_byte" ;;
            host) _expect="$HOST_NAMES" ;;
            *) echo "merged bindings: no merged directory set for tier $_d" >&2; exit 2 ;;
        esac
        python3 tools/merged_bindings.py check --dir "$_d" --platform darwin --byte-lm "$PACKAGE_BYTE_LM" \
            --expect "$_expect" || { echo "merged bindings: fix bindings/merged_groups.json ($_d) or the lists above" >&2; exit 2; }
        # A member own file would shadow its merged file (the loader prefers
        # it) and ship stale; merged_build.sh removes them for a compile, and
        # this covers a file placed from the compile cache.
        for _n in $_expect; do rm -f "$(merged_pkgdir "$_d")/$_n.so"; done
    done
    # THE COMPILE CACHE KEY. tools/bincache.py (closure-v2) keys each group's
    # own import closure, its members and its exact root text; this digest is
    # kept for the v1 rule (MOJOLEARN_BINCACHE_SOURCE=tree) only. The members
    # each merged file reads back after the build are checked against the plan
    # as well (PYMERGED below), so a cached file can never serve another plan.
    MOJOLEARN_MERGED_KEY=$(cat bindings/merged_groups.json tools/merged_bindings.py | shasum -a 256 | cut -d' ' -f1)
    export MOJOLEARN_MERGED_KEY
fi
case "$BUILD_JOBS" in ''|*[!0-9]*|0) echo 'MOJOLEARN_BUILD_JOBS must be 1..16' >&2; exit 2;; esac
[ "$BUILD_JOBS" -le 16 ] || { echo 'MOJOLEARN_BUILD_JOBS must be 1..16' >&2; exit 2; }
BUILD_LOGS=$(mktemp -d "${TMPDIR:-/tmp}/mojolearn-release-builds.XXXXXX")
# THE APPLE BUILD ON GITHUB'S FREE macOS RUNNERS (lane mac-speed-1, 2026-11-27; .github/workflows/
# apple-release-build.yml, tools/apple_github_build.py): each runner compiles some merged files through THIS script
# with MOJOLEARN_RELEASE_MACOS_GROUPS="<dir>:<stem> ..." (merged layout only), so a group's environment, cache key
# and bytes are exactly the ones the full build below would make, and stops after the build loop: no staging, no
# gate, no wheel (those run once, in the pack job, over every group placed from the runners' archives). The
# variable is under MOJOLEARN_RELEASE_ (tools/bincache.py NON_BUILD_PREFIXES): it never reaches a key.
GROUPS_ONLY="${MOJOLEARN_RELEASE_MACOS_GROUPS:-}"
if [ -n "$GROUPS_ONLY" ] && [ "$MERGED" != 1 ]; then
    echo 'MOJOLEARN_RELEASE_MACOS_GROUPS needs the merged layout (MOJOLEARN_MERGED_BINDINGS=1)' >&2; exit 2
fi
build_pairs() {
    if [ "$MERGED" = 1 ]; then
        # One job per merged file: "<dir> merged:<stem>", the dir being fast,
        # identical or host.
        for d in $(merged_dirs); do
            merged_plan "$d" | while read -r stem _cls _members; do
                # ONE GROUP PER RUNNER (MOJOLEARN_RELEASE_MACOS_GROUPS, below): only the named files
                if [ -n "$GROUPS_ONLY" ]; then
                    case " $GROUPS_ONLY " in *" $d:$stem "*) ;; *) continue ;; esac
                fi
                printf '%s merged:%s\n' "$d" "$stem"
            done
        done
        return 0
    fi
    for mode in $MODES; do
        [ "$mode" = identical ] || continue
        for script in $BUILD_SCRIPTS; do printf '%s %s\n' "$mode" "$script"; done
        for script in $IDENTICAL_ONLY_SCRIPTS; do printf '%s %s\n' "$mode" "$script"; done
        for script in $FAST_CLASSICAL_SCRIPTS; do printf '%s %s\n' "$mode" "$script"; done
        if [ "$PACKAGE_BYTE_LM" = 1 ]; then printf '%s %s\n' "$mode" build_byte_lm.sh; fi
        # The host bindings. Identical only, and built with no accelerator
        # target, which is why they are named here rather than added to a
        # tier list: none is a tier member or a vendor member.
        if [ "$PACKAGE_BYTE_LM" = 1 ]; then
            for f in $HOST_FAMILIES; do printf '%s %s\n' "$mode" "build_${f}_host.sh"; done
        fi
    done
    for mode in $MODES; do
        [ "$mode" = identical ] && continue
        for script in $BUILD_SCRIPTS; do printf '%s %s\n' "$mode" "$script"; done
        if [ "$mode" = fast ]; then
            for script in $FAST_CLASSICAL_SCRIPTS; do printf '%s %s\n' "$mode" "$script"; done
            if [ "$PACKAGE_BYTE_LM" = 1 ]; then printf '%s %s\n' "$mode" build_byte_lm.sh; fi
        fi
    done
}
# HEAVIEST FIRST. The seconds are the 0.8.13 cold compile times (one worker,
# build_seconds in the cache manifests); every pair not named weighs 0 and
# keeps its place (a stable sort). A stale entry only moves wall time: the
# pairs are independent. Measured order-versus-heaviest-first at four builds:
# 664 s against 595 s of compile.
pair_weight() {
    # A merged file is one compile of many bindings, so they all outweigh any
    # per-binding pair; the default-flags files hold the trees, mamba and the
    # byte LM (the heaviest compiles above), then the host file, then the
    # metal:1 files.
    case "$2" in
        merged:*_m1) echo 1000; return 0 ;;
        merged:*) case "$1" in host) echo 2000 ;; *) echo 3000 ;; esac; return 0 ;;
    esac
    case "$1 $2" in
        "identical build_mamba.sh") echo 323 ;;
        "identical build_byte_lm.sh") echo 182 ;;
        "identical build_hdbscan.sh") echo 182 ;;
        "fast build_gbdt.sh") echo 157 ;;
        "identical build_transformer.sh") echo 136 ;;
        "identical build_kernel_methods.sh") echo 111 ;;
        "identical build_ivf.sh") echo 110 ;;
        "identical build_gbdt.sh") echo 87 ;;
        "identical build_mixture.sh") echo 71 ;;
        "identical build_resample.sh") echo 58 ;;
        "identical build_gbdt_host.sh") echo 52 ;;
        *) echo 0 ;;
    esac
}
ordered_pairs() {
    build_pairs | while read -r mode script; do
        printf '%s %s %s\n' "$(pair_weight "$mode" "$script")" "$mode" "$script"
    done | sort -s -k1,1nr | cut -d' ' -f2-
}
[ "$(ordered_pairs | sort)" = "$(build_pairs | sort)" ] || { echo 'build order lost or added a pair' >&2; exit 2; }
echo "== building $(build_pairs | wc -l | tr -d ' ') $([ "$MERGED" = 1 ] && echo merged files || echo extensions), $BUILD_JOBS at a time, $MOJOLEARN_COMPILE_JOBS compiler worker(s) each (logs in $BUILD_LOGS)"
ordered_pairs | xargs -P "$BUILD_JOBS" -n 2 sh -c '
    logs=$1; mode=$2; script=$3; log="$logs/${mode}_${script%.sh}.log"
    # A MERGED FILE (MOJOLEARN_MERGED_BINDINGS=1): mode is the directory set
    # (fast, identical, host) and script is merged:<stem>. One compile of
    # every member; host/ compiles the CPU column with no accelerator target
    # and no output directory override, exactly as the host pairs below.
    case "$script" in merged:*)
        stem="${script#merged:}"
        log="$logs/${mode}_merged_${stem}.log"
        case "$mode" in
            host) output="python/mojolearn/host/$stem.so"; kind=host ;;
            fast) output="python/mojolearn/$stem.so"; kind=gpu ;;
            *) output="python/mojolearn/$mode/$stem.so"; kind=gpu ;;
        esac
        members=$(python3 tools/merged_bindings.py plan --dir "$mode" --platform darwin | awk -v s="$stem" "\$1==s{print \$3}")
        [ -n "$members" ] || { echo "== merged $mode/$stem: not in the plan"; exit 1; }
        runner=sh
        if [ -n "${MOJOLEARN_BINCACHE_DIR:-}" ]; then
            runner="python3 tools/bincache.py build"
            export MOJOLEARN_BINCACHE_OUTPUTS="$output" MOJOLEARN_BINCACHE_SHELL=sh
            rm -f "$output"
        fi
        if [ "$kind" = host ]; then
            set -- env -u MOJOLEARN_GPU_ARCHS -u MOJOLEARN_HOST_OUTDIR MOJOLEARN_NUMERIC_MODE=identical MOJOLEARN_TARGET_COLUMN=cpu
        else
            set -- env MOJOLEARN_NUMERIC_MODE="$mode"
        fi
        if bash packaging/linux/binding_timeout.sh merged "$log" "$@" $runner ./bindings/merged_build.sh "$kind" --group "$stem"; then
            python3 tools/binding_stamps.py write-merged "$output" "$members" >> "$log" 2>&1 || { echo "== merged $mode/$stem STAMP FAILED"; cat "$log"; exit 1; }
            { echo "== merged $mode/$stem.so OK"; cat "$log"; }
        else
            { echo "== merged $mode/$stem.so FAILED"; cat "$log"; }
            exit 1
        fi
        exit 0 ;;
    esac
    # The byte LM build keeps its own gate on, as it always did here.
    skip=1; [ "$script" = build_byte_lm.sh ] && skip=
    # THE ONE FILE THIS PAIR WRITES, declared for the compile cache. Named
    # the way the gates below name it: build.sh is _mojolearn, build_X.sh is
    # _mojolearn_X, a host shim is host/_mojolearn_X_host, the byte LM lives
    # in its selected tier, and the fast tier is the package directory itself.
    case "$script" in
        build_*_host.sh) f="${script#build_}"; output="python/mojolearn/host/_mojolearn_${f%_host.sh}_host.so" ;;
        build_byte_lm.sh) ext=_mojolearn_byte_lm ;;
        build.sh) ext=_mojolearn ;;
        *) e="${script#build_}"; ext="_mojolearn_${e%.sh}" ;;
    esac
    case "$script" in build_*_host.sh) ;; *)
        if [ "$mode" = fast ]; then output="python/mojolearn/$ext.so"; else output="python/mojolearn/$mode/$ext.so"; fi ;;
    esac
    # A REUSED BINDING IS PLACED, NOT BUILT (the header above BUILD_JOBS).
    if [ -n "${MOJOLEARN_REUSE_PLAN:-}" ]; then
        want=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[\"files\"].get(sys.argv[2], {}).get(\"sha256\", \"\"))" "$MOJOLEARN_REUSE_PLAN" "$output")
        if [ -n "$want" ]; then
            src="$MOJOLEARN_REUSE_DIR/$output"
            [ -f "$src" ] || { echo "== $script ($mode) REUSE FAILED: $src is absent"; exit 1; }
            got=$(shasum -a 256 "$src" | cut -d" " -f1)
            [ "$got" = "$want" ] || { echo "== $script ($mode) REUSE FAILED: $src sha256 $got, the plan says $want"; exit 1; }
            mkdir -p "$(dirname "$output")"
            rm -f "$output"
            cp "$src" "$output"
            chmod 755 "$output"
            touch "$output"
            python3 tools/binding_stamps.py write "$script" "$output" > "$log" 2>&1 || { echo "== $script ($mode) STAMP FAILED"; cat "$log"; exit 1; }
            echo "== $script ($mode) REUSED from the published wheel, sha256 $got"
            exit 0
        fi
    fi
    runner=bash
    if [ -n "${MOJOLEARN_BINCACHE_DIR:-}" ]; then
        runner="python3 tools/bincache.py build"
        export MOJOLEARN_BINCACHE_OUTPUTS="$output" MOJOLEARN_BINCACHE_SHELL=bash
        # The cache never replaces an existing file, so a .so left by an
        # earlier local build would force a compile. Every build script
        # replaces its output anyway, and the staleness gate below requires a
        # file newer than this run, so removing it first loses nothing.
        rm -f "$output"
    fi
    # A host build must never see an accelerator target: it has no device
    # code, and MOJOLEARN_GPU_ARCHS reaching it is the one way it can be
    # silently wrong. Both output directory variables (the per-family one and
    # the shared MOJOLEARN_HOST_OUTDIR) are unset for the same reason the byte
    # LM build unsets its own (NO APOSTROPHE IN THIS BLOCK: it is one
    # single-quoted sh -c string), so it lands in the package tree. It compiles the CPU
    # column only and refuses any other MOJOLEARN_TARGET_COLUMN by name, so
    # the column is pinned to cpu here (packaging/linux/build_sets.sh does the
    # same; the Linux legs export the GPU column to every build).
    case "$script" in build_*_host.sh)
        fam="${script#build_}"; fam="${fam%_host.sh}"
        FAM=$(printf "%s" "$fam" | tr "a-z" "A-Z")
        if MOJOLEARN_NUMERIC_MODE=$mode MOJOLEARN_SKIP_BUILD_GATE=$skip MOJOLEARN_TARGET_COLUMN=cpu \
             bash packaging/linux/binding_timeout.sh binding "$log" env -u MOJOLEARN_GPU_ARCHS -u MOJOLEARN_HOST_OUTDIR -u "MOJOLEARN_${FAM}_HOST_OUTDIR" \
             $runner "./bindings/$script"; then
            python3 tools/binding_stamps.py write "$script" "$output" >> "$log" 2>&1 || { echo "== $script ($mode) STAMP FAILED"; cat "$log"; exit 1; }
            { echo "== $script ($mode) OK"; cat "$log"; }
        else
            { echo "== $script ($mode) FAILED"; cat "$log"; }
            exit 1
        fi
        exit 0 ;;
    esac
    if MOJOLEARN_NUMERIC_MODE=$mode MOJOLEARN_SKIP_BUILD_GATE=$skip bash packaging/linux/binding_timeout.sh binding "$log" $runner "./bindings/$script"; then
        # The sources this binding was built from, for the release passes
        # (tools/binding_stamps.py check refuses a binding whose sources moved).
        python3 tools/binding_stamps.py write "$script" "$output" >> "$log" 2>&1 || { echo "== $script ($mode) STAMP FAILED"; cat "$log"; exit 1; }
        { echo "== $script ($mode) OK"; cat "$log"; }
    else
        { echo "== $script ($mode) FAILED"; cat "$log"; }
        exit 1
    fi' build_one_pair "$BUILD_LOGS" 2>&1 || { echo "== at least one extension failed to build (logs in $BUILD_LOGS)" >&2; exit 1; }
if [ -n "$GROUPS_ONLY" ]; then
    [ -n "$(build_pairs)" ] || { echo "== MOJOLEARN_RELEASE_MACOS_GROUPS named no file of the plan: $GROUPS_ONLY" >&2; exit 2; }
    echo "== groups only (MOJOLEARN_RELEASE_MACOS_GROUPS): built $(build_pairs | wc -l | tr -d ' ') merged file(s); no staging, gate or wheel here"
    exit 0
fi

# THE FILES THE REST OF THIS SCRIPT GATES: EXT_NAMES x MODES (three tree
# bindings x two tiers = six) plus IDENTICAL_ONLY_NAMES in identical/
# alone (thirteen), twenty-two on the default build as of DEVIATION 2490. Built above or absent, never
# stale: every one is checked for existence and for being newer than this
# script's start, so a build script that silently left the old file in place
# fails here instead of shipping.
# One entry per extension per tier. `fast` is the package directory itself and
# every other tier is a subdirectory of the same name, so this loop does not
# need to know which tiers exist, only what MODES says.
ALL_SOS=""
HOST_SOS=""
if [ "$MERGED" = 1 ]; then
    # THE INDEX OF EACH DIRECTORY, written again here one file at a time from
    # the plan (a file placed from the compile cache was never indexed by
    # merged_build.sh), then held to the plan exactly: every planned file and
    # member, nothing stale. The index files are package data and ship.
    for d in $(merged_dirs); do
        dpath=$(merged_pkgdir "$d")
        rm -f "$dpath/$MERGED_INDEX"
        merged_plan "$d" > "$BUILD_LOGS/plan_$d.txt"
        while read -r stem _cls members; do
            python3 tools/merged_bindings.py index --outdir "$dpath" --stem "$stem" --members "$members" < /dev/null
            ALL_SOS="$ALL_SOS $dpath/$stem.so"
            [ "$d" = host ] && HOST_SOS="$HOST_SOS $dpath/$stem.so"
        done < "$BUILD_LOGS/plan_$d.txt"
        python3 tools/merged_bindings.py check-index --outdir "$dpath" --dir "$d" --platform darwin \
            --byte-lm "$PACKAGE_BYTE_LM" || { echo "ERROR: $dpath/$MERGED_INDEX does not match the plan" >&2; exit 1; }
    done
    # EACH MERGED FILE READS BACK ITS MEMBERS: PyInit_<stem> answers
    # merged_members(), which the generated root spells from the plan, so a
    # file built from another manifest (or placed from a cache) fails here.
    set --
    for d in $(merged_dirs); do
        while read -r stem _cls members; do
            set -- "$@" "$(merged_pkgdir "$d")/$stem.so" "$stem" "$members"
        done < "$BUILD_LOGS/plan_$d.txt"
    done
    pixi run -e pkg python - "$@" <<'PYMERGED'
import importlib.util, json, os, sys
# The bindings read their fixed module connections from `mojolearn._native_loaded_modules`, the
# import-time registry `import mojolearn` loads before any binding. This read-back imports ONE
# binary standalone, so it loads that registry first; without it the host tokenizer member's
# transport_initialize aborted (2026-10-24, the same fix as packaging/linux/build_sets.sh).
_reg = "mojolearn._native_loaded_modules"
if _reg not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_reg, os.path.join(os.getcwd(), "python", "mojolearn", "_native_loaded_modules.py"))
    _mod = importlib.util.module_from_spec(_spec); sys.modules[_reg] = _mod; _spec.loader.exec_module(_mod)
args = sys.argv[1:]
for i in range(0, len(args), 3):
    path, stem, want = args[i:i + 3]
    spec = importlib.util.spec_from_file_location(stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    got = str(module.merged_members())
    assert sorted(got.split(',')) == sorted(want.split(',')), f'{path} serves {got}, the plan says {want}'
    print(f'merged: {path} serves {len(want.split(","))} member(s), as planned')
PYMERGED
    set --
fi
# THE PER-BINDING FILES (MOJOLEARN_MERGED_BINDINGS=0): NONE IN A MERGED BUILD,
# whose ALL_SOS is the merged files above. The read-backs further down load
# every host member and the byte LM from whichever file serves it.
[ "$MERGED" = 1 ] || for n in $EXT_NAMES; do
    for mode in $MODES; do
        if [ "$mode" = "fast" ]; then
            ALL_SOS="$ALL_SOS $PKG/$n.so"
        else
            ALL_SOS="$ALL_SOS $PKG/$mode/$n.so"
        fi
    done
done
# The identical-only lanes are gated in ONE tier, whatever MODES says.
[ "$MERGED" = 1 ] || case " $MODES " in *" identical "*)
    for n in $IDENTICAL_ONLY_NAMES $FAST_CLASSICAL_NAMES; do ALL_SOS="$ALL_SOS $PKG/identical/$n.so"; done ;;
esac
# Classical ML also ships the fast tier (the package directory itself).
[ "$MERGED" = 1 ] || case " $MODES " in *" fast "*)
    for n in $FAST_CLASSICAL_NAMES; do ALL_SOS="$ALL_SOS $PKG/$n.so"; done ;;
esac
if [ "$PACKAGE_BYTE_LM" = 1 ]; then
    # Every host binding is gated for existence and staleness like every
    # other extension, but each is asked a different question: it must report
    # 'cpu' as its vendor AND as its kernel-matrix column, because a GPU
    # vendor here would mean the CPU-only build saw an accelerator target, and
    # a GPU column would mean the build box's GPU name was folded into a
    # vendor-neutral binary (the 0.8.5 freeze caught exactly that: the NVIDIA
    # and AMD legs' copies differed by 43 bytes and the packer refused the
    # wheel). They live beside the tiers, in host/, which is where the
    # runtime looks rather than through _backend.binding().
    for n in $HOST_NAMES; do
        host_path="$PKG/host/$n.so"
        if [ "$MERGED" = 1 ]; then
            # Loaded from the merged file under its own name: CPython looks up
            # PyInit_<name> in whatever file it is given.
            host_path=$(python3 tools/merged_bindings.py owner --outdir "$PKG/host" --name "$n")
            [ -n "$host_path" ] || { echo "ERROR: no merged host file serves $n" >&2; exit 1; }
        else
            ALL_SOS="$ALL_SOS $host_path"
        fi
        pixi run -e pkg python - "$host_path" "$n" <<'PYHOST'
import importlib.util, json, os, sys
# The bindings read their fixed module connections from `mojolearn._native_loaded_modules`, the
# import-time registry `import mojolearn` loads before any binding. This read-back imports ONE
# binary standalone, so it loads that registry first; without it the host tokenizer member's
# transport_initialize aborted (2026-10-24, the same fix as packaging/linux/build_sets.sh).
_reg = "mojolearn._native_loaded_modules"
if _reg not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_reg, os.path.join(os.getcwd(), "python", "mojolearn", "_native_loaded_modules.py"))
    _mod = importlib.util.module_from_spec(_spec); sys.modules[_reg] = _mod; _spec.loader.exec_module(_mod)
path, name = sys.argv[1], sys.argv[2]
prefix = name[len('_mojolearn_'):]
spec = importlib.util.spec_from_file_location(name, path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert getattr(module, prefix + '_numeric_mode')() == 1, name + ' must be IDENTICAL'
assert getattr(module, prefix + '_vendor')() == 'cpu', name + ' must report cpu'
assert str(getattr(module, prefix + '_column')()) == 'cpu', name + ' must compile as the CPU column'
assert not bool(getattr(module, prefix + '_sabotage')()), name + ' is a sabotage build'
print(json.dumps(dict(extension=name, native_vendor='cpu', column='cpu',
    numeric_mode=1, supported_modes=['identical'],
    unsupported_modes=['fast'])))
PYHOST
    done
    for byte_mode in $MODES; do
        case "$byte_mode" in fast) byte_path="$PKG/_mojolearn_byte_lm.so" ;;
            identical) byte_path="$PKG/identical/_mojolearn_byte_lm.so" ;;
            *) continue ;;
        esac
        if [ "$MERGED" = 1 ]; then
            byte_path=$(python3 tools/merged_bindings.py owner --outdir "$(dirname "$byte_path")" --name _mojolearn_byte_lm)
            [ -n "$byte_path" ] || { echo "ERROR: no merged $byte_mode file serves _mojolearn_byte_lm" >&2; exit 1; }
        else
            ALL_SOS="$ALL_SOS $byte_path"
        fi
        pixi run -e pkg python - "$byte_path" "$byte_mode" <<'PYBYTE'
import importlib.util, json, os, sys
# The bindings read their fixed module connections from `mojolearn._native_loaded_modules`, the
# import-time registry `import mojolearn` loads before any binding. This read-back imports ONE
# binary standalone, so it loads that registry first; without it the host tokenizer member's
# transport_initialize aborted (2026-10-24, the same fix as packaging/linux/build_sets.sh).
_reg = "mojolearn._native_loaded_modules"
if _reg not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_reg, os.path.join(os.getcwd(), "python", "mojolearn", "_native_loaded_modules.py"))
    _mod = importlib.util.module_from_spec(_spec); sys.modules[_reg] = _mod; _spec.loader.exec_module(_mod)
spec = importlib.util.spec_from_file_location('_mojolearn_byte_lm', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.byte_lm_numeric_mode() == {"fast": 0, "identical": 1}[sys.argv[2]]
assert module.byte_lm_vendor() == 'metal'
# Base profile plus this binary's arithmetic tags (packaging/byte_lm_profile.py; an arm define adds one).
_ps = importlib.util.spec_from_file_location('_byte_lm_profile', os.path.join(os.getcwd(), 'packaging', 'byte_lm_profile.py'))
_pm = importlib.util.module_from_spec(_ps); _ps.loader.exec_module(_pm)
_pm.check(module.byte_lm_profile())
print(json.dumps(dict(extension='_mojolearn_byte_lm', native_vendor='metal', numeric_mode=module.byte_lm_numeric_mode(),
    profile=module.byte_lm_profile(), supported_modes=['fast', 'identical'], unsupported_modes=[])))
PYBYTE
    done
fi
# THE FRAMEWORK ADAPTERS (packaging/adapters/build.sh, 2026-10-24): the native
# adapter library (adapters/native/c_api.mojo with the IDENTICAL flags), the
# PyTorch registration linked against the pinned macOS torch wheel
# (packaging/adapters/pins.json) and the MAX custom-operation package, in
# python/mojolearn/_adapters/ with their adapters.json. The library joins
# ALL_SOS (staged, re-signed, floor-, ISA- and Metal-checked like a binding);
# the Torch registration needs torch, which is never staged, so it is held to
# the stray, floor and ISA checks only and carries its own package-relative
# rpath (@loader_path/../../torch/lib). MOJOLEARN_RELEASE_ADAPTERS=0 builds none.
ADAPTER_DIR="$PKG/_adapters"
ADAPTER_TORCH_SO=""
rm -rf "$ADAPTER_DIR"
case "${MOJOLEARN_RELEASE_ADAPTERS:-1}" in
    1)
        bash "$here/packaging/adapters/build.sh" "$ADAPTER_DIR" "$BUILD_LOGS/adapters" metal apple \
            > "$BUILD_LOGS/adapters.log" 2>&1 || {
            echo "ERROR: the framework adapters did not build ($BUILD_LOGS/adapters.log):" >&2
            tail -n 8 "$BUILD_LOGS/adapters.log" >&2
            exit 1
        }
        ALL_SOS="$ALL_SOS $ADAPTER_DIR/libmojolearn_adapter.so"
        ADAPTER_TORCH_SO="$ADAPTER_DIR/mojolearn_torch.so"
        echo "framework adapters: $(ls "$ADAPTER_DIR" | tr '\n' ' ')"
        ;;
    0) echo "framework adapters: off (MOJOLEARN_RELEASE_ADAPTERS=0)" ;;
    *) echo "MOJOLEARN_RELEASE_ADAPTERS must be 0 or 1" >&2; exit 2 ;;
esac
# macOS /bin/sh's -nt compares whole seconds. A reused binding can be
# placed after STAMP within that same second; preserve the strict freshness
# check using the filesystem's nanosecond timestamps instead.
# shellcheck disable=SC2086
python3 - "$STAMP" $ALL_SOS <<'PYFRESH'
import pathlib, sys
started = pathlib.Path(sys.argv[1]).stat().st_mtime_ns
for name in sys.argv[2:]:
    path = pathlib.Path(name)
    if not path.is_file():
        raise SystemExit(f"ERROR: {path} was not produced")
    if path.stat().st_mtime_ns <= started:
        raise SystemExit(f"ERROR: {path} predates this build (stale)")
PYFRESH

# AND NOTHING ELSE. The loop above walks ALL_SOS, so it can only ever check a
# file it already expects; a .so that is on NO list is neither required nor
# refused. pyproject.toml's package-data globs `*.so` and
# `identical/*.so` unconditionally, so such a file is not absent from the wheel,
# it SHIPS -- built by a different commit, for a different layout, with nothing
# anywhere naming it.
#
# This is not hypothetical. On 2026-09-12 this tree held eighteen extensions
# dated to the 0.6.0 build, nine in `fast` and nine in `deterministic`, from
# before DEVIATION 2490 narrowed the lower tiers to the three tree lanes. Every
# gate in this script passed over them in silence. PyPI was spared only because
# the published wheel is built by release-provenance.yml on a FRESH CHECKOUT,
# where .gitignore means they do not exist -- luck of the build environment, not
# a check. A local build had no such luck, and this is the check.
EXPECTED_SOS=$(mktemp "${TMPDIR:-/tmp}/mojolearn-expected-sos.XXXXXX")
for so in $ALL_SOS $ADAPTER_TORCH_SO; do printf '%s\n' "${so#"$PKG/"}"; done | sort -u > "$EXPECTED_SOS"
UNEXPECTED_SOS=$( (cd "$PKG" && find . -name '*.so') | sed 's|^\./||' | sort -u \
    | grep -Fxv -f "$EXPECTED_SOS" || true )
rm -f "$EXPECTED_SOS"
if [ -n "$UNEXPECTED_SOS" ]; then
    echo "ERROR: $PKG holds extensions this build does not expect." >&2
    echo "       They are not absent from the wheel; package-data globs *.so," >&2
    echo "       so they SHIP STALE. Remove them and build again:" >&2
    printf '%s\n' "$UNEXPECTED_SOS" | sed 's|^|           '"$PKG"'/|' >&2
    exit 1
fi
echo "package tree: exactly the $(printf '%s\n' $ALL_SOS | sort -u | wc -l | tr -d ' ') expected extensions, no strays"

# The FULL transitive closure, walked rather than sampled. See
# packaging/macos/stage_dylibs.py: reading only the extension's direct
# dependencies staged 2 dylibs when the real closure is 4, and shipped a wheel
# that failed on install with "Library not loaded:
# @rpath/libMSupportGlobals.dylib, referenced from .dylibs/libAsyncRT...".
# It also verifies statically that nothing is left unresolved, which is the
# only form of this check that means anything on the build machine.
# EVERY EXTENSION OF EVERY TIER IN ONE CALL, because there is one `.dylibs`
# and the
# script wipes it before staging. Separate calls would leave earlier closures
# deleted -- invisibly, because on THIS machine the original rpath still
# resolves into the pixi environment. The identical/ set sits one directory
# down and gets @loader_path/../.dylibs; the stager computes that per file.
# A REUSED EXTENSION IS ALREADY STAGED AND SIGNED (its load commands point at
# @loader_path/.dylibs and the release that shipped it signed it), so the
# stager must not rewrite or re-sign it: the bytes are the published ones or
# they are nothing. It still counts toward the closure and is still verified
# closed against the fresh .dylibs.
STAGE_SKIP=""
for so in $ALL_SOS; do
    want=$(reused_sha "${so#"$here/"}")
    [ -n "$want" ] && STAGE_SKIP="$STAGE_SKIP $so"
done
# shellcheck disable=SC2086
MOJOLEARN_STAGE_SKIP="$STAGE_SKIP" pixi run -e pkg python "$here/packaging/macos/stage_dylibs.py" \
    $ALL_SOS "$ENV_LIB" --codec-lib "$here/.pixi/envs/pkg/lib"
pixi run -e pkg python "$here/packaging/portable_math/stage.py" "$PKG/.dylibs" \
    --receipt "$here/portable-math-build.json"
# THE GATE ON REUSE: every reused binding still carries the plan's sha256
# after staging. A byte moved is a build that must not ship.
for so in $ALL_SOS; do
    want=$(reused_sha "${so#"$here/"}")
    [ -n "$want" ] || continue
    got=$(shasum -a 256 "$so" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "ERROR: reused ${so#$PKG/} changed after placement: $got, the plan says $want" >&2; exit 1; }
    echo "reused: ${so#$PKG/} sha256 $got (the published bytes)"
done
# The adapters' shipped digests, after staging re-signed the library
# (shrink_wheel.py refreshes them again after it strips and re-signs).
if [ -n "$ADAPTER_TORCH_SO" ]; then
    python3 "$here/packaging/adapters/manifest.py" finalize "$ADAPTER_DIR" || exit 1
fi



# The outer Mach-O minimum is insufficient: embedded Metal libraries carry
# their own platform floor (the 2026-10-22 audit found macOS26 payloads inside
# minos11 extensions). Derive the tag from all native/Metal metadata and the
# supported Mojo runtime floor. setup.py repeats this for direct wheel builds
# and checks the finalized wheel, so this release wrapper is not an exception.
if [ -n "${MOJOLEARN_MACOS_DEPLOYMENT_TARGET:-}" ]; then
    pixi run -e pkg python "$here/packaging/macos/compatibility.py" \
        --package "$PKG" --requested-floor "$MOJOLEARN_MACOS_DEPLOYMENT_TARGET"
else
    pixi run -e pkg python "$here/packaging/macos/compatibility.py" --package "$PKG"
fi

# THE ISA BASELINE, WHICH NO HEADER CAN SEE. arm64 Mach-O cpusubtype stays
# ARM64_ALL whatever --target-cpu was, so this has to disassemble. Gates the
# wheel: a binary carrying bf16, i8mm or SME instructions SIGILLs on the Macs
# the selected wheel platform and portable CPU contract admit.
# shellcheck disable=SC2086
pixi run -e pkg python "$here/packaging/isa_baseline.py" $ALL_SOS $ADAPTER_TORCH_SO

# NO GPU KERNELS, NO WHEEL. A build on a machine without a usable Apple GPU
# emits the host half and silently no Metal shader code, exits 0, and produces
# a wheel that imports and then dies on the first fit. That shipped once, as
# TestPyPI 0.1.0a2. See packaging/macos/check_gpu_embedded.py.
#
# EVERY EXTENSION EXCEPT THE HOST BINDINGS (DEVIATION 2680). Those are built
# with `env -u MOJOLEARN_GPU_ARCHS`, contain no device code by design and read
# back vendor 'cpu', so they have ZERO AIR markers and this gate refuses them
# correctly. The exclusion is HERE, at the call site, and NOT inside
# check_gpu_embedded.py: that script exists because 0.1.0a2 shipped a host-only
# build that passed every other gate, so teaching it to skip a file whose name
# looks host-like would reopen the hole it was written to close. The exclusion
# is by the exact names the manifest lists, never by a host-like pattern.
# Every other consumer of ALL_SOS still sees the host bindings, and must:
# stage_dylibs.py wipes and rebuilds the one .dylibs directory, the metadata
# inspector keeps the wheel tag consistent with all shipped native payloads, and
# isa_baseline.py is a HOST-code check, which is precisely what they are.
GPU_SOS=""
for so in $ALL_SOS; do
    is_host=0
    for n in $HOST_NAMES; do
        [ "$so" = "$PKG/host/$n.so" ] && is_host=1
    done
    # merged: the host files of the plan, by their exact paths
    for h in $HOST_SOS; do
        [ "$so" = "$h" ] && is_host=1
    done
    [ "$is_host" = 1 ] || GPU_SOS="$GPU_SOS $so"
done
# shellcheck disable=SC2086
pixi run -e pkg python "$here/packaging/macos/check_gpu_embedded.py" $GPU_SOS

# IDENTICAL APPLE GPU ARITHMETIC (lane fb13-identity-audit, 2026-11-17): every AIR
# module of the identical set compiled with fast math off, no fast-math flag but
# `contract`, no approximate math intrinsic (packaging/macos/air_contract.py; the
# NVIDIA and AMD halves are packaging/linux/ptx_contract.py and hip_contract.py).
# The FAST tier (python/mojolearn/*.so) is Apple-only and not held to it.
IDN_GPU_SOS=""
for so in $GPU_SOS; do
    case "$so" in "$PKG"/identical/*) IDN_GPU_SOS="$IDN_GPU_SOS $so" ;; esac
done
if [ -n "$IDN_GPU_SOS" ]; then
    mkdir -p "$here/build"
    # shellcheck disable=SC2086
    python3 "$here/packaging/macos/air_contract.py" audit $IDN_GPU_SOS > "$here/build/air_audit.jsonl" \
        || { echo "REFUSING: IDENTICAL Apple GPU code with fast math or an approximate intrinsic (build/air_audit.jsonl):" >&2
             grep -v '"refused": \[\], "allowed"' "$here/build/air_audit.jsonl" | head -5 | cut -c1-240 >&2; exit 1; }
fi

# THE IDENTITY PAYLOAD (the packaging lane, 2026-09-14; docs/VERIFY.md).
# `python -m mojolearn verify` needs the one card comparator and
# mojolearn/reference_cards/; `python -m mojolearn identity` needs
# tools/identity_break.py, the three training GPU columns the manifest
# names, and a commit witness (an installed wheel has no git, and
# identity_break refuses to write a column with an empty commit). All are
# COPIES made here of files that live once in git, so the wheel has no
# second implementation of anything; python/.gitignore keeps the copies out
# of the checkout. The Linux packer (packaging/linux/pack_wheel.py) reads
# the same sources straight into the archive.
rm -f "$PKG/_identity_trace_diff.py" "$PKG/_identity_break.py"
rm -rf "$PKG/identity_columns"
cp "$here/tools/identity_trace_diff.py" "$PKG/_identity_trace_diff.py"
cp "$here/tools/identity_break.py" "$PKG/_identity_break.py"
# The expansion lanes' identity lanes (lane/algos-prep, 2026-09-27): the
# harness copy loads `_identity_lane_<lane>.py` beside itself.
rm -f "$PKG"/_identity_lane_*.py
for f in "$here"/tools/identity_lanes/*.py; do
    cp "$f" "$PKG/_identity_lane_$(basename "$f")"
done
python3 "$here/tools/verification_ctr_payload.py" --output "$PKG/verify_reference/ctr_models" || exit 1
RECORD=$(python3 python/mojolearn/host_surface.py --training-gpu-column-record) || exit 1
mkdir -p "$PKG/identity_columns/$RECORD"
for col in $(python3 python/mojolearn/host_surface.py --training-gpu-columns); do
    [ -f "$here/$col" ] || { echo "ERROR: the manifest names $col, which is not in this checkout" >&2; exit 1; }
    cp "$here/$col" "$PKG/identity_columns/$RECORD/$(basename "$col")"
done
COMMIT=$(git -C "$here" rev-parse HEAD) || { echo "ERROR: no commit witness; the wheel's identity columns need one" >&2; exit 1; }
printf '%s\n' "$COMMIT" > "$PKG/identity_columns/COMMIT"
echo "identity payload: $(ls "$PKG/identity_columns/$RECORD" | wc -l | tr -d ' ') columns from $RECORD, commit $COMMIT"

cd "$here/python"
rm -rf dist build ./*.egg-info
pixi run -e pkg python -m build --wheel --no-isolation
# PyPI refuses a file over 100 MiB: strip local symbols, re-sign, deflate 9, and fail here if still over.
python3 "$here/packaging/macos/shrink_wheel.py" "$here/python/dist/"*.whl || exit 1
# THE PACKED WHEEL CARRIES EACH MERGED DIRECTORY'S INDEX, byte for byte the
# one checked above, and every file it names: without the index the loader
# finds no member at all.
if [ "$MERGED" = 1 ]; then
    for d in $(merged_dirs); do
        case "$d" in fast) printf '%s\n' "$MERGED_INDEX" ;; *) printf '%s\n' "$d/$MERGED_INDEX" ;; esac
    done > "$BUILD_LOGS/indexes.txt"
    python3 - "$PKG" "$BUILD_LOGS/indexes.txt" "$here/python/dist/"*.whl <<'PYINDEX' || exit 1
import json, pathlib, sys, zipfile
pkg, listing, wheel = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
with zipfile.ZipFile(wheel) as z:
    names = set(z.namelist())
    for rel in pathlib.Path(listing).read_text().split():
        member = 'mojolearn/' + rel
        if member not in names:
            raise SystemExit(f'ERROR: {pathlib.Path(wheel).name} lacks {member}')
        if z.read(member) != (pkg / rel).read_bytes():
            raise SystemExit(f'ERROR: {member} in the wheel differs from the checked index')
        base = member.rsplit('/', 1)[0]
        for fname in json.loads(z.read(member))['files']:
            if base + '/' + fname not in names:
                raise SystemExit(f'ERROR: {member} names {fname}, which the wheel lacks')
        print(f'wheel index: {member} ({len(json.loads(z.read(member))["files"])} merged file(s))')
PYINDEX
fi
python3 "$here/tools/wheel_api_audit.py" --require-complete \
    --output "$here/python/dist/API-macos.json" "$here/python/dist/"*.whl

echo "wheel:"
ls -la "$here/python/dist"/*.whl

# Run the installed wheel gate by default. Explicit --build-only is for a
# release reusing completed merged-lane checks; it records that no fresh
# runtime verification was performed and cannot be used as a smoke receipt.
cd "$here"
if [ "$BUILD_ONLY" = 1 ]; then
    echo 'BUILD ONLY: wheel packed; runtime verification intentionally not rerun (reuse completed lane checks).'
else
    ./packaging/macos/verify_wheel.sh
fi
