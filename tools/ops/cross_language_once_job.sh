#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# ============================================================================================================
# THE CROSS-LANGUAGE IDENTITY TEST (the same cases from all ten languages on every device: identical digests).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-language-identity.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-23.)
# ============================================================================================================
# tools/ops/cross_language_once_job.sh -- THE CROSS-LANGUAGE IDENTITY TEST, ONE MACHINE'S PART (lane w620, 2026-12-21).
# A box job: submitted by tools/ops/cross_language_once.sh through tools/nvidia_central.sh submit (the NVIDIA pod: the
# CPU and NVIDIA columns) or tools/do_amd_steward.sh run (the AMD droplet: the AMD column), so its results persist to R2
# from the box (tools/box_persist_run.sh); run on the orchestrator's Mac by `cross_language_once.sh rehearse` and
# `apple` (the Apple column). It rents nothing, starts no other machine and computes nothing itself: every language is
# installed and its case runner run by tools/ops/install_checks.sh (INSTALL_PROGRAM=cross_language: the install a user
# does, then the language's generated runner, <lang>/cross_language/), every digest is the core's, and the column's
# file is tools/ops/cross_language_verdict.py collect's. docs/verification/CROSS_LANGUAGE_ONCE.md is the procedure.
#
#   env MOJOLEARN_RESULTS_DIR  the results (tools/box_persist_run.sh sets it): <column>/ per column (install_checks.sh's
#                     results, toolchains.txt, machine.txt and column.json)
#       XL_COMMIT     the commit under test: the tree must be it (tools/ops/tree_commit.sh); its packages are the ones
#       XL_COLUMNS    this machine's columns, a comma list of cpu, nvidia, amd, apple, run one after another (each takes
#                     the machine's cores and its device): cpu with the core archive alone (the CPU library); nvidia /
#                     amd with the GPU's vendor archive unpacked over it and that GPU's identical library expected
#                     (INSTALL_EXPECT_AUTO: the library lib/mojolearn_select chooses on this machine); apple on a Mac,
#                     the macOS archive's own choice (its Metal library), checked by the verdict's vendor rule
#       XL_DIST, XL_NATIVE  the commit's packages on this machine (the release build's dist/ with SHA256SUMS and native/
#                     with NATIVE-SHA256SUMS: tools/ops/capi_release_build_job.sh, or on the Mac the Apple build's
#                     dist/macos and native/macos), or
#       XL_URL        a GitHub release of the commit's packages (a candidate's or a release's download base): this
#                     platform's wheels and native archives are downloaded and checked against their sums first
#       XL_LANGS      the languages (default every one of the ten: c,python,go,rust,cpp,julia,r,matlab,lean,mojo)
#       INSTALL_PYTHON, INSTALL_TIMEOUT, AT_TOOLCHAINS  as tools/ops/install_checks.sh takes them
#
# Exit 0 when every column's languages all ran their cases (the digests are the verdict's to judge), 1 otherwise, 2 when
# the inputs are not there.
#
# PARALLEL PLAN: inside a column, tools/ops/install_checks.sh runs the languages side by side, as many at once as the
# allocation has cores, each build on every core (its own PARALLEL PLAN); the columns run one after the other because
# each holds the machine's device and cores. The downloads run at once. Nothing else here does work worth splitting.
set -u
RES=${MOJOLEARN_RESULTS_DIR:?cross_language_once_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
COMMIT=${XL_COMMIT:?XL_COMMIT (the commit under test)}
COLUMNS=${XL_COLUMNS:?XL_COLUMNS (this machine's columns: cpu, nvidia, amd, apple)}
LANGS=${XL_LANGS:-c,python,go,rust,cpp,julia,r,matlab,lean,mojo}
TREE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TREE" || exit 2
[ -d /root/.pixi/bin ] && export PATH="/root/.pixi/bin:$PATH"
mkdir -p "$RES" || exit 2
say() { echo "[$(date -u +%H:%M:%S) cross-language] $*"; }
command -v sha256sum > /dev/null 2>&1 || sha256sum() { shasum -a 256 "$@"; }
. "$TREE/tools/ops/tree_commit.sh"
here=$(tree_commit .)
[ "${here#"$COMMIT"}" != "$here" ] || [ "${COMMIT#"$here"}" != "$COMMIT" ] \
    || { say "the tree holds ${here:-unknown}, not $COMMIT"; exit 2; }
for col in ${COLUMNS//,/ }; do
    case "$col" in cpu|nvidia|amd|apple) ;; *) say "XL_COLUMNS holds '$col': the columns are cpu, nvidia, amd, apple"; exit 2 ;; esac
done

# ---- the commit's packages: given, or downloaded from its GitHub release (this platform's files only)
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) TAG=manylinux ;;
    Darwin-arm64) TAG=macosx ;;
    *) say "no packages are built for $(uname -s) $(uname -m)"; exit 2 ;;
esac
if [ -n "${XL_URL:-}" ]; then
    IN="$TREE/build/cross-language/inputs"   # (outside the results: the persisted bundle carries no wheel)
    rm -rf "$IN" && mkdir -p "$IN/dist" "$IN/native" || exit 2
    curl -fsSL -o "$IN/SHA256SUMS.all" "$XL_URL/SHA256SUMS" && curl -fsSL -o "$IN/NATIVE.all" "$XL_URL/NATIVE-SHA256SUMS" \
        || { say "the release $XL_URL has no SHA256SUMS or NATIVE-SHA256SUMS"; exit 2; }
    grep "$TAG" "$IN/SHA256SUMS.all" > "$IN/dist/SHA256SUMS"
    grep "$TAG" "$IN/NATIVE.all" > "$IN/native/NATIVE-SHA256SUMS"
    : > "$IN/failed"
    while read -r _sum name; do
        [ -n "$name" ] || continue
        curl -fsSL -o "$IN/dist/$name" "$XL_URL/$name" || echo "$name" >> "$IN/failed" &
    done < "$IN/dist/SHA256SUMS"
    while read -r _sum name; do
        [ -n "$name" ] || continue
        curl -fsSL -o "$IN/native/$name" "$XL_URL/$name" || echo "$name" >> "$IN/failed" &
    done < "$IN/native/NATIVE-SHA256SUMS"
    wait
    [ ! -s "$IN/failed" ] || { say "did not download: $(tr '\n' ' ' < "$IN/failed")"; exit 2; }
    XL_DIST="$IN/dist"; XL_NATIVE="$IN/native"
fi
DIST=${XL_DIST:?XL_DIST and XL_NATIVE (the commit's packages here), or XL_URL}
NATIVE=${XL_NATIVE:?XL_NATIVE (the native archives with NATIVE-SHA256SUMS)}
[ -f "$DIST/SHA256SUMS" ] && [ -f "$NATIVE/NATIVE-SHA256SUMS" ] || { say "no SHA256SUMS in $DIST or no NATIVE-SHA256SUMS in $NATIVE"; exit 2; }

# ---- the toolchains (tools/ops/adapter_toolchains.sh, the install checks' own: installed once, kept) and their
# versions, one line per language, as the units will run them
. "$TREE/tools/ops/adapter_toolchains.sh"
at_toolchains_env
at_toolchains_install "$LANGS" "$RES/toolchains-install.log" > /dev/null 2>&1 || true
first_line() { "$@" 2>&1 | head -n 1 | tr '\t' ' '; }
toolchains() {  # <file>: `<lang>\t<version line>` for every language of the run
    local lang v
    : > "$1"
    for lang in ${LANGS//,/ }; do
        case "$lang" in
            c) v=$(first_line cc --version) ;;
            cpp) v=$(first_line c++ --version) ;;
            go) v=$(first_line go version) ;;
            rust) v=$(first_line rustc --version) ;;
            julia) v=$(first_line julia --version) ;;
            python) v=$(first_line "${INSTALL_PYTHON:-python3}" --version) ;;
            r) v=$(first_line R --version) ;;
            matlab)
                if command -v matlab > /dev/null 2>&1; then v="MATLAB $(first_line matlab -batch 'disp(version)')"
                else v="GNU Octave (MATLAB is not installed here; the adapter's MEX built under Octave): $(first_line octave --version)"
                fi ;;
            lean) v=$( cd "$TREE/lean" && { command -v lean > /dev/null 2>&1 && first_line lean --version || first_line lake --version; } ) ;;
            mojo) v=$(first_line pixi run --frozen --manifest-path "$TREE/pixi.toml" mojo --version) ;;
            *) v="unknown language" ;;
        esac
        printf '%s\t%s\n' "$lang" "${v:-(not found)}" >> "$1"
    done
}
word() { printf '%s' "$1" | sed 's/^ *//; s/ *$//; s/[^A-Za-z0-9._-]\{1,\}/_/g'; }
machine() {  # <column> <file>: `gpu`, `driver`, `os`, `cpu` and `host` lines (spaces and punctuation as `_`)
    local m="none" d="none" os cpu
    case "$1" in
        nvidia) IFS=, read -r m d < <(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null | head -n 1) ;;
        amd) m=$(rocm-smi --showproductname 2> /dev/null | sed -n 's/.*Card [Ss]eries:[[:space:]]*//p' | head -n 1)
             d=$(cat /sys/module/amdgpu/version 2> /dev/null || echo unknown) ;;
        apple) m=$(system_profiler SPDisplaysDataType 2> /dev/null | sed -n 's/^ *Chipset Model: *//p' | head -n 1)
               d="Metal" ;;
    esac
    if [ "$(uname -s)" = Darwin ]; then
        os="macOS_$(sw_vers -productVersion 2> /dev/null)"; cpu=$(sysctl -n machdep.cpu.brand_string 2> /dev/null)
    else
        os=$(sed -n 's/^PRETTY_NAME="\{0,1\}\([^"]*\)"\{0,1\}$/\1/p' /etc/os-release 2> /dev/null | head -n 1)
        cpu=$(sed -n 's/^model name[[:space:]]*:[[:space:]]*//p' /proc/cpuinfo 2> /dev/null | head -n 1)
    fi
    printf 'gpu %s\ndriver %s\nos %s\ncpu %s\nhost %s\n' "$(word "${m:-unknown}")" "$(word "${d:-unknown}")" \
        "$(word "${os:-unknown}")" "$(word "${cpu:-unknown}")" "$(word "$(hostname)")" > "$2"
}
# the GPU's library as a user's machine chooses it: the core archive and this platform's vendor archives unpacked into
# a directory of this run and lib/mojolearn_select asked with no name given (adapters/select/mojolearn_select.c)
gpu_library() {  # <column>: the library name, or nothing
    local d="$TREE/build/cross-language/select" a lib
    rm -rf "$d" && mkdir -p "$d" || return 1
    for a in "$NATIVE"/mojolearn-*.tar.gz; do tar -C "$d" -xzf "$a" 2> /dev/null; done
    lib=$(ls -d "$d"/mojolearn-*/lib 2> /dev/null | head -n 1)
    [ -n "$lib" ] && env -u MOJOLEARN_LIB_NAME -u MOJOLEARN_NUMERIC_MODE "$lib/mojolearn_select" "$lib" 2> /dev/null
}

fail=0
for col in ${COLUMNS//,/ }; do
    out="$RES/$col"
    rm -rf "$out" && mkdir -p "$out" || exit 2
    toolchains "$out/toolchains.txt"
    machine "$col" "$out/machine.txt"
    expect=""
    case "$col" in
        nvidia|amd)
            expect=$(gpu_library "$col")
            case "$col:$expect" in
                nvidia:*_sm_*_identical|amd:*_gfx*_identical) ;;
                *) say "column $col: this machine's library choice is '${expect:-nothing}', not that GPU's identical library"; fail=1; continue ;;
            esac ;;
    esac
    say "column $col: $(tr '\n' ' ' < "$out/machine.txt"); library ${expect:-the archive's own choice}; languages $LANGS"
    ( cd "$TREE" && env ${expect:+INSTALL_EXPECT_AUTO="$expect"} INSTALL_PROGRAM=cross_language INSTALL_DIST="$DIST" \
        INSTALL_NATIVE="$NATIVE" MOJOLEARN_RESULTS_DIR="$out" bash tools/ops/install_checks.sh "$LANGS" ) \
        > "$out/install-checks.log" 2>&1
    rc=$?
    python3 "$TREE/tools/ops/cross_language_verdict.py" collect --run "$out" --column "$col" --out "$out/column.json" \
        > "$out/collect.log" 2>&1 || { say "column $col: the collect failed ($out/collect.log)"; fail=1; }
    say "column $col: install_checks.sh rc $rc; $(sed -n 3,4p "$out/SUMMARY.md" 2> /dev/null | tr '\n' ' ')"
    [ "$rc" = 0 ] || fail=1
done
exit $fail
