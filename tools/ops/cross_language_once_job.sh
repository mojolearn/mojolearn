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
#       XL_COMMIT     the commit under test: the tree must be it (tools/ops/tree_commit.sh) and is made to hold it whole,
#                     HEAD included (tools/ops/once_packages.sh once_tree_at: the Go, Rust and Lean units take their
#                     package from `git archive HEAD`); the packages' headers must be its headers (once_headers)
#       XL_COLUMNS    this machine's columns, a comma list of cpu, nvidia, amd, apple, run one after another (each takes
#                     the machine's cores and its device): cpu, on Linux, as a machine with no GPU has it (the NVIDIA
#                     driver's devices hidden, CUDA_VISIBLE_DEVICES=-1: the `mojolearn` wheel and the Julia package bring
#                     the GPU libraries wherever a driver is, and would choose them; no GPU can be hidden from the
#                     AMD choice or on a Mac, so there the column is refused); nvidia /
#                     amd with the GPU's vendor archive unpacked over it and that GPU's identical library expected
#                     (INSTALL_EXPECT_AUTO: the library lib/mojolearn_select chooses on this machine); apple on a Mac,
#                     the macOS archive's own choice (its Metal library), checked by the verdict's vendor rule
#       XL_DIST, XL_NATIVE  the commit's packages on this machine (the release build's dist/ with SHA256SUMS and native/
#                     with NATIVE-SHA256SUMS: tools/ops/capi_release_build_job.sh, or on the Mac the Apple build's
#                     dist/macos and native/macos), or
#       XL_URL        a GitHub release of the commit's packages (a candidate's or a release's download base): this
#                     platform's wheels and native archives are downloaded and checked against their sums first
#       XL_LANGS      the languages (default every one of the ten: c,python,go,rust,cpp,julia,r,matlab,lean,mojo)
#       INSTALL_PYTHON, INSTALL_TIMEOUT (default 3600 here: every language's build shares the cores with nine others),
#                     INSTALL_UNIT_PEAK_MB, INSTALL_RUST_VERSION, AT_TOOLCHAINS  as tools/ops/install_checks.sh takes them
#
# Exit 0 when every column's languages all ran their cases (the digests are the verdict's to judge), 1 otherwise, 2 when
# the inputs are not there.
#
# PARALLEL PLAN: inside a column, tools/ops/install_checks.sh runs the languages side by side, as many at once as the
# allocation's cores and its memory allow (its own PARALLEL PLAN, which samples the busy cores), each build on every
# core; the columns run one after the other because each holds the machine's device and cores. The downloads run at
# once. Nothing else here does work worth splitting.
set -u
RES=${MOJOLEARN_RESULTS_DIR:?cross_language_once_job.sh needs MOJOLEARN_RESULTS_DIR (set by tools/box_persist_run.sh)}
COMMIT=${XL_COMMIT:?XL_COMMIT (the commit under test)}
COLS=${XL_COLUMNS:?"XL_COLUMNS (this machine's columns: cpu, nvidia, amd, apple)"}   # (never COLUMNS: bash 5 writes the terminal's width there)
LANGS=${XL_LANGS:-c,python,go,rust,cpp,julia,r,matlab,lean,mojo}
TREE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TREE" || exit 2
[ -d /root/.pixi/bin ] && export PATH="/root/.pixi/bin:$PATH"
mkdir -p "$RES" || exit 2
say() { echo "[$(date -u +%H:%M:%S) cross-language] $*"; }
command -v sha256sum > /dev/null 2>&1 || sha256sum() { shasum -a 256 "$@"; }
say "job start on $(hostname): columns $COLS"   # (the command waits for these words: the job runs from here on)
. "$TREE/tools/ops/tree_commit.sh"
. "$TREE/tools/ops/once_packages.sh"
here=$(tree_commit .)
[ -n "$here" ] && [ "$here" = "$COMMIT" ] || { say "the tree holds ${here:-unknown}, not $COMMIT"; exit 2; }
SYSTEM=$(uname -s)
amd_gpu() { grep -q '^gfx_target_version [1-9]' /sys/class/kfd/kfd/topology/nodes/*/properties 2> /dev/null; }
for col in ${COLS//,/ }; do
    case "$col:$SYSTEM" in
        nvidia:Linux|amd:Linux|apple:Darwin) ;;
        cpu:Linux) ! amd_gpu || { say "the cpu column does not run on a machine with an AMD GPU: the packages would choose its library"; exit 2; } ;;
        cpu:*|nvidia:*|amd:*|apple:*) say "the $col column does not run on $SYSTEM (cpu, nvidia and amd on Linux, apple on a Mac)"; exit 2 ;;
        *) say "XL_COLUMNS holds '$col': the columns are cpu, nvidia, amd, apple"; exit 2 ;;
    esac
done
once_tree_at "$TREE" "$COMMIT" || exit 2
# what the units need and a bare GPU image may lack; a tool that is still absent is its language's row, named there
if [ "$SYSTEM" = Linux ] && [ "$(id -u)" = 0 ] && command -v apt-get > /dev/null 2>&1; then
    lack=()
    for t in git curl tar; do command -v "$t" > /dev/null 2>&1 || lack+=("$t"); done
    command -v cc > /dev/null 2>&1 || lack+=(build-essential)
    "${INSTALL_PYTHON:-python3}" -c 'import ensurepip' > /dev/null 2>&1 || lack+=(python3-venv)
    [ ${#lack[@]} = 0 ] || { say "apt: ${lack[*]}"
        { DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 update -qq \
            && DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=300 install -y -qq "${lack[@]}"; } \
            > "$RES/apt.log" 2>&1 || say "apt-get failed (apt.log): the languages that need ${lack[*]} will say so"; }
fi

# ---- the commit's packages: given, or downloaded from its GitHub release (this platform's files only)
case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) TAG=manylinux ;;
    Darwin-arm64) TAG=macosx ;;
    *) say "no packages are built for $(uname -s) $(uname -m)"; exit 2 ;;
esac
if [ -n "${XL_URL:-}" ]; then
    IN="$TREE/build/cross-language/inputs"   # (outside the results: the persisted bundle carries no wheel)
    once_url_of_commit "$XL_URL" "$COMMIT" || exit 2
    ( once_download "$XL_URL" SHA256SUMS "$TAG" "$IN/dist" ) & wheels=$!
    ( once_download "$XL_URL" NATIVE-SHA256SUMS "$TAG" "$IN/native" ) & archives=$!
    wait "$wheels"; wheels_rc=$?
    wait "$archives"; archives_rc=$?
    [ "$wheels_rc" = 0 ] && [ "$archives_rc" = 0 ] || exit 2
    XL_DIST="$IN/dist"; XL_NATIVE="$IN/native"
fi
DIST=${XL_DIST:?"XL_DIST and XL_NATIVE (the commit's packages here), or XL_URL"}
NATIVE=${XL_NATIVE:?XL_NATIVE (the native archives with NATIVE-SHA256SUMS)}
[ -f "$DIST/SHA256SUMS" ] && [ -f "$NATIVE/NATIVE-SHA256SUMS" ] || { say "no SHA256SUMS in $DIST or no NATIVE-SHA256SUMS in $NATIVE"; exit 2; }
CORE=$(ls "$NATIVE"/mojolearn-[0-9]*"$TAG"*.tar.gz 2> /dev/null | head -n 1)
[ -n "$CORE" ] || { say "no core archive mojolearn-<version>-$TAG in $NATIVE"; exit 2; }
SELECT="$TREE/build/cross-language/select"   # the archives unpacked for the header check and the library choice
rm -rf "$SELECT" && mkdir -p "$SELECT" && tar -C "$SELECT" -xzf "$CORE" || { say "$(basename "$CORE") did not unpack"; exit 2; }
SELECT=$(ls -d "$SELECT"/mojolearn-* | head -n 1)
once_headers "$SELECT" "$TREE" || exit 2

# ---- the toolchains (tools/ops/adapter_toolchains.sh, the install checks' own: installed once, kept) and their
# versions, one line per language, as the units will run them: Rust at the version install_checks.sh takes (the one
# line there that states it), Mojo from the checkout's environment, installed first so that no unit and no version
# question waits on it
if [ -z "${INSTALL_RUST_VERSION:-}" ]; then
    INSTALL_RUST_VERSION=$(sed -n 's/^AT_RUST_VERSION=.*INSTALL_RUST_VERSION:-\([0-9.]*\).*/\1/p' "$TREE/tools/ops/install_checks.sh")
fi
[ -n "$INSTALL_RUST_VERSION" ] || { say "tools/ops/install_checks.sh no longer states its Rust version on the line read here"; exit 2; }
export INSTALL_RUST_VERSION AT_RUST_VERSION="$INSTALL_RUST_VERSION"
. "$TREE/tools/ops/adapter_toolchains.sh"
at_toolchains_env
at_toolchains_install "$LANGS" "$RES/toolchains-install.log" > /dev/null 2>&1 || true
case ",$LANGS," in *,mojo,*) pixi install --frozen --manifest-path "$TREE/pixi.toml" > "$RES/pixi-install.log" 2>&1 \
    || say "pixi install failed (pixi-install.log): the mojo row will say so" ;; esac
# the first line of a program's own answer: its whole output is read (a reader that stops early would end a first run
# that is still installing), and what it says on stderr (rustup, elan and pixi name their downloads there) is not it
first_line() { local out; out=$("$@" 2> /dev/null < /dev/null); printf '%s\n' "$out" | sed -n '/[^[:space:]]/{p;q;}' | tr '\t' ' '; }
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
# the GPU's library as a user's machine chooses it: this platform's vendor archives unpacked over the core archive and
# lib/mojolearn_select asked with no name given (adapters/select/mojolearn_select.c)
gpu_library() {  # the library name, or nothing
    local a
    for a in "$NATIVE"/mojolearn-[a-z]*"$TAG"*.tar.gz; do tar -C "$(dirname "$SELECT")" -xzf "$a" 2> /dev/null; done
    env -u MOJOLEARN_LIB_NAME -u MOJOLEARN_NUMERIC_MODE -u MOJOLEARN_VENDOR "$SELECT/lib/mojolearn_select" "$SELECT/lib" 2> /dev/null
}

fail=0
for col in ${COLS//,/ }; do
    out="$RES/$col"
    rm -rf "$out" && mkdir -p "$out" || exit 2
    toolchains "$out/toolchains.txt"
    machine "$col" "$out/machine.txt"
    # nothing of the caller's names a library, a mode or a directory: every language chooses as on a user's machine
    words=(env -u INSTALL_EXPECT_AUTO -u MOJOLEARN_LIB_NAME -u MOJOLEARN_NUMERIC_MODE -u MOJOLEARN_VENDOR
           -u MOJOLEARN_LIB_DIR -u MOJOLEARN_MODELS_DIR -u MOJOLEARN_UNPACK_DIR)
    choice="the archive's own choice"
    case "$col" in
        cpu) words+=(CUDA_VISIBLE_DEVICES=-1); choice="mojolearn_core (no GPU visible)" ;;
        nvidia|amd)
            choice=$(gpu_library)
            case "$col:$choice" in
                nvidia:*_sm_*_identical|amd:*_gfx*_identical) words+=(INSTALL_EXPECT_AUTO="$choice") ;;
                *) say "column $col: this machine's library choice is '${choice:-nothing}', not that GPU's identical library"; fail=1; continue ;;
            esac ;;
    esac
    say "column $col: $(tr '\n' ' ' < "$out/machine.txt"); library $choice; languages $LANGS"
    ( cd "$TREE" && "${words[@]}" INSTALL_PROGRAM=cross_language INSTALL_DIST="$DIST" INSTALL_NATIVE="$NATIVE" \
        INSTALL_TIMEOUT="${INSTALL_TIMEOUT:-3600}" MOJOLEARN_RESULTS_DIR="$out" bash tools/ops/install_checks.sh "$LANGS" ) \
        > "$out/install-checks.log" 2>&1
    rc=$?
    python3 "$TREE/tools/ops/cross_language_verdict.py" collect --run "$out" --column "$col" --out "$out/column.json" \
        > "$out/collect.log" 2>&1 || { say "column $col: the collect failed ($out/collect.log)"; fail=1; }
    say "column $col: install_checks.sh rc $rc; $(sed -n 3,4p "$out/SUMMARY.md" 2> /dev/null | tr '\n' ' ') $(grep -m 1 'busy cores of' "$out/SUMMARY.md" 2> /dev/null)"
    [ "$rc" = 0 ] || fail=1
done
rm -rf "$TREE/build/cross-language"
exit $fail
