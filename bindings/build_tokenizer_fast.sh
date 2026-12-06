#!/bin/sh
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/build_defines.sh"  # MOJOLEARN_BUILD_DEFINES -> $MOJOLEARN_BUILD_DEFINE_FLAGS (compile line)
. "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/compile_jobs.sh"  # MOJOLEARN_COMPILE_JOBS or 1 -> $MOJOLEARN_COMPILE_JOBS_RESOLVED (compile line -j; one thread per unit)
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# The FAST-tier tokenizer binding: BPE training and encode_batch on the Apple GPU
# (tokenizer/fast/, ported from lane/apple-fast-bpe). FAST ONLY: the IDENTICAL door is
# bindings/build_tokenizer_host.sh (unchanged). Output bindings/mojolearn/_mojolearn_tokenizer_fast.so
# (the fast tier's directory), which tools/afc_ab_def.sh swaps per arm as binding `tokenizer_fast`.
#
#   MOJOLEARN_NUMERIC_MODE=fast bash bindings/build_tokenizer_fast.sh
#   MOJOLEARN_MOJO_BUILD_FLAGS="-D MOJOLEARN_<DEFINE>"          experiment defines (the BPE ones were deleted 2026-11-15)
#   MOJOLEARN_COMPILE_JOBS                                      compile jobs; unset: bindings/compile_jobs.sh
#   MOJOLEARN_SKIP_BUILD_GATE                                   accepted (there is no gate)
# Every define is default off; a build with none compiles no kernel and the Python door keeps
# every call on the host binding.
set -eu
MACOS_FLOOR="11.0"
cd "$(dirname "$0")/.."
if [ "${MOJOLEARN_BUILD_LOCK_HELD:-}" != 1 ]; then
    exec tools/with_build_lock.sh sh bindings/build_tokenizer_fast.sh "$@"
fi
[ "${MOJOLEARN_NUMERIC_MODE:-identical}" = fast ] || {
    echo 'build_tokenizer_fast.sh: FAST only (MOJOLEARN_NUMERIC_MODE=fast); the tokenizer IDENTICAL door is bindings/build_tokenizer_host.sh' >&2
    exit 2; }
[ "$(uname)" = Darwin ] || {
    echo 'build_tokenizer_fast.sh: the FAST tokenizer device path is Apple only; build it on macOS' >&2
    exit 2; }
# Match existing bindings: environment deployment target disables Metal AOT.
unset MACOSX_DEPLOYMENT_TARGET
sdk=$(xcrun --sdk macosx --show-sdk-version)
link_flags="-Xlinker -platform_version -Xlinker macos -Xlinker $MACOS_FLOOR -Xlinker $sdk"
target_flags="--target-cpu apple-m1 --target-accelerator metal:1"
entry_file=build/entry/entry__mojolearn_tokenizer_fast.mojo
python3 tools/merged_bindings.py entry --name "_mojolearn_tokenizer_fast" >/dev/null
# The Unicode class table the pre-tokenizer imports is generated, not tracked.
sh tokenizer/tools/gen_unicode_table.sh
outdir=bindings/mojolearn
tmpdir=$(mktemp -d "$outdir/.tokenizer-fast-build.XXXXXX")
trap 'rm -rf "$tmpdir"' EXIT INT TERM
out=$tmpdir/_mojolearn_tokenizer_fast.so
# Intentionally split compiler option lists, consistent with existing builders.
# compiles the entry build/entry/entry__mojolearn_tokenizer_fast.mojo (tools/merged_bindings.py entry writes it at build time, below), which imports the module body bindings/_mojolearn_tokenizer_fast.mojo.
# The entry is named literally on the compile line (not "$entry_file"): tools/bincache.py script_plan reads this line
# to key the binding cache and the stamps, and tools/lane_map_import_graph.py reads it to reach tokenizer/fast/.
pixi run mojo build -j "$MOJOLEARN_COMPILE_JOBS_RESOLVED" --emit shared-lib ${MOJOLEARN_MOJO_BUILD_FLAGS:-} ${MOJOLEARN_BUILD_DEFINE_FLAGS:-} \
    $target_flags $link_flags -I . -I bindings \
    build/entry/entry__mojolearn_tokenizer_fast.mojo -o "$out"
mv "$out" "$outdir/_mojolearn_tokenizer_fast.so"
echo "built $outdir/_mojolearn_tokenizer_fast.so"
