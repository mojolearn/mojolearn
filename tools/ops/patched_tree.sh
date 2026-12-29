#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/patched_tree.sh -- A SCRATCH COPY OF THE TREE WITH FAULT PATCHES APPLIED, READY TO BUILD. The one copy of
# these steps for the shell scripts that build a faulted library: tools/ops/core_verify_column.sh --poison-arm (the Mamba
# poison check) and tools/runpod_cpu_leg.sh --sabotage-build (the CPU leg's negative control). The product holds no
# fault: a faulted library is the clean one's sources plus a patch. (tools/ops/native_fault_runner.py keeps its own tree a
# worker and applies and reverses one patch after another in it.) Sourced; it defines two functions and runs nothing.
#
#   patched_tree_make ROOT DEST PATCH...   DEST: a new tree of ROOT with every PATCH (repository-relative, src/...patch)
#                                          applied and the sources a build writes (tools/ops/write_build_sources.sh)
#                                          written. ROOT a git checkout: a detached worktree of its HEAD. ROOT a shipped
#                                          tree without git (the CPU leg's pod): a copy of its files, build/ and .pixi/ left
#                                          out, so an edit that shipped uncommitted is in both libraries; DEST is then under
#                                          ROOT/build. Nonzero at the first step that fails; a patch that does not apply is
#                                          a failure, and then none of them is applied.
#   patched_tree_remove ROOT DEST          takes DEST away again
#
# Serial by nature: one tree, one `git apply`, four small generated files (seconds). The builds are the caller's.

patched_tree_make() {
    local root=$1 dest=$2
    shift 2
    [ $# -gt 0 ] || { echo "patched_tree: no patch named" >&2; return 2; }
    root=$(cd "$root" && pwd -P) || return 1
    if [ -e "$root/.git" ]; then
        git -C "$root" worktree add --detach --force "$dest" HEAD || return 1
        dest=$(cd "$dest" && pwd -P) || return 1
    else
        mkdir -p "$dest" || return 1
        dest=$(cd "$dest" && pwd -P) || return 1
        case "$dest" in "$root"/build/?*) ;; *) echo "patched_tree: $dest is not under $root/build" >&2; return 2 ;; esac
        [ -z "$(ls -A "$dest")" ] || { echo "patched_tree: $dest is not empty" >&2; return 2; }
        tar -C "$root" --exclude=./build --exclude=./.pixi -cf "$dest.tar" . || return 1
        tar -C "$dest" -xf "$dest.tar" || return 1
        rm -f "$dest.tar"
    fi
    mkdir -p "$dest/build/capi" || return 1   # where tools/ops/capi_build.sh leaves the selector, whatever its --out-dir
    # one call: every patch or none; the ceiling keeps git from taking a repository above DEST for its own
    ( cd "$dest" && GIT_CEILING_DIRECTORIES=$(dirname "$dest") git apply --directory=src "$@" ) || return 1
    pixi run --manifest-path "$root/pixi.toml" bash "$dest/tools/ops/write_build_sources.sh" patched_tree || return 1
}

patched_tree_remove() {
    if [ -e "$1/.git" ]; then
        git -C "$1" worktree remove --force "$2"
    else
        rm -rf "$2"
    fi
}
