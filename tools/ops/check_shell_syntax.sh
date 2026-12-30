#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# EVERY TRACKED SHELL SCRIPT PARSES (audit w1114a, 2026-12-29; the merge check `shsyntax`, tools/ops/merge_checks.sh).
# tools/ops/core_verify_column.sh, which runs every device column of a release, did not parse from 2026-12-20 on: the
# apostrophe in `${2:?--models-dir needs the package's models directory}` opens a quotation that never closes, and nothing
# read the script before it was needed. Two things are held here, over every tracked *.sh:
#   - `bash -n` of the file, one process a file (it runs nothing);
#   - no apostrophe or backtick in the unquoted message of a `${name:?message}`: two of them in one file close each other, so
#     the file parses and the lines between them are text (tools/ops/cross_vendor_once_job.sh was such a file).
#     `${name:?"message"}` is the form.
#
#   bash tools/ops/check_shell_syntax.sh [ROOT]     ROOT: a git checkout (default: this one)
#
# One line `SHSYNTAX <file>: <what bash says>` per finding, then `check_shell_syntax: <n> scripts, <m> findings`; exit 1 on
# any. Parallel plan: the files are independent, one worker a core, a few milliseconds each. bash 3.2 (macOS) runs it.
set -u
cd "${1:-$(dirname "$0")/../..}" || exit 2
files=$(git ls-files -- '*.sh') || exit 2
[ -n "$files" ] || { echo "check_shell_syntax: no tracked script in $PWD"; exit 2; }
cores=$(getconf _NPROCESSORS_ONLN 2> /dev/null || echo 2)
# (each worker prints one whole line, so two never mix; a file that is tracked and gone is a finding: bash says so)
found=$(git ls-files -z -- '*.sh' | xargs -0 -n 1 -P "$cores" bash -c \
    'said=$(bash -n "$1" 2>&1) || printf "SHSYNTAX %s: %s\n" "$1" "$(printf %s "$said" | tr "\n" " ")"' shell-syntax)
loose='\$\{[A-Za-z0-9_]+:?\?[^}"]*['"'"'`]'
quotes=$(git grep -n -I -E -e "$loose" -- '*.sh' | grep -v '^[^:]*:[0-9]*:[[:space:]]*#' \
    | sed 's/^\([^:]*:[0-9]*\):.*/SHSYNTAX \1: an apostrophe or a backtick in the unquoted message of a ${name:?message}: quote the message/')
all=$(printf '%s\n%s\n' "$found" "$quotes" | sed '/^$/d' | sort)
[ -z "$all" ] || printf '%s\n' "$all"
n=$(printf '%s\n' "$all" | grep -c '^SHSYNTAX ')
echo "check_shell_syntax: $(printf '%s\n' "$files" | wc -l | tr -d ' ') scripts, $n findings"
[ "$n" = 0 ]
