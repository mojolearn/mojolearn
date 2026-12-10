#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Python-free kernel directories and RUN modules. Exit non-zero, listing the
# files, when
#   - a Mojo file outside experiments/, bench/ and tests/ imports Python, or
#   - a file listed in tools/python_free_doors.txt (paths or globs; RUN modules
#     and entry tables), or any file matching `*_run.mojo`, imports Python, or
#   - a Mojo file outside experiments/, bench/ and tests/ imports a module of
#     bindings/ or providers.python (the old Python package and its doors,
#     deleted by lane old-python-core 2026-12-08: the core is Mojo only and is
#     reached through the C interface; no Mojo file has a Python boundary).
# "Imports Python" is `from python ...`, `from std.python ...`, `import
# python`, a `providers.python` module, or naming the `PythonObject` type.
# A kernel directory whose files import no Python cannot run Python. This is an
# import grep, not a source-count gate: one match is a failure, and there is no
# baseline (AGENTS.md "The Python source guards are retired" forbids count
# gates). It takes milliseconds; the pre-push hook runs it over the pushed tree.
#
# Usage: tools/python_free_dirs.sh [<commit>]
#   no argument: the working tree of the checkout this script lives in (tracked
#                and untracked, not ignored, files: what the compiler would
#                read); outside a git checkout (a `git archive` source tree on
#                a box) a plain grep over the same directories.
#   <commit>:    that commit's tree, as the pre-push hook does (run from inside
#                the repository; the hook runs a temporary copy of the script).
set -u -o pipefail
rev=${1:-}
pattern='^[[:space:]]*(from|import)[[:space:]]+((std\.)?python|providers\.python)([.[:space:]]|$)|PythonObject'
doors_file=tools/python_free_doors.txt
kernel_excludes=(experiments bench tests)
# src/ is the Mojo import root (2026-12-09): a door entry with a slash is import-root-relative (`core/x.mojo`) and is
# resolved under it; a bare name still matches in any directory.
SRC=src

if [ -z "$rev" ]; then
    cd "$(dirname "$0")/.." || exit 2
fi
in_git=0
git rev-parse --is-inside-work-tree >/dev/null 2>&1 && in_git=1
if [ -n "$rev" ] && [ $in_git = 0 ]; then
    echo "python_free_dirs: a commit argument needs a git checkout" >&2
    exit 2
fi
[ $in_git = 1 ] && [ -z "$rev" ] && cd "$(git rev-parse --show-toplevel)"

# The doors list: from the commit when one is given, else from the tree.
if [ -n "$rev" ]; then
    doors_text=$(git show "$rev:$doors_file" 2>/dev/null) || {
        echo "python_free_dirs: $rev has no $doors_file" >&2; exit 2; }
else
    [ -f "$doors_file" ] || { echo "python_free_dirs: $doors_file is missing" >&2; exit 2; }
    doors_text=$(cat "$doors_file")
fi
doors=('*_run.mojo')
while IFS= read -r line; do
    line=${line%%#*}
    line=$(printf '%s' "$line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')
    [ -n "$line" ] && doors+=("$line")
done <<< "$doors_text"

# A literal door entry (no glob) that does not exist is a stale list entry.
missing=()
for door in "${doors[@]}"; do
    case "$door" in *[*?[]*) continue ;; esac
    case "$door" in */*) door_path="$SRC/$door" ;; *) door_path=$door ;; esac
    if [ -n "$rev" ]; then
        git cat-file -e "$rev:$door_path" 2>/dev/null || missing+=("$door")
    else
        [ -f "$door_path" ] || missing+=("$door")
    fi
done

# grep_paths <pathspec...>: the files among them that import Python.
grep_status=0
if [ $in_git = 1 ]; then
    grep_paths() {
        local out status
        if [ -n "$rev" ]; then
            out=$(git grep -l -E "$pattern" "$rev" -- "$@")
            status=$?
            out=$(printf '%s' "$out" | sed "s#^$rev:##")
        else
            out=$(git grep -l --untracked -E "$pattern" -- "$@")
            status=$?
        fi
        [ $status -gt 1 ] && grep_status=$status
        [ -n "$out" ] && printf '%s\n' "$out"
        return 0
    }
    kernel_spec=('*.mojo')
    for d in "${kernel_excludes[@]}"; do kernel_spec+=(":(exclude)$d/"); done
    door_spec=()
    for door in "${doors[@]}"; do
        # a slash anchors at the import root (src/); a bare name matches in any directory
        case "$door" in */*) door_spec+=(":(glob)$SRC/$door") ;; *) door_spec+=(":(glob)**/$door") ;; esac
    done
else
    # No git: find + grep with the same meaning (`-path` for a door with a
    # slash, `-name` for a bare name).
    grep_paths() {
        local -a names=() prune=() hit=()
        local item
        for item in "$@"; do
            case "$item" in
                ':(exclude)'*) item=${item#':(exclude)'}; prune+=(-path "./${item%/}" -prune -o) ;;
                ':(glob)'*) item=${item#':(glob)'}
                    case "$item" in */*) names+=(-path "./$item" -o) ;; *) names+=(-name "$item" -o) ;; esac ;;
                *) names+=(-name "$item" -o) ;;
            esac
        done
        unset 'names[${#names[@]}-1]'
        while IFS= read -r -d '' f; do
            grep -q -E "$pattern" "$f" && hit+=("${f#./}")
        done < <(find . -path ./.git -prune -o -path ./.pixi -prune -o ${prune[@]+"${prune[@]}"} -type f \( "${names[@]}" \) -print0)
        [ ${#hit[@]} -gt 0 ] && printf '%s\n' "${hit[@]}" | sort
        return 0
    }
    kernel_spec=('*.mojo')
    for d in "${kernel_excludes[@]}"; do kernel_spec+=(":(exclude)$d/"); done
    door_spec=()
    for door in "${doors[@]}"; do
        case "$door" in */*) door_spec+=(":(glob)$SRC/$door") ;; *) door_spec+=(":(glob)$door") ;; esac
    done
fi

# import_lines: "<file>:<line>" for every `from|import bindings.<x>` or
# `providers.python.<x>` line of the Mojo files outside experiments/, bench/
# and tests/ (one grep over the tree, as grep_paths reads it).
import_pattern='^[[:space:]]*(from|import)[[:space:]]+(bindings|providers\.python)\.[A-Za-z0-9_]'
import_lines() {
    # (--text, lane json-compact: .gitattributes marks generated files -diff; without it git grep prints
    # "Binary file X matches" for them instead of the importing line)
    local out status
    if [ $in_git = 1 ]; then
        if [ -n "$rev" ]; then
            out=$(git grep --text -E "$import_pattern" "$rev" -- '*.mojo' \
                  ':(exclude)experiments/' ':(exclude)bench/' ':(exclude)tests/')
            status=$?
            out=$(printf '%s' "$out" | sed "s#^$rev:##")
        else
            out=$(git grep --text -H --untracked -E "$import_pattern" -- '*.mojo' \
                  ':(exclude)experiments/' ':(exclude)bench/' ':(exclude)tests/')
            status=$?
        fi
        [ $status -gt 1 ] && grep_status=$status
    else
        out=$(find . -path ./.git -prune -o -path ./.pixi -prune -o -path ./experiments -prune -o \
                   -path ./bench -prune -o -path ./tests -prune -o -type f -name '*.mojo' -print0 \
              | xargs -0 grep -H -E "$import_pattern" 2>/dev/null | sed 's#^\./##')
    fi
    [ -n "$out" ] && printf '%s\n' "$out"
    return 0
}

# import_hits: "<file> imports <module>" for each Mojo file (outside
# experiments/, bench/ and tests/) that imports a module of bindings/ or
# providers.python (the third check; see the header).
import_hits() {
    local line f mod
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        f=${line%%:*}
        # The module name, by parameter expansion (no process per line).
        mod=${line#*:}
        mod=${mod#"${mod%%[![:space:]]*}"}
        case "$mod" in from*) mod=${mod#from} ;; import*) mod=${mod#import} ;; esac
        mod=${mod#"${mod%%[![:space:]]*}"}
        mod=${mod%%[!A-Za-z0-9_.]*}
        printf '%s imports %s (the core never imports the old package)\n' "$f" "$mod"
    done < <(import_lines)
}

kernel_hits=$(grep_paths "${kernel_spec[@]}")
door_hits=$(grep_paths "${door_spec[@]}")
imp_hits=$(import_hits)
if [ $grep_status -ne 0 ]; then
    echo "python_free_dirs: git grep failed (status $grep_status)" >&2
    exit 2
fi
bad=0
if [ -n "$kernel_hits" ]; then
    echo "python_free_dirs: these Mojo files outside experiments/, bench/ and tests/ import Python;" >&2
    echo "the core is Mojo only (Python is an adapter over the C interface, python_capi/):" >&2
    printf '  %s\n' $kernel_hits >&2
    bad=1
fi
if [ -n "$door_hits" ]; then
    echo "python_free_dirs: these RUN modules or entry tables ($doors_file, or *_run.mojo) import Python;" >&2
    echo "RUN uses typed Mojo values:" >&2
    printf '  %s\n' $door_hits >&2
    bad=1
fi
if [ -n "$imp_hits" ]; then
    echo "python_free_dirs: these Mojo files import a module of bindings/ or providers.python (the deleted old" >&2
    echo "package); the core takes typed values and entry tables, never an adapter import:" >&2
    printf '%s\n' "$imp_hits" | sed 's/^/  /' >&2
    bad=1
fi
if [ ${#missing[@]} -gt 0 ]; then
    echo "python_free_dirs: $doors_file lists files that do not exist (renamed or removed? update the list):" >&2
    printf '  %s\n' "${missing[@]}" >&2
    bad=1
fi
[ $bad = 0 ] || exit 1
echo "python_free_dirs: no kernel-directory Mojo file, listed door or *_run.mojo imports Python, and no Mojo file imports the old package"
