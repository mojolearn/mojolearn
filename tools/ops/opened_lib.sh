# SPDX-License-Identifier: Apache-2.0
# tools/ops/opened_lib.sh -- THE ONE READING of a loader's trace as the built C libraries a program opened (sourced, never
# run: tools/ops/native_testsuite.sh `run` for a native check, tools/ops/capi_smoke.sh for a verify unit's process). The
# names are the words of tools/ops/verdict_table.py CARRIED BY WHAT IT OPENED; a change of what this function reads raises
# OPENED_FORM there, so that no record of the old reading carries a row.
#
# opened_libraries <trace prefix> <program file name> [<own suffix>]: the built C libraries the traced processes opened
# (files <prefix>.<digits>, glibc's or dyld's), a comma list: `front` and
# the units' names for the column's own library, whose files end in <own suffix> (none on the CPU column,
# `_sm_89_identical`); on a device column `cpu:` before those of the CPU column's library beside it, and on a fast column
# `identical:` before those of the target's identical one (tools/ops/verdict_table.py device_libraries: the same words).
# `none` for none; "" when no trace shows the program itself starting (then nothing is known). A file of any other name
# gives a name no key has, and the row is decided by its key
opened_libraries() {
    local own=${3:-} ident="" f base where got=""
    cat "$1".[0-9]* 2> /dev/null | grep -E 'transferring control: |<[0-9A-Fa-f-]{36}> /' | grep -F "/$2" > /dev/null || return 0
    case "$own" in *_fast) ident=${own%_fast}_identical ;; esac
    for f in $(cat "$1".[0-9]* | grep -oE 'libmojolearn_(core|unit)[A-Za-z0-9_]*\.(so|dylib)' | sort -u); do
        base=${f%.*}; base=${base#libmojolearn_}; where=""
        if [ -n "$own" ]; then
            if [ "${base%"$own"}" != "$base" ]; then base=${base%"$own"}
            elif [ -n "$ident" ] && [ "${base%"$ident"}" != "$base" ]; then base=${base%"$ident"}; where=identical:
            else where=cpu:; fi
        fi
        if [ "$base" = core ]; then base=front; else base=${base#unit_}; fi
        got="$got $where$base"
    done
    [ -n "$got" ] || { echo none; return 0; }
    printf '%s\n' $got | sort -u | tr '\n' ',' | sed 's/,$//'
}
