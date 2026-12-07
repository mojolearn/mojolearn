#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# The source checks the orchestrator runs at every merge, in one command.
#
#   bash tools/ops/merge_checks.sh LOGDIR
#
# Run from anywhere; the checks run from the worktree root this script lives in. Each check that
# exists runs IN PARALLEL with the others (one worker per check; the checks that use a process pool
# keep their own pool of os.cpu_count() workers), each to LOGDIR/<name>.log. Then one line per check:
#
#   <name> rc=<rc> count=<count> [new=<n>] <log>
#
# and the exit status: 0 when every check passed, 1 when any failed. "Failed" is each check's own
# verdict, unchanged: its exit status, except for the import check, which has no base option of its
# own and fails only on lines its base file lacks (the comparison the briefs ask for). A check whose
# script is absent is printed as "absent" and does not fail the run.
#
# The checks (their semantics are their own; this script only runs them and reports):
#   admitted  tools/check_admitted_call.py                      count = calls over allowance
#   pyfree    tools/python_free_dirs.sh                         count = '-' (pass/fail only)
#   keys      tools/gen_keys_table.py --check                   count = tables that differ
#   imports   tools/ops/check_imports_defined.py ROOT           count = unresolved, new = not in
#             (base tools/ops/check_imports_defined.base.txt)           the base
#   status    tools/ops/python_out_of_core_status.py --check    count = rows that differ
#   names     tools/ops/check_names_used_defined.py --base tools/ops/check_names_used_defined.base.txt
#             --kinds acdef                                     count = findings not in the base
#   hand      tools/ops/check_hand_numbers.py                   count = problems
#   adapter   tools/ops/check_python_only_in_adapter.py --adapter-imports
#                                                               count = offending lines (no allow list:
#             Python only in bindings/, the adapter's one tree; tests/, bench/, experiments/ exempt; and no
#             file outside those imports a bindings/ module: the core never imports the adapter, lane SPLIT)
#   core      tools/ops/core_only_build.sh --stage-only          count = '-' (pass/fail: the Mojo-only member
#             test's closure and the Mojo adapter's test (mojo_api/tests/mojo_api_smoke.mojo, lane MOJOAPI) stage
#             with no adapter module and no Python import; no compile)
#   capi      tools/ops/check_capi_header.py                    count = problems (capi/mojolearn_core.h's defines
#             mirror the Mojo constants; its functions are the library root's @export functions; lane CAPI)
#   pypi      tools/ops/check_pypi_in_adapter.py                count = offending lines (PyPI is the Python
#             adapter's, lane RELSPLIT: no file outside bindings/, docs/, docs-site/ names the package-index
#             publication unless it is on the check's explicit reasoned list; tools/release.py capped)
#   schema    tools/ops/gen_member_schema.py --check            count = generated files that differ from
#             core/schema/*.json (core/member_schema_table.mojo, capi/mojolearn_estimators.h, the manifest
#             capi/mojolearn_api.json, capi/tests/conformance.json / .h), an invalid JSON, or a Python signature
#             that differs from the schema's; then tools/ops/gen_adapters.py --check (every language's wrappers
#             generated from the manifest: C++, Go, Julia, MATLAB, Mojo, Python, R, Rust; lane ADAPTER-GEN)
#   formats   tools/ops/gen_import_formats.py --check           count = generated files that differ from
#             core/schema/imports/*.json (core/import_formats_table.mojo, capi/mojolearn_import_formats.json,
#             bindings/mojolearn/_import_formats.py, the docs-site and R pages), with any rule-zero problem, DRIFT
#             between the data and the code that decides support, or excluded name on the page (lane FORMATS)
set -u

if [ $# -ne 1 ]; then
    echo "usage: bash tools/ops/merge_checks.sh LOGDIR" >&2
    exit 2
fi
mkdir -p "$1" || exit 2
logdir=$(cd "$1" && pwd)
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root" || exit 2

names=(admitted pyfree keys imports status names hand adapter core capi pypi schema formats)
script_of() {
    # no associative arrays: macOS /bin/bash is 3.2
    case $1 in
        admitted) echo tools/check_admitted_call.py ;;
        pyfree) echo tools/python_free_dirs.sh ;;
        keys) echo tools/gen_keys_table.py ;;
        imports) echo tools/ops/check_imports_defined.py ;;
        status) echo tools/ops/python_out_of_core_status.py ;;
        names) echo tools/ops/check_names_used_defined.py ;;
        hand) echo tools/ops/check_hand_numbers.py ;;
        adapter) echo tools/ops/check_python_only_in_adapter.py ;;
        core) echo tools/ops/core_only_build.sh ;;
        capi) echo tools/ops/check_capi_header.py ;;
        pypi) echo tools/ops/check_pypi_in_adapter.py ;;
        schema) echo tools/ops/gen_member_schema.py ;;
        formats) echo tools/ops/gen_import_formats.py ;;
    esac
}
imports_base=tools/ops/check_imports_defined.base.txt

run_one() {
    # $1 = check name; writes LOGDIR/<name>.log and LOGDIR/<name>.rc
    local name=$1 log="$logdir/$1.log" rc
    case $name in
        admitted) python3 tools/check_admitted_call.py ;;
        pyfree) bash tools/python_free_dirs.sh ;;
        keys) python3 tools/gen_keys_table.py --check ;;
        imports) python3 tools/ops/check_imports_defined.py "$root" ;;
        status) python3 tools/ops/python_out_of_core_status.py --check ;;
        names) python3 tools/ops/check_names_used_defined.py --base tools/ops/check_names_used_defined.base.txt \
                   --kinds acdef ;;
        hand) python3 tools/ops/check_hand_numbers.py ;;
        adapter) python3 tools/ops/check_python_only_in_adapter.py --adapter-imports ;;
        core) bash tools/ops/core_only_build.sh --stage-only core/tests/core_member_smoke.mojo mojo_api/tests/mojo_api_smoke.mojo ;;
        capi) python3 tools/ops/check_capi_header.py ;;
        pypi) python3 tools/ops/check_pypi_in_adapter.py ;;
        schema) python3 tools/ops/gen_member_schema.py --check && python3 tools/ops/gen_adapters.py --check ;;
        formats) python3 tools/ops/gen_import_formats.py --check ;;
    esac > "$log" 2>&1
    rc=$?
    echo "$rc" > "$logdir/$name.rc"
}

for name in "${names[@]}"; do
    rm -f "$logdir/$name.rc" "$logdir/$name.log" "$logdir/$name.new"
    if [ -f "$(script_of "$name")" ]; then
        run_one "$name" &
    fi
done
wait

status=0
for name in "${names[@]}"; do
    log="$logdir/$name.log"
    if [ ! -f "$(script_of "$name")" ]; then
        printf '%-9s absent (%s)\n' "$name" "$(script_of "$name")"
        continue
    fi
    rc=$(cat "$logdir/$name.rc" 2>/dev/null || echo 99)
    count=-
    extra=
    failed=$rc
    case $name in
        admitted) count=$(sed -n 's/.* \([0-9][0-9]*\) over allowance.*/\1/p' "$log" | tail -n 1) ;;
        keys) count=$(grep -c '^KEYS-TABLE ' "$log") ;;
        imports)
            count=$(sed -n 's/^check_imports_defined: \([0-9][0-9]*\) unresolved.*/\1/p' "$log" | tail -n 1)
            grep -v '^check_imports_defined: ' "$log" | grep -vxF -f "$imports_base" > "$logdir/imports.new"
            new=$(grep -c . "$logdir/imports.new")
            extra=" new=$new"
            # the import check fails only on lines its base lacks (its raw rc is kept in the line)
            if [ "$rc" -le 1 ]; then failed=$(( new > 0 ? 1 : 0 )); fi
            ;;
        status)
            count=$(sed -n 's/^[Cc]heck: \([0-9][0-9]*\) rows differ.*/\1/p' "$log" | head -n 1)
            [ -z "$count" ] && [ "$rc" = 0 ] && count=0
            ;;
        names) count=$(sed -n 's/.*(not in base: \([0-9][0-9]*\)).*/\1/p' "$log" | tail -n 1) ;;
        hand) count=$(sed -n 's/^check_hand_numbers: .*, \([0-9][0-9]*\) problems.*/\1/p' "$log" | tail -n 1) ;;
        adapter) count=$(grep -c '^  ' "$log") ;;
        schema) count=$(sed -n 's/^gen_member_schema: .*, \([0-9][0-9]*\) files differ.*/\1/p' "$log" | tail -n 1) ;;
        formats) count=$(sed -n 's/^gen_import_formats: \([0-9][0-9]*\) files differ.*/\1/p' "$log" | tail -n 1) ;;
        capi) count=$(sed -n 's/^check_capi_header: .*, \([0-9][0-9]*\) problems.*/\1/p' "$log" | tail -n 1) ;;
        pypi) count=$(grep -c '^  ' "$log") ;;
    esac
    [ -z "$count" ] && count=-
    printf '%-9s rc=%s count=%s%s %s\n' "$name" "$rc" "$count" "$extra" "$log"
    [ "$failed" != 0 ] && status=1
done
echo "merge_checks: $([ $status = 0 ] && echo pass || echo FAIL) (logs in $logdir)"
exit $status
