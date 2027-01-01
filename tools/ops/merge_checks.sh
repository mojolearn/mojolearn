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
#   pyfree    tools/python_free_dirs.sh                         count = '-' (pass/fail only)
#   (admitted, tools/check_admitted_call.py, and keys, tools/gen_keys_table.py, checked the old Python package's
#   doors; deleted with them, old-python-core r3, held at 59f6732427)
#   imports   tools/ops/check_imports_defined.py ROOT           count = unresolved (no base list: a module a build
#             writes resolves from its generator, lane w406-merge-checks 2026-12-16; the base lists went then)
#   names     tools/ops/check_names_used_defined.py --kinds acdef
#                                                               count = findings (no base list, w406)
#   hand      tools/ops/check_hand_numbers.py                   count = problems
#   adapter   tools/ops/check_python_only_in_adapter.py --adapter-imports
#                                                               count = offending lines (no allow list:
#             no tracked .mojo file imports Python or names PythonObject (the Python adapter, python_capi/,
#             is Python over the C interface and holds no Mojo); tests/, bench/, experiments/ exempt; and no
#             file imports a module of the deleted bindings/ or providers/python/, lane SPLIT)
#   core      tools/ops/core_only_build.sh --stage-only          count = '-' (pass/fail: the Mojo-only member
#             test's closure stages with no adapter module and no Python import; no compile. The Mojo adapter's
#             test is its forms test over the stub library, mojo_api/tests/stub_forms.mojo, tools/ops/adapter_forms.sh)
#   capi      tools/ops/check_capi_header.py                    count = problems (capi/mojolearn_core.h's defines
#             mirror the Mojo constants; the internal entries stay out of it and the required ones are in it; lane
#             CAPI. Its functions against the library root's @export functions: `schema`, gen_core_header.py, w141)
#   pypi      tools/ops/check_python_only_in_adapter.py --rule pypi   count = offending lines (PyPI is the Python
#             adapter's, lane RELSPLIT: no file outside python_capi/, docs/, docs-site/ names the package-index
#             publication unless it is on the check's explicit reasoned list)
#   schema    tools/ops/gen_core_header.py --check              count = generated files that differ from their
#             sources: first capi/mojolearn_core.h against capi/mojolearn_core.h.in and the C blocks of the library
#             root's @export functions (an input problem counts the header as differing; lane w141); then
#             tools/ops/gen_member_schema.py --check against
#             core/schema/*.json (core/member_schema_table.mojo, capi/mojolearn_estimators.h, the manifest
#             capi/mojolearn_api.json), an invalid JSON, or a Python signature that differs from the schema's;
#             then tools/ops/gen_function_schema.py --check (core/function_schema_table.mojo,
#             capi/mojolearn_functions.h and capi/tests/conformance.d, whose member records conformance.json
#             held and gen_member_schema --check compared until lane cases-one removed it; audit cases-one: the
#             count is the two generators' "files differ" summed); then tools/ops/gen_adapters.py --check (every
#             language's wrappers generated from the manifest: C++, Go, Julia, MATLAB, Mojo, Python, R, Rust; lane
#             ADAPTER-GEN)
#   vcover    tools/ops/gen_verify_table.py --check, then tools/ops/check_verify_coverage.py
#                                                               count = VERIFY TABLE files that differ from their
#             inputs, then VERIFY_UNCOVERED / VERIFY_EXEMPT_* findings (every public name of the manifest is executed
#             by a verify lane or has its reasoned row in tools/ops/verify_coverage_exempt.tsv; it was in no gate and
#             stayed red from 2026-12-12 through 0.9.1 with four names no lane ran; lane w509, 2026-12-20)
#   vmethods  tools/ops/check_verify_coverage.py --methods --jobs 2   count = VERIFY_METHOD_* findings (a public
#             method or function whose answer no verify test judges by a stated value, and that the committed list
#             tools/ops/verify_methods_owed.tsv does not name; or a name listed there that is judged now. The words:
#             tools/ops/verify_method_coverage.py. With no committed list it only reports)
#   mwords    tools/ops/check_method_words.py --jobs 2        count = SAME_BODY / WORD_UNREAD / WORD_UNTESTED /
#             WORD_OWED_STALE / METHOD_WORDS_* findings (two words of a method-like parameter on one code are declared
#             in tools/ops/method_words_same_body.tsv or fail; a served word no test passes is on the work list
#             tools/ops/method_words_untested.tsv or fails; lane w749, 2026-12-23; tools/tests/test_check_method_words.py)
#   formats   tools/ops/gen_import_formats.py --check          count = generated files that differ from
#             core/schema/imports/*.json (core/import_formats_table.mojo, capi/mojolearn_import_formats.json,
#             the docs-site and R pages), with any rule-zero problem, DRIFT
#             between the data and the code that decides support, or excluded name on the page (lane FORMATS)
#   layering  tools/ops/check_layering.py   count = violations (shared code never imports family code; lane split-layering;
#             and the `words` rule, 2026-12-16: no Error( text under src/ and no schema refusal text holds an internal
#             word: DEVIATION n, IDENTITY_PATHS, lane, RUN OWED, TODO, audit, a date, a rung number;
#             tools/tests/test_check_layering.py)
#   versions  tools/ops/check_versions.py   count = places whose package version differs from capi/VERSION.txt
#   guards    tools/experiment_guards.py roots   count = problems (every experiment-guard module is asserted by the C
#             root and by a split unit root, so a removed or illegal -D MOJOLEARN_* set is refused in every build;
#             lane lost-mechanisms)
#   pipes     tools/ops/check_pipefail_pipes.py   count = findings (no pipefail shell script under tools/ decides
#             anything through a reader that can exit early: `| grep -q`, `| head` and the like, whose SIGPIPE reads a
#             FOUND as NOT FOUND; lane pipefail-scripts)
#   srconly   tools/ops/check_python_only_in_adapter.py --rule src   count = findings (nothing but Mojo sources and the data they read under
#             src/: no Python file, no other program; lane src-no-python)
#   unicode   tools/tokenizer/gen_unicode_table.sh --check   count = '-' (the tokenizer's class table text hashes to its
#             pin and every generated Unicode table present is what its generator writes; writes nothing; lane
#             src-no-python)
#   mathlint  tools/identity_math_lint.py   count = MATHLINT FAIL lines (a raw std.math call or a float-exponent `**`
#             under src/ outside checks/numerics.mojo's seams and the allow list tools/identity_math_lint_allow.txt,
#             a stale or malformed allow line; lane mathlint, 2026-12-09)
#   budget    tools/ops/capi_split.py check, then tools/ops/core_reach.py --budget check   count = BUDGET lines (a library of the split C library whose
#             tracked lines, or src/core lines, grew over the margin of its row in tools/ops/core_reach_budget.tsv, a
#             library with no row, a row of a library no longer built; it stages the split tree and compiles nothing;
#             a growth that is meant is recorded with --budget write in the change that causes it; lanes w55-layers
#             and w58-sched, 2026-12-13)
#   health    tools/ops/untangle_demo.py --health check   count = HEALTH lines (an example edit of docs/ARCHITECTURE.md,
#             made in a scratch copy, that rebuilds more libraries or reverifies more groups, related or not, than its
#             row of docs/ARCHITECTURE_HEALTH.tsv says; one that leaves a key still which it must move: stale evidence
#             would be taken; an edit that can no longer be made. A tree that never had the record passes, saying so. A
#             growth that is meant is written with `bash tools/ops/untangle_demo.sh --health write` in the change that
#             causes it. The copy is kept between runs (~/.cache/mojolearn/untangle-tree-*, about 0.7 GB) and moved to the
#             commit; a run after no change of the sources, tools or verify data answers from the last one's counts;
#             lane w1111, 2026-12-29)
#   cprov     tools/ops/check_c_provenance.py   count = C_PROVENANCE lines (a tracked .c/.h file neither GENERATED by a
#             generator whose --check `schema` runs nor on tools/ops/c_files_authorized.txt, an unknown generator, a
#             stale list entry; 2026-12-14)
#   placeh    git grep (no script; this file)   count = PLACEHOLDER lines (a tracked file under src/ or
#             docs/apple-fast/EXPERIMENTS.md that still holds a fill-in token of a prepared A/B outcome: <DATE>, <TAG>,
#             <SHA>, <GEOMEAN>, <NOISE>, <VERDICT>, <R>, <NONE OR LIST>, "<N> cases", <JOB..., <HOST...; a promotion
#             or a retirement is merged only with the measured numbers written in; 2026-12-15)
#   stage     git grep (no script; this file)   count = STAGE lines (a text a user reads that states a maturity stage:
#             "is beta", "in alpha", "(beta)" after a package or language name, "alpha release", "Development
#             Status", "pre-release software" and the like, in stage_paths below: READMEs, docs-site/, docs/release/,
#             the citation and package metadata, the Homebrew and R-universe packaging, the schema and the adapter
#             templates. A parameter, a method or a distribution (`alpha=`, `beta_loss`, `conf_int(alpha)`, "(alpha)
#             must be", a Beta distribution) is never matched; CHANGELOG.md's past entries are history and not
#             scanned. AGENTS.md part 7, 2026-12-16; tools/tests/test_merge_checks_stage.py)
#   fastonly  tools/ops/fast_only_lint.py   count = FASTONLY REFUSE lines (an import of a file marked fast-only that is
#             not in a branch no identical build takes, in another marked file or in a check program; a `# fast-only:`
#             line that is not the exact marker at its place; a marked file and a module it imports importing each
#             other; a row of the lint's condition table whose proof no longer holds. It reads only; 2026-12-16;
#             tools/tests/test_fast_only_lint.py)
#   metalptr  tools/ops/check_metal_pointers.py                count = METALPTR FAIL lines (a kernel form that reads
#             zeros on an Apple GPU only)
#   mojonames tools/mojo_name_lint.py       count = NAMELINT FAIL lines (compile errors a reading finds: a reserved word
#             as a name, an unresolved name or import, a raise out of a function without `raises`, ... outside
#             tools/mojo_name_lint_allow.txt). The lint existed and nothing ran it: a parameter named `out` in a native
#             check cost the box run cpc1-0008 (2026-12-16; tools/tests/test_mojo_name_lint.py)
#   ptrlife   tools/pointer_lifetime_lint.py count = PTRLIFE FAIL lines (an address of a local, `Int(x.unsafe_ptr())`,
#             read or written after the local's last named use, where Mojo has freed it; a list grown while its address
#             is held; outside tools/pointer_lifetime_lint_allow.txt). No compiler reports it: forest_member_run.mojo
#             `_tree_arrays`'s `syy` cost two box rounds (lane w686a, 2026-12-22; tools/tests/test_pointer_lifetime_lint.py)
#   entropy   tools/ops/check_entropy_readers.py               count = ENTROPY FAIL lines (a Mojo source that reads the
#             operating system's entropy, a clock, or the splitters' new-seed group outside the check's own lists:
#             defaults are deterministic, Andrew 2026-12-22; tools/tests/test_check_entropy_readers.py)
#   shsyntax  tools/ops/check_shell_syntax.sh                  count = SHSYNTAX lines (a tracked *.sh that `bash -n` does
#             not parse, or an apostrophe or backtick in the unquoted message of a `${name:?message}`, which opens a
#             quotation; it runs none of them. The release's column script did not parse from 2026-12-20 to 2026-12-29;
#             audit w1114a; tools/tests/test_check_shell_syntax.py)
#   capable   tools/ops/capability_coverage.py --check         count = CAPABILITY lines (a public operation without a
#             gradient whose reason nothing says, a differentiable one of which op_declared.mojo tells the planner nothing,
#             neither in tools/ops/capability_baseline.tsv, which --write-baseline writes; a line of that file or of
#             src/core/schema/gradient_reasons.tsv that is no longer so; a rule none of whose arguments is named; a rule's
#             number that two families hold, both named; a family's words the reader can not read. It builds the catalog in
#             memory from the generated manifest: lane w1244, 2026-12-31; tools/tests/test_capability_coverage.py,
#             test_rule_readers.py); and, before it, tools/ops/gen_residency_tests.py --check: RESIDENCY lines (a generated
#             residency test file, or the arm table's block of them, that is not what the default-settings cases give) and,
#             in the coverage, an operation whose copies no verify test counts and nothing states, which
#             tools/ops/residency_baseline.tsv does not name (lane w1274; tools/tests/test_gen_residency_tests.py); and
#             tools/ops/gen_gradient_checks.py --check: GRADIENT lines (a generated gradient check file, or its arm's row,
#             that is not what the default-settings cases and the rules give: lane w1376;
#             tools/tests/test_gen_gradient_checks.py); and, before them all, tools/ops/gen_property_tests.py --check: PROPERTY
#             lines (a row of src/core/schema/property_tests.tsv that is refused, one without a fault arm among them, or a
#             generated property test file, or the arms' rows, that is not what the rows give: lane S21;
#             tools/tests/test_gen_property_tests.py)
#   noscipy   tools/ops/check_no_scipy.py                     count = NOSCIPY FAIL lines (a file under src/ or a tool under
#             tools/ops/ that imports SciPy and is not a study script of the check's own list, or a listed one that no
#             longer does: SciPy is an oracle of the tests, never a source of the product's numbers; lane w1269, 2026-12-31;
#             tools/tests/test_check_no_scipy.py)
#   refinv    tools/ops/reference_inventory.py --check        count = REFINV lines (a public name of a reference library that is
#             not served and has no reason in docs/reference/<reference>_reasons.tsv, or is owed and not in
#             tools/ops/refinv_<reference>_baseline.tsv, which --write-baseline writes; a reason or a line of that file that is
#             no longer so; lane w1286, 2026-12-31; tools/tests/test_reference_inventory.py)
#   pcover    tools/ops/parameter_coverage.py --check --jobs 2   count = PCOVER lines (a parameter of a public estimator, method or
#             function that no verify test, conformance case or member case runs at a value other than its default, and that
#             tools/ops/parameter_coverage_baseline.tsv, which --write-baseline writes and which only shrinks, does not name; a
#             line of that file that is covered now. With no baseline it only reports. Lane w1342, 2026-01-02;
#             tools/tests/test_parameter_coverage.py); and, before it, tools/ops/gen_parameter_tests.py --check: a generated
#             parameter test file, or the arm table's block of them, that is not what the stated cases give (lane w1348;
#             tools/tests/test_gen_parameter_tests.py)
set -u

# the stage check's pattern (git grep -i -E) and the paths it scans; tools/tests/test_merge_checks_stage.py reads both
stage_re='(^|[^a-z0-9_])((is|are|still|remains|stays) (still )?(in )?(an? )?(alpha|beta)([.,;:!)]|$)|in (alpha|beta)([.,;:!)]|$)|(alpha|beta)[ -](release|software|stage|quality|status|preview|channel|tester|api)s?([^a-z0-9_]|$)|(mojolearn|package|library|adapter|toolbox|module|crate|formula|python|rust|go|julia|c\+\+|matlab|lean|mojo|r) \((alpha|beta)\)|development status|pre-?release (software|stage|quality|status|product|package|library)|(is|still) (in )?(an? )?pre-?release([.,;:!)]|$))'
stage_paths=('*README.md' '*README' docs-site docs/release 'CITATION.*' '*pyproject.toml' '*Cargo.toml' '*Project.toml' '*DESCRIPTION' '*CMakeLists.txt' '*go.mod' 'lean/lakefile*' go/mojolearn/doc.go julia/Mojolearn.jl/src/Mojolearn.jl python_capi/mojolearn_capi/__init__.py matlab/package_toolbox.m matlab/mojolearn_getting_started.m packaging/homebrew packaging/r-universe src/core/schema tools/ops/adapter_templates)

if [ $# -ne 1 ]; then
    echo "usage: bash tools/ops/merge_checks.sh LOGDIR" >&2
    exit 2
fi
mkdir -p "$1" || exit 2
logdir=$(cd "$1" && pwd)
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root" || exit 2

# A NEW WORKTREE (lane w506, 2026-12-19): the sources a build writes before it compiles are gitignored, so a worktree
# no build has run in lacks them, and the checks that stage the source closure (core, layering) then stop at
# "unresolved import ... core.unicode_printable_generated". They are written here once, by the build's own script
# (seconds, four small files), only when one is absent; its output is LOGDIR/build-sources.log.
for generated in src/core/unicode_printable_generated.mojo src/tokenizer/impl/unicode_steps_generated.mojo \
        src/core/archive_unicode_names_generated.mojo; do
    if [ ! -f "$generated" ]; then
        bash tools/ops/write_build_sources.sh merge_checks > "$logdir/build-sources.log" 2>&1 \
            || echo "build-sources rc=1 count=- $logdir/build-sources.log (the checks that stage sources will say so)"
        break
    fi
done

names=(pyfree imports names hand adapter core capi pypi schema vcover vmethods mwords formats layering versions guards pipes srconly unicode mathlint budget health cprov placeh stage fastonly mojonames metalptr ptrlife entropy shsyntax capable noscipy refinv pcover)
script_of() {
    # no associative arrays: macOS /bin/bash is 3.2
    case $1 in
        pyfree) echo tools/python_free_dirs.sh ;;
        imports) echo tools/ops/check_imports_defined.py ;;
        names) echo tools/ops/check_names_used_defined.py ;;
        hand) echo tools/ops/check_hand_numbers.py ;;
        adapter) echo tools/ops/check_python_only_in_adapter.py ;;
        core) echo tools/ops/core_only_build.sh ;;
        capi) echo tools/ops/check_capi_header.py ;;
        pypi) echo tools/ops/check_python_only_in_adapter.py ;;
        schema) echo tools/ops/gen_member_schema.py ;;
        vcover) echo tools/ops/check_verify_coverage.py ;;
        vmethods) echo tools/ops/verify_method_coverage.py ;;
        mwords) echo tools/ops/check_method_words.py ;;
        formats) echo tools/ops/gen_import_formats.py ;;
        layering) echo tools/ops/check_layering.py ;;
        versions) echo tools/ops/check_versions.py ;;
        guards) echo tools/experiment_guards.py ;;
        pipes) echo tools/ops/check_pipefail_pipes.py ;;
        srconly) echo tools/ops/check_python_only_in_adapter.py ;;
        unicode) echo tools/tokenizer/gen_unicode_table.sh ;;
        mathlint) echo tools/identity_math_lint.py ;;
        budget) echo tools/ops/core_reach.py ;;
        health) echo tools/ops/untangle_demo.py ;;
        cprov) echo tools/ops/check_c_provenance.py ;;
        placeh) echo tools/ops/merge_checks.sh ;;
        stage) echo tools/ops/merge_checks.sh ;;
        fastonly) echo tools/ops/fast_only_lint.py ;;
        mojonames) echo tools/mojo_name_lint.py ;;
        metalptr) echo tools/ops/check_metal_pointers.py ;;
        ptrlife) echo tools/pointer_lifetime_lint.py ;;
        entropy) echo tools/ops/check_entropy_readers.py ;;
        shsyntax) echo tools/ops/check_shell_syntax.sh ;;
        capable) echo tools/ops/capability_coverage.py ;;
        noscipy) echo tools/ops/check_no_scipy.py ;;
        refinv) echo tools/ops/reference_inventory.py ;;
        pcover) echo tools/ops/parameter_coverage.py ;;
    esac
}

run_one() {
    # $1 = check name; writes LOGDIR/<name>.log and LOGDIR/<name>.rc
    local name=$1 log="$logdir/$1.log" rc
    case $name in
        pyfree) bash tools/python_free_dirs.sh ;;
        imports) python3 tools/ops/check_imports_defined.py "$root" ;;
        names) python3 tools/ops/check_names_used_defined.py --kinds acdef ;;
        hand) python3 tools/ops/check_hand_numbers.py ;;
        adapter) python3 tools/ops/check_python_only_in_adapter.py --adapter-imports ;;
        core) bash tools/ops/core_only_build.sh --stage-only core/tests/core_member_smoke.mojo ;;
        capi) python3 tools/ops/check_capi_header.py ;;
        pypi) python3 tools/ops/check_python_only_in_adapter.py --rule pypi ;;
        schema) python3 tools/ops/gen_core_header.py --check && python3 tools/ops/gen_member_schema.py --check \
                    && python3 tools/ops/gen_function_schema.py --check && python3 tools/ops/gen_adapters.py --check ;;
        # the coverage table is the verify table generator's: it is compared with its inputs first, so a stale
        # table never passes the coverage check (lane w509)
        vcover) python3 tools/ops/gen_verify_table.py --check && python3 tools/ops/check_verify_coverage.py ;;
        # two workers, as mwords below: the laptop runs one job at a time
        vmethods) python3 tools/ops/check_verify_coverage.py --methods --jobs 2 ;;
        # two workers: the laptop runs one job at a time and this one only parses the schema and case files
        mwords) python3 tools/ops/check_method_words.py --jobs 2 ;;
        formats) python3 tools/ops/gen_import_formats.py --check ;;
        layering) python3 tools/ops/check_layering.py ;;
        versions) python3 tools/ops/check_versions.py ;;
        guards) python3 tools/experiment_guards.py roots ;;
        pipes) python3 tools/ops/check_pipefail_pipes.py ;;
        srconly) python3 tools/ops/check_python_only_in_adapter.py --rule src ;;
        unicode) sh tools/tokenizer/gen_unicode_table.sh --check ;;
        mathlint) python3 tools/identity_math_lint.py ;;
        # the unit map first (every routed family in exactly one unit; `capi_split.py check`): the first compile
        # round of 2026-12-21 stopped every library build in 2 s on a retired family still named as routed, which
        # no laptop check ran
        budget) python3 tools/ops/capi_split.py check && python3 tools/ops/core_reach.py --budget check ;;
        health) python3 tools/ops/untangle_demo.py --health check --copies 1 ;;
        cprov) python3 tools/ops/check_c_provenance.py ;;
        fastonly) python3 tools/ops/fast_only_lint.py ;;
        mojonames) python3 tools/mojo_name_lint.py ;;
        metalptr) python3 tools/ops/check_metal_pointers.py ;;
        ptrlife) python3 tools/pointer_lifetime_lint.py ;;
        entropy) python3 tools/ops/check_entropy_readers.py ;;
        shsyntax) bash tools/ops/check_shell_syntax.sh ;;
        # the generated residency tests first: they are what the coverage counts
        capable) python3 tools/ops/gen_property_tests.py --check && python3 tools/ops/gen_residency_tests.py --check && python3 tools/ops/gen_gradient_checks.py --check && python3 tools/ops/capability_coverage.py --check ;;
        noscipy) python3 tools/ops/check_no_scipy.py ;;
        refinv) python3 tools/ops/reference_inventory.py --check ;;
        # two workers, as vmethods above; the generated parameter tests first: they are what the coverage counts
        pcover) python3 tools/ops/gen_parameter_tests.py --check && python3 tools/ops/parameter_coverage.py --check --jobs 2 ;;
        # passes only when git grep finds nothing (rc 1); a hit (rc 0) or a git error (rc 128) fails
        placeh) git grep -n -I -E '<(DATE|TAG|SHA|GEOMEAN|NOISE|VERDICT|R|NONE OR LIST)>|<N> cases|<JOB|<HOST' \
                    -- src docs/apple-fast/EXPERIMENTS.md > "$logdir/placeh.hits"
                prc=$?
                sed 's/^/PLACEHOLDER /' "$logdir/placeh.hits"
                [ "$prc" = 1 ] ;;
        # the same: passes only when git grep finds nothing (rc 1)
        stage) git grep -n -I -i -E -e "$stage_re" -- "${stage_paths[@]}" > "$logdir/stage.hits"
               grc=$?
               sed 's/^/STAGE /' "$logdir/stage.hits"
               [ "$grc" = 1 ] ;;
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
        imports)
            count=$(sed -n 's/^check_imports_defined: \([0-9][0-9]*\) unresolved.*/\1/p' "$log" | tail -n 1)
            ;;
        names) count=$(sed -n 's/.*(not in base: \([0-9][0-9]*\)).*/\1/p' "$log" | tail -n 1) ;;
        hand) count=$(sed -n 's/^check_hand_numbers: .*, \([0-9][0-9]*\) problems.*/\1/p' "$log" | tail -n 1) ;;
        adapter) count=$(grep -c '^  ' "$log") ;;
        schema) count=$(sed -n -e 's/^gen_core_header: .*, \([0-9][0-9]*\) files differ.*/\1/p' \
                    -e 's/^gen_member_schema: .*, \([0-9][0-9]*\) files differ.*/\1/p' \
                    -e 's/^gen_function_schema: .*, \([0-9][0-9]*\) files differ.*/\1/p' "$log" \
                    | awk '{ s += $1; n++ } END { if (n) print s }') ;;
        # the coverage findings, or the verify table files that differ from their inputs
        vcover) count=$(grep -c -E '^VERIFY_(UNCOVERED|EXEMPT_[A-Z]+) |^VERIFY TABLE ' "$log") ;;
        vmethods) count=$(grep -c '^VERIFY_METHOD_' "$log") ;;
        mwords) count=$(grep -c -E '^(SAME_BODY(_DOC)?|WORD_(UNREAD|UNTESTED|OWED_STALE)|METHOD_WORDS_(BAD|OWED_MISSING)) ' "$log") ;;
        formats) count=$(sed -n 's/^gen_import_formats: \([0-9][0-9]*\) files differ.*/\1/p' "$log" | tail -n 1) ;;
        layering) count=$(grep -c '^LAYERING ' "$log") ;;
        versions) count=$(grep -c '^VERSION ' "$log") ;;
        guards) count=$(sed -n 's/^experiment-guards: .*, \([0-9][0-9]*\) problems.*/\1/p' "$log" | tail -n 1) ;;
        capi) count=$(sed -n 's/^check_capi_header: .*, \([0-9][0-9]*\) problems.*/\1/p' "$log" | tail -n 1) ;;
        pypi) count=$(grep -c '^  ' "$log") ;;
        pipes) count=$(grep -c '^PIPEFAIL ' "$log") ;;
        srconly) count=$(grep -c '^SRC_NOT_MOJO ' "$log") ;;
        mathlint) count=$(grep -c '^MATHLINT FAIL ' "$log") ;;
        budget) count=$(grep -c '^BUDGET ' "$log") ;;
        health) count=$(grep -c '^HEALTH ' "$log") ;;
        cprov) count=$(grep -c '^C_PROVENANCE ' "$log") ;;
        placeh) count=$(grep -c '^PLACEHOLDER ' "$log") ;;
        stage) count=$(grep -c '^STAGE ' "$log") ;;
        fastonly) count=$(grep -c '^FASTONLY REFUSE ' "$log") ;;
        mojonames) count=$(grep -c '^NAMELINT FAIL ' "$log") ;;
        metalptr) count=$(grep -c '^METALPTR FAIL ' "$log") ;;
        ptrlife) count=$(grep -c '^PTRLIFE FAIL ' "$log") ;;
        entropy) count=$(grep -c '^ENTROPY FAIL ' "$log") ;;
        shsyntax) count=$(grep -c '^SHSYNTAX ' "$log") ;;
        capable) count=$(grep -c -E '^(CAPABILITY|RESIDENCY|PROPERTY) ' "$log") ;;
        noscipy) count=$(grep -c '^NOSCIPY FAIL ' "$log") ;;
        refinv) count=$(grep -c '^REFINV ' "$log") ;;
        pcover) count=$(grep -c '^PCOVER ' "$log") ;;
        # a SKIP (no Python with the pinned unicodedata) is shown, never read as a pass
        unicode) if grep '^SKIP ' "$log" > /dev/null; then extra=" SKIPPED(nothing-compared)"; fi ;;
    esac
    [ -z "$count" ] && count=-
    printf '%-9s rc=%s count=%s%s %s\n' "$name" "$rc" "$count" "$extra" "$log"
    [ "$failed" != 0 ] && status=1
done
echo "merge_checks: $([ $status = 0 ] && echo pass || echo FAIL) (logs in $logdir)"
exit $status
