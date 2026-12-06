# Sourced (POSIX sh) by every binding build script, right after build_defines.sh, and by bindings/merged_build.sh.
# Sets MOJOLEARN_COMPILE_JOBS_RESOLVED, the `-j` (compiler threads) of the one compile line.
#
#   MOJOLEARN_COMPILE_JOBS set:   used as is (a positive integer, else the build stops).
#   unset or empty:               1, on every platform (laptop, GitHub runners, rented boxes).
#
# ONE COMPILER THREAD PER UNIT, UNITS SIDE BY SIDE (AGENTS.md "Compiles", Andrew 2026-12-06). On 2026-12-06 the core
# C library built with the compiler's default thread count (all threads) came out with wrong constants in integer
# if-chains (an operation table answering other operations' rows, exchanged counts) and crashed in five estimators;
# the same source built with `-j 1` had none of it (168 smoke parts: 8 crashed at the default, 0 at `-j 1`). Evidence
# and the ask for Modular: ~/mojolearn-evidence/CAPI_LIBRARY_WRONG_CONSTANTS_2026-12-06.md. Every `mojo build` of
# every binary therefore runs with one compiler thread. The cores of a rented host (HARD RULE "use 100 percent of
# rented CPU") are filled by compiling several units at the same time: the caller's unit count (MOJOLEARN_BUILD_JOBS
# and its equivalents) comes from the cores this process may use and the measured memory per unit, resolved by
# tools/build_sizing.py, the one helper (it took over the nproc / cgroup quota logic that lived here until then).
# MOJOLEARN_COMPILE_JOBS stays the override: it is how a later check that the compiler is fixed runs a build at
# more threads. The rule ends when Modular fixes it and a build at the default thread count passes the same smoke.
mojolearn_compile_jobs() {
    if [ -n "${MOJOLEARN_COMPILE_JOBS:-}" ]; then
        case "$MOJOLEARN_COMPILE_JOBS" in
            *[!0-9]* | 0*) echo "error: MOJOLEARN_COMPILE_JOBS='$MOJOLEARN_COMPILE_JOBS' is not a positive integer" >&2
                           return 2 ;;
        esac
        echo "$MOJOLEARN_COMPILE_JOBS"
        return 0
    fi
    echo 1
}
MOJOLEARN_COMPILE_JOBS_RESOLVED=$(mojolearn_compile_jobs) || exit 2
# Printed once per build script (one unit), so every unit's log shows the thread count it compiled with.
echo "compile: ${MOJOLEARN_COMPILE_JOBS_RESOLVED} compiler thread(s) per unit (bindings/compile_jobs.sh; MOJOLEARN_COMPILE_JOBS=${MOJOLEARN_COMPILE_JOBS:-unset})" >&2
