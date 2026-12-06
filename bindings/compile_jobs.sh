# Sourced (POSIX sh) by every binding build script, right after build_defines.sh, and by bindings/merged_build.sh.
# Sets MOJOLEARN_COMPILE_JOBS_RESOLVED, the `-j` (compiler threads) of the one compile line.
#
#   unset or empty:               1, on every platform (laptop, GitHub runners, rented boxes).
#   MOJOLEARN_COMPILE_JOBS=1:     1.
#   MOJOLEARN_COMPILE_JOBS=N > 1: REFUSED (the build stops, exit 2) unless MOJOLEARN_REPRODUCE_COMPILER_DEFECT=1 is
#                                 also set: more than one compiler thread is KNOWN to miscompile (below), so a value
#                                 above one is never a speed setting, only the arm of the check that reproduces the
#                                 defect or shows that a new compiler fixed it. Anything else (0, a word, a leading
#                                 zero) stops the build.
#
# mojolearn_compile_jobs_check VALUE NAME is the one gate: bindings/linux/build_sets.sh sources this file and passes
# MOJOLEARN_AMD_COMPILE_JOBS through it too, and tools/build_sizing.py compile_threads applies the same rule in Python.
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
# MOJOLEARN_COMPILE_JOBS above one stays possible only behind MOJOLEARN_REPRODUCE_COMPILER_DEFECT=1: it is how the
# check that reproduces the defect, or shows a new compiler fixed it, runs a build at more threads (an environment
# left over from before 2026-12-06, such as a box job exporting MOJOLEARN_COMPILE_JOBS=4, is refused instead of
# building wrong constants). The rule ends when Modular fixes it and a build at the default thread count passes
# the same smoke.
mojolearn_compile_jobs_check() {  # VALUE NAME: prints VALUE when it is allowed, else explains and returns 2
    case "$1" in
        '' | *[!0-9]* | 0*) echo "error: $2='$1' is not a positive integer" >&2
                            return 2 ;;
    esac
    if [ "$1" != 1 ] && [ "${MOJOLEARN_REPRODUCE_COMPILER_DEFECT:-}" != 1 ]; then
        echo "error: $2=$1 refused: more than one compiler thread is known to build wrong constants (AGENTS.md" \
             "\"Compiles\", ~/mojolearn-evidence/CAPI_LIBRARY_WRONG_CONSTANTS_2026-12-06.md). Unset it (one thread" \
             "per unit; units run side by side), or set MOJOLEARN_REPRODUCE_COMPILER_DEFECT=1 to reproduce the defect" \
             "or test a fixed compiler." >&2
        return 2
    fi
    echo "$1"
}
mojolearn_compile_jobs() {
    if [ -n "${MOJOLEARN_COMPILE_JOBS:-}" ]; then
        mojolearn_compile_jobs_check "$MOJOLEARN_COMPILE_JOBS" MOJOLEARN_COMPILE_JOBS
        return $?
    fi
    echo 1
}
MOJOLEARN_COMPILE_JOBS_RESOLVED=$(mojolearn_compile_jobs) || exit 2
# Printed once per build script (one unit), so every unit's log shows the thread count it compiled with.
echo "compile: ${MOJOLEARN_COMPILE_JOBS_RESOLVED} compiler thread(s) per unit (bindings/compile_jobs.sh; MOJOLEARN_COMPILE_JOBS=${MOJOLEARN_COMPILE_JOBS:-unset})" >&2
