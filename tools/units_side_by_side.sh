# Sourced (bash) by box leg scripts that compile several independent units (binding build scripts) in a row.
# ONE COMPILER THREAD PER UNIT, UNITS SIDE BY SIDE (AGENTS.md "Compiles", Andrew 2026-12-06): every unit compiles with
# one thread (bindings/compile_jobs.sh), so a leg that builds its units one after another leaves every core but one
# idle on the box it rents (HARD RULE "use 100 percent of rented CPU"). These functions run the leg's own build
# commands side by side instead, each still writing its own log and status line through the leg's own helpers.
#
#   units_resolve REPO   sets UNITS: MOJOLEARN_BUILD_JOBS when it is a number; else tools/build_sizing.py on this
#                        box (the cores this process may use, cgroup quota respected, bounded by 3 GiB a unit);
#                        1 when the sizing refuses (its reason is printed) and 1 on macOS (the laptop compiles one
#                        unit at a time: tools/compile_slot.sh). Prints the units and the threads per unit once.
#   unit_start CMD...    runs CMD in the background once fewer than UNITS units started here still run.
#   units_wait           waits for the units started here (and only them: a leg's own background sampler is not
#                        waited on); the leg reads each unit's result from its own status line, as before.
UNIT_PIDS=()

units_resolve() {
    local repo=${1:-.} sizing
    UNITS=${MOJOLEARN_BUILD_JOBS:-auto}
    if [ "$UNITS" = auto ]; then
        if [ "$(uname -s)" = Darwin ]; then
            UNITS=1
        else
            sizing=$(python3 "$repo/tools/build_sizing.py" --jobs auto --shell) || sizing=""
            UNITS=$(printf '%s\n' "$sizing" | sed -n 's/^BUILD_JOBS=//p')
            [ -n "$UNITS" ] || { echo "units_side_by_side: build sizing refused or failed; one unit at a time" >&2; UNITS=1; }
        fi
    fi
    case "$UNITS" in
        '' | *[!0-9]* | 0*) echo "units_side_by_side: MOJOLEARN_BUILD_JOBS='$UNITS' must be auto or a positive count" >&2
                            return 2 ;;
    esac
    echo "units_side_by_side: $UNITS unit(s) at once x ${MOJOLEARN_COMPILE_JOBS:-1} compiler thread(s) per unit" >&2
}

unit_start() {
    local p live
    while :; do
        live=()
        for p in ${UNIT_PIDS[@]+"${UNIT_PIDS[@]}"}; do
            kill -0 "$p" 2>/dev/null && live+=("$p")
        done
        UNIT_PIDS=(${live[@]+"${live[@]}"})
        [ "${#UNIT_PIDS[@]}" -lt "${UNITS:-1}" ] && break
        sleep 1
    done
    "$@" &
    UNIT_PIDS+=("$!")
}

units_wait() {
    local p
    for p in ${UNIT_PIDS[@]+"${UNIT_PIDS[@]}"}; do
        wait "$p" || true
    done
    UNIT_PIDS=()
}
