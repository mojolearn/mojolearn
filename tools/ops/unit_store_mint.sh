# SPDX-License-Identifier: Apache-2.0
# tools/ops/unit_store_mint.sh -- THE UNIT STORE'S URL MAP, minted at submit (lane w101-unit-store, 2026-12-14; the
# store: tools/ops/unit_store.py). Sourced by tools/nvidia_central.sh central_submit (and so by tools/cpu_central.sh,
# which sources it), beside the native-check program map: for the jobs below that build the split C library, a URL map
# of tools/bincache.py namespace "lib" (GET every stored unit any box built, PUT into this job's inbox), minted here with
# this Mac's R2 credentials (tools/bincache_leg.sh plan; the credentials never reach the box) and staged as a 0600 file
# beside job.sh, named to the job by MOJOLEARN_UNIT_STORE_URLS. tools/box_persist.py fetch promotes what the job
# uploaded. No credentials or a failed listing: the job builds every library itself, as before.
#   tools/ops/capi_release_build_job.sh   puts what it built (tools/cpu_central.sh build)
#   tools/ops/native_checks_gpu_job.sh    fetches its sm_89 and CPU libraries, builds and puts the misses
#   tools/ops/cpu_box_checks_job.sh       the CPU column's library (tools/ops/check_tiers.py lib): the same
#   tools/ops/cross_vendor_once_job.sh    (one time, on request) the pod's library when no release holds the commit's
# MOJOLEARN_UNIT_STORE_R2=0 on the Mac turns it off for a submit. Bash; the caller's `say`, `sq`, `$ROOT`, `$lane`,
# `$BP_TAG` and `$BP_BOX_ROOT` are used.

#: the R2 partition every library unit is kept under (tools/ops/unit_store.py: the target, mode and platform are in
#: each object's fields, so one map serves a job that needs two columns)
UNIT_STORE_PARTITION=split/linux-x86_64

# unit_store_plan <script basename> <scratch dir>: LSMAP (the map's path on the box) and <scratch>/lib-urls.tsv when this
# job builds the library and a map could be minted; LSMAP='' otherwise. Prints one line on stderr either way.
unit_store_plan() {
    LSMAP=''
    case "$1" in
        capi_release_build_job.sh|native_checks_gpu_job.sh|cpu_box_checks_job.sh|cross_vendor_once_job.sh) ;;
        *) return 0 ;;
    esac
    [ "${MOJOLEARN_UNIT_STORE_R2:-1}" = 1 ] || { say "library units in R2: off (MOJOLEARN_UNIT_STORE_R2=0)" >&2; return 0; }
    if sh "$ROOT/tools/bincache_leg.sh" plan --namespace lib --partition "$UNIT_STORE_PARTITION" \
            --image "nvidia_central:$lane" --leg-id "$BP_TAG" --slots "${MOJOLEARN_UNIT_STORE_SLOTS:-256}" \
            --max-get "${MOJOLEARN_UNIT_STORE_MAX_GET:-4000}" --expires "${MOJOLEARN_UNIT_STORE_EXPIRES:-86400}" \
            > "$2/lib-urls.tsv" 2> "$2/lib-urls.err" \
            && grep -q '^#namespace	lib$' "$2/lib-urls.tsv"; then
        LSMAP=$BP_BOX_ROOT/jobs/$BP_TAG/lib-urls.tsv
        say "library units in R2: $(grep -c '^get' "$2/lib-urls.tsv") stored, map staged with the job (MOJOLEARN_UNIT_STORE_URLS)" >&2
    else
        say "library units in R2: off for this job ($(tail -n 1 "$2/lib-urls.err" 2> /dev/null | cut -c1-160)); it builds every library itself" >&2
    fi
}

# unit_store_stage <scratch dir>: the lines of the staging script that write the map on the box (0600), when LSMAP is set
unit_store_stage() {
    [ -n "$LSMAP" ] || return 0
    printf '(umask 077; mkdir -p %s && cat > %s) <<'"'"'LIB_MAP_EOF'"'"'\n' "$(sq "$(dirname "$LSMAP")")" "$(sq "$LSMAP")"
    cat "$1/lib-urls.tsv"
    printf 'LIB_MAP_EOF\n'
}
