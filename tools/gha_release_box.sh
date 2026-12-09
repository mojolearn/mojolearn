#!/usr/bin/env bash
# tools/gha_release_box.sh swap GIB RECORD -- ON A GITHUB RUNNER, before docker: add swap for a large compile
# (.github/workflows/parse-each.yml, release-autograd-build.yml, release-linux-build.yml call it).
#
# GONE (old-python-core r3, 2026-12-08): the shard / assemble / host / ptx-stage modes built the old Python package's
# bindings (tools/release_linux_cpu_box.sh through tools/bincache.py, the merged binding groups) inside the pinned
# image on a GitHub runner; they went with those bindings and are recoverable at 59f6732427. Only `swap` stays.
set -u

# swap GIB RECORD: on the runner, with sudo. The reserve keeps the build's own
# disk (tree, image, pixi env, outputs) free when the swap must share /.
swap_up() {
    local want=$1 rec=$2 dir=/ free m cap reserve=30 made f=/mojolearn-build.swap
    mkdir -p "$(dirname "$rec")"
    [[ "$want" =~ ^[0-9]+$ ]] || { echo "swap: GiB must be a number, got '$want'" >&2; return 2; }
    if (( want == 0 )); then { echo "requested_gib=0 made_gib=0"; free -g; } > "$rec"; return 0; fi
    free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
    if [[ -d /mnt ]]; then
        m=$(df -BG --output=avail /mnt | tail -1 | tr -dc 0-9)
        if (( m - 4 > free - reserve )); then dir=/mnt; free=$m; reserve=4; f=/mnt/mojolearn-build.swap; fi
    fi
    cap=$((free - reserve)); (( cap > 0 )) || cap=0
    made=$want; (( made <= cap )) || made=$cap
    if (( made > 0 )); then
        { sudo fallocate -l "${made}G" "$f" && sudo chmod 600 "$f" && sudo mkswap "$f" > /dev/null && sudo swapon "$f"; } \
            || { echo "swap: could not add ${made}G at $f" >&2; made=0; }
    fi
    { echo "requested_gib=$want made_gib=$made file=$f disk=$dir disk_free_gib=$free reserve_gib=$reserve"
      swapon --show; free -g; } | tee "$rec"
    (( made >= want )) || echo "::warning::swap: ${made} of ${want} GiB on $dir; the compile may run out of memory"
    return 0
}
MODE=${1:?swap GIB RECORD}
case "$MODE" in
    swap) swap_up "${2:?GiB}" "${3:?record file}"; exit $? ;;
    shard|assemble|host|ptx-stage)
        echo "gha_release_box: $MODE built the old Python package's bindings, deleted with them (old-python-core r3)" >&2
        exit 2 ;;
    *) echo "usage: gha_release_box.sh swap GIB RECORD" >&2; exit 2 ;;
esac
