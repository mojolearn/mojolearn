#!/bin/bash
# compile_memory_guard.sh <root pid> <record dir>: stop a laptop compile before it takes the machine down.
#
# Why (2026-12-26): the laptop (16 GiB) panicked twice in one day, 15:55 and 19:51, both "userspace watchdog timeout"
# with the memory compressor at 98 to 99 percent of its limit and about 40 swap files. Both panic reports show Apple's
# Metal linker `air-lld` holding 14 to 28 GiB a process. At 19:51 it was linking ONE kernel of unit prep
# (x_prep/device.mojo st_kernel, a 213 KB AIR file: ~/mojolearn-evidence/w947/crash-195120/). A kernel the Metal
# tools cannot digest does not always segfault them: it can make them grow without bound, and macOS has no per-process
# memory limit to set (ulimit -v and -m are not enforced), so the limit is this watcher.
#
# What it does: once a second it reads the processes that descend from <root pid> (tools/compile_slot.sh's own shell)
# and ends ALL of them, the compile fails in words and the slot is freed, when
#   - one Metal tool process (air-lld, metal, metallib, metal-as) holds more than MOJOLEARN_METAL_TOOL_MEM_GB
#     (default 4; the whole decomposition unit, hundreds of kernels, peaked at 5.7 GiB for the WHOLE tree), or
#   - the tree together holds more than MOJOLEARN_COMPILE_MEM_GB (default: the machine's physical memory), or
#     (2026-12-27, measured on unit prep's Metal compile: the mojo compiler's own footprint reached 10 to 12 GiB on
#     this 16 GiB machine with the free-memory level at 66 to 78 percent and swap flat: a footprint counts compressed
#     pages at their full size and the compiler's pages compress well. So for the compiler the footprint alone is no
#     sign of trouble below physical memory; the swap and free-level stops below are the measures of the machine, and
#     the 4 GiB limit of a Metal tool, whose growth did fill swap, is unchanged and is never raised.)
#   Sizes are PHYSICAL FOOTPRINTS (tools/ops/proc_footprint.py), not resident sizes: at 21:30 the same day a link run
#   with the tool limit raised to 8 GiB to measure it showed 3 GiB resident while 20 GiB of swap filled in 15 minutes;
#   the resident size falls as macOS compresses and swaps the pages. For the same reason:
#   - swap in use has grown more than MOJOLEARN_COMPILE_SWAP_GB (default 3) since the compile began, or
#   - the machine's free-memory level (kern.memorystatus_level) is under MOJOLEARN_COMPILE_FREE_FLOOR percent
#     (default 15) on three readings in a row: resident sizes shrink as pages are compressed, so the level is the
#     measure that still moves when the sizes do not; it also covers another session's job on the same laptop.
# It writes what it ended, with the largest process's command line (which names the kernel file), to
# <record dir>/guard-<time>.txt and to stderr. It ends nothing outside the tree. macOS only: a rented box has its own
# cgroup limit. Serial by nature: one watcher for one compile.
# THE MARK (lane w1462, 2027-01-02): a third argument names a file. BEFORE anything is ended, one machine-readable line
# is written there whole (through a rename): `COMPILE_GUARD ended reason=<metal-tool|tree|swap|free-level> limit=<..>
# seen=<..> tree_gib=<GiB> record=<file>`. tools/compile_slot.sh reads it when the compile is over, prints it and exits
# with its own status, so an ended compile is never taken for one that failed by itself or for one that passed.
root=$1; rec=$2; mark=${3:-}
[ -n "$root" ] && [ -n "$rec" ] || { echo "usage: compile_memory_guard.sh <root pid> <record dir>" >&2; exit 2; }
[ "$(uname -s)" = Darwin ] || exit 0
phys_kb=$(( $(/usr/sbin/sysctl -n hw.memsize) / 1024 ))
tool_kb=$(awk -v g="${MOJOLEARN_METAL_TOOL_MEM_GB:-4}" 'BEGIN{printf "%d", g*1048576}')
tree_kb=$(awk -v g="${MOJOLEARN_COMPILE_MEM_GB:-}" -v p="$phys_kb" 'BEGIN{printf "%d", (g==""? p*1.0 : g*1048576)}')
floor=${MOJOLEARN_COMPILE_FREE_FLOOR:-15}
here=$(cd "$(dirname "$0")" && pwd)
swap_mb() { /usr/sbin/sysctl -n vm.swapusage | sed -n 's/.*used = \([0-9]*\).*/\1/p'; }
swap_limit=$(awk -v g="${MOJOLEARN_COMPILE_SWAP_GB:-3}" 'BEGIN{printf "%d", g*1024}')
swap0=$(swap_mb); swap0=${swap0:-0}
low=0
while kill -0 "$root" 2>/dev/null; do
  level=$(/usr/sbin/sysctl -n kern.memorystatus_level 2>/dev/null || echo 100)
  if [ "$level" -lt "$floor" ]; then low=$((low + 1)); else low=0; fi
  machine="free-level|${floor}%|${level}%"  # THE MARK's words when the machine's measures, not the sizes, end it
  grown=$(( $(swap_mb) - swap0 ))
  if [ "$grown" -gt "$swap_limit" ]; then
    low=3; machine="swap|${swap_limit}MiB|${grown}MiB"
    level="$level (swap grew ${grown} MiB since the compile began, limit ${swap_limit})"
  fi
  # one line: why, the largest process, the tree's pids, then the mark's words (reason, limit, seen, the tree's GiB);
  # "ok" when nothing is over a limit
  out=$(/bin/ps -axo pid=,ppid=,rss=,comm= | /usr/bin/python3 "$here/proc_footprint.py" | awk -v root="$root" -v me="$$" -v tool="$tool_kb" -v tree="$tree_kb" \
      -v low="$low" -v level="$level" -v floor="$floor" -v machine="$machine" '
    { pid[NR]=$1; par[$1]=$2; rss[$1]=$3; name=$4; for (i=5;i<=NF;i++) name=name" "$i; n=split(name,a,"/"); nm[$1]=a[n] }
    END {
      inq[root]=1; grew=1
      while (grew) { grew=0; for (i=1;i<=NR;i++) { p=pid[i]; if (!(p in inq) && (par[p] in inq) && p!=me) { inq[p]=1; grew=1 } } }
      total=0; big=0; why=""
      for (p in inq) { if (p==root) continue; total+=rss[p]; if (rss[p]>rss[big]) big=p
        if (nm[p] ~ /^(air-lld|metal|metallib|metal-as)$/ && rss[p]>tool) {
          why=sprintf("Metal tool %s (pid %s) holds %.1f GiB, limit %.1f", nm[p], p, rss[p]/1048576, tool/1048576)
          words=sprintf("metal-tool|%.2fGiB|%.2fGiB", tool/1048576, rss[p]/1048576) } }
      if (why=="" && total>tree) { why=sprintf("the compile holds %.1f GiB, limit %.1f", total/1048576, tree/1048576)
        words=sprintf("tree|%.2fGiB|%.2fGiB", tree/1048576, total/1048576) }
      if (why=="" && low>=3) { why=sprintf("free memory level %s percent, floor %s, three readings", level, floor); words=machine }
      if (why=="") { print "ok"; exit }
      printf "%s|%s|", why, big; for (p in inq) if (p!=root) printf "%s ", p; printf "|%s|%.2f\n", words, total/1048576
    }')
  if [ "$out" != ok ] && [ -n "$out" ]; then
    # (split without a here-string: bash 3.2 writes one to a temporary file, and with the disk full of swap, which is when
    # this runs, every word came out empty and nothing was ended)
    why=${out%%|*}; rest=${out#*|}; big=${rest%%|*}; rest=${rest#*|}; pids=${rest%%|*}; rest=${rest#*|}
    reason=${rest%%|*}; rest=${rest#*|}; limit=${rest%%|*}; rest=${rest#*|}; seen=${rest%%|*}; tree_gib=${rest#*|}
    # (no process of the compile was read, it has not started or `ps` answered nothing: there is nothing to end, so nothing
    # is said to have been ended and the watch goes on)
    if [ -z "${pids// /}" ]; then sleep 1; continue; fi
    mkdir -p "$rec"; f=$rec/guard-$(date +%Y%m%d-%H%M%S).txt
    if [ -n "$mark" ]; then
      echo "COMPILE_GUARD ended reason=$reason limit=$limit seen=$seen tree_gib=$tree_gib record=$f" > "$mark.part" && mv -f "$mark.part" "$mark"
    fi
    { echo "compile_memory_guard: ENDED the compile: $why"
      echo "largest process: $(/bin/ps -o rss=,command= -p "$big" 2>/dev/null | cut -c1-2000)"
      echo "free memory level: $level percent; tree: $pids"; } | tee "$f" >&2
    kill -TERM $pids 2>/dev/null; sleep 2; kill -KILL $pids 2>/dev/null
    exit 0
  fi
  sleep 1
done
