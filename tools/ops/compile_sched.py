#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE ORDER AND THE ACCOUNT OF THE SPLIT LIBRARY'S UNIT COMPILES (lane w57-board, 2026-12-13; the reviewer's
priorities 1 and 5: measure compilation per library, schedule by measured duration under the memory limit).

tools/ops/capi_split.py `build` compiles the front and every unit side by side, one compiler thread each. This module
holds what decides WHEN each of those compiles starts and how each is TIMED, and nothing else:

  time_prefix / usage     the timing wrapper of one compile (/usr/bin/time) and its reading from the unit's log: the
                          compiler's peak resident set, and its own real, user and system seconds
  compiler_seconds        THE DURATION OF A COMPILE (below): the compiler's own seconds, never the elapsed ones
  record / plan_order     THE HISTORY (below): each build writes the compiler seconds of its good compiles, keyed by
                          target, mode and unit, with the toolchain; the next build of that target takes its start
                          order from them
  order                   the start order: longest first; a unit never measured goes before them (it may be the
                          longest), largest estimated memory first; with no measurement at all that is the memory order
  Turn                   the admission discipline under the build's lock: the first waiting unit of the order that
                          fits the memory starts; a later unit passes an earlier one only when the earlier needs more
                          memory and does not fit now (backfill)
  simulate                the same discipline over recorded seconds and peaks: the wall time, the tail (how long only
                          the last library still compiles) and the idle worker seconds of a build that never ran
  unit_text / wall_text   the build's log lines (one per unit, one for the whole build) and their readers
  parse_log               (tools/ops/compile_board.py reads a finished build from its log with these)
  slot_prefix / cmd_slot  THE BOX'S COMPILE CORES (lane w645): on a box job, every library compile of every build waits
                          for one of the box's cores before it starts, the host library's first, then longest first
  simulate_slots / plan   THE PLAN of a job's library builds over those cores: the expected busy cores over time and
                          the job's cap (tools/cpu_central.sh check at submit, tools/ops/cpu_box_checks_job.sh at start)

NOT IN THE LIBRARY'S BUILD KEY, BY CONSTRUCTION. capi_split.py is hashed into every library's build key and every
verify key (capi_split.KEY_BUILD): an edit of it rebuilds every library and re-runs every verify row once. The order
of the compiles, their admission and their timing never change a compiled byte, so they live here, in a file no key
hashes, and a change of the order no longer costs a rebuild. THE RULE THAT KEEPS THAT TRUE: nothing in this module
may change WHAT is compiled. No compiler flag, no compiler environment, no input or output path, no thread count: the
command line is built in capi_split.compile_one and this module only puts /usr/bin/time in front of it, decides the
moment it starts and reads its log afterwards. A change that would touch what is compiled belongs in capi_split.py,
where the key sees it. (The toolchain pin's version is read here only as a LABEL of a history row.)

THE DURATION OF A COMPILE (lane w58-sched, 2026-12-13; the review of wave 57). A unit line's `<n>s` is the seconds of
the compile CALL: with --slot it holds the wait for a compile slot, and on a box whose cores are shared it holds the
time the compiler stood descheduled. Neither is the unit's own cost, so neither may rank it. The history stores, per
compile (`compiler_seconds`):
  * `real`: the compiler's own wall seconds (/usr/bin/time wraps the compiler alone, inside the slot wrapper and
    after the unit's turn, so the slot's wait and the wait for a turn, memory or a worker are not in it). This is the
    reviewer's "real minus wait": in our line the wait is recorded apart (`wait=`) and was never inside `real=`.
  * `cpu`: user + system seconds, taken INSTEAD when the compile ran with one compiler thread and its CPU seconds are
    under its real seconds. With one thread the compiler can use at most one core, so real above CPU is time it did
    not compute: other jobs had its core (box job 0105: 84 percent of a core per library while build-cpu ran beside
    it), or it waited for pages. That time belongs to the build it ran in, not to the unit, and the next build will
    not repeat it. When CPU is ABOVE real (a phase that used more threads, the linker) real is the wall the next
    build will see, and it is kept. With more than one compiler thread CPU over the thread count would assume every
    phase is parallel, which it is not: real is kept.
  * `elapsed`: a row of a log written before the compiler's seconds were captured (no user=/sys=/real=). Its call
    seconds are used AS THEY ARE and the row is marked `elapsed`; the build's order line names the units ranked by
    such rows. The next good compile of the unit replaces the row.

THE HISTORY IS TARGET-SPECIFIC (same review). Before, a build without --peaks and without its own peaks.tsv ranked
its units by the newest peaks.tsv of the checkout, whatever column wrote it, and two columns built into one directory
(the Apple build: host, then metal, into one libs/) share one peaks.tsv, so the metal build was ranked by the host
build's seconds. Now the seconds that rank a build come only from `compile_history.tsv` rows, each keyed by target
(host, metal, sm_80, sm_89, gfx942), mode and unit and carrying the toolchain it was compiled with. A build takes,
per unit, the best row of: (0) its target, its mode and its toolchain; (1) its target and mode, another toolchain;
(2) its target, another mode; the newest row within a rank. NEVER a row of another target: with none of the three, the
unit counts as never measured, and with no row at all the build falls back to the memory order. peaks.tsv keeps its
five columns and its readers (the MEMORY plan); it ranks nothing any more, and for the memory plan too a unit's
peak of this target and mode in the history comes before a peaks.tsv that does not say which column wrote it
(`target_peaks`; an explicit --peaks is taken as given). A build writes its rows into its out
directory's compile_history.tsv and, when MOJOLEARN_COMPILE_HISTORY names a file, into that file too (the laptop's
Apple builds go into a new directory per commit: the variable is what carries their history from one to the next);
a build reads both, the history beside a --peaks file, and every compile_history.tsv under the checkout's build/.
One row per (target, mode, unit), replaced by the unit's next good compile: the file cannot pile up.

    compile_sched.py seed --log LOG [--log LOG ...] --out FILE [--toolchain LABEL] [--threads N]
    compile_sched.py show --target T [--mode M] [--history FILE ...] [--out-dir DIR] [--only]
    compile_sched.py slot -- <compile command>      (put in front of each compile by time_prefix; never by hand)
    compile_sched.py plan --cores N [--build T:M:P ...] [--units-map FILE] [--history FILE ...] [--only]
                          [--tests-s S] [--staging-s S] [--margin X] [--programs TARGET:FILE ...] [--record FILE]
                          [--budget-gib G] [--shapes FILE]
                                                    the PLAN lines (THE CHECK PROGRAMS IN THE PLAN, THE BOXES), then
                                                    `CAP <minutes>`
    compile_sched.py hold --name N [--took S]       ONE TOTAL: hold one of the box's compile cores until stdin closes
    compile_sched.py lib-peaks --history F --target T --mode M --out FILE   a library's peaks.tsv from THE HISTORY

`seed` writes history rows from finished builds' logs (their header line names the target and the mode; lines without
the compiler's seconds become `elapsed` rows), so builds that ran before the history existed still rank the next one.
`show` prints the rows a build of that target would rank by and their rank. The orchestrator runs them.

SERIAL BY NATURE: every function here is a few dictionary operations per unit (26 units) or one small file read; the
work they order is the parallel part (capi_split `build`: one thread per unit, each a compiler process). Stdlib only.
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import statistics
import sys
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # no flock on this platform: the history is then written without the directory's lock
    fcntl = None

REPO = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------- the timing wrapper of one compile

#: GNU time's format: the peak resident set (kB) as before, and one more line with the compiler's elapsed, user and
#: system seconds (`\n` is GNU time's own escape). The capture costs nothing: /usr/bin/time already wrapped every
#: compile for the peak, and the kernel keeps these counters for every process either way.
GNU_FORMAT = "MOJOLEARN_PEAK_KB %M\\nMOJOLEARN_TIME %e %U %S"
_PEAK_KB = re.compile(r"MOJOLEARN_PEAK_KB (\d+)")
_GNU_TIME = re.compile(r"MOJOLEARN_TIME ([0-9.]+) ([0-9.]+) ([0-9.]+)")
_BSD_PEAK = re.compile(r"(\d+)\s+maximum resident set size")
_BSD_TIME = re.compile(r"^\s*([0-9.]+) real\s+([0-9.]+) user\s+([0-9.]+) sys\s*$", re.M)


def time_prefix(platform=None, have_time=None, environ=None):
    """What goes in front of one compile's command: GNU time with GNU_FORMAT on Linux, the BSD `time -l` report on
    macOS (it prints real, user and sys with the peak), nothing where /usr/bin/time is absent; and, first, THE BOX'S
    COMPILE CORES wrapper when the build's environment names the box's slots (`slot_prefix`, below; nothing
    otherwise, so the laptop and every caller that sets nothing get exactly the prefix of before)."""
    platform = sys.platform if platform is None else platform
    have = Path("/usr/bin/time").is_file() if have_time is None else have_time
    timing = [] if not have else (["/usr/bin/time", "-l"] if platform == "darwin"
                                  else ["/usr/bin/time", "-f", GNU_FORMAT])
    return slot_prefix(environ) + timing


# ---------------------------------------------------------------- THE BOX'S COMPILE CORES

#: THE BOX'S COMPILE CORES (lane w645, 2026-12-23; round 5 on the rented CPU box). Each split library build
#: (capi_split.py build) starts up to one compile per unit at once, its admission by memory only, and the box job ran
#: three of them side by side (the host library and the two fast GPU libraries): 75 one-thread compilers on 32 cores.
#: Nothing finished early, and the compilers' own CPU seconds rose about twentyfold (sm_80 fast formats: 85 user
#: seconds recorded in THE HISTORY, 1,700 in round 5; linalg 309 and 5,700), so after the job's 180-minute cap 7 of
#: 75 libraries had finished. Now every library compile of a box job waits, before /usr/bin/time and the compiler
#: start, for one of the box's compile cores: a lock file of `<slots dir>/slot.<i>`, i < MOJOLEARN_COMPILE_SLOTS (the
#: job's cores), held for the compile's life and released when its process ends, so at most that many library
#: compilers run at once on the box, whatever builds they belong to. Waiting compiles take the free cores in the
#: order (MOJOLEARN_COMPILE_PRIORITY, the host library 0 before the GPU-target libraries 1; then a unit never measured
#: first; then THE HISTORY's compiler seconds of the unit for its target and mode, longest first; then arrival), so
#: the host library, which the native checks, the adapters and the verify smoke need, gets the cores first and
#: finishes as early as alone, and the GPU-target libraries take what it leaves. The variables are set by the box job
#: (tools/ops/cpu_box_checks_job.sh) for its library units only; unset, nothing waits. NOT IN ANY KEY, BY THE RULE
#: OF THIS MODULE: the wrapper decides when the compile starts and changes nothing of it (its command line, its
#: environment and its working directory are passed through as they are; the wrapper writes nothing in the staging
#: directory: `-B`, no byte code). The compile's admission by memory stays capi_split's (MemoryGate): a unit admitted
#: and waiting here holds its memory reservation while it waits (on the box, 85 percent of 503 GB against about
#: 100 GiB for every unit of the three libraries at once: the cores bind, not the memory). The unit line's call
#: seconds (`<n>s`) then hold the wait, as they hold --slot's; THE HISTORY ranks by the compiler's own seconds, which
#: do not. A wrapper that is told TERM while it waits leaves at once; while its compile runs it passes the signal on.
SLOTS_DIR_ENV = "MOJOLEARN_COMPILE_SLOTS_DIR"
SLOTS_ENV = "MOJOLEARN_COMPILE_SLOTS"
PRIORITY_ENV = "MOJOLEARN_COMPILE_PRIORITY"
#: seconds between two looks of a waiting compile at the free cores (a library compile takes minutes to an hour)
SLOT_POLL_S = 1.0


def slot_prefix(environ=None):
    """[] unless the environment names the box's slots directory (SLOTS_DIR_ENV); then the wrapper that waits for a
    compile core and runs the rest of the command line (`compile_sched.py slot -- <command>`)."""
    env = os.environ if environ is None else environ
    if not env.get(SLOTS_DIR_ENV):
        return []
    return [sys.executable or "python3", "-B", str(Path(__file__).resolve()), "slot", "--"]


def cores_here():
    """The cores this process may use (its affinity, else the machine's)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


#: capi_split.library_suffix: "" for the host, else _<target>_<mode> (a target may hold "_": sm_80)
_UNIT_FILE = re.compile(r"^libmojolearn_(?:unit_([a-z]+)|(core))((?:_(?:sm_[0-9]+[a-z]*|[a-z0-9]+)_(?:identical|fast))?)"
                        r"\.(?:so|dylib)$")


def compile_unit(argv):
    """(unit, target, mode, out path) of a compile's command line: the library it writes (`-o`), named as capi_split.py
    names it (libmojolearn_core<suffix> is "front", libmojolearn_unit_<unit><suffix> a unit; the suffix
    _<target>_<mode>, none for the host), the host's mode from the identical define capi_split.IDENTICAL_DEFINES puts
    on every identical build. ("?", "?", "?", None) when the command writes no such library."""
    argv = list(argv)
    out = None
    for i, word in enumerate(argv[:-1]):
        if word == "-o":
            out = Path(argv[i + 1])
    got = _UNIT_FILE.match(out.name) if out is not None else None
    if not got:
        return "?", "?", "?", out
    name = got.group(1) or "front"
    suffix = got.group(3)
    if suffix:
        target, mode = suffix[1:].rsplit("_", 1)
    else:
        target = "host"
        mode = "identical" if any("MOJOLEARN_NUMERIC_IDENTICAL=1" in w for w in argv) else "fast"
    return name, target, mode, out


def slot_rank(priority, took, arrival_ns):
    """The order in which waiting compiles take free cores (module note THE BOX'S COMPILE CORES): priority, a unit
    never measured (`took` None) first, then the longest recorded compile, then the earliest arrival. A LONG COMPILE
    (LONG_COMPILE_S) of a later priority ranks with the CPU check programs."""
    priority = int(priority)
    if took is not None and float(took) >= LONG_COMPILE_S:
        priority = min(priority, PRIORITY_CHECK_PROGRAMS)
    return (priority, 0 if took is None else 1, -float(took or 0.0), int(arrival_ns))


def _alive(pid):
    """Whether the waiter or holder `pid` still lives: the process is there and, where /proc says, it is a wrapper of
    this module (an entry left by a killed wrapper whose pid another process took is gone, never a waiter for ever)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:
        cmdline = Path("/proc/%d/cmdline" % pid).read_bytes()
    except OSError:
        return True   # no /proc (macOS): the pid alone
    return b"compile_sched.py" in cmdline or pid == os.getpid()


def read_entries(directory):
    """{pid: fields} of the live entries of a slots subdirectory ("wait" or "run"): one file per process, named by its
    pid, holding tab-separated fields; the entry of a process that is gone is removed where it is found."""
    out = {}
    d = Path(directory)
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        if not _alive(pid):
            try:
                (d / name).unlink()
            except OSError:
                pass
            continue
        try:
            out[pid] = (d / name).read_text().rstrip("\n").split("\t")
        except OSError:
            continue
    return out


def _write_entry(path, fields):
    tmp = path.with_name(".%s.tmp" % path.name)
    tmp.write_text("\t".join(str(f) for f in fields) + "\n")
    os.replace(tmp, path)


def _try_slot(directory, i):
    """An open descriptor holding slot i's lock, or None when another compile holds it."""
    fd = os.open(str(Path(directory) / ("slot.%d" % i)), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def free_slots(directory, slots):
    """The slots no compile holds now (each tried and let go: a reading, another waiter may take one first)."""
    out = []
    for i in range(slots):
        fd = _try_slot(directory, i)
        if fd is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            out.append(i)
    return out


#: THE CHECK PROGRAMS' COMPILES ON THE SAME CORES (audit w645a). The box job's native check programs (and the C
#: library's -O0 compile check) are `pixi run mojo build` lines of tools/ops/native_testsuite.sh and capi_build.sh,
#: which run beside the library builds and do not pass through this wrapper. They are not made to wait for a core:
#: native_testsuite.sh times each program from before its `pixi run` (NC_TS_COSTS), and the next plan sizes the check
#: programs from those seconds (tools/ops/native_testsuite_groups.py PROGRAMS SIZED FOR WALL TIME), so a wait inside
#: the timed span would split the programs otherwise and move their keys; and that script is a FAST_BUILD_INPUTS file
#: of tools/ops/check_tiers.py, whose edit compiles every fast program again. Instead a library compile counts them:
#: it takes a free core only while the cores its peers hold plus the running `mojo build` processes that write no
#: library (`compile_unit` names none) at a nice below FOREIGN_NICE number fewer than the box's cores. So the checks
#: never wait, their seconds stay their own, and the library compiles fill exactly the cores they leave. The GPU-target
#: fast check programs run at nice 10 (cpu_box_checks_job.sh run_unit), below every check and test as the GPU-target
#: libraries are, and are not counted. Read from /proc only when this waiter would otherwise take a core (a few times
#: per freed core, not per poll); where there is no /proc (macOS), none are counted, the wrapper of before.
#: ON A BOX JOB THIS COUNT IS REPLACED (audit w670a): the check programs now hold slots themselves (`hold`) and the box
#: scheduler's dealt cores are counted instead (ONE TOTAL OF COMPILERS AND TESTS ON THE BOX, below); this count stays
#: for a caller whose environment names no jobs directory.
FOREIGN_NICE = 10


def foreign_compiles(proc="/proc"):
    """How many running `mojo build` processes write no library and run at a nice below FOREIGN_NICE (module note
    above): the check programs' compiles, which hold cores of the box no slot names."""
    try:
        names = os.listdir(proc)
    except OSError:
        return 0
    count = 0
    for name in names:
        if not name.isdigit():
            continue
        try:
            argv = [w.decode(errors="replace") for w in Path(proc, name, "cmdline").read_bytes().split(b"\0") if w]
        except OSError:
            continue
        if len(argv) < 2 or os.path.basename(argv[0]) != "mojo" or argv[1] != "build":
            continue
        if compile_unit(argv)[1] != "?":
            continue   # a library compile: the core it holds is a slot
        try:
            nice = int(Path(proc, name, "stat").read_text().rsplit(")", 1)[1].split()[16])
        except (OSError, ValueError, IndexError):
            nice = 0
        if nice < FOREIGN_NICE:
            count += 1
    return count


def take_slot(directory, slots, me, rank, poll=SLOT_POLL_S, clock=time.sleep, others=foreign_compiles):
    """Wait for a compile core (module note THE BOX'S COMPILE CORES): this process's entry `me` (its pid) waits in
    <directory>/wait with its `rank`; a waiter takes a free core when fewer waiters rank before it than cores are free,
    the cores the check programs' compiles hold (`others`, THE CHECK PROGRAMS' COMPILES ON THE SAME CORES) not counted
    as free. Returns (the descriptor holding the core's lock, its index). The waiting entry is removed by the caller."""
    directory = Path(directory)
    while True:
        waiting = read_entries(directory / "wait")
        ahead = 0
        for pid, fields in waiting.items():
            if pid == me:
                continue
            try:
                theirs = slot_rank(fields[0], None if fields[1] == "-" else float(fields[1]), fields[2])
            except (IndexError, ValueError):
                continue
            if theirs < rank:
                ahead += 1
        free = free_slots(directory, slots)
        if ahead < len(free) and ahead < len(free) - others():
            for i in free[ahead:] + free[:ahead]:
                fd = _try_slot(directory, i)
                if fd is not None:
                    return fd, i
        clock(poll)


def cmd_slot(a):
    """`slot -- <command>`: THE BOX'S COMPILE CORES' wrapper of one compile (module note): wait for a core, run the
    command, pass its exit on (a signal's as 128 + its number)."""
    import signal
    import subprocess
    argv = list(a.command)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        print("compile_sched slot: no command", file=sys.stderr)
        return 2
    env = os.environ
    directory = Path(env.get(SLOTS_DIR_ENV, ""))
    if not env.get(SLOTS_DIR_ENV) or fcntl is None:
        return subprocess.call(argv)
    try:
        slots = int(env.get(SLOTS_ENV) or 0) or cores_here()
        priority = int(env.get(PRIORITY_ENV) or 0)
    except ValueError:
        slots, priority = cores_here(), 0
    name, target, mode, out = compile_unit(argv)
    took = None
    if out is not None and target != "?":
        row = history_for(target, mode, out.parent, REPO).get(name)
        took = row["compiler_s"] if row else None
    arrival = time.time_ns()
    me = os.getpid()
    for sub in ("wait", "run"):
        (directory / sub).mkdir(parents=True, exist_ok=True)
    waiting, running = directory / "wait" / str(me), directory / "run" / str(me)
    state = {"proc": None}

    def on_signal(signum, _frame):
        if state["proc"] is not None:
            state["proc"].send_signal(signum)
        else:
            raise SystemExit(128 + signum)

    before = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    held = None
    try:
        _write_entry(waiting, [priority, "-" if took is None else "%.2f" % took, arrival, name, target, mode, out or "-"])
        held, index = take_slot(directory, slots, me, slot_rank(priority, took, arrival),
                                others=box_others(priority, directory, env))
        _write_entry(running, [name, target, mode, out or "-", index, int(time.time())])
        waiting.unlink(missing_ok=True)
        state["proc"] = subprocess.Popen(argv)
        rc = state["proc"].wait()
        return 128 - rc if rc < 0 else rc
    finally:
        waiting.unlink(missing_ok=True)
        running.unlink(missing_ok=True)
        if held is not None:
            os.close(held)  # the core is free for the next waiting compile
        for sig, handler in before.items():
            signal.signal(sig, handler)


#: ONE TOTAL OF COMPILERS AND TESTS ON THE BOX (audit w670a, 2026-12-23). Round 6 (main tier, one 32-vCPU box): the
#: library's compiles took these slots, but build-cpu's check programs and the two GPU-target fast check sets ran their
#: own compile workers (up to the box's cores each, native_testsuite_groups.py compile), link-cpu its linked compiles
#: and the box scheduler its test slices, each counted in a tier of its own (lane w670's doubt: "cores are capped per
#: tier, not in total"), and the CPU check programs, which gate the tier's verdict, got 3 of 39 compiles running while
#: the compile-only GPU-target sets ran 4 each. Now EVERY compile of a box job takes one of these slots: the library's
#: through `slot` (above), each check program's through `hold` (below, taken by native_testsuite_groups.py compile
#: BEFORE its memory admission, so a compile waiting for a core reserves no memory and its recorded seconds hold no
#: wait), and the box scheduler deals its other units (the linked compiles, the test slices, the adapters) the cores no
#: slot holds (tools/ops/box_mem_sched.sh THE FREE CORES). The slots then count those dealt cores as held
#: (`dealt_cores`: <MOJOLEARN_BOX_JOBS_DIR>/<tag>-<unit> "<pid> <cores> ...", the scheduler's own record), and a unit
#: of the scheduler that waits for cores posts how many it needs (`wanted_cores`: <slots dir>/want/<tag> "<pid> <cores>"),
#: which every waiter of priority 1 or more leaves free. THE ORDER OF WORK, the result soonest: priority 0 the host
#: library (everything else needs it); 1 the CPU check programs, whose tests wait for each and gate the verdict, beside
#: the tests themselves (a waiting test slice is served before a new compile); 2 the GPU-target fast libraries; 3 the
#: GPU-target fast check programs (compile-only evidence, in the cores the rest leave). So the sum of compilers and test
#: workers on the box is at most its cores at every decision (a compile is never stopped: a lower-priority one that
#: started before a higher one arrived runs to its end, and no new one starts while the higher one waits). Without the
#: jobs directory (another caller, the laptop) the count is `foreign_compiles`, as before.
BOX_JOBS_ENV = "MOJOLEARN_BOX_JOBS_DIR"
#: the priorities of THE ORDER OF WORK (the box job passes them as MOJOLEARN_COMPILE_PRIORITY)
PRIORITY_HOST_LIBRARY, PRIORITY_CHECK_PROGRAMS, PRIORITY_FAST_LIBRARIES, PRIORITY_FAST_PROGRAMS = 0, 1, 2, 3
#: LONG COMPILES START EARLY WHATEVER THEIR PRIORITY (lane w873, 2026-12-25). A compile is one thread, so a long one
#: started late is the job's tail alone. In round r41 the GPU-target libraries' longest (sm_80 nnseq 1,519 s, nnrt
#: 1,011 s, trees 1,169 s; gfx942 nnrt 1,603 s, nnseq 1,486 s) waited behind every check program, 20 s ones included.
#: From this many recorded seconds a compile of priority 2 or 3 ranks with the CPU check programs, the longest first
#: among them all; the short compiles, each a few minutes at most, are then what fills the cores at the end. The host
#: library (0) stays first: the checks that open it, the adapters and the verify smoke wait for it. Ten minutes: about
#: a sixth of a full round's wall on 32 cores, so what may still start late can only add a small tail
LONG_COMPILE_S = 600.0


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _pid_counts(directory):
    """[(pid, count)] of the live "<pid> <count> ..." files of `directory` (whitespace separated; a file whose pid is
    gone or that does not parse is skipped, never removed here: the box scheduler owns these files)."""
    out = []
    try:
        names = os.listdir(directory)
    except OSError:
        return out
    for name in names:
        try:
            fields = (Path(directory) / name).read_text().split()
            pid, count = int(fields[0]), int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
        if count > 0 and _pid_alive(pid):
            out.append((pid, count))
    return out


def dealt_cores(jobs_dir):
    """The cores the box scheduler dealt to its running units (module note ONE TOTAL)."""
    return sum(n for _pid, n in _pid_counts(jobs_dir)) if jobs_dir else 0


def wanted_cores(slots_dir):
    """The cores the box scheduler's units waiting for cores need (module note ONE TOTAL)."""
    return sum(n for _pid, n in _pid_counts(Path(slots_dir) / "want")) if slots_dir else 0


def box_others(priority, slots_dir, environ=None, proc="/proc"):
    """The `others` of take_slot for a waiter of `priority` (module note ONE TOTAL): the cores the box scheduler dealt,
    and those its waiting units want unless the waiter is the host library (priority 0); `foreign_compiles` when the
    environment names no jobs directory."""
    env = os.environ if environ is None else environ
    jobs = env.get(BOX_JOBS_ENV, "")
    if not jobs:
        return lambda: foreign_compiles(proc)
    return lambda: dealt_cores(jobs) + (wanted_cores(slots_dir) if int(priority) >= 1 else 0)


def cmd_hold(a):
    """`hold --name N [--took S]`: ONE TOTAL's slot for a compile that its caller runs itself (native_testsuite_groups.py
    compile, one per check program): wait for a core in the order (MOJOLEARN_COMPILE_PRIORITY, then `--took`, the
    caller's estimate, longest first, then arrival), print `held <index>` and keep the core until standard input closes
    (the caller closes it when its compile ends, or dies). Without the slots in the environment: `held -1` at once."""
    import signal
    env = os.environ
    if not env.get(SLOTS_DIR_ENV) or fcntl is None:
        print("held -1", flush=True)
        sys.stdin.read()
        return 0
    directory = Path(env[SLOTS_DIR_ENV])
    try:
        slots = int(env.get(SLOTS_ENV) or 0) or cores_here()
        priority = int(env.get(PRIORITY_ENV) or 0)
    except ValueError:
        slots, priority = cores_here(), 0
    took = a.took if a.took is not None and a.took >= 0 else None
    arrival = time.time_ns()
    me = os.getpid()
    for sub in ("wait", "run"):
        (directory / sub).mkdir(parents=True, exist_ok=True)
    waiting, running = directory / "wait" / str(me), directory / "run" / str(me)

    def on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, on_signal)
    held = None
    try:
        _write_entry(waiting, [priority, "-" if took is None else "%.2f" % took, arrival, a.name, "check", "-", "-"])
        held, index = take_slot(directory, slots, me, slot_rank(priority, took, arrival),
                                others=box_others(priority, directory, env))
        _write_entry(running, [a.name, "check", "-", "-", index, int(time.time())])
        waiting.unlink(missing_ok=True)
        print("held %d" % index, flush=True)
        sys.stdin.read()   # until the caller closes it: its compile ended (or it is gone)
        return 0
    finally:
        waiting.unlink(missing_ok=True)
        running.unlink(missing_ok=True)
        if held is not None:
            os.close(held)


def running_units(directory):
    """{pid: (unit, target, mode, out path)} of the library compiles holding a core of the box now."""
    out = {}
    for pid, fields in read_entries(Path(directory) / "run").items():
        if len(fields) >= 4:
            out[pid] = tuple(fields[:4])
    return out


def usage(text):
    """The compiler's account read from one unit's log: {"peak_gib", "real_s", "user_s", "sys_s"}, each -1.0 when the
    log does not hold it (no /usr/bin/time, or a log written before the seconds were captured). The last report of
    the log is the compile's."""
    out = {"peak_gib": -1.0, "real_s": -1.0, "user_s": -1.0, "sys_s": -1.0}
    found = _PEAK_KB.findall(text)
    if found:
        out["peak_gib"] = int(found[-1]) / 1048576.0
    found = _BSD_PEAK.findall(text)
    if found:
        out["peak_gib"] = int(found[-1]) / float(1 << 30)
    found = _GNU_TIME.findall(text) or _BSD_TIME.findall(text)
    if found:
        out["real_s"], out["user_s"], out["sys_s"] = (float(v) for v in found[-1])
    return out


# ---------------------------------------------------------------- the order

def compiler_seconds(seconds, real_s=-1.0, user_s=-1.0, sys_s=-1.0, threads=1):
    """(the seconds that rank a compile, their basis) by THE DURATION OF A COMPILE (module note): ("real" | "cpu" |
    "elapsed"). `seconds`: the compile call's; `real_s`, `user_s`, `sys_s`: the compiler's own, -1 when not read;
    `threads`: the compiler threads the compile ran with."""
    if real_s is None or real_s < 0:
        return float(seconds), "elapsed"
    if threads == 1 and user_s is not None and sys_s is not None and user_s >= 0 and sys_s >= 0:
        cpu = float(user_s) + float(sys_s)
        if 0 < cpu < real_s:
            return cpu, "cpu"
    return float(real_s), "real"


#: the history a build leaves in its out directory, and the variable that names one more file (module note)
HISTORY_NAME = "compile_history.tsv"
HISTORY_ENV = "MOJOLEARN_COMPILE_HISTORY"
#: one row per (target, mode, unit). compiler_s and basis: `compiler_seconds`; seconds: the compile call's; real_s,
#: user_s, sys_s, wait_s: the unit line's fields (-1: not recorded); threads: the compiler threads; when: the epoch
#: second the row was written (a seeded row: its log's); host: where it ran, for the reader (never matched on);
#: shape: THE UNIT'S SHAPE it was measured at (below), "" when the build knew none
HISTORY_COLUMNS = ("target", "mode", "unit", "toolchain", "compiler_s", "basis", "seconds", "real_s", "user_s",
                   "sys_s", "wait_s", "threads", "peak_gib", "host", "when", "shape")
_HISTORY_NUMBERS = ("compiler_s", "seconds", "real_s", "user_s", "sys_s", "wait_s", "threads", "peak_gib", "when")
_HISTORY_WHOLE = ("seconds", "threads", "when")
_PIN = re.compile(r'^\s*mojo\s*=\s*"[=<>~!\s]*([0-9][^"\s,]*)', re.M)
#: the ranks of a history row for a build (module note THE HISTORY IS TARGET-SPECIFIC), in words for the order line
TIERS = ("this toolchain", "another toolchain", "another mode")


#: THE CARRIED MEASUREMENT AND THE UNIT'S SHAPE (lane w873, 2026-12-25). Round r41 (32 cores, budget 202.7 GiB) sat at 6
#: to 9 busy cores for 29 minutes, then at 3 for 25: the memory was reserved, not used. The unit `prep` had compiled at
#: 56 to 58 GiB in round r40; the change under test cut it into eight units (stagebase .. stagelast), it now compiles
#: at 1.0 GiB for the host and 9.5 for the GPU targets, and it kept its NAME, so its old figure was carried to it in
#: four places: this history (prep est 56.1 and 58.0), the box scheduler's class rows (lib-cpu 56.1, build-cpu 58.4,
#: fastlib 58.0 GiB held for the units' whole lives), the library's claim, and the check programs' record (24 of 113
#: programs, those importing the code that was cut out, at 58 to 62 GiB each: three at a time, measured 0.3 to 5 GB).
#:
#: So a measurement is carried only to the unit it measured. THE SHAPE of a library, or of a check, is a digest of what
#: a cut changes: the seam modules of the split's front overlay its staged closure reaches (the only way code leaves a
#: unit: a new seam, or a seam that calls other units) and the unit's own rows in the map. An ordinary edit, or a new
#: ordinary module, keeps the shape. A routing table of the overlay (not named seam_*) counts by name only: it names
#: every unit and would move with each unit added. The shapes of a job are one JSON file, {library: shape}, written
#: by `verdict_table.py keys` from its one walk of the staged library (else by unit_store.py from its own) and named by
#: MOJOLEARN_UNIT_SHAPES; each good compile writes its shape into its row. A row of another shape neither plans memory
#: nor ranks: the unit is never measured, takes UNMEASURED_PEAK_GIB, and both are said. A row with no shape is taken
#: when it is of round r41 or later (SHAPE_SINCE: the last rows written without one measured the units as they were cut
#: then), never when older. With no shapes file (the laptop, a hand-run build) rows are matched as before.
#:
#: WHERE IT LIVES: $CPU_CHECKS_HOME/compile_history.tsv on the box (MOJOLEARN_COMPILE_HISTORY), a copy in every job's
#: results (keep_records, every ten minutes and on TERM) and so in R2; tools/cpu_central.sh `up` calls restore_ship, which
#: writes the newest persisted job's copy into a new box before any job. The check programs' record
#: (ts-cache/compile-costs.tsv and, beside it, compile-costs.tsv.shapes) travels the same way.
#:
#: NOT LOWERED WHILE A COMPILE RUNS. A reservation falls when its compile ends (capi_split.MemoryGate.finish), not when
#: the compile seems to have peaked: the peak comes in the last passes (box job cpc1-0102: compiles at 10 to 12 GB after
#: 30 minutes peaked at 21 to 25 GB), so a lower reading says nothing safe, and only the ended process has a known peak.
SHAPES_ENV = "MOJOLEARN_UNIT_SHAPES"
SHAPE_SINCE = 1798201287.0
#: THE RESERVATION OF A COMPILE NEVER MEASURED AT ITS PRESENT SHAPE (lane w976, 2026-12-28): the MEDIAN of the measured
#: ones of its build's target and mode, as `plan_seconds` counts its seconds; with no measurement at all this, GiB: the
#: largest of the three columns' medians in round r50's history (host 1.15 of 72 libraries, sm_80 1.93, gfx942 1.97),
#: rounded up. It was 10 GiB each, the largest compile ever: round r50 reserved its first plan at 72 x 10 against a 202
#: GiB budget (20 compiles at once on 32 cores, 2,160 idle core minutes by its own PLAN line), and the 13 unmeasured of
#: its build at 130 GiB for libraries that peaked at 0.4 to 1.3. It bounds how many start, never what one may use: the
#: gate reads the free memory again at every admission (capi_split.MemoryGate), the budget is 85 percent of the
#: allocation, and a unit that failed is never reserved below what it reached
UNMEASURED_PEAK_GIB = 2.0
#: a recorded check program whose peak is over this many times its library's largest measured compile measured another cut
#: of the library (tools/ops/native_testsuite_groups.py FRONT_STALE_FACTOR says from which record)
OTHER_CUT_FACTOR = 6.0
#: what a measured peak is reserved with: a compile's peak repeats within 1 percent (native_testsuite_groups.py
#: PEAK_MARGIN, the same 5 percent for the check programs)
PEAK_MARGIN = 0.05


def seam_shape(files, callees, own=()):
    """THE SHAPE of one closure: `files` (staged paths) against `callees` ({overlay module: the units it calls}, every
    overlay module a key), and the caller's `own` words."""
    import hashlib
    words = []
    for path in sorted(set(files) & set(callees)):
        named = str(path).rsplit("/", 1)[-1].startswith("seam_")
        words.append("%s>%s" % (path, ",".join(sorted(callees[path])) if named else "*"))
    return hashlib.sha256("\n".join(words + sorted(own)).encode()).hexdigest()[:12]


def unit_shapes(m, closures, callees):
    """{library ("front" and each unit): its shape} of the unit map `m`, from the staged `closures` ({library: the files
    it reads}) and `callees` (check_tiers.seam_callees)."""
    import json
    calls = {path: set(callees.get(path) or ()) for path in ((m.get("front") or {}).get("overlay") or {})}
    rows = {u["unit"]: u for u in m.get("units", [])}
    out = {}
    for name, files in closures.items():
        entry = rows.get(name, {})
        own = ["%s=%s" % (k, json.dumps(entry[k], sort_keys=True))
               for k in ("root", "member_rows", "function_rows", "families") if k in entry]
        out[name] = seam_shape(files, calls, own)
    return out


def read_shapes(path):
    """{library: shape} of a shapes file; None when there is none (rows are then matched without shapes)."""
    import json
    if not path:
        return None
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return {str(k): str(v) for k, v in doc.items()} if isinstance(doc, dict) and doc else None


def shape_moved(row, shapes):
    """Whether a history row measured another cut of its unit than `shapes` holds (block note above)."""
    now = (shapes or {}).get(row.get("unit"))
    if not now:
        return False
    had = row.get("shape") or ""
    return had != now if had else float(row.get("when", 0.0)) < SHAPE_SINCE


def toolchain(repo=REPO):
    """The toolchain a build of the checkout `repo` compiles with, as a history row's label: "mojo-<version>" read
    from the pin in its pixi.toml (`mojo = "==1.2.0"`), "?" when the file or the line is not there. No process runs.
    "?" never counts as the same toolchain as anything, itself included."""
    try:
        got = _PIN.search((Path(repo) / "pixi.toml").read_text(errors="replace"))
    except OSError:
        return "?"
    return "mojo-" + got.group(1) if got else "?"


def host_label():
    """Where a history row was measured, for the reader: "<platform>-<machine>-<cores>c"."""
    return "%s-%s-%dc" % (sys.platform, platform.machine() or "?", os.cpu_count() or 0)


def read_history(path):
    """The rows of a compile_history.tsv, each a dict of its header's columns with the numeric ones as floats; [] when
    the file is absent or is not one. A row that does not parse is left out; a column a later version adds is kept."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines() if path else []
    except OSError:
        return []
    rows, header = [], None
    for raw in lines:
        if raw.startswith("#") or not raw.strip():
            continue
        cols = raw.split("\t")
        if header is None:
            header = cols
            if not {"target", "mode", "unit", "compiler_s"} <= set(header):
                return []
            continue
        if len(cols) != len(header):
            continue
        row = dict(zip(header, cols))
        try:
            for key in _HISTORY_NUMBERS:
                if row.get(key, "") == "":
                    row.pop(key, None)  # a column this row's writer did not have: absent, not zero
                else:
                    row[key] = float(row[key])
        except ValueError:
            continue
        if "compiler_s" in row:
            rows.append(row)
    return rows


def history_text(rows):
    """A compile_history.tsv's text: HISTORY_COLUMNS (then any other column the rows carry), the rows by target, mode
    and unit."""
    extra = sorted({key for row in rows for key in row} - set(HISTORY_COLUMNS))
    columns = list(HISTORY_COLUMNS) + extra
    out = ["# THE COMPILER SECONDS OF EACH LIBRARY'S LAST GOOD COMPILE (tools/ops/compile_sched.py: THE HISTORY). One",
           "# row per target, mode and unit, replaced by the unit's next good compile. basis: real = the compiler's own",
           "# wall; cpu = its user + system seconds (one thread, under its wall); elapsed = the call's seconds of a row",
           "# without the compiler's own. Rows of one target rank only builds of that target.",
           "\t".join(columns)]

    def cell(key, value):
        if isinstance(value, float):
            return "%d" % value if key in _HISTORY_WHOLE else "%.2f" % value
        return str(value)

    for row in sorted(rows, key=lambda r: (str(r.get("target")), str(r.get("mode")), str(r.get("unit")))):
        out.append("\t".join(cell(key, row.get(key, "")) for key in columns))
    return "\n".join(out) + "\n"


def merge_history(path, new):
    """Write `new` rows into the history at `path`: a row there with a new row's (target, mode, unit) is replaced, every
    other row is kept. Under the directory's lock (two columns that build side by side into one directory, or into
    the file MOJOLEARN_COMPILE_HISTORY names, do not lose each other's rows) and through a rename (a reader never
    sees half a file, and a scratch directory that holds the file as a hard link of a store's, as
    tools/ops/native_fault_runner.py scratch_library makes them, never writes the store's). Raises OSError when the
    file cannot be written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    held = os.open(str(path.parent), os.O_RDONLY)
    try:
        if fcntl is not None:
            fcntl.flock(held, fcntl.LOCK_EX)
        latest = {(r["target"], r["mode"], r["unit"]): r for r in new}  # two rows of one key in `new`: the later
        kept = [r for r in read_history(path) if (r.get("target"), r.get("mode"), r.get("unit")) not in latest]
        scratch = path.with_name("%s.%d.tmp" % (path.name, os.getpid()))
        scratch.write_text(history_text(kept + list(latest.values())))
        os.replace(scratch, path)
    finally:
        os.close(held)  # closing the descriptor releases the lock


def history_rows(target, mode, tool, threads, units, when, host=None, shapes=None):
    """The history rows of one build's GOOD compiles. `units`: {unit: {"rc", "seconds", "peak_gib", and the compiler's
    "real_s", "user_s", "sys_s" and the unit's "wait_s" where they were read}}; `shapes`: {unit: THE SHAPE compiled}. A
    failed compile writes no row: its seconds say nothing about how long the unit takes (it may have stopped at its
    first error), and the row of the unit's last good compile stays."""
    rows = []
    for name in sorted(units):
        u = units[name]
        if u.get("rc") != 0:
            continue
        value, basis = compiler_seconds(u.get("seconds", 0), u.get("real_s", -1.0), u.get("user_s", -1.0),
                                        u.get("sys_s", -1.0), threads)
        if value <= 0:
            continue
        rows.append({"target": target, "mode": mode, "unit": name, "toolchain": tool, "compiler_s": float(value),
                     "basis": basis, "seconds": float(u.get("seconds", 0)), "real_s": float(u.get("real_s", -1.0)),
                     "user_s": float(u.get("user_s", -1.0)), "sys_s": float(u.get("sys_s", -1.0)),
                     "wait_s": float(u.get("wait_s", -1.0)), "threads": float(threads),
                     "peak_gib": float(u.get("peak_gib", -1.0)), "host": host or host_label(), "when": float(when),
                     "shape": (shapes or {}).get(name, "")})
    return rows


def record(out_dir, target, mode, repo, threads, units, env=None, now=None):
    """A build's rows into THE HISTORY: <out_dir>/compile_history.tsv and the file MOJOLEARN_COMPILE_HISTORY names.
    Returns the files written. FAILS SOFT: the history only orders the next build, so a file that cannot be written
    is said in one line and the build goes on."""
    env = os.environ if env is None else env
    rows = history_rows(target, mode, toolchain(repo), threads, units, time.time() if now is None else now,
                        shapes=read_shapes(env.get(SHAPES_ENV, "")))
    written = []
    if not rows:
        return written
    targets = [Path(out_dir) / HISTORY_NAME] + ([Path(env[HISTORY_ENV])] if env.get(HISTORY_ENV) else [])
    for path in targets:
        if str(path.resolve()) in written:
            continue
        try:
            merge_history(path, rows)
            written.append(str(path.resolve()))
        except OSError as problem:
            print("compile_sched: the compile history was not written to %s (%s); the next build of %s %s is ordered "
                  "without this build's seconds" % (path, problem, target, mode), flush=True)
    return written


def history_files(out_dir=None, repo=None, peaks_path="", env=None, more=()):
    """The history files a build reads, each once: its out directory's, the one MOJOLEARN_COMPILE_HISTORY names, the
    one beside a --peaks file, every compile_history.tsv a split build left under the checkout's build/, and `more`.
    Every row is keyed by its target, so reading them all can never rank a build by another target's seconds."""
    env = os.environ if env is None else env
    candidates = [Path(p) for p in more]
    if out_dir:
        candidates.append(Path(out_dir) / HISTORY_NAME)
    if env.get(HISTORY_ENV):
        candidates.append(Path(env[HISTORY_ENV]))
    if peaks_path:
        candidates.append(Path(peaks_path).parent / HISTORY_NAME)
    if repo:
        for pattern in ("build/capi*/" + HISTORY_NAME, "build/capi_split/*/" + HISTORY_NAME):
            candidates += sorted(Path(repo).glob(pattern))
    found, seen = [], set()
    for path in candidates:
        if path.is_file() and path.resolve() not in seen:
            seen.add(path.resolve())
            found.append(path)
    return found


def match(rows, target, mode, tool, shapes=None, stale=None):
    """{unit: its best history row for a build of (`target`, `mode`, toolchain `tool`), with "tier" added}: 0 the same
    target, mode and toolchain; 1 the same target and mode, another toolchain; 2 the same target, another mode; the
    newest row within a tier. A row of another target is never taken (module note), nor, with `shapes`, one that
    measured another cut of its unit (`shape_moved`): the newest such row of this mode goes into `stale` ({unit: row})
    when given, so the caller can say what it did not take."""
    best = {}
    for row in rows:
        if row.get("target") != target or row.get("compiler_s", 0.0) <= 0:
            continue
        if shape_moved(row, shapes):
            if stale is not None and row.get("mode") == mode and (
                    row.get("when", 0.0) >= stale.get(row["unit"], {}).get("when", 0.0)):
                stale[row["unit"]] = row
            continue
        if row.get("mode") != mode:
            tier = 2
        elif tool != "?" and row.get("toolchain") == tool:
            tier = 0
        else:
            tier = 1
        rank = (tier, -row.get("when", 0.0))
        unit = row.get("unit")
        if unit not in best or rank < best[unit][0]:
            best[unit] = (rank, dict(row, tier=tier))
    return {unit: row for unit, (_rank, row) in best.items()}


def order_text(sequence, got, target, mode, tool):
    """How the order was decided, for the build's `capi_split: order (...)` line (no parenthesis inside: parse_log
    reads the line): the history's key, and BY NAME every unit that was not ranked by this target's, mode's and
    toolchain's own compiler seconds."""
    ranked = [n for n in sequence if n in got]
    if not ranked:
        return "no compiler seconds recorded for %s: largest memory first" % target
    parts = ["compiler seconds of %s %s %s, longest first" % (target, mode, tool)]
    never = [n for n in sequence if n not in got]
    if never:
        parts.append("%d never measured first: %s" % (len(never), " ".join(never)))
    for tier in (1, 2):
        names = [n for n in ranked if got[n]["tier"] == tier]
        if names:
            parts.append("%d from %s: %s" % (len(names), TIERS[tier], " ".join(names)))
    old = [n for n in ranked if got[n].get("basis") == "elapsed"]
    if old:
        parts.append("%d by elapsed seconds of rows without the compiler's own: %s" % (len(old), " ".join(old)))
    return "; ".join(parts)


def history_for(target, mode, out_dir=None, repo=REPO, peaks_path="", env=None, more=(), stale=None):
    """{unit: its best history row} for a build of (`target`, `mode`) of the checkout `repo`: `match` over every row
    of `history_files`, at the shapes the environment names (SHAPES_ENV; `stale`: match). Read once per build."""
    rows = [row for path in history_files(out_dir, repo, peaks_path, env, more) for row in read_history(path)]
    shapes = read_shapes((os.environ if env is None else env).get(SHAPES_ENV, ""))
    return match(rows, target, mode, toolchain(repo), shapes, stale)


def target_peaks(got):
    """{unit: the GiB to reserve: the measured peak of its last good compile of THIS target and mode plus PEAK_MARGIN}
    from `history_for`'s rows (a row of another mode is left out: other flags, other memory). The build plans a unit's
    memory from it before the out directory's peaks.tsv, which does not say which column wrote it: the Apple metal
    build of 684438c419 was planned from the host build's peaks (stats: 2.7 GiB planned, 4.0 GiB used)."""
    return {unit: row["peak_gib"] * (1.0 + PEAK_MARGIN) for unit, row in got.items()
            if row["tier"] <= 1 and row.get("peak_gib", -1.0) > 0}


def carried_peaks(units, got, stale=None, failed=None):
    """{unit: (GiB to reserve, why)} for every one of `units` (THE CARRIED MEASUREMENT AND THE UNIT'S SHAPE): its measured
    peak plus the margin (`target_peaks` of `got`), else the median of the measured ones (none: UNMEASURED_PEAK_GIB) with
    the reason (never measured, or its record is of another cut: `stale`), never below what a failed compile of it
    reached (`failed`: {unit: GiB})."""
    measured = target_peaks(got)
    default = float(statistics.median(measured.values())) if measured else UNMEASURED_PEAK_GIB
    out = {}
    for unit in units:
        if unit in measured:
            out[unit] = (measured[unit], "measured")
            continue
        old = (stale or {}).get(unit)
        why = "never measured" if old is None else "its record, %.1f GiB, is of another cut of the unit" % (
            old.get("peak_gib", -1.0))
        out[unit] = (max(default, (failed or {}).get(unit, 0.0)), "default: " + why)
    return out


def carried_text(table):
    """The one line that says where a build's reservations come from: how many are measured, every default by name and
    reason."""
    defaults = {u: v for u, v in table.items() if v[1] != "measured"}
    said = "%d of %d units at their carried peak plus %d%%" % (len(table) - len(defaults), len(table),
                                                             round(100 * PEAK_MARGIN))
    if defaults:
        said += "; %d at the default %.1f GiB (%s): %s" % (len(defaults), min(v[0] for v in defaults.values()),
                                                         "the median of the measured ones" if len(defaults) < len(table)
                                                         else "none measured", ", ".join(
            "%s (%s)" % (u, defaults[u][1][len("default: "):]) for u in sorted(defaults)))
    return said


def failed_peaks(path):
    """{unit: the GiB its FAILED compile reached} of a build's peaks.tsv (a lower bound of what the unit needs): the
    column `fold_failed_peaks` adds, else the third."""
    try:
        lines = Path(path).read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return {}
    out = {}
    names = lines[0].split("\t") if lines else []
    folded = names.index("failed_peak_gib") if "failed_peak_gib" in names else len(names)
    for line in lines[1:]:
        cols = line.split("\t")
        try:
            if int(cols[4]) != 0:
                out[cols[0]] = float(cols[folded] if len(cols) > folded else cols[2])
        except (IndexError, ValueError):
            continue
    return out


def write_planned_peaks(out_dir, units, target, mode, repo=REPO, env=None):
    """The reservation of every one of `units` (`carried_peaks`) into <out_dir>/peaks.tsv, the file capi_split.py build
    plans from, before a box job's build; returns the line to print. Why the file: without a row capi_split.py takes
    its module-count estimate (r41: 1.8 GiB for the stage units, which peaked at 7.5 to 8.8), and with an old row a
    stale figure; and capi_split.py is in every library's key, so the rule is not written there. The build replaces
    the rows of what it compiles; the next plan replaces them all. With no history row of this target and mode the
    file is left as it is (a caller that keeps its own table per target there), and that is said."""
    path = Path(out_dir) / "peaks.tsv"
    stale = {}
    got = history_for(target, mode, out_dir, repo, "", env, stale=stale)
    if not got and not stale and path.is_file():
        return "memory plan %s %s: no compile history of this column: planned from %s" % (target, mode, path)
    table = carried_peaks(units, got, stale, failed_peaks(path))
    lines = ["unit\tseconds\tpeak_gib\test_gib\trc"]
    lines += ["%s\t%.0f\t%.3f\t%.3f\t0" % (u, got[u]["compiler_s"] if u in got else 0.0, gib, gib)
              for u, (gib, _why) in sorted(table.items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".%s.%d.part" % (path.name, os.getpid()))
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, path)
    return "memory plan %s %s: %s" % (target, mode, carried_text(table))


def fold_failed_peaks(path) -> int:
    """A FAILED COMPILE'S PEAK IS NEVER PLANNED BELOW ITS RESERVATION (audit w590a, 2026-12-21). capi_split.py build
    writes every unit's row into <out>/peaks.tsv (unit, seconds, peak_gib, est_gib, rc), a failed one too, and the
    next build plans a unit's memory from that file wherever THE HISTORY (good compiles only) has no row of the unit
    (capi_split.read_peaks, then target_peaks over it). A compile that stopped at its first error peaked low (cpc1-0001:
    trees failed at 0.6 GiB, estimated 7.0), so a unit whose only measurement was a failure was admitted at that peak
    and could over-fill the box when it compiled for real. This rewrites, in place, each row whose rc is not 0 to the
    larger of its peak and its est_gib (the reservation that build planned for it: the estimate, or an earlier good
    peak), keeping the measured peak in a last column (failed_peak_gib: the sixth of a table without the `kind` column
    of tools/ops/compile_outcome.py, else the seventh) so nothing measured is lost. Rows of good
    compiles, and a row already folded, are kept byte for byte. Returns the rows changed (0 when the file is absent or
    unreadable: it fails soft, as the history does).

    Why here, not in capi_split.read_peaks: capi_split.py is in every library's build key (KEY_BUILD, its code bytes:
    capi_split.key_file_bytes), so a code change there rebuilds every unit and re-runs every verify row; this module
    and tools/ops/unit_store.py (the caller, around every split build of the box: check_tiers.py lib and the fast
    libraries) are in no key (core_reach.build_common reads the KEY_TOOLCHAIN and KEY_BUILD files, the flags, KEY_ENV
    and the C compiler; peaks.tsv is no input of any key). What a peak changes is when a unit is admitted, never a
    compiled byte (module note THE RULE THAT KEEPS THAT TRUE)."""
    p = Path(path)
    try:
        lines = p.read_text().splitlines()
    except (OSError, UnicodeDecodeError):
        return 0
    out, changed = [], 0
    width = 6 if lines and "kind" in lines[0].split("\t") else 5
    for i, line in enumerate(lines):
        cols = line.split("\t")
        if i == 0 or len(cols) != width:
            out.append(line)   # the header, a row of another form, or a row already folded (one column more)
            continue
        try:
            peak, est, rc = float(cols[2]), float(cols[3]), int(cols[4])
        except ValueError:
            out.append(line)
            continue
        if rc == 0 or peak >= est:
            out.append(line)
            continue
        out.append("\t".join(cols[:2] + ["%.2f" % est] + cols[3:width] + ["%.2f" % peak]))
        changed += 1
    if not changed:
        return 0
    if out and out[0].startswith("unit\t") and "failed_peak_gib" not in out[0]:
        out[0] += "\tfailed_peak_gib"
    tmp = p.with_name(".%s.%d.part" % (p.name, os.getpid()))
    try:
        tmp.write_text("\n".join(out) + "\n")
        os.replace(tmp, p)
    except OSError:
        tmp.unlink(missing_ok=True)
        return 0
    return changed


def plan_order(names, need, target, mode, out_dir=None, repo=REPO, peaks_path="", env=None, more=(), got=None):
    """(the start order of the units `names`, how it was decided in words) for a build of (`target`, `mode`): `order`
    over the compiler seconds THE HISTORY holds for that target (`got`: `history_for`'s rows when the caller has read
    them already, else read here); `need`: {unit: GiB}."""
    tool = toolchain(repo)
    if got is None:
        got = history_for(target, mode, out_dir, repo, peaks_path, env, more)
    names = list(names)
    sequence = order(names, need, {n: got[n]["compiler_s"] for n in names if n in got})
    return sequence, order_text(sequence, got, target, mode, tool)


def order(names, need, took):
    """The start order of the units `names`: every unit with no measured duration first (it may be the longest; among
    them the largest memory `need` first), then the measured ones, longest first (`took`: seconds). With no measurement
    at all this is the memory order the build had. Ties by memory, then by name, so the order never depends on the
    order of a directory listing or of a dictionary."""
    names = list(names)
    unmeasured = sorted((n for n in names if n not in took), key=lambda n: (-need[n], n))
    measured = sorted((n for n in names if n in took), key=lambda n: (-took[n], -need[n], n))
    return unmeasured + measured


class Turn:
    """WHOSE TURN IT IS among the waiting units, used under the build's lock. `waiting` is the start order. A unit may
    start when it is the first waiting unit, or when every waiting unit before it needs MORE memory than it does and
    does not fit the memory now (`fits(need)`: the build's MemoryGate, asked only for those larger units). A unit
    before it that needs no more memory is never passed: if this one fits, that one fits, and it goes first. So the
    longest compiles start first, and a long, large unit that must wait for memory does not hold back the small units
    behind it (the head-of-line wait lane w38-tools removed from the check compiles). Before this class the build
    started one thread per unit in the order and every waiting thread raced for each freed slot: after the first wave
    the order was whichever thread woke first (the Apple build of 2026-12-13 compiled nnrt, the largest, first and then
    lmbyte, 21 s, second, with seventeen longer units waiting).
    At most one memory reading per larger unit ahead, per decision (a slot that frees, or the 30 s re-read while a
    unit waits); never per unit of work."""

    def __init__(self, sequence):
        self.waiting = list(sequence)

    def may_start(self, name, need, fits):
        for other in self.waiting:
            if other == name:
                return True
            if need[other] <= need[name] or fits(need[other]):
                return False
        return False

    def started(self, name):
        self.waiting.remove(name)


# ---------------------------------------------------------------- the same discipline, simulated

def simulate(units, sequence, workers, budget_gib):
    """A build of `units` ({unit: (seconds, peak GiB)}) started in `sequence` by `Turn`, `workers` compiles at most at
    once and the running peaks within `budget_gib` (a unit alone always starts, as MemoryGate admits it). Returns
    {"wall_s", "last" (the unit that ends last), "tail_s" (how long only that unit still compiles: the wall less the
    end of the unit before it), "idle_worker_s" (worker seconds with nothing to compile: min(workers, units) x wall less
    the units' seconds), "peak_running", "peak_gib", "start": {unit: s}, "end": {unit: s}}."""
    sequence = [n for n in sequence if n in units]
    need = {n: float(units[n][1]) for n in sequence}
    turn = Turn(sequence)
    running, start, end = {}, {}, {}
    state = {"gib": 0.0}
    now, peak_running, peak_gib = 0.0, 0, 0.0

    def fits(gib):
        return not running or state["gib"] + gib <= budget_gib

    while turn.waiting or running:
        admitted = True
        while admitted and len(running) < workers:
            admitted = False
            for name in list(turn.waiting):
                if turn.may_start(name, need, fits) and fits(need[name]):
                    turn.started(name)
                    start[name] = now
                    running[name] = now + float(units[name][0])
                    state["gib"] += need[name]
                    admitted = True
                    break
        peak_running = max(peak_running, len(running))
        peak_gib = max(peak_gib, state["gib"])
        if not running:  # nothing can start and nothing runs: cannot happen (a unit alone always starts)
            break
        now = min(running.values())
        for name in [n for n, t in running.items() if t <= now]:
            end[name] = running.pop(name)
            state["gib"] -= need[name]
    ends = sorted(end.values())
    wall = ends[-1] if ends else 0.0
    last = max(end, key=lambda n: (end[n], n)) if end else ""
    slots = min(max(1, workers), max(1, len(sequence)))
    return {"wall_s": wall, "last": last, "tail_s": wall - ends[-2] if len(ends) > 1 else 0.0,
            "idle_worker_s": slots * wall - sum(float(units[n][0]) for n in sequence),
            "peak_running": peak_running, "peak_gib": peak_gib, "start": start, "end": end}


#: THE PLAN OF A JOB'S LIBRARY BUILDS AND THE CAP IT GIVES (lane w645, 2026-12-23; round 5 was cut by the fixed
#: 180-minute cap with 7 of 75 libraries built). A unit with no row in THE HISTORY (a new or a renamed one) is counted at
#: the MEDIAN of the units of its target that have one; a target with no row at all, at the median of the history's rows of
#: the build's mode, else of every row; with no history at all, at UNMEASURED_DEFAULT_S, the median of round r49's 61 host
#: libraries (163 s; the longest was 1,272). The plan's line says which. (Lane w962, 2026-12-27: it was the longest unit,
#: else 3,600 s, so round r50 counted 72 libraries at an hour each and asked a cap over the queue's 180-minute maximum.)
#: A unit that takes longer than the median is inside CAP_MARGIN and the raise the box job makes as its plans are
#: written, and it still starts first (`slot_rank`). STAGING_S: the job's work the history holds no seconds of,
#: counted once (the worktree, the pixi environments, the build-written sources, the keys and each build's staging:
#: round 5's keys step was 99.7 s, 91 s of it staging, before the per-walk caches of tools/ops/stage.py), used only
#: until the box has measured its own: each box job writes the staging its library builds took into
#: <box home>/plan_staging_s and both callers pass it as --staging-s (audit w645a; tools/ops/cpu_box_checks_job.sh THE
#: STAGING THE PLAN COUNTS). THE SCHEDULE, NOT ALL AT ONCE: `simulate_slots` gives each unit a core only when one is
#: free, so 75 libraries on 32 cores take three waves, never the longest unit's time. The seconds are THE HISTORY's
#: compiler seconds (`compiler_seconds`: the compiler's own CPU seconds of a one-thread compile, never the call's wall
#: with its waits). The cap:
#: (STAGING_S + the simulated wall of the compiles + the tier's test seconds) x CAP_MARGIN, + CAP_UPLOAD_MIN for the
#: summary and the final upload; the same margin and upload allowance as the box job's cap from its evidence plan.
UNMEASURED_DEFAULT_S = 163.0
STAGING_S = 600.0
CAP_MARGIN = 1.5
CAP_UPLOAD_MIN = 20


def plan_seconds(units, got, rows=(), mode=""):
    """{unit: (seconds, measured)} of the units of one build from `history_for`'s rows `got`; `rows`: the whole history,
    read for a build whose target has no row, those of `mode` first (module note THE PLAN)."""
    measured = [row["compiler_s"] for row in got.values() if row.get("compiler_s", 0.0) > 0]
    if not measured:
        timed = [row for row in rows if row.get("compiler_s", 0.0) > 0]
        measured = [row["compiler_s"] for row in ([r for r in timed if r.get("mode") == mode] or timed)]
    fallback = float(statistics.median(measured)) if measured else UNMEASURED_DEFAULT_S
    return {u: ((got[u]["compiler_s"], True) if u in got and got[u].get("compiler_s", 0.0) > 0 else (fallback, False))
            for u in units}


#: THE MEMORY IN THE PLAN (lane w873, 2026-12-25). The plan of round r41 expected 32 busy cores for 70 minutes and the
#: checks' compiles done at 44; they ended at 102, the box at 3 to 9 busy cores for 54 minutes, because 26 compiles were
#: reserved at 56 to 62 GiB each and the plan never looked at the memory. Given the budget and each compile's
#: reservation (`peaks`: {label: {unit: GiB}}, the carried table the builds reserve by) a waiting compile starts only
#: beside the running ones it fits with (one alone always starts, and a smaller one passes a larger one that does not
#: fit, as the builds' gates admit them), so the expected ends, the busy cores and the cap see it, and `held_s` is the
#: core seconds that stood idle with a compile waiting for memory: a stale reservation shows before the first compile.
def simulate_slots(builds, cores, peaks=None, budget_gib=0.0):
    """THE BOX'S COMPILE CORES simulated: `builds` [(label, priority, {unit: (seconds, measured)})] all queued at once,
    at most `cores` compiles at a time, each free core taken by the waiting unit of the smallest `slot_rank` (the
    wrapper's order; arrival: the build's place in `builds`, then the unit's name) whose reservation fits
    `budget_gib` (THE MEMORY IN THE PLAN; 0: no memory). Returns {"start", "end": {(label, unit): s}, "done": {label:
    s}, "wall_s", "held_s", "peak_gib"}. A few hundred compiles: one pass over the waiting ones per end."""
    import heapq
    waiting = sorted((slot_rank(prio, secs if measured else None, i), label, unit, secs)
                     for i, (label, prio, units) in enumerate(builds) for unit, (secs, measured) in sorted(units.items()))
    running, start, end, now = [], {}, {}, 0.0
    cores = max(1, int(cores))
    peaks = peaks or {}
    used = held = most = 0.0
    while waiting or running:
        at = 0
        while at < len(waiting) and len(running) < cores:
            _rank, label, unit, secs = waiting[at]
            gib = float(peaks.get(label, {}).get(unit, 0.0))
            if budget_gib > 0 and running and used + gib > budget_gib:
                at += 1
                continue
            del waiting[at]
            start[(label, unit)] = now
            used += gib
            heapq.heappush(running, (now + float(secs), label, unit, gib))
        most = max(most, used)
        before, free = now, cores - len(running)
        now, label, unit, gib = heapq.heappop(running)
        used -= gib
        held += (now - before) * min(free, len(waiting))
        end[(label, unit)] = now
    done = {}
    for (label, _unit), t in end.items():
        done[label] = max(done.get(label, 0.0), t)
    return {"start": start, "end": end, "done": done, "wall_s": max(end.values()) if end else 0.0, "held_s": held,
            "peak_gib": most}


def plan_cap(compile_s, tests_s=0.0, staging_s=STAGING_S, margin=CAP_MARGIN, upload_min=CAP_UPLOAD_MIN):
    """The job's cap in minutes from its plan (module note THE PLAN)."""
    return int(-(-((float(staging_s) + float(compile_s) + float(tests_s)) * float(margin)) // 60)) + int(upload_min)


def unrecorded_seconds(checks, cores):
    """The compile seconds of `checks` native checks no record holds, spread over the cores (ONE OWNER, below)."""
    return checks * TESTS_COMPILE_S / max(1, int(cores))


def plan_text(builds, cores, tests_s=0.0, staging_s=STAGING_S, margin=CAP_MARGIN, upload_min=CAP_UPLOAD_MIN,
              peaks=None, budget_gib=0.0, unrecorded=0):
    """(the plan's lines, the cap in minutes): per build its libraries, recorded seconds and when it is done; the
    expected busy cores over time and, with a budget, the memory (THE MEMORY IN THE PLAN); the cap, its parts once.
    `tests_s`: the tests' runs, no compile in it; `unrecorded`: the native checks to compile that no plan and no recorded
    program holds, TESTS_COMPILE_S each over the cores."""
    sim = simulate_slots(builds, cores, peaks, budget_gib)
    lines = ["PLAN library compiles on %d cores: at most %d at once, priority first, then longest first "
             "(tools/ops/compile_sched.py THE BOX'S COMPILE CORES)" % (cores, cores)]
    for label, prio, units in builds:
        never = sorted(u for u, (_s, measured) in units.items() if not measured)
        longest = max(units.items(), key=lambda kv: (kv[1][0], kv[0])) if units else ("-", (0.0, True))
        # (THE CHECK PROGRAMS IN THE PLAN: a program set's label starts "checks ")
        what = "check programs" if label.startswith("checks ") else "libraries"
        at = "" if label.startswith("checks ") else " (the median of the units with recorded seconds)"
        lines.append("PLAN %s (priority %d): %d %s, %d compiler seconds recorded%s, longest %s %d s; done at "
                     "about %d min" % (label, prio, len(units), what, sum(s for s, _m in units.values()),
                                       "; %d never measured, counted at %d s each%s: %s" % (
                                           len(never), units[never[0]][0], at, ",".join(never)) if never else "",
                                       longest[0], longest[1][0], round(sim["done"].get(label, 0.0) / 60)))
    wall = sim["wall_s"]
    step = max(300.0, 60.0 * -(-wall // (60.0 * 24))) if wall else 300.0
    series = running_series(sim["start"], sim["end"], step)
    lines.append("PLAN expected busy cores of %d: %s" % (cores, ", ".join(
        "%dm %d" % (round(i * step / 60), n) for i, n in enumerate(series)) or "none (nothing to compile)"))
    if wall:
        work = sum(s for _l, _p, units in builds for s, _m in units.values())
        lines.append("PLAN expected busy mean of the compiles: %.1f of %d (%d core seconds over %d s)" % (
            work / wall, cores, work, wall))
    if budget_gib > 0:
        top = sorted((((peaks or {}).get(label, {}).get(u, 0.0), u, label) for label, _p, units in builds for u in units),
                     reverse=True)[:3]
        lines.append("PLAN memory: budget %.1f GiB, at most %.1f reserved at once; %d core minutes idle waiting for "
                     "memory; the largest reservations: %s" % (
                         budget_gib, sim["peak_gib"], round(sim["held_s"] / 60),
                         ", ".join("%s %s %.1f" % (label, u, g) for g, u, label in top) or "none known"))
    guessed = unrecorded_seconds(unrecorded, cores)
    if unrecorded:
        lines.append("PLAN %d native checks are in no planned and no recorded program: %d s of compile each, %d s over "
                     "%d cores" % (unrecorded, TESTS_COMPILE_S, guessed, cores))
    cap = plan_cap(wall + guessed, tests_s, staging_s, margin, upload_min)
    lines.append("PLAN cap: (staging %d s + compiles %d s%s + tests' runs %d s) x %.1f + %d min upload = %d min" % (
        staging_s, wall, " + compiles never recorded %d s" % guessed if unrecorded else "", tests_s, margin, upload_min,
        cap))
    return lines, cap


#: THE CHECK PROGRAMS IN THE PLAN (audit w670a, 2026-12-23). Round 6's main tier was cut at its 178-minute cap with
#: build-cpu 1 of 39 programs done and the GPU-target sets 7 and 3 of 13: the plan had counted the library's compiles
#: and the evidence plan's 3,373 s for 635 checks "on 32 cores", never the check programs' own compiles, which ran 455
#: to 5,240 s each (fast-checks logs: stats 455, kernel 1,911, shared_0 2,032, prob 2,821, linear 3,056,
#: resident_second_call 3,810, cluster 5,240; shared_18 on the CPU column 601) against plan estimates of 90 to 2,038 s.
#: Now the plan counts them on the same cores, in THE ORDER OF WORK (module note ONE TOTAL): the CPU check programs at
#: priority 1, each GPU-target set at 3. Their seconds: `--programs TARGET:FILE`, a check-program plan
#: (native_testsuite_groups.py plan's lines, written by each build when it starts: the box job passes them as they
#: appear and raises its cap), or `--record FILE`, the box's record of program compiles (NC_TS_COSTS,
#: compile-costs.tsv: column, kind, id, seconds, peak, members; restored to a new box by tools/cpu_central.sh up), each
#: check counted once, in its newest program (`recorded_programs`), the CPU column's for the host and the GPU column's
#: for each fast target. A program the plan estimates but never measured counts at the longest measured program of the plan, else at UNMEASURED_PROGRAM_S (round
#: 6's eight measured programs: 455 to 5,240 s, mean about 2,600): an upper bound for the cap, never the plan's
#: unmeasured estimate (90 s for a program that took 3,810).
UNMEASURED_PROGRAM_S = 3000.0
PROGRAM_PRIORITY = {"host": PRIORITY_CHECK_PROGRAMS}
#: THE BOXES (audit w670a): the plan also simulates the same work split as tools/cpu_central.sh --box cpc1..cpc3 can
#: run it: two boxes (cpc1 the tier on the host library: its library, every check program set and the tests; cpc2 the
#: compile tier of both GPU-target libraries) and three (cpc2 and cpc3 one GPU-target library each). The fast check
#: programs stay on cpc1: no tier compiles them without the host library (cpu_central.sh check: "without host only the
#: compile tier"). It recommends the fewest boxes whose wall is within BOX_SLACK of the shortest: a second box is worth
#: renting only when it shortens the wall by more than a fifth
BOX_SLACK = 1.25


def read_program_plan(path):
    """{program: (seconds, measured)} of one check-program plan file (THE CHECK PROGRAMS IN THE PLAN): every `group`
    with its `cost` line (`cost <id> <seconds> <peak> <measured>/<members>`: measured when every member is) and every
    `single` with its `est` line (never measured by the plan's own account). {} when the file is absent."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError:
        return {}
    groups, singles, cost, est = [], [], {}, {}
    for line in text.splitlines():
        f = line.split()
        if len(f) >= 3 and f[0] == "group":
            groups.append(f[1])
        elif len(f) >= 2 and f[0] == "single":
            singles.append(f[1])
        elif len(f) >= 4 and f[0] == "cost":
            try:
                k, n = (f[4].split("/") + ["", ""])[:2] if len(f) >= 5 else ("", "")
                cost[f[1]] = (float(f[2]), k.isdigit() and k == n and n != "0")
            except ValueError:
                continue
        elif len(f) >= 3 and f[0] == "est" and f[1] not in est:
            try:
                est[f[1]] = float(f[2])
            except ValueError:
                continue
    out = {g: cost[g] for g in groups if g in cost}
    out.update({s: (est[s], False) for s in singles if s in est})
    return out


def program_peaks(path):
    """{program: the GiB it is reserved at} of one check-program plan file (its `cost` and `est` lines' fourth word, kB,
    margin included: what native_testsuite_groups.py compile admits it with)."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return {}
    out, est = {}, {}
    for line in lines:
        f = line.split()
        try:
            if len(f) >= 4 and f[0] in ("cost", "est"):
                (out if f[0] == "cost" else est)[f[1]] = float(f[3]) / 1048576.0
        except ValueError:
            continue
    return dict(est, **out)


def recorded_programs(path, column, names=None, most_gib=0.0):
    """({program: (seconds, True)}, {program: the GiB it is reserved at: its peak plus PEAK_MARGIN}, the checks of
    `names` in none of them) from the box's record of program compiles at `path` (oldest first; a row is
    `column<TAB>kind<TAB>id<TAB>seconds<TAB>peak kB<TAB>member,member,...`, native_testsuite_groups.read_costs), for
    `column` "cpu" or "gpu". EACH CHECK ONCE (lane w976): the newest program first, a program taken when it holds a check
    (of `names`; None: any) that no newer one holds, so a check dealt anew since is not counted in its old program too.
    A program whose peak is over `most_gib` (0: no bound) is a measurement of another cut (OTHER_CUT_FACTOR): left out.
    Two programs of one id are both kept, the older as `<id>~<n>`."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines() if path else []
    except OSError:
        lines = []
    seconds, peaks, taken = {}, {}, set()
    for line in reversed(lines):
        f = line.split("\t")
        if len(f) != 6 or f[0].split("/")[0] != column:
            continue
        try:
            secs, gib = float(f[3]), float(f[4]) / 1048576.0
        except ValueError:
            continue
        new = {m for m in f[5].split(",") if m and (names is None or m in names)} - taken
        if not new or (most_gib > 0 and gib > most_gib):
            continue
        taken |= new
        label = f[2] if f[2] not in seconds else "%s~%d" % (f[2], len(seconds))
        seconds[label], peaks[label] = (secs, True), gib * (1.0 + PEAK_MARGIN)
    return seconds, peaks, set(names or ()) - taken


def run_names(a):
    """The native checks the planned job runs: --run-native's file (a check a line), else, with --explain, the evidence
    plan's (`explain_run_names`); None when neither says: every recorded check is then counted."""
    path = getattr(a, "run_native", "")
    if path:
        try:
            return {line.split()[0] for line in Path(path).read_text(errors="replace").splitlines() if line.strip()}
        except OSError:
            return None
    return explain_run_names(a) if getattr(a, "explain", False) else None


def explain_run_names(a):
    """The native checks the explained job runs (`plan --explain`): the evidence plan's run.tsv native rows and the
    checks the change reaches (--reached); None without an evidence plan."""
    tests_dir = getattr(a, "evidence_dir", "")
    if not tests_dir:
        return None
    names = set()
    for path, col in ((Path(tests_dir) / "run.tsv", 1), (Path(getattr(a, "reached", "") or "/nonexistent"), 0)):
        try:
            for line in path.read_text(errors="replace").splitlines():
                f = line.split("\t")
                if col == 0 and line.strip():
                    names.add(line.strip())
                elif col == 1 and len(f) >= 3 and f[0] == "native":
                    names.add(f[1])
        except OSError:
            continue
    return names


def program_seconds(programs):
    """THE CHECK PROGRAMS IN THE PLAN: an unmeasured program at the longest measured one, else UNMEASURED_PROGRAM_S,
    never below its own estimate."""
    measured = [s for s, m in programs.values() if m]
    floor = max(measured) if measured else UNMEASURED_PROGRAM_S
    return {p: (s, True) if m else (max(s, floor), False) for p, (s, m) in programs.items()}


def plan_boxes(builds, targets, cores, peaks=None, budget_gib=0.0):
    """THE BOXES: the lines that compare one, two and three boxes of `cores` (and `budget_gib`) each for `builds`
    (simulate_slots' builds), `targets` the target of each build (host, sm_80, gfx942)."""
    def wall(parts):
        return max((simulate_slots(p, cores, peaks, budget_gib)["wall_s"] for p in parts if p), default=0.0)
    host = [b for b, t in zip(builds, targets) if t == "host"]
    rest = [b for b, t in zip(builds, targets) if t != "host"]
    walls = {1: wall([builds]), 2: wall([host, rest]),
             3: wall([host] + [[b for b, t in zip(builds, targets) if t == x] for x in sorted(set(targets) - {"host"})])}
    if not rest:
        return ["PLAN boxes: one box (no GPU-target library to put on another box)"], 1
    best = min(walls.values())
    pick = min(n for n, w in walls.items() if w <= BOX_SLACK * best)
    return ["PLAN boxes: one box %d min of compiles; two boxes %d min (cpc1: the tier with the host library, every "
            "check program set and the tests; cpc2: the compile tier of the GPU-target libraries); three boxes %d min "
            "(cpc2, cpc3: one GPU-target library each); recommended: %d (the fewest within %.2fx of the shortest)" % (
                round(walls[1] / 60), round(walls[2] / 60), round(walls[3] / 60), pick, BOX_SLACK)], pick


#: THE CHECK PROGRAMS' MEMORY ON A NEW BOX (audit w670a, 2026-12-23). A check program never compiled on the box is
#: reserved at its library unit's measured compile peak (native_testsuite_groups.py THE ESTIMATES: the store's
#: peaks.tsv, --lib-peaks), else at FRONT_DEFAULT, 12 GiB. In round 6 build-cpu planned beside lib-cpu, whose store
#: had no peaks.tsv yet (a new box), so all 39 CPU programs and all 26 GPU-target ones were reserved at 12.6 GiB with
#: the margin (testsuite-plan-*.txt `cost ... 13212058 0/N`) against measured peaks of 0.4 to 3.5 GB: 3 CPU and 4 + 4
#: GPU-target compiles fitted beside the link unit, at 8 to 20 busy cores of 32 for two hours. `lib-peaks` writes the
#: same table from THE HISTORY (every library build's rows, restored to a new box by tools/cpu_central.sh up), so the
#: plan reserves each program by its unit's measured peak from the first job on a new box.
def cmd_lib_peaks(a):
    rows = [row for path in a.history for row in read_history(path)]
    # (a row of another cut of its unit is left out and named: its programs' plan then takes the stated default)
    stale = {}
    got = match(rows, a.target, a.mode, a.toolchain or toolchain(REPO),
                read_shapes(getattr(a, "shapes", "") or os.environ.get(SHAPES_ENV, "")), stale)
    for unit in sorted(set(stale) - set(got)):
        print("compile_sched lib-peaks: %s %s %s: no measurement of this cut (its record, %.1f GiB, is of another): the "
              "programs of it are planned at the default" % (a.target, a.mode, unit, stale[unit].get("peak_gib", -1.0)))
    lines = ["unit\tseconds\tpeak_gib\test_gib\trc"]
    for unit, row in sorted(got.items()):
        peak = float(row.get("peak_gib", -1.0))
        if peak > 0 and row.get("compiler_s", 0.0) > 0:
            lines.append("%s\t%.0f\t%.3f\t%.3f\t0" % (unit, row["compiler_s"], peak, peak))
    if len(lines) == 1:
        print("compile_sched lib-peaks: no row of %s %s with a measured peak" % (a.target, a.mode))
        return 1
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = out.with_name("%s.%d.tmp" % (out.name, os.getpid()))
    scratch.write_text("\n".join(lines) + "\n")
    os.replace(scratch, out)
    print("compile_sched lib-peaks: %d units of %s %s -> %s" % (len(lines) - 1, a.target, a.mode, out))
    return 0


def map_units(path):
    """"front" and every unit of a unit map (tools/ops/capi_units.json): the libraries of a whole build."""
    import json
    doc = json.loads(Path(path).read_text())
    return ["front"] + sorted(u["unit"] for u in doc.get("units", []))


#: THE PLAN BEFORE A BOX IS RENTED (lane w679, `plan --explain`): a library a store holds is fetched, not compiled. The
#: fetch of one library, seconds (round 6, box-r6-4d2f5ce6fa logs/lib-cpu.log: 30 libraries, 71.8 MB, 253 s summed, 27 s
#: of wall on the fetch's pool), and the libraries fetched at once (unit_store.fetch's pool: about ten in round 6)
FETCH_S, FETCH_AT_ONCE = 9.0, 10
#: a native check never timed, as tools/ops/verdict_table.py estimate prices its run (DEFAULT_SECONDS native), and the
#: compile of a check that is in no plan and no recorded program (native_testsuite_groups.DEFAULT_CHECK_SECONDS).
#: ONE OWNER OF THE CHECK PROGRAMS' COMPILES (lane w976, 2026-12-28): this module's plan. Before, the evidence plan's
#: `EVIDENCE seconds`, which the job passes as --tests-s, also held 90 s of compile for every native check, beside the
#: programs the plan simulates from their record or their own plan: 971 checks x 90 s on 32 cores = 2,731 s of a job's
#: wall counted twice, x 1.5 = 68 minutes of its cap (round r50: 4,978 s of `tests` in a 520-minute cap). Now --tests-s is
#: the runs alone and the default is used here, for the checks no record holds and nothing else
TESTS_RUN_S, TESTS_COMPILE_S = 120.0, 90.0


def read_decisions(path):
    """{library: (action, reason)} of a decide file (tools/ops/unit_store.py decide: `<library>\\t<compile|fetch>\\t<why>`
    a line); {} when absent. A library the file does not name is compiled (an upper bound)."""
    out = {}
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        f = line.split("\t")
        if len(f) >= 3 and f[1] in ("compile", "fetch") and not line.startswith("#"):
            out[f[0]] = (f[1], f[2])
    return out


#: a build's line of plan_text: its label and when it is done
_PLAN_DONE = re.compile(r"^PLAN (.+?) \(priority \d+\): .*; done at about (\d+) min$")
_EVIDENCE_S = re.compile(r"^EVIDENCE seconds (\d+)$")
#: the job's unit of each build label of the plan (tools/ops/cpu_box_checks_job.sh)
STAGE_UNITS = {"host identical": "lib-cpu", "sm_80 fast": "fastlib-sm_80", "gfx942 fast": "fastlib-gfx942",
               "checks host": "build-cpu", "checks sm_80": "fastchecks-sm_80", "checks gfx942": "fastchecks-gfx942"}


def expected_stages(plan_lines, evidence_lines=()):
    """[(stage, its unit, expected end in seconds after the plan)] from plan_text's lines (each build's `done at about
    N min`) and the evidence plan's `EVIDENCE seconds N` (the tests' runs over the cores, after the host library and the
    check programs, whose compiles hold the cores until then), the tests last."""
    done = {}   # (a label planned again, the job's later plans with the check programs: its last line counts)
    for line in plan_lines:
        m = _PLAN_DONE.match(line.strip())
        if m:
            done[m.group(1)] = 60.0 * int(m.group(2))
    out = [(label, STAGE_UNITS.get(label, "-"), secs) for label, secs in done.items()]
    tests = [float(m.group(1)) for m in (_EVIDENCE_S.match(line.strip()) for line in evidence_lines) if m]
    if tests:   # (the last plan's: the job's second plan, by the built bytes, when there is one)
        out.append(("tests (checks, adapters, verify smoke)", "shard-*,link-cpu,adapters",
                    max(done.get("host identical", 0.0), done.get("checks host", 0.0)) + tests[-1]))
    return out


def actual_end(unit, rc_dir, start):
    """Seconds after START at which UNIT ended (its rc file's time; a glob such as `shard-*` or a comma list: the last
    of them), None when it never ended."""
    ends = []
    for name in unit.split(","):
        for path in Path(rc_dir).glob(name):
            try:
                ends.append(path.stat().st_mtime - float(start))
            except OSError:
                continue
    return max(ends) if ends else None


def stages_text(expected, rc_dir=None, start=None, plan_at=0.0):
    """THE STAGES' TABLE (lane w679): one row per stage, the expected end (minutes after the job's start: the plan's
    `done at` plus when the plan was made) and, with RC_DIR and START, the actual end beside it. The same table is
    printed by `plan --explain` before a box is rented (no actual) and by the job's SUMMARY.md after it."""
    lines = ["| stage | job unit | expected end (min) | actual end (min) |", "|---|---|---:|---:|"]
    for stage, unit, secs in expected:
        got = actual_end(unit, rc_dir, start) if rc_dir is not None and start is not None and unit != "-" else None
        lines.append("| %s | %s | %d | %s |" % (stage, unit, round((secs + float(plan_at)) / 60),
                                               "-" if got is None else "%d" % round(got / 60)))
    return lines


def cmd_stages(a):
    plan = []
    for path in a.plan:
        try:
            plan += Path(path).read_text(errors="replace").splitlines()
        except OSError:
            continue
    try:
        evidence = Path(a.evidence).read_text(errors="replace").splitlines() if a.evidence else []
    except OSError:
        evidence = []
    expected = expected_stages(plan, evidence)
    if not expected:
        print("no plan lines to compare (%s)" % ", ".join(a.plan or ["none given"]))
        return 0
    for line in stages_text(expected, a.rc_dir or None, a.start, a.plan_at):
        print(line)
    return 0


def explain_libraries(builds, decisions, units):
    """THE PLAN BEFORE A BOX IS RENTED: each build's units cut to those its decide file says compile (the others are
    fetched); (the builds to simulate, the EXPLAIN lines, the fetch seconds of the libraries fetched). A build with no
    decide file keeps every unit (an upper bound), said."""
    out, lines, fetched = [], [], 0
    for label, prio, secs in builds:
        decided = decisions.get(label)
        if decided is None:
            lines.append("EXPLAIN libraries %s: no decide file: every library counted as compiled (an upper bound)"
                         % label)
            out.append((label, prio, secs))
            continue
        keep = {}
        for unit in units:
            action, why = decided.get(unit, ("compile", "not in the decide file"))
            s, measured = secs.get(unit, (UNMEASURED_DEFAULT_S, False))
            lines.append("EXPLAIN library %s %s: %s: %s%s" % (
                label, unit, action, why, "; %d s %s" % (s, "recorded" if measured else "never measured")
                if action == "compile" else ""))
            if action == "compile":
                keep[unit] = (s, measured)
            else:
                fetched += 1
        # (audit w679a: said to be a prediction: the laptop cannot compute a box's store key)
        lines.append("EXPLAIN libraries %s: %d to compile, %d to fetch (A PREDICTION from the change since the last job "
                     "and R2's listing: the box decides every library by its own key)"
                     % (label, len(keep), len(units) - len(keep)))
        out.append((label, prio, keep))
    return out, lines, fetched


#: AUDIT w679a: the C replay a change since the last job reaches, priced at round 6's whole replay in one process
#: (box-r6-4d2f5ce6fa, the adapters step's c: 1,256 s): its parts now run side by side, so this is an upper bound; it runs
#: beside the native checks, so it raises the tests' stage to at least this, never adds to it
REPLAY_S = 1256.0


def explain_tests(run_tsv, carried_txt, reached=(), reached_why="", rows_more=()):
    """The EXPLAIN lines of the evidence plan the laptop made (tools/ops/round_explain.sh: verdict_table.py plan of the
    last box job's keys against the table that job left, --out DIR: DIR/run.tsv, every row to run with its cause;
    DIR/carried.txt, every carried row with the key it was carried by), widened by REACHED (the native checks the change
    since that job's commit reaches, check_tiers.py select: their keys moved, so they run, REACHED_WHY) and ROWS_MORE
    ((kind, name) of the other rows it reaches: the C replay, the verify smoke; audit w679a: only native checks were
    widened, so a runner, case or library change since the last job left the replay out of the plan): the counts by kind
    and cause, the first rows of each; (lines, the native rows REACHED adds, the other rows ROWS_MORE adds)."""
    lines = []
    try:
        rows = [ln.split("\t") for ln in Path(run_tsv).read_text(errors="replace").splitlines() if ln.strip()]
    except OSError:
        rows = None
    added, more = 0, []
    if rows is None:
        lines.append("EXPLAIN tests: no run list (%s)" % run_tsv)
    else:
        have = {(r[0], r[1]) for r in rows if len(r) >= 3}
        for name in reached:
            if ("native", name) not in have:
                rows.append(["native", name, "reached: " + (reached_why or "the change reaches it")])
                added += 1
        for kind, name in rows_more:
            if (kind, name) not in have:
                rows.append([kind, name, "reached: " + (reached_why or "the change reaches it")])
                have.add((kind, name))
                more.append((kind, name))
        by = {}
        for r in rows:
            if len(r) >= 3:
                by.setdefault((r[0], r[2].split(":")[0]), []).append(r[1])
        for (kind, cause), names in sorted(by.items()):
            lines.append("EXPLAIN tests run: %d %s rows, %s (%s%s)" % (
                len(names), kind, cause, ", ".join(names[:6]), ", ..." if len(names) > 6 else ""))
        if not by:
            lines.append("EXPLAIN tests run: none")
    try:
        carried = [ln for ln in Path(carried_txt).read_text(errors="replace").splitlines() if ln.startswith("CARRIED ")]
    except OSError:
        carried = []
    reached = set(reached)
    runs_more = set(more)
    kinds = {}
    for ln in carried:
        w = ln.split()
        if len(w) < 3 or (w[1] == "native" and w[2] in reached) or (w[1], w[2]) in runs_more:
            continue   # (a reached row runs: counted above)
        how = "by the built library's bytes" if "built library's bytes" in ln else "by its key"
        kinds[(w[1], how)] = kinds.get((w[1], how), 0) + 1
    for (kind, how), n in sorted(kinds.items()):
        lines.append("EXPLAIN tests carried: %d %s rows %s" % (n, kind, how))
    return lines, added, more


def cmd_plan(a):
    units = map_units(a.units_map)
    rows = [row for path in (history_files(more=a.history, env={}) if a.only else history_files(None, REPO,
                                                                                              more=a.history))
            for row in read_history(path)]
    tool = a.toolchain or toolchain(REPO)
    shapes = read_shapes(getattr(a, "shapes", "") or os.environ.get(SHAPES_ENV, ""))
    builds = []
    peaks = {}   # {label: {unit: GiB}} (THE MEMORY IN THE PLAN): what each build reserves its compiles at
    decisions = {}
    for spec in getattr(a, "decide", []) or []:
        target, _sep, rest = spec.partition(":")
        mode, _sep, path = rest.partition(":")
        if not (target and mode and path):
            print("compile_sched plan: --decide TARGET:MODE:FILE, not %r" % spec)
            return 2
        decisions["%s %s" % (target, mode)] = read_decisions(path)
    for spec in a.build:
        try:
            target, mode, prio = spec.split(":")
            prio = int(prio)
        except ValueError:
            print("compile_sched plan: --build TARGET:MODE:PRIORITY, not %r" % spec)
            return 2
        stale = {}
        got = match(rows, target, mode, tool, shapes, stale)
        label = "%s %s" % (target, mode)
        builds.append((label, prio, plan_seconds(units, got, rows, mode)))
        table = carried_peaks(units, got, stale)
        peaks[label] = {u: gib for u, (gib, _why) in table.items()}
        if a.budget_gib > 0:
            print("PLAN %s: %s" % (label, carried_text(table)))
    explain = []
    staging_s = a.staging_s
    if getattr(a, "explain", False):
        builds, explain, fetched = explain_libraries(builds, decisions, units)
        # (the fetches before the compiles: the library step's own time with every library fetched, round 6)
        staging_s += FETCH_S * fetched / FETCH_AT_ONCE
    targets = [label.split()[0] for label, _p, _u in builds]
    # THE CHECK PROGRAMS IN THE PLAN: each set's plan file when the build wrote it, else the box's record of programs
    planned = {}
    for spec in a.programs:
        target, _sep, path = spec.partition(":")
        if target not in ("host", "sm_80", "gfx942") or not path:
            print("compile_sched plan: --programs host|sm_80|gfx942:FILE, not %r" % spec)
            return 2
        got = read_program_plan(path)
        if got:
            planned[target] = got
            peaks["checks %s" % target] = program_peaks(path)
    # (the CPU column's programs are only those holding a check that runs, when the caller names them (`run_names`): the
    # job compiles only its run list)
    runs = run_names(a)
    # (the check programs of each library this plan builds and of each set planned; only when the caller says the job
    # compiles them: a plan, the record or the run list)
    with_programs = (list(targets) + sorted(t for t in planned if t not in targets)) if (a.programs or a.record) else []
    if runs is not None and "host" not in with_programs:
        with_programs.insert(0, "host")
    missing, unrecorded = [], 0
    for target in with_programs:
        if runs is not None and not runs and target == "host" and target not in planned:
            print("PLAN checks host: none (no native check runs)")
            continue
        progs = planned.get(target)
        if progs is None:
            built = max((g for label, table in peaks.items() if not label.startswith("checks ")
                         and label.split()[0] == target for g in table.values()), default=0.0)
            progs, held, left = recorded_programs(a.record, "cpu" if target == "host" else "gpu",
                                                  runs if target == "host" else None, OTHER_CUT_FACTOR * built)
            peaks["checks %s" % target] = held
            unrecorded += len(left)
            if not progs and left:
                continue   # (every check that runs is counted at the default: plan_text's line says so)
        if not progs:
            missing.append(target)
            continue
        builds.append(("checks %s" % target, PROGRAM_PRIORITY.get(target, PRIORITY_FAST_PROGRAMS),
                       program_seconds(progs)))
        targets.append("host")   # (THE BOXES: every program set runs in the tier on the host library's box)
    if getattr(a, "explain", False):
        for line in explain:
            print(line)
        for label, _prio, progs in builds:
            if label.startswith("checks "):
                # (a program's key holds the box's linker and C compiler, which the laptop cannot compute for the box: a
                # program is taken by its key on the box, from its program cache, then R2; counted here as compiled)
                print("EXPLAIN programs %s: %d programs, %d compiler seconds if every one compiles (an upper bound: "
                      "each is taken by its key on the box where a store holds it)" % (
                          label[len("checks "):], len(progs), sum(s for s, _m in progs.values())))
    tests_s = a.tests_s
    lower = []   # (audit w679a: what the wall below leaves out, said: never an optimistic number without its words)
    if getattr(a, "explain", False):
        tests_dir = getattr(a, "evidence_dir", "")
        if tests_dir:
            reached = []
            if getattr(a, "reached", ""):
                try:
                    reached = [n.strip() for n in Path(a.reached).read_text().splitlines() if n.strip()]
                except OSError:
                    reached = []
            rows_more = []
            if getattr(a, "reached_rows", ""):
                try:
                    rows_more = [tuple(ln.split("\t")[:2]) for ln in Path(a.reached_rows).read_text().splitlines()
                                 if len(ln.split("\t")) >= 2]
                except OSError:
                    rows_more = []
            tlines, added, more_rows = explain_tests(Path(tests_dir) / "run.tsv", Path(tests_dir) / "carried.txt",
                                                     reached, getattr(a, "reached_why", ""), rows_more)
            for line in tlines:
                print(line)
            if added:
                # (a check the change reaches, priced as the evidence plan prices the run of a check never timed, over the
                # cores: verdict_table.estimate; its compile is in the programs above: ONE OWNER)
                more = added * TESTS_RUN_S / max(1, a.cores)
                tests_s += more
                print("EXPLAIN tests: %d rows the change reaches add about %d s on %d cores" % (added, more, a.cores))
            if ("adapter", "c") in more_rows and tests_s < REPLAY_S:
                tests_s = REPLAY_S
                print("EXPLAIN tests: the C replay the change reaches: the tests' stage at least %d s (round 6's whole "
                      "replay in one process, an upper bound)" % REPLAY_S)
        else:
            lower.append("the tests (no evidence plan of the last job: no keys file)")
            print("EXPLAIN tests: NOT ESTIMATED: no evidence plan of the last job (round_explain.sh found no "
                  "verdict-table/keys.tsv): the tests' seconds are not in the wall below")
        if missing:
            lower.append("the check programs of %s (no plan and no record of their compiles)" % ", ".join(missing))
    lines, cap = plan_text(builds, a.cores, tests_s, staging_s, a.margin, peaks=peaks, budget_gib=a.budget_gib,
                           unrecorded=unrecorded)
    for line in lines:
        print(line)
    if missing:
        print("PLAN check programs of %s: no plan and no record of program compiles on this box, not counted; the job "
              "raises its cap when each set's build plan is written" % ", ".join(missing))
    box_lines, _pick = plan_boxes(builds, targets, a.cores, peaks, a.budget_gib)
    for line in box_lines:
        print(line)
    if getattr(a, "explain", False):
        # THE STAGES' TABLE, expected only (the job's SUMMARY.md prints it again with the actual ends beside)
        tests_s += unrecorded_seconds(unrecorded, a.cores)
        evidence = ["EVIDENCE seconds %d" % tests_s] if tests_s else []
        print("EXPLAIN stages on %d cores (staging %d s first):" % (a.cores, staging_s))
        stages = expected_stages(lines, evidence)
        for line in stages_text(stages, plan_at=staging_s):
            print("EXPLAIN " + line)
        print("EXPLAIN wall: about %d min on %d cores (staging, then the last stage's end: the tests %d s after the host "
              "library and its check programs), cap %d min%s" % (
                  round((staging_s + max([s for _st, _u, s in stages] or [0.0])) / 60), a.cores, tests_s, cap,
                  ("; A LOWER BOUND: it leaves out " + "; ".join(lower)) if lower else ""))
    print("CAP %d" % cap)
    return 0


def running_series(start, end, step=60.0):
    """[how many units compile at t = 0, step, 2 step, ...] up to the last end, from {unit: start s} and {unit: end s}."""
    if not end:
        return []
    last = max(end.values())
    out, t = [], 0.0
    while t < last:
        out.append(sum(1 for n in end if start.get(n, 0.0) <= t < end[n]))
        t += step
    return out


# ---------------------------------------------------------------- the build's log lines, written and read here

_UNIT_LINE = re.compile(r"^capi_split: ([a-z][a-z0-9_]*)\s+rc=(-?\d+)\s+(\d+)s peak=(\S+) GiB \(est ([0-9.]+)\)(.*)$")
_HEAD_LINE = re.compile(r"^capi_split: (\S+) (\S+), (\d+) libraries, up to (\d+) at once \((\d+) cores allowed, "
                        r"(-?\d+) GiB for compiles, peaks: (\w+)\)")
_ORDER_LINE = re.compile(r"^capi_split: order \(([^)]*)\): (.*)$")
_WALL_LINE = re.compile(r"^capi_split: wall=")
_END_LINE = re.compile(r"^capi_split: (PASS|FAIL) \(")
_FIELD = re.compile(r"(\w+)=(-?[0-9.]+)")
#: the fields a unit line carries after its estimate, in this order, each left out when it was not read
UNIT_FIELDS = ("user", "sys", "real", "wait", "bytes")


def unit_text(used, wait_s, size):
    """The tail of a unit's line after `(est N)`: " user=665s sys=32s real=698s wait=0s bytes=123456". `used`: `usage`'s
    account (a field it could not read is left out); `wait_s`: the seconds the unit waited for its turn, its memory and
    a worker (it was queued when the compiles began, so this is also when it started); `size`: the library's bytes, -1
    when it was not written. Last, for a unit that did not compile, `kind=<what it was>` (tools/ops/compile_outcome.py),
    from `used`["kind"]."""
    parts = []
    for key in ("user", "sys", "real"):
        value = (used or {}).get(key + "_s", -1.0)
        if value >= 0:
            parts.append("%s=%ds" % (key, round(value)))
    if wait_s is not None and wait_s >= 0:
        parts.append("wait=%ds" % round(wait_s))
    if size is not None and size >= 0:
        parts.append("bytes=%d" % size)
    if (used or {}).get("kind", "compiled") != "compiled":
        parts.append("kind=%s" % used["kind"])
    return "".join(" " + p for p in parts)


def wall_text(wall, prepare, compiling, finish, units, unit_sum, cpu):
    """The build's own line: its wall seconds and their three parts (before the compiles: the map check, the staging,
    the plan and the pinned tools; the compiles; after them: the seam digests, the record and the export checks), the
    number of libraries compiled, the sum of their seconds and the compiler's user+system seconds (-1: not read)."""
    return ("capi_split: wall=%ds prepare=%ds compile=%ds finish=%ds units=%d unit_sum=%ds cpu=%ds"
            % (wall, prepare, compiling, finish, units, unit_sum, cpu))


def _number(text):
    try:
        return float(text)
    except ValueError:
        return -1.0


def parse_log(text):
    """The split builds a log holds, in the log's order: [{"target", "mode", "libraries", "workers", "cores", "gib",
    "peaks" ("measured" | "estimated"), "order" ([] when the build printed none), "order_by", "units": [{"unit", "rc",
    "seconds", "peak_gib", "est_gib", and "user_s", "sys_s", "real_s", "wait_s", "bytes" (-1 when the line does not carry
    them)}] in the order the units ENDED, "wall": {wall, prepare, compile, finish, units, unit_sum, cpu} or {},
    "status": "PASS" | "FAIL" | "" (the log ends before the build did)}]. A unit line before any header (a log cut at
    its start) opens a build with unknown column."""
    builds = []

    def new(target="?", mode="?", libraries=-1, workers=-1, cores=-1, gib=-1, peaks="?"):
        builds.append({"target": target, "mode": mode, "libraries": libraries, "workers": workers, "cores": cores,
                       "gib": gib, "peaks": peaks, "order": [], "order_by": "", "units": [], "wall": {}, "status": ""})

    for line in text.splitlines():
        if not line.startswith("capi_split: "):
            continue
        got = _HEAD_LINE.match(line)
        if got:
            new(got.group(1), got.group(2), int(got.group(3)), int(got.group(4)), int(got.group(5)),
                int(got.group(6)), got.group(7))
            continue
        got = _UNIT_LINE.match(line)
        if got:
            if not builds or builds[-1]["status"]:
                new()
            fields = dict(_FIELD.findall(got.group(6)))
            row = {"unit": got.group(1), "rc": int(got.group(2)), "seconds": int(got.group(3)),
                   "peak_gib": _number(got.group(4)), "est_gib": float(got.group(5))}
            for key in UNIT_FIELDS:
                row[key if key == "bytes" else key + "_s"] = _number(fields[key]) if key in fields else -1.0
            builds[-1]["units"].append(row)
            continue
        if not builds:
            continue
        got = _ORDER_LINE.match(line)
        if got:
            builds[-1]["order_by"], builds[-1]["order"] = got.group(1), got.group(2).split()
            continue
        if _WALL_LINE.match(line):
            builds[-1]["wall"] = {k: _number(v) for k, v in _FIELD.findall(line)}
            continue
        got = _END_LINE.match(line)
        if got:
            builds[-1]["status"] = got.group(1)
    return builds


# ---------------------------------------------------------------- the history from the command line

def seed_rows(text, tool, threads, when, host):
    """The history rows of the builds a log holds (`parse_log`): each build's good compiles under its header's target
    and mode. A build whose header the log does not hold (target "?") gives none: its seconds have no target."""
    rows = []
    for build in parse_log(text):
        if build["target"] == "?":
            continue
        rows += history_rows(build["target"], build["mode"], tool, threads, {u["unit"]: u for u in build["units"]},
                             when, host)
    return rows


def cmd_seed(a):
    out = Path(a.out)
    out = out / HISTORY_NAME if out.is_dir() else out
    tool = a.toolchain or toolchain(REPO)
    rows = []
    for raw in a.log:
        log = Path(raw)
        if not log.is_file():
            print("compile_sched: no log at %s" % log)
            return 2
        got = seed_rows(log.read_text(errors="replace"), tool, a.threads, log.stat().st_mtime, "seed:" + log.name)
        columns = sorted({(r["target"], r["mode"]) for r in got})
        for target, mode in columns:
            mine = [r for r in got if (r["target"], r["mode"]) == (target, mode)]
            print("compile_sched seed: %s: %s %s, %d libraries, %d compiler seconds (%s)" % (
                log.name, target, mode, len(mine), sum(r["compiler_s"] for r in mine),
                ", ".join("%d %s" % (len([r for r in mine if r["basis"] == b]), b)
                          for b in ("real", "cpu", "elapsed") if [r for r in mine if r["basis"] == b])))
        if not got:
            print("compile_sched seed: %s: no good compile under a header line (nothing to rank by)" % log.name)
        rows += got
    if not rows:
        return 1
    merge_history(out, rows)
    print("compile_sched seed: %d rows as toolchain %s into %s" % (len(rows), tool, out))
    return 0


def cmd_show(a):
    tool = a.toolchain or toolchain(REPO)
    files = history_files(more=a.history, env={}) if a.only else history_files(a.out_dir or None, REPO, more=a.history)
    got = match([row for path in files for row in read_history(path)], a.target, a.mode, tool)
    print("compile_sched show: %s %s %s; %d history files: %s" % (a.target, a.mode, tool, len(files),
                                                                  " ".join(str(p) for p in files) or "none"))
    if not got:
        print("no compiler seconds recorded for %s: a build of it starts its units largest memory first" % a.target)
        return 0
    print("%-14s %10s  %-7s  %-17s  %-12s %8s  %s" % ("unit", "compiler_s", "basis", "rank", "toolchain", "call_s", "host"))
    for name in sorted(got, key=lambda n: (-got[n]["compiler_s"], n)):
        row = got[name]
        print("%-14s %10.1f  %-7s  %-17s  %-12s %8d  %s" % (name, row["compiler_s"], row.get("basis", "?"),
                                                           TIERS[row["tier"]], row.get("toolchain", "?"),
                                                           row.get("seconds", -1.0), row.get("host", "")))
    print("%d libraries, %d compiler seconds; units with no row here start first (never measured)"
          % (len(got), sum(r["compiler_s"] for r in got.values())))
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["slot"]:
        # (the wrapper's command line is passed on word for word, never through argparse: its options are the
        # compile's, `/usr/bin/time -f ...` first)
        return cmd_slot(argparse.Namespace(command=argv[1:]))
    ap = argparse.ArgumentParser(description="the start order of the split library's compiles: its history")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed", help="write history rows from finished builds' logs")
    s.add_argument("--log", action="append", required=True, help="a build log with capi_split's lines (repeatable)")
    s.add_argument("--out", required=True, help="the history file (or a directory: its %s)" % HISTORY_NAME)
    s.add_argument("--toolchain", default="", help="the toolchain those builds compiled with (default: this "
                   "checkout's pin; pass the builds' own when the pin moved since)")
    s.add_argument("--threads", type=int, default=1, help="the compiler threads those builds ran with (default 1)")
    w = sub.add_parser("show", help="the rows a build of a target would rank its units by")
    w.add_argument("--target", required=True)
    w.add_argument("--mode", default="identical")
    w.add_argument("--toolchain", default="", help="default: this checkout's pin")
    w.add_argument("--history", action="append", default=[], help="a history file to read as well (repeatable)")
    w.add_argument("--out-dir", default="", help="the build's out directory (its %s is read)" % HISTORY_NAME)
    w.add_argument("--only", action="store_true", help="read the --history files alone (not %s's, not the "
                   "checkout's build/)" % HISTORY_ENV)
    s = sub.add_parser("slot", help="THE BOX'S COMPILE CORES: wait for a core of the box, then run the command")
    s.add_argument("command", nargs=argparse.REMAINDER)
    p = sub.add_parser("plan", help="THE PLAN of a job's library builds: their recorded seconds, the expected busy "
                       "cores over time and the job's cap")
    p.add_argument("--cores", type=int, required=True)
    p.add_argument("--build", action="append", default=[], help="TARGET:MODE:PRIORITY (repeatable; priority 0 "
                   "first, as the box job gives its library units; none: the check programs alone)")
    p.add_argument("--units-map", default=str(REPO / "tools" / "ops" / "capi_units.json"),
                   help="the unit map whose front and units each build compiles (every one: an upper bound, the "
                   "store's hits are not known before the keys)")
    p.add_argument("--history", action="append", default=[], help="a history file (repeatable)")
    p.add_argument("--only", action="store_true", help="read the --history files alone")
    p.add_argument("--toolchain", default="", help="default: this checkout's pin")
    p.add_argument("--tests-s", type=float, default=0.0, help="the seconds the tier's tests run, no compile in them "
                   "(verdict_table.py plan's EVIDENCE seconds; default 0)")
    p.add_argument("--run-native", default="", help="a file of the native checks the job runs, one a line: the CPU "
                   "column's programs are counted for these, a check in none of them at %d s (ONE OWNER OF THE CHECK "
                   "PROGRAMS' COMPILES)" % TESTS_COMPILE_S)
    p.add_argument("--staging-s", type=float, default=STAGING_S)
    p.add_argument("--margin", type=float, default=CAP_MARGIN)
    p.add_argument("--budget-gib", type=float, default=0.0, help="the memory the box's compiles fit in (THE MEMORY IN "
                   "THE PLAN; default 0: the cores alone)")
    p.add_argument("--shapes", default="", help="the units' shapes (THE CARRIED MEASUREMENT AND THE UNIT'S SHAPE; "
                   "default: the file %s names)" % SHAPES_ENV)
    p.add_argument("--programs", action="append", default=[], help="TARGET:FILE, a check-program set's plan "
                   "(native_testsuite_groups.py plan's lines; THE CHECK PROGRAMS IN THE PLAN; repeatable)")
    p.add_argument("--record", default="", help="the box's record of program compiles (compile-costs.tsv), for the "
                   "sets with no plan file yet")
    p.add_argument("--explain", action="store_true", help="THE PLAN BEFORE A BOX IS RENTED (tools/ops/round_explain.sh): "
                   "each library to compile or fetch with its reason, the programs, the tests run and carried with "
                   "their causes, the stages' expected ends and the wall")
    p.add_argument("--decide", action="append", default=[], help="TARGET:MODE:FILE, tools/ops/unit_store.py decide's "
                   "file for that build (with --explain: only its `compile` libraries are simulated)")
    p.add_argument("--evidence-dir", default="", help="with --explain: verdict_table.py plan's --out directory "
                   "(run.tsv, carried.txt) of the laptop's evidence plan")
    p.add_argument("--reached", default="", help="with --explain: the native checks the change since the last job "
                   "reaches (check_tiers.py select's native.txt): they run")
    p.add_argument("--reached-why", default="", help="the reason REACHED's checks run, as the EXPLAIN lines say it")
    p.add_argument("--reached-rows", default="", help="with --explain: the other rows the change reaches, `kind<TAB>name` "
                   "a line (the C replay `adapter c`, the verify smoke `verify-smoke cpu`): they run")
    t = sub.add_parser("stages", help="THE STAGES' TABLE: each stage's expected end from the job's plan lines beside "
                       "its actual end (the job's SUMMARY.md)")
    t.add_argument("--plan", action="append", default=[], help="a file holding plan_text's PLAN lines (repeatable)")
    t.add_argument("--evidence", default="", help="the evidence plan's log (its `EVIDENCE seconds N` line)")
    t.add_argument("--rc-dir", default="", help="the job's rc/ directory (each unit's end is its file's time)")
    t.add_argument("--start", type=float, default=None, help="the job's start, epoch seconds")
    t.add_argument("--plan-at", type=float, default=0.0, help="seconds after the start at which the plan's clock began")
    h = sub.add_parser("hold", help="ONE TOTAL: hold one of the box's compile cores until standard input closes")
    h.add_argument("--name", default="check", help="what the core is held for (the run entry names it)")
    h.add_argument("--took", type=float, default=None, help="the caller's estimate of the compile, seconds")
    k = sub.add_parser("lib-peaks", help="a library's peaks.tsv (unit, seconds, peak GiB) from THE HISTORY, for the "
                       "check programs' plan when the library's own peaks.tsv is not written yet")
    k.add_argument("--history", action="append", required=True, help="a history file (repeatable)")
    k.add_argument("--target", required=True)
    k.add_argument("--mode", required=True)
    k.add_argument("--toolchain", default="", help="default: this checkout's pin")
    k.add_argument("--shapes", default="", help="the units' shapes (default: the file %s names)" % SHAPES_ENV)
    k.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"seed": cmd_seed, "show": cmd_show, "slot": cmd_slot, "plan": cmd_plan, "hold": cmd_hold,
            "lib-peaks": cmd_lib_peaks, "stages": cmd_stages}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
