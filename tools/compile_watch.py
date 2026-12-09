#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE STALL RULE AND THE ONE FIRST-ERROR READER of every compile watchdog (lane xcc-retire-1, 2026-11-27).

A compile is STALLED when, for `stall` seconds, its CPU time has not moved by more than STALL_CPU_STEP and its
log has not grown. The 0.8.19 svm hang was exactly this: 30 s of CPU, then the main thread parked in codegen
for the rest of the leg's bound. Its two callers, tools/cross_compile_check.py run_one (the per-binding check) and
bindings/linux/binding_timeout.sh with_binding_timeout (every old release build leg, through `compile_watch.py
watch` below), went with the old package's binding builds (old-python-core r3, 2026-12-08); today
tools/release_github_build.py reads first_error_lines, and no build script runs `watch` (old-python-core r4 C1:
reported, for the C library build to wire it or for `watch` to go). The watchdog keeps the build in the caller's
process group (the job guards measure RSS over it), so the CPU is summed over the build's process tree using Linux
/proc or the macOS process table.

    python3 tools/compile_watch.py watch --pid PID --log LOG --stall 240 --marker LOG.stalled

THE CLOCK RUNS ONLY WHILE A COMPILER RUNS (review of the 0.9.0 integration, 2026-11-27). The build leg's tree also
downloads and uploads cache archives (bincache.py) and runs the macOS packer: a slow R2 transfer sits at low CPU
with no log output and is not a stalled compile. `watch` therefore sums the CPU of the compiler processes in the
tree only (COMPILER_NAMES: the mojo driver, the linkers and the C compilers it calls; RELEASE_STALL_COMPILERS
names others, comma separated) and holds the clock at zero while none is live.

`watch` exits 0 when PID ends and 3 after writing the verdict line to MARKER once the build stalls; the
watchdog then stops the tree and fails the build as STALLED by name. One watcher per compile: it is a
watchdog over one process, not a unit of work to split.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

#: CPU seconds a compile must gain to count as moving (the probe reads whole-second TIME on macOS `ps`)
STALL_CPU_STEP = 0.5
#: process names (comm, basename) that are compiles; everything else in the tree (transfers, packers) is not timed
COMPILER_NAMES = frozenset({"mojo", "ld", "ld.lld", "lld", "ld64", "ld64.lld", "clang", "clang++", "cc", "c++",
                            "gcc", "g++", "collect2", "cc1", "cc1plus"})
#: toolchain suffixes (the conda linker x86_64-conda-linux-gnu-ld; /proc comm keeps 15 characters, so "-conda-li")
COMPILER_MARKS = ("-ld", "-gcc", "-g++", "-cc", "-clang", "-conda-li", "-conda-l")


def is_compiler(name, names):
    return name in names or name.endswith(COMPILER_MARKS)
#: lines of a failed build log that name it (first compiler diagnostics, else its last lines)
ERROR_LINES = 6


class StallClock:
    """The stall rule. observe(now, cpu, output) is True once neither the CPU time (cpu, seconds, None when
    unreadable) nor the output (any comparable stamp of the log, None when not watched) has moved for
    `stall` seconds. stall 0 never stalls."""

    def __init__(self, stall, start):
        self.stall = stall
        self.last_cpu = -1.0
        self.last_output = None
        self.last_move = start

    def observe(self, now, cpu, output=None, active=True):
        if not self.stall:
            return False
        if cpu is None or not active:
            # No compiler live (a cache transfer, the packer) or a failed observation: neither is idle compile time.
            # A failed observation cannot establish how long the compiler was idle.
            self.last_move = now
            self.last_cpu = -1.0
            return False
        moved = False
        # a completed child can lower the sum of live-child CPU: the next phase's clock starts from the new sum
        if cpu > self.last_cpu + STALL_CPU_STEP or cpu < self.last_cpu:
            self.last_cpu, moved = cpu, True
        if output is not None and output != self.last_output:
            self.last_output, moved = output, True
        if moved:
            self.last_move = now
            return False
        return now - self.last_move >= self.stall

    def describe(self):
        return f"compiler CPU flat at {max(self.last_cpu, 0):.0f} s for {self.stall:.0f} s, no new output"


def first_error_lines(text, n=ERROR_LINES):
    """The first `n` lines of a failed compile's log that carry "error", else its last `n` lines."""
    lines = text.splitlines()
    return [ln for ln in lines if "error" in ln][:n] or lines[-n:]


def _tree_sum(pid, children, cpu):
    if pid not in cpu:
        return None
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        total += cpu[p]
        todo.extend(children.get(p, ()))
    return total


def _ps_cpu(pid, group=False):
    """Read one process-table snapshot on macOS or Linux. ps TIME is [[dd-]hh:]mm:ss[.ss]."""
    try:
        result = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid=,time="], capture_output=True,
                                text=True, timeout=10, check=True)
        children, cpu = {}, {}
        for row in result.stdout.splitlines():
            process, parent, pgid, stamp = row.split()
            if group and int(pgid) != pid:
                continue
            days, separator, clock = stamp.rpartition("-")
            seconds = 0.0
            for component in clock.split(":"):
                seconds = seconds * 60 + float(component)
            process = int(process)
            children.setdefault(int(parent), []).append(process)
            cpu[process] = seconds + (86400 * int(days) if separator else 0)
        if group:
            return sum(cpu.values()) if cpu else None
        return _tree_sum(pid, children, cpu)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def group_cpu_seconds(pgid):
    return _ps_cpu(pgid, group=True)


def tree_cpu_seconds(pid, proc="/proc"):
    """User + system CPU seconds of PID and its live descendants, plus their reaped children's (Linux /proc),
    or live descendant CPU from ps on macOS. None when the probe cannot read PID."""
    if proc == "/proc" and sys.platform == "darwin":
        return _ps_cpu(pid)
    try:
        tick = os.sysconf("SC_CLK_TCK")
    except (ValueError, OSError, AttributeError):
        return None
    children, cpu = {}, {}
    try:
        entries = os.listdir(proc)
    except OSError:
        return None
    for name in entries:
        if not name.isdigit():
            continue
        try:
            text = Path(proc, name, "stat").read_text()
        except OSError:
            continue
        rest = text.rsplit(")", 1)[-1].split()
        # after "pid (comm)": state ppid ... utime(12th) stime cutime cstime
        try:
            ppid, ticks = int(rest[1]), sum(int(x) for x in rest[11:15])
        except (IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(name))
        cpu[int(name)] = ticks
    ticks = _tree_sum(pid, children, cpu)
    return ticks / tick if ticks is not None else None


def compiler_names():
    extra = os.environ.get("RELEASE_STALL_COMPILERS", "")
    return COMPILER_NAMES | {n.strip() for n in extra.split(",") if n.strip()}


def _compiler_sum(pid, children, cpu, comm, names):
    """(CPU of the compiler subtrees under PID, whether any compiler is live). None CPU when PID is unreadable."""
    if pid not in cpu:
        return None, False
    roots, todo = [], [pid]
    while todo:
        p = todo.pop()
        if is_compiler(comm.get(p, ""), names):
            roots.append(p)
            continue
        todo.extend(children.get(p, ()))
    if not roots:
        return 0.0, False
    return float(sum(_tree_sum(r, children, cpu) for r in roots)), True


def compile_cpu_seconds(pid, proc="/proc", names=None):
    """(CPU seconds of the compiler processes in PID's tree, compiler live) from Linux /proc, or the macOS process
    table. (None, False) when PID cannot be read."""
    names = compiler_names() if names is None else names
    if proc == "/proc" and sys.platform == "darwin":
        try:
            result = subprocess.run(["ps", "-axo", "pid=,ppid=,time=,comm="], capture_output=True, text=True,
                                    timeout=10, check=True)
            children, cpu, comm = {}, {}, {}
            for row in result.stdout.splitlines():
                process, parent, stamp, command = row.split(None, 3)
                days, separator, clock = stamp.rpartition("-")
                seconds = 0.0
                for component in clock.split(":"):
                    seconds = seconds * 60 + float(component)
                process = int(process)
                children.setdefault(int(parent), []).append(process)
                cpu[process] = seconds + (86400 * int(days) if separator else 0)
                comm[process] = os.path.basename(command.strip())
            return _compiler_sum(pid, children, cpu, comm, names)
        except (OSError, ValueError, subprocess.SubprocessError):
            return None, False
    try:
        tick = os.sysconf("SC_CLK_TCK")
        entries = os.listdir(proc)
    except (ValueError, OSError, AttributeError):
        return None, False
    children, cpu, comm = {}, {}, {}
    for name in entries:
        if not name.isdigit():
            continue
        try:
            text = Path(proc, name, "stat").read_text()
        except OSError:
            continue
        head, _, tail = text.rpartition(")")
        rest = tail.split()
        try:
            ppid, ticks = int(rest[1]), sum(int(x) for x in rest[11:15])
        except (IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(name))
        cpu[int(name)] = ticks / tick
        comm[int(name)] = head.partition("(")[2]
    return _compiler_sum(pid, children, cpu, comm, names)


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie (exited, not yet reaped by the watchdog) is not a compile
    try:
        state = Path("/proc", str(pid), "stat").read_text().rsplit(")", 1)[-1].split()[0]
        return state != "Z"
    except (OSError, IndexError):
        return True


def watch(pid, log, stall, marker, poll=5.0, clock=time.monotonic, sleep=time.sleep, cpu_probe=compile_cpu_seconds,
          is_alive=alive):
    """0 when PID ends; 3 after writing the STALLED line to MARKER. cpu_probe(pid) gives (cpu, compiler live) or a
    bare CPU figure (always live)."""
    sc = StallClock(stall, clock())
    while is_alive(pid):
        try:
            size = Path(log).stat().st_size
        except OSError:
            size = None
        probe = cpu_probe(pid)
        cpu, active = probe if isinstance(probe, tuple) else (probe, True)
        if sc.observe(clock(), cpu, size, active):
            Path(marker).write_text(sc.describe() + "\n")
            return 3
        sleep(poll)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch", help="mark one compile STALLED (the watchdog over one build's process tree)")
    w.add_argument("--pid", type=int, required=True)
    w.add_argument("--log", required=True)
    w.add_argument("--stall", type=float, required=True, help="seconds of flat CPU and no output")
    w.add_argument("--marker", required=True)
    w.add_argument("--poll", type=float, default=5.0)
    a = ap.parse_args(argv)
    return watch(a.pid, a.log, a.stall, a.marker, a.poll)


if __name__ == "__main__":
    sys.exit(main())
