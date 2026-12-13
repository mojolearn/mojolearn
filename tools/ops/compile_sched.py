#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE ORDER AND THE ACCOUNT OF THE SPLIT LIBRARY'S UNIT COMPILES (lane w57-board, 2026-12-13; the reviewer's
priorities 1 and 5: measure compilation per library, schedule by measured duration under the memory limit).

tools/ops/capi_split.py `build` compiles the front and every unit side by side, one compiler thread each. This module
holds what decides WHEN each of those compiles starts and how each is TIMED, and nothing else:

  time_prefix / usage     the timing wrapper of one compile (/usr/bin/time) and its reading from the unit's log: the
                          compiler's peak resident set, and its own real, user and system seconds
  durations / order       the start order: the measured duration of each unit's last good compile (the peaks.tsv a
                          build writes), longest first; a unit never measured goes before them (it may be the longest),
                          largest estimated memory first; with no measurement at all that is the memory order
  Turn                    the admission discipline under the build's lock: the first waiting unit of the order that
                          fits the memory starts; a later unit passes an earlier one only when the earlier needs more
                          memory and does not fit now (backfill)
  simulate                the same discipline over recorded seconds and peaks: the wall time, the tail (how long only
                          the last library still compiles) and the idle worker seconds of a build that never ran
  unit_text / wall_text   the build's log lines (one per unit, one for the whole build) and their readers
  parse_log               (tools/ops/compile_board.py reads a finished build from its log with these)

NOT IN THE LIBRARY'S BUILD KEY, BY CONSTRUCTION. capi_split.py is hashed into every library's build key and every
verify key (capi_split.KEY_BUILD): an edit of it rebuilds every library and re-runs every verify row once. The order
of the compiles, their admission and their timing never change a compiled byte, so they live here, in a file no key
hashes, and a change of the order no longer costs a rebuild. THE RULE THAT KEEPS THAT TRUE: nothing in this module
may change WHAT is compiled. No compiler flag, no compiler environment, no input or output path, no thread count: the
command line is built in capi_split.compile_one and this module only puts /usr/bin/time in front of it, decides the
moment it starts and reads its log afterwards. A change that would touch what is compiled belongs in capi_split.py,
where the key sees it.

SERIAL BY NATURE: every function here is a few dictionary operations per unit (26 units) or one small file read; the
work they order is the parallel part (capi_split `build`: one thread per unit, each a compiler process). Stdlib only.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# ---------------------------------------------------------------- the timing wrapper of one compile

#: GNU time's format: the peak resident set (kB) as before, and one more line with the compiler's elapsed, user and
#: system seconds (`\n` is GNU time's own escape). The capture costs nothing: /usr/bin/time already wrapped every
#: compile for the peak, and the kernel keeps these counters for every process either way.
GNU_FORMAT = "MOJOLEARN_PEAK_KB %M\\nMOJOLEARN_TIME %e %U %S"
_PEAK_KB = re.compile(r"MOJOLEARN_PEAK_KB (\d+)")
_GNU_TIME = re.compile(r"MOJOLEARN_TIME ([0-9.]+) ([0-9.]+) ([0-9.]+)")
_BSD_PEAK = re.compile(r"(\d+)\s+maximum resident set size")
_BSD_TIME = re.compile(r"^\s*([0-9.]+) real\s+([0-9.]+) user\s+([0-9.]+) sys\s*$", re.M)


def time_prefix(platform=None, have_time=None):
    """What goes in front of one compile's command: GNU time with GNU_FORMAT on Linux, the BSD `time -l` report on
    macOS (it prints real, user and sys with the peak), nothing where /usr/bin/time is absent."""
    platform = sys.platform if platform is None else platform
    have = Path("/usr/bin/time").is_file() if have_time is None else have_time
    if not have:
        return []
    return ["/usr/bin/time", "-l"] if platform == "darwin" else ["/usr/bin/time", "-f", GNU_FORMAT]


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

def history(path):
    """{unit: (seconds, peak GiB, rc)} of a peaks.tsv a split build wrote (`unit seconds peak_gib est_gib rc`); {} when
    there is none. Rows that do not parse are left out."""
    out = {}
    if not path or not Path(path).is_file():
        return out
    for line in Path(path).read_text(errors="replace").splitlines()[1:]:
        cols = line.split("\t")
        try:
            out[cols[0]] = (float(cols[1]), float(cols[2]), int(cols[4]))
        except (IndexError, ValueError):
            continue
    return out


def durations(path):
    """{unit: seconds of its last GOOD compile} from a peaks.tsv. A failed compile's seconds say nothing about how
    long the unit takes (it may have stopped at its first error), so that unit counts as never measured."""
    return {unit: seconds for unit, (seconds, _peak, rc) in history(path).items() if rc == 0 and seconds > 0}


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

_UNIT_LINE = re.compile(r"^capi_split: ([a-z]+)\s+rc=(-?\d+)\s+(\d+)s peak=(\S+) GiB \(est ([0-9.]+)\)(.*)$")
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
    when it was not written."""
    parts = []
    for key in ("user", "sys", "real"):
        value = (used or {}).get(key + "_s", -1.0)
        if value >= 0:
            parts.append("%s=%ds" % (key, round(value)))
    if wait_s is not None and wait_s >= 0:
        parts.append("wait=%ds" % round(wait_s))
    if size is not None and size >= 0:
        parts.append("bytes=%d" % size)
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
