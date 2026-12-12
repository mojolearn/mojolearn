#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE MEMORY ADMISSION of a build's compiles inside one box-job unit, shared by every such build.

Two classes, lifted unchanged out of tools/ops/capi_split.py (lane w30-groups, 2026-12-12) so the native checks' program
compiles (tools/ops/native_testsuite_groups.py `compile`) are admitted by the same code as the split library's units
(capi_split.py `build`, which imports them from here): one gate, not a second copy.

  MemoryGate  a compile starts while the running compiles' peaks plus its own fit the memory, re-read at each decision
  BoxLedger   the box's shared ledger (tools/ops/box_mem_sched.sh, header UNIT MEMORY THAT GROWS) seen from the unit:
              the room left by every other job's entries, and this unit's own entry kept at what its compiles reserve
"""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import capi_fanout_check as fanout  # noqa: E402  (the allocation's available memory: mem_available_gib)


class MemoryGate:
    """THE MEMORY ADMISSION of `build` (lane fix-round2b; audit of it), used under the build's lock. `need` is a unit's
    peak (measured, else estimated). A unit alone always starts, and the reading taken then (`base`, the memory for
    compiles while none of ours runs) is exact. Beside running units, a unit starts while the running peaks plus its own
    fit the memory for compiles, re-read at every decision (each slot that frees, and every 30 s a unit waits):
    `max(base, fresh)` so that our own running units (whose memory the fresh reading no longer counts, while their peaks
    are counted again on top of it) do not halve the parallelism; capped by `fresh + running peaks`, which is never less
    than what our units can still use, so that when OTHER jobs grew after `base` was read the stale `base` cannot admit
    more than the memory now there (the lane's `max` alone could: audit of lane fix-round2b). Cannot starve: a waiting
    unit starts at the latest when nothing of ours runs. One memory reading per decision, never per unit of work."""

    def __init__(self, reserve_gib, read=None, ledger=None):
        self.read = read or fanout.mem_available_gib
        self.reserve = float(reserve_gib)
        self.ledger = ledger  # BoxLedger: the box's shared ledger when this build is a box job's unit, else None
        self.n = 0
        self.gib = 0.0
        self.base = self.available()

    def available(self):
        return self.read() - self.reserve

    def fits(self, need):
        if self.n == 0:
            self.base = self.available()
            return True
        fresh = self.available()
        if self.gib + need > min(max(self.base, fresh), fresh + self.gib):
            return False
        # beside our running units, also within the box's budget less every other job's entries (BoxLedger)
        return self.ledger is None or self.gib + need <= self.ledger.room_gib()

    def admit(self, need):
        """`fits` then `start`, as one decision under the box ledger's lock (the other jobs' schedulers decide under it)."""
        with self.ledger.locked() if self.ledger is not None else contextlib.nullcontext():
            if not self.fits(need):
                return False
            self.start(need)
            return True

    def start(self, need):
        self.n += 1
        self.gib += need
        if self.ledger is not None:
            self.ledger.publish(self.gib)

    def finish(self, need):
        self.n -= 1
        self.gib -= need
        if self.ledger is not None:
            with self.ledger.locked():
                self.ledger.publish(self.gib)


class BoxLedger:
    """THE BOX'S MEMORY LEDGER seen from a build that is one unit of a box job (lane w8-boxlock, 2026-12-12;
    tools/ops/box_mem_sched.sh, header UNIT MEMORY THAT GROWS). The job's scheduler admitted this build with an entry
    of its largest compile ($SCHED_LEDGER_ENTRY, "<unit pid> <kB>") and exported the box's budget ($SCHED_BUDGET_KB).
    `room_gib` is that budget less every OTHER live entry and reservation (the files the scheduler reads, under the
    same $SCHED_HOME/ledger.lock), so this build's compiles never take memory another job was promised; `publish`
    rewrites this build's own entry to what its compiles reserve now, never below the estimate it was admitted with, so
    the other jobs see it. Before: a split library reserved the whole budget to run alone (212.5 GB on cpc1, which
    deadlocked against another job's waiting compiles), or a smaller entry while its gate filled the free memory
    unaccounted. Reads a few small files per admission, never per unit of work."""

    GIB_KB = 1048576

    def __init__(self, entry, budget_kb):
        self.entry = Path(entry)
        self.home = self.entry.parent.parent
        self.budget_kb = int(budget_kb)
        self.floor_kb = None  # the scheduler's estimate, read from the entry the first time it is there

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        entry, budget = env.get("SCHED_LEDGER_ENTRY", ""), env.get("SCHED_BUDGET_KB", "")
        if not entry or not budget.isdigit() or not Path(entry).parent.is_dir():
            return None
        return cls(entry, budget)

    @staticmethod
    def _live(path):
        """(pid, kB) of a ledger or reservation file whose process lives, else None."""
        try:
            fields = path.read_text().split()
            pid, kb = int(fields[0]), int(fields[1])
        except (OSError, ValueError, IndexError):
            return None
        try:
            os.kill(pid, 0)
        except PermissionError:
            pass
        except OSError:
            return None
        return pid, kb

    @contextlib.contextmanager
    def locked(self):
        """The ledger's lock, flock(2) on $SCHED_HOME/ledger.lock as the schedulers take it (`flock 8`)."""
        import fcntl
        with open(self.home / "ledger.lock", "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def others_kb(self):
        total = 0
        for sub in ("ledger", "reserve"):
            d = self.home / sub
            for path in (d.iterdir() if d.is_dir() else ()):
                if path == self.entry:
                    continue
                got = self._live(path)
                if got:
                    total += got[1]
        return total

    def room_gib(self):
        return (self.budget_kb - self.others_kb()) / float(self.GIB_KB)

    def publish(self, gib):
        own = self._live(self.entry)
        if own is None:  # the scheduler writes the entry once the unit has started: nothing to keep up yet
            return
        if self.floor_kb is None:
            self.floor_kb = own[1]
        kb = max(self.floor_kb, int(gib * self.GIB_KB))
        tmp = self.entry.with_name(self.entry.name + ".tmp")
        tmp.write_text("%d %d\n" % (own[0], kb))
        os.replace(tmp, self.entry)
