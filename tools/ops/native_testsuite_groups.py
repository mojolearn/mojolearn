#!/usr/bin/env python3
"""The GROUPED build of the TestSuite check files (lane ts-build, 2026-11-22; tools/ops/native_testsuite.sh build).

Why: one binary per file recompiled the code the files share (core/, bindings/, the family's own modules) once per
file: the 361 GPU-column files took 4,741 s on the 14-core L40S (job nvc1-0004) against about 50 min for the old one
`run_gpu` program. Here the files of a column are dealt into group programs; each group is ONE compile, so what its
members share is compiled once per group.

    plan --column C --list LIST [--select SEL] --gen DIR [--costs TSV] [--cores N] [--target-seconds S] [--repo R]
         [--tree CHECK_TREE --lib-peaks PEAKS_TSV]

With --tree (what tools/ops/native_testsuite.sh build passes unless NC_TS_FORM=core) the plan is THE UNIT FRONT FOR
CHECKS (block note at `plan_front`; tools/ops/check_overlay.py): every core check compiled against the split stage, one
program per library unit, the other families from the built unit libraries at run time. Without it, the whole-core plan
below (every module of the checkout, every family compiled into a program that reaches the resolver), kept behind that
switch until the front form is measured on a box (AGENTS.md "remove what a change made unnecessary").

LIST is `native_checks_report.py testsuite` output (`<name> <path>` per line) of the core-compiled checks this run
runs; SEL (same form, default LIST) narrows it. ONLY THE SELECTED CHECKS ARE PLANNED (lane w30-groups, 2026-12-12):
the programs hold selected checks and nothing else, so a check the change reaches never drags the unselected checks of
its unit into its compile (before, the groups were planned over every check of the column and a group holding one
selected check was built whole: one changed nnsession check compiled all 104). Why that loses no reuse: in the
`affected` and `main` tiers a check is selected because its verdict key moved (its source closure, the flags, the
toolchain or the runner), and every program holding it would miss its key anyway; a run of the same selection again
(a failed job repeated) plans the same programs while the box's record of compiles has not moved its estimates. DIR (in
the build tree, never tracked) receives, per member of a built group, `ts_<name>.mojo`: a copy of the check file whose
`main()` lists its tests by name (see "Why a copy" below), per built group `ts_group_<id>.mojo`: the generated driver,
and `plan.txt`:

    group <id> <name> <name> ...     (one compile; `bin/ts/<name>` is a wrapper running `ts_group_<id>` for <name>)
    single <name> <reason>           (compiled alone from its own file, as before)
    why <id> <unit> <what>           (per built group: the product unit it exercises and why it is core-compiled)
    cost <id> <seconds> <peak kB> <m>/<n>  (per built group: its estimated compile seconds and the peak it is ADMITTED
                                     with, the margin included, m of its n members measured on this box; PROGRAMS SIZED
                                     FOR WALL TIME, MEMORY-BOUND CHECKS)
    est <name> <seconds> <peak kB>   (per planned check: its own estimate, the margin included, for a failed group's
                                     files rebuilt alone)
    slow <name> <seconds> <how>      (a check over the target alone: `measured-alone` or `share`)
    memory <budget kB> <bound kB> <checks> <programs> <seconds>  (MEMORY-BOUND CHECKS: the memory the plan fits, a
                                     check's peak from which memory and not cores bounds it, how many such checks, the
                                     programs they were dealt into, the plan's simulated compile wall time)
(Removed 2026-12-12, lane w30-groups: `idle <id> <n>`, a group with no selected member; only selected checks are planned.)

GROUPS BY PRODUCT UNIT (lane w9-test-tiers, 2026-12-12). Before, the files were dealt by compile cost into G groups,
G from the box's cores: every added file, and every box of another core count, moved members between groups, so the
generated drivers changed and every program key missed (cpc1-0083: 31 misses of 31, the first differing field
`generated.driver` in 29 of them, 5,698 s of its 8,080 s). Now a check belongs to the C library unit it exercises
(tools/ops/capi_units.json: a unit OWNS the top-level source directories its rows and hook modules live in, and
those only its root's import closure reaches; a check's unit is the one owning most files of its closure; none:
`shared`). ONE GROUP PER UNIT, named after it (Andrew, 2026-12-12: "the check groups line up exactly with the library
units"), so a change in one unit's sources recompiles that unit's group only (and `shared`'s when shared code
changed). (Lane w30-groups: a unit is now split into programs sized for wall time, below, and only selected checks
are planned; "one group per unit" and "no membership depends on the machine" went with that, measured above as one
busy core of 32.) Every group is core-compiled: no core check imports only the C library's public
surface (2026-12-12: the two that import capi/ import core/ too); the checks of that surface are the linked suites
of tests/native (tools/ops/native_testsuite.sh THE LINKED CHECKS), never in a group. The `why` line says so per group.

The driver's `main()` reads MOJOLEARN_TS_FILE and calls that member's `main()`; TestSuite then reads the command line
as it does in a single-file binary (`--only`, `--skip`, `--skip-all`), and prints the same per-test lines and Summary
the single binary prints. So a check is still one process per file with its own result row, and a crash is still
localised to the test by native_testsuite.sh run.

Why a copy (measured on cpc2, Mojo 1.2.0, 2026-11-22): (1) a module with `main()` cannot be imported through a package
("'main()' is not supported within packages"), and checks/ and checks/native_tests/ are packages, so the copy lives in
DIR, a plain directory on the include path; (2) `__functions_in_module()` called from an imported module's `main()`
does not list that module's functions (0 tests ran), so the copy's `main()` registers each `test_*` by name
(`suite.test[test_x]()`, the form the files whose GPU kernels refuse discovery already use), in source order. A file
whose `main()` already lists its tests is copied unchanged.

Singles: a file whose `main()` is neither form, and the names in SINGLES (with the reason). (Removed 2026-12-12:
`deal`, the LPT over families into G groups by cost, --groups / NC_TS_GROUPS, the count from the cores, and
tools/ops/native_testsuite_costs.tsv, the per-file compile seconds only `deal` read; see GROUPS BY PRODUCT UNIT.)

PROGRAMS SIZED FOR WALL TIME (lane w30-groups, 2026-12-12). One program per unit left the box at one busy core of 32:
each program is ONE single-threaded `mojo build`, and the largest units (nnsession 104 checks, shared 90, trees 84,
prep 65) set the wall time (box job cpc1-0098: `build-cpu` still running 55 minutes in with three compilers and one
busy core; every full run: build-cpu 5,698 s of 8,080 s, the box at 10 to 16 busy cores, then 1). Measured on cpc1-0090
(the same files dealt into 27 groups of about 32): a group of ~32 compiled in 3,700 to 5,600 s (peak 21 to 26 GB), a
group of ~10 in 1,000 s, and the 38 core files rebuilt alone in 7 to 293 s each (mean 87 s, peak 0.2 to 3.4 GB): the
compile cost grows FASTER than the member count, and the code members share costs seconds, not minutes. So each
unit's checks are split into as many programs as it takes for every program's ESTIMATED compile time to be under
TARGET_SECONDS, and the whole plan has never fewer programs than the box's cores while there are that many checks (the
unit with the longest programs gets one more until then). Members are dealt longest first into the unit's programs
(LPT, ties by name: deterministic from the names and the costs). The estimates come from the box's own record of every
compile (NC_TS_COSTS, written by tools/ops/native_testsuite.sh compile_unit: column, kind, id, seconds, peak kB,
members), the newest program holding the check: its seconds and peak divided by its member count (a check never
compiled here counts DEFAULT_CHECK_SECONDS and DEFAULT_CHECK_PEAK_MB). A share is the average of its program, so the
plan converges over runs: a slow check shared with two fast ones makes all three look slow, the next plan puts each
alone, and the one after knows each one's own time. A check that compiles ALONE in over the target (measured alone,
or its share already over the target) is named in the plan (`slow` line): it is the wall-time floor no split removes.
Program ids: the unit's name when it is one program, else `<unit>_<i>`.

MEMORY-BOUND CHECKS (lane w38-tools, 2026-12-12). Box job cpc1-0102 (32 cores, budget 202.7 GiB) ran build-cpu at 13
busy cores of 32: 10 compiles, every one a single check of the `trees` unit reserving about 19.5 GiB. Those
reservations were right: job cpc1-0101 measured the same checks compiled ALONE at 19.6 to 25.4 GB peak and 1,580 to
3,840 s (native/logs/testsuite-units-regroup-cpu.txt: thin5_core_check 3,836 s 25,383 MB, lock_device_cluster_check
2,999 s 21,714 MB, ...; a reading of 10 to 12 GB at 30 minutes is the middle of such a compile, not its peak). About
thirty checks import the same large closure; compiled one per program, each recompiles it, and memory (not cores)
caps them at 9 or 10 at once: four waves of about 2,900 s. What the record shows instead:
- A program's peak is its largest member's, not the sum: cpc1-0101's trees_4 (three of those checks, 19.7 to 21.7 GB
  each alone, and one light one) had reached 21,558 MB when it was killed at 4,785 s; trees_22 compiled at 25,239 MB
  (its thin6_core_check is of thin5_core_check's kind, 25,383 MB alone); job cpc1-0090's programs of about 32 checks at 20.8 to 26.1 GB.
- Their compile time is shared, not added: cpc1-0090's programs of about 32 checks, about two of these each, took
  4,090 to 5,571 s against about 2,900 s for one alone; so a further member of such a program costs about BIG_SHARE
  (0.35) of its time alone (the constant says how rough that is). A light check's time adds in full (cpc1-0090: a
  group of about 10 light checks in 1,000 s, the same files alone 87 s each).
So a check whose peak is above the memory per core (the budget over the cores: memory, not cores, bounds how many
compile at once) is MEMORY-BOUND: its unit's memory-bound checks are dealt into the number of programs that makes the
whole plan's simulated wall time shortest (`simulate`: the gate of cmd_compile, longest first, up to the cores, within
the budget), trying every count ceil(N / k), and the fewer programs on a tie. 36 such checks of 2,900 s at 21 GB in
202.7 GiB on 32 cores: 9 programs of 4 (about 5,950 s, one wave) against 36 programs of one (four waves, 11,600 s); a
change reaching 5 of them: 5 programs of one (one wave). The light checks keep the split above. The plan says it in
its `memory` line, and native_testsuite.sh build prints it.

THE ESTIMATES (same lane). Every row of the record is one compiled program: its seconds, its peak and its members. A
check measured alone takes its NEWEST run alone. Otherwise its share of the newest program it was measured in: of a
memory-bound program the program's own peak (no member peaked above it) and
its seconds over 1 + BIG_SHARE x (members - 1); of a light program its seconds and peak over its members, as before.
A program compiled before with exactly these members is estimated from its own newest run;
any other from its members: memory-bound, the largest peak and the shared seconds; light, the sums (never below one
check alone). Every program and check is ADMITTED with its estimated peak plus PEAK_MARGIN. (THE NEWEST, NOT THE LARGEST
OF THE LAST RECENT_RUNS, lane w873, 2026-12-25: a run's peak repeats within 1 percent, so the largest of three only
differed when the code had changed, and then it was the old code's. Round r41's record holds trees_0, 18 checks,
at 58.4 GiB from round r40 and at 4.7 from r41: by the largest, the next round would have reserved 61.3 for it
again. A front check's peak bound stays the smallest of its recent programs': FrontRecord.estimate.) (Removed with this:
SHARE_TRUST_MEMBERS, which floored a share of a large program at the defaults; a memory-bound program now gives each
member its whole peak, so a share is never taken from one.)

LIBRARY FIRST (same lane). cmd_compile admits each compile as it starts within the box's ledger, and so does the
library's build (tools/ops/capi_split.py, unit lib-cpu): whoever asked first took the memory, and in cpc1-0102 the
checks' compiles held 195.7 GiB while the library, which the linked checks and the adapters wait on, ran 3 units. The
library's build (tools/ops/check_tiers.py lib) now writes a CLAIM, $SCHED_HOME/claim/<its ledger entry's name>: `<pid>
<kB> <its ledger entry>`, the measured peaks of its units not yet compiled, lowered as each ends. The checks'
compiles see the box's room less every live claim beyond the claimant's own ledger entry (LibraryFirst), so a library
unit waiting for memory is never passed by a check compile; the library's own gate does not read claims.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compile_sched  # noqa: E402  (stdlib only: the stated default of an unmeasured compile, another cut's factor)

# Files that cannot share a program, with the reason (measured; empty until one is found).
SINGLES: dict[str, str] = {}

#: THE TARGET (module note PROGRAMS SIZED FOR WALL TIME): no program's estimated compile over 5 minutes. Why 5: the
#: per-change tier must be light (Andrew 2026-12-12: "per change should be ... LIGHT"); at ~90 s a check (cpc1-0090) a
#: program then holds about three checks, so a selection of a few hundred checks still makes fewer programs than the
#: R2 inbox's 400 upload slots a job is given (tools/nvidia_central.sh NC_TS_SLOTS), and the code the members share
#: (seconds: the 38 core files compiled alone took 7 to 293 s) is compiled at most a few hundred times. Lower it when
#: the box record shows programs well under it and the wall time is still the longest program's.
TARGET_SECONDS = 300
#: a check never compiled on this box: cpc1-0090 compiled 852 files in 86,638 group seconds (about 102 s a file) and
#: rebuilt 38 of them alone in a mean of 87 s (core_state_check's 2,596 s left out): 90 s
DEFAULT_CHECK_SECONDS = 90
#: its peak share, MB: the 38 files alone peaked at 0.2 to 3.4 GB on the host column (NC_TS_PEAK_MB, 1200, the build's
#: budget of one file alone since 2026-11-22); the device column's group peaks were 1.9 times the host's on cpc2
#: (13.2 GB against 7.0 GB): 2300
DEFAULT_CHECK_PEAK_MB = {"cpu": 1200, "gpu": 2300}
#: the record is rewritten without superseded rows once it passes this size (one row per compiled program)
COSTS_COMPACT_BYTES = 4 << 20
#: the measurements kept of each program and check: an estimate takes the newest, a front check's peak bound the
#: smallest of them (module note THE ESTIMATES)
RECENT_RUNS = 3
#: THE RESERVATION MARGIN (module note THE ESTIMATES): a program is admitted with its estimated peak plus 5 percent. A
#: program's peak repeats within 1 percent run to run (cpc1-0101: the trees programs 21,642 to 21,697 MB); 5 percent
#: covers members never measured together. The box budget is itself 85 percent of the allocation (cpu_box_checks_job.sh
#: BUDGET_KB), so a peak above both is still inside the cgroup. 10 percent would admit 8 of the 21 GB programs in 202.7
#: GiB instead of 9.
PEAK_MARGIN = 0.05
#: WHAT MEMORY-BOUND MEMBERS SHARE (module note MEMORY-BOUND CHECKS): each member of such a program after its longest
#: adds this fraction of its time alone. Readings: cpc1-0101 trees_4 was still compiling at 4,785 s (then killed, rc
#: 137) against 2,970 s for its longest member alone and 5,032 s for the other three alone (at least 0.36);
#: cpc1-0090's programs of about 32 checks, about two such checks each, took 4,090 to 5,571 s against about 2,900 s for
#: one alone (about 0.4). Both are under memory pressure, so the value is rough; at any value up to 1, programs that
#: fill the memory in one wave are never slower than one check a program, and `simulate` picks the count with it.
BIG_SHARE = 0.35


def _keep_recent(seen: list, item) -> None:
    seen.append(item)
    if len(seen) > RECENT_RUNS:
        del seen[0]


def read_costs(path: str, column: str) -> list[tuple[tuple[str, ...], float, float]]:
    """[(members, seconds, peak kB)] of this column's compiled programs, oldest first, from the box's record of compiles
    (module note THE ESTIMATES). Rows are `column<TAB>kind<TAB>id<TAB>seconds<TAB>peak kB<TAB>member,member,...`; a
    malformed row is skipped. A record past COSTS_COMPACT_BYTES is rewritten with only the rows among the last
    RECENT_RUNS holding some check of their column (a row another job appends in that instant may be lost: one
    estimate, never a result)."""
    p = Path(path) if path else None
    if p is None or not p.is_file():
        return []
    rows = p.read_text(errors="replace").splitlines()
    recent: dict[tuple[str, str], list[int]] = {}
    out: list[tuple[tuple[str, ...], float, float]] = []
    for i, line in enumerate(rows):
        f = line.split("\t")
        if len(f) != 6:
            continue
        try:
            secs, peak = float(f[3]), float(f[4])
        except ValueError:
            continue
        members = tuple(sorted({m for m in f[5].split(",") if m}))
        if not members:
            continue
        for m in members:
            _keep_recent(recent.setdefault((f[0], m), []), i)
        if f[0] == column:
            out.append((members, secs, peak))
    if p.stat().st_size > COSTS_COMPACT_BYTES:
        keep = sorted({i for kept in recent.values() for i in kept})
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text("".join(rows[i] + "\n" for i in keep))
        tmp.replace(p)
    return out


def with_margin(est: tuple[float, float]) -> tuple[float, float]:
    """(seconds, the peak a program or check is admitted with: its estimate plus PEAK_MARGIN)."""
    return est[0], est[1] * (1.0 + PEAK_MARGIN)


class Estimates:
    """A check's and a program's estimated compile (seconds, peak kB) (module notes THE ESTIMATES and MEMORY-BOUND
    CHECKS) from the record's rows (read_costs). `bound_kb`: the peak from which a check is memory-bound (the budget
    over the cores; math.inf when the memory is unknown: every check light, the split of PROGRAMS SIZED FOR WALL
    TIME). DEFAULT_CHECK_SECONDS and `peak_default` for a check never compiled here."""

    def __init__(self, rows, peak_default: float, bound_kb: float = math.inf):
        self.peak_default, self.bound_kb = float(peak_default), bound_kb
        self.program: dict[tuple[str, ...], list[tuple[float, float]]] = {}
        self.alone: dict[str, list[tuple[float, float]]] = {}
        self.shared: dict[str, list[tuple[float, float]]] = {}
        for members, secs, peak in rows:
            _keep_recent(self.program.setdefault(members, []), (secs, peak))
            if len(members) == 1:
                _keep_recent(self.alone.setdefault(members[0], []), (secs, peak))
                continue
            k = len(members)
            # memory-bound: no member peaked above the program, and the members share their large closure; light:
            # additive (module note THE ESTIMATES)
            share = (secs / (1.0 + BIG_SHARE * (k - 1)), peak) if peak >= bound_kb else (secs / k, peak / k)
            for m in members:
                _keep_recent(self.shared.setdefault(m, []), share)

    def check(self, m: str) -> tuple[float, float]:
        got = self.alone.get(m) or self.shared.get(m)
        if not got:
            return float(DEFAULT_CHECK_SECONDS), self.peak_default
        return got[-1]   # (the newest measurement: module note THE ESTIMATES)

    def measured(self, m: str) -> bool:
        return m in self.alone or m in self.shared

    def bound(self, m: str) -> bool:
        """True when memory, not cores, bounds how many of this check compile at once."""
        return self.check(m)[1] >= self.bound_kb

    def program_estimate(self, members) -> tuple[float, float]:
        """(seconds, peak kB) of one program before the margin: its own newest run when a program of exactly these
        members was compiled here, else from its members' estimates (program_model)."""
        got = self.program.get(tuple(sorted(members)))
        if got:
            return got[-1]
        return program_model([self.check(m) for m in members], self.bound_kb, self.peak_default)


def program_model(est: list[tuple[float, float]], bound_kb: float, peak_default: float) -> tuple[float, float]:
    """(seconds, peak kB) of a program from its members' (seconds, peak kB) (module note MEMORY-BOUND CHECKS): with a
    memory-bound member, the largest peak and the longest member plus BIG_SHARE of the others; else the sums, the peak
    never below one check alone."""
    secs, peaks = [s for s, _ in est], [p for _, p in est]
    if max(peaks) >= bound_kb:
        return max(secs) + BIG_SHARE * (sum(secs) - max(secs)), max(peaks)
    return sum(secs), max(peak_default, sum(peaks))


def deal(members: list[str], seconds: dict[str, float], k: int) -> list[list[str]]:
    """`members` into k programs, longest first (ties by name) into the least loaded (ties by index), each sorted."""
    load = [0.0] * k
    bins: list[list[str]] = [[] for _ in range(k)]
    for m in sorted(members, key=lambda m: (-seconds[m], m)):
        i = min(range(k), key=lambda j: (load[j], j))
        load[i] += seconds[m]
        bins[i].append(m)
    return [sorted(b) for b in bins]


def name_programs(per_unit: dict[str, list[list[str]]]) -> dict[str, list[str]]:
    """{program id: members}: the unit's name when it is one program, else `<unit>_<i>`, units in name order."""
    out: dict[str, list[str]] = {}
    for u in sorted(per_unit):
        bins = [b for b in per_unit[u] if b]
        for i, members in enumerate(bins):
            out[u if len(bins) == 1 else f"{u}_{i}"] = members
    return out


def split_bins(units: dict[str, list[str]], seconds, cores: int, target: float = TARGET_SECONDS) -> dict[str, list[list[str]]]:
    """{unit: its programs} (module note PROGRAMS SIZED FOR WALL TIME): each unit's checks in ceil(estimated seconds /
    target) programs (at most one a check), one more for the unit with the longest programs until there are
    min(cores, checks) programs, dealt by `deal`. `seconds(name)` is a check's estimate. Deterministic from the names
    and the estimates."""
    units = {u: ms for u, ms in units.items() if ms}
    est = {m: float(seconds(m)) for ms in units.values() for m in ms}
    total = {u: sum(est[m] for m in ms) for u, ms in units.items()}
    k = {u: max(1, min(len(ms), math.ceil(total[u] / target))) for u, ms in units.items()}
    want = min(max(1, cores), sum(len(ms) for ms in units.values()))
    while sum(k.values()) < want:
        u = max((u for u in k if k[u] < len(units[u])), key=lambda u: (total[u] / k[u], u))
        k[u] += 1
    return {u: deal(units[u], est, k[u]) for u in sorted(k)}


def split_programs(units: dict[str, list[str]], seconds, cores: int, target: float = TARGET_SECONDS) -> dict[str, list[str]]:
    """{program id: its members, sorted}: split_bins named by name_programs."""
    return name_programs(split_bins(units, seconds, cores, target))


def simulate(programs: list[tuple[float, float]], cores: int, budget_kb: float) -> float:
    """The wall time of compiling `programs` [(seconds, peak kB)] the way cmd_compile does: longest first, up to
    `cores` at once, at every start and end the first waiting program that fits (its peak plus the running ones' within
    `budget_kb`; no budget when it is not above 0), one alone always admitted."""
    pending = sorted(programs, key=lambda p: -p[0])
    running: list[tuple[float, float]] = []   # heap of (end, peak)
    used = now = 0.0
    while pending or running:
        i = 0
        while i < len(pending) and len(running) < max(1, cores):
            secs, peak = pending[i]
            if running and budget_kb > 0 and used + peak > budget_kb:
                i += 1
                continue
            heapq.heappush(running, (now + secs, peak))
            used += peak
            del pending[i]
        now, peak = heapq.heappop(running)
        used -= peak
    return now


def memory_programs(units: dict[str, list[str]], est: Estimates, others: list[tuple[float, float]], cores: int,
                    budget_kb: float) -> tuple[dict[str, list[list[str]]], float]:
    """({unit: its memory-bound checks' programs}, the simulated wall time) (module note MEMORY-BOUND CHECKS): for each
    total count n = ceil(N / k), k = 1..N (never fewer than the units holding such checks), one program per unit and
    then one more for the unit whose programs are longest until there are n, each unit's checks dealt by `deal`; the
    count whose programs, beside `others` (the light programs, admitted (seconds, peak kB)), simulate shortest wins,
    the fewer compile seconds on a tie. Serial by nature: at most 2 x sqrt(N) candidates, each one list-scheduling pass
    over the plan's programs, well under a second in all, less than starting a worker process."""
    units = {u: ms for u, ms in units.items() if ms}
    if not units:
        return {}, simulate(others, cores, budget_kb)
    secs = {m: est.check(m)[0] for ms in units.values() for m in ms}
    load = {u: sum(secs[m] for m in ms) for u, ms in units.items()}
    n_all = len(secs)
    best: tuple[float, float, dict[str, list[list[str]]]] | None = None
    for n in sorted({max(len(units), math.ceil(n_all / k)) for k in range(1, n_all + 1)}):
        k = {u: 1 for u in units}
        while sum(k.values()) < n:
            u = max((u for u in k if k[u] < len(units[u])), key=lambda u: (load[u] / k[u], u))
            k[u] += 1
        bins = {u: deal(units[u], secs, k[u]) for u in sorted(units)}
        progs = [with_margin(est.program_estimate(b)) for u in sorted(bins) for b in bins[u]]
        wall, work = simulate(progs + others, cores, budget_kb), sum(s for s, _ in progs)
        if best is None or (wall, work) < best[:2]:
            best = (wall, work, bins)
    return best[2], best[0]


def budget_kb(given_gib: float) -> float:
    """The memory the plan fits its compiles in, kB: --budget-gib, else the box's budget when the build is a box job's
    unit (SCHED_BUDGET_KB, tools/ops/box_mem_sched.sh), else the allocation's available memory
    (tools/ops/allocation.py); 0 when none is known (then memory bounds nothing in the plan)."""
    if given_gib > 0:
        return given_gib * 1048576.0
    env = os.environ.get("SCHED_BUDGET_KB", "")
    if env.isdigit():
        return float(env)
    import allocation
    got = allocation.mem_available_bytes()
    return got / 1024.0 if got else 0.0

_MAIN = re.compile(r"^def main\(\) raises:\n((?:[ \t]+[^\n]*\n|[ \t]*\n)*)", re.M)
_DISCOVER = re.compile(r"^\s*TestSuite\.discover_tests\[__functions_in_module\(\)\]\(\)\.run\(\)\s*$")
_TEST_DEF = re.compile(r"^def (test_\w+)\(\)( raises)?\s*:", re.M)
_TEST_IMPORT = re.compile(r"^from [\w.]+ import ([^\n(]+)$", re.M)


def family(name: str) -> str:
    return name.split("_", 1)[0]


def copy_source(src: str) -> tuple[str | None, str]:
    """The member copy (main lists its tests by name), or None and the reason it must stay single."""
    m = _MAIN.search(src)
    if not m:
        return None, "no `def main() raises:`"
    body = m.group(1)
    if "suite.test[" in body or ".test[" in body:
        return src, ""
    if not _DISCOVER.fullmatch(body.strip()):
        return None, "main() is neither discovery nor tests listed by name"
    tests: list[str] = []
    for im in _TEST_IMPORT.finditer(src[:m.start()]):
        for item in im.group(1).split(","):
            alias = item.split(" as ")[-1].strip()
            if alias.startswith("test_") and alias not in tests:
                tests.append(alias)
    for d in _TEST_DEF.finditer(src):
        if d.group(1) not in tests:
            tests.append(d.group(1))
    lines = ["def main() raises:",
             "    # generated (tools/ops/native_testsuite_groups.py): the tests by name, in source order",
             "    var suite = TestSuite()"]
    lines += [f"    suite.test[{t}]()" for t in tests]
    lines += ["    suite^.run()", ""]
    return src[:m.start()] + "\n".join(lines) + src[m.end():], ""


def unit_roots(repo: Path, src: Path | None = None) -> list[tuple[str, Path]]:
    """[(unit, its root file)] of tools/ops/capi_units.json under the import root `src` (default src/; the check tree
    of THE UNIT FRONT FOR CHECKS, where a root's closure is the one its library compiles)."""
    src = Path(src) if src is not None else repo / "src"
    m = json.loads((repo / "tools" / "ops" / "capi_units.json").read_text())
    return [(u["unit"], src / u["root"]) for u in m.get("units", []) if (src / u["root"]).is_file()]


def unit_owned_dirs(repo: Path, sources=None, src: Path | None = None) -> dict[str, str]:
    """{top-level source directory under src/: the C library unit that OWNS it} (module note GROUPS BY PRODUCT UNIT):
    the directories of a unit's rows and hook modules (tools/ops/capi_units.json), and the directories exactly one
    unit root's import closure reaches (the same walk as the program keys: native_testsuite_cache.Sources). A
    directory two units claim belongs to neither (shared). `src`: the import root walked (the check tree: each root's
    closure through the front's resolver, the library unit's own)."""
    import native_testsuite_cache as ntc
    m = json.loads((repo / "tools" / "ops" / "capi_units.json").read_text())
    src = Path(src).resolve() if src is not None else repo / "src"
    claims: dict[str, set[str]] = {}
    for u in m.get("units", []):
        own = {r.split("/", 1)[0] for r in u.get("member_rows", []) + u.get("function_rows", [])}
        own |= {h.split(".", 1)[0] for h in u.get("hook_modules", [])}
        for d in own:
            claims.setdefault(d, set()).add(u["unit"])
    explicit = {d: next(iter(us)) for d, us in claims.items() if len(us) == 1}
    roots = unit_roots(repo, src)
    reach: dict[str, set[str]] = {}
    if roots:
        # one parse of the graph for the unit roots and the checks (check_units passes it)
        sources = sources or ntc.Sources(repo, [r for _, r in roots], src=src)
        for unit, root in roots:
            files, _ = sources.closure(root)
            for f in files:
                if f.is_relative_to(src):
                    rel = f.relative_to(src).parts
                    if len(rel) > 1:
                        reach.setdefault(rel[0], set()).add(unit)
    out = {d: next(iter(us)) for d, us in reach.items() if len(us) == 1}
    out.update(explicit)
    return out


#: THE CHECKS' SHAPES (lane w873, 2026-12-25; tools/ops/compile_sched.py THE CARRIED MEASUREMENT AND THE UNIT'S SHAPE). A
#: check compiles the code its closure reaches in the check tree, so a cut of a library unit changes what it compiles:
#: in round r41 the prep unit's host stages had moved behind a new seam, and the 24 programs whose checks import them were
#: still reserved at the 56 to 62 GiB measured before the cut (three at a time, 25 minutes at 3 busy cores of 32) while
#: they peaked at 0.3 to 5 GB. The record's rows carry no shape, so the shape each check was last planned at is
#: kept beside the record, <record>.shapes ({column: {check: shape}}): when a check's shape is not the one kept, every
#: row in the record that holds it was measured before the change and says nothing of it. Those rows are left out of
#: the plan (that program and check are then never measured: the unit library's peak, else FRONT_DEFAULT) and
#: said, and the new shapes are written; the compiles of this build then record the new measurements. The rows are also
#: taken out of the file, so no later plan reads them again. A check with no shape kept (a record older than the
#: file) is taken as it is, its newest measurement.
def drop_moved_rows(costs: str, column: str, shapes: dict[str, str]) -> list[str]:
    """Take the rows of `column` that hold a check whose shape moved out of the record at `costs`, keep `shapes` for the
    checks planned now, and return the checks that moved. Under the record's directory lock, each file replaced
    whole. No record: nothing."""
    path = Path(costs) if costs else None
    if path is None or not path.is_file() or not shapes:
        return []
    import fcntl
    kept_at = Path(str(path) + ".shapes")
    held = os.open(str(path.parent), os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        try:
            doc = json.loads(kept_at.read_text())
        except (OSError, ValueError):
            doc = {}
        doc = doc if isinstance(doc, dict) else {}
        kept = doc.get(column) if isinstance(doc.get(column), dict) else {}
        moved = {n for n, s in shapes.items() if kept.get(n, s) != s}
        if moved:
            def stale(line: str) -> bool:
                f = line.split("\t")
                return len(f) == 6 and f[0] == column and not moved.isdisjoint(f[5].split(","))
            lines = path.read_text(errors="replace").splitlines()
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text("".join(ln + "\n" for ln in lines if not stale(ln)))
            os.replace(tmp, path)
        doc[column] = dict(kept, **shapes)
        tmp = kept_at.with_name(f"{kept_at.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(doc, sort_keys=True))
        os.replace(tmp, kept_at)
        return sorted(moved)
    finally:
        os.close(held)


def check_units(repo: Path, entries: list[tuple[str, str]], tree: Path | None = None, seams: dict | None = None
                ) -> tuple[dict[str, str], dict[str, list[str]], set[str]]:
    """({check: its unit or "shared"}, {check: the core directories its closure reaches, most files first}, {the
    checks whose closure reaches the split runtime, core/split_unit.mojo}), from each check's import closure: the unit
    owning most of its files (ties: the unit name). `tree`: walk the closures in the check tree (THE UNIT FRONT FOR
    CHECKS: what the program compiles there; a check that reaches the split runtime opens unit libraries at run time);
    without it, in src/ (the third set is then empty). `seams`, when given, receives {check: THE CHECK'S SHAPE} from the
    same closures."""
    import native_testsuite_cache as ntc
    src = Path(tree).resolve() if tree is not None else repo / "src"

    def where(path: str) -> Path:   # a check's file under the walked import root
        return src / Path(path).relative_to("src") if tree is not None and Path(path).parts[:1] == ("src",) \
            else repo / path
    roots = unit_roots(repo, src) if (repo / "tools" / "ops" / "capi_units.json").is_file() else []
    sources = ntc.Sources(repo, [r for _, r in roots] + [where(p) for _, p in entries], src=src)
    owned = unit_owned_dirs(repo, sources, src) if roots else {}
    runtime = (src / "core" / "split_unit.mojo").resolve()
    units, dirs, reach = {}, {}, set()
    calls: dict[str, set[str]] = {}
    if seams is not None and roots:
        import check_tiers
        m = json.loads((repo / "tools" / "ops" / "capi_units.json").read_text())
        named = check_tiers.seam_callees(m)
        calls = {t: named.get(t, set()) for t in (m.get("front") or {}).get("overlay") or {}}
    for name, path in entries:
        files, _ = sources.closure(where(path))
        if calls:
            seams[name] = compile_sched.seam_shape(
                [f.relative_to(src).as_posix() for f in files if f.is_relative_to(src)], calls)
        if tree is not None and runtime in files:
            reach.add(name)
        per_unit: dict[str, int] = {}
        per_dir: dict[str, int] = {}
        for f in files:
            if not f.is_relative_to(src):
                continue
            rel = f.relative_to(src).parts
            if len(rel) < 2 or rel[0] == "checks":
                continue
            per_dir[rel[0]] = per_dir.get(rel[0], 0) + 1
            if rel[0] in owned:
                per_unit[owned[rel[0]]] = per_unit.get(owned[rel[0]], 0) + 1
        units[name] = min(per_unit, key=lambda u: (-per_unit[u], u)) if per_unit else "shared"
        dirs[name] = sorted(per_dir, key=lambda d: (-per_dir[d], d))
    return units, dirs, reach


def unit_groups(names: list[str], unit_of: dict[str, str]) -> dict[str, list[str]]:
    """{group id = the unit's name: its members, sorted} (module note GROUPS BY PRODUCT UNIT; Andrew 2026-12-12: "the
    check groups line up exactly with the library units"): ONE group per unit, deterministic from the names and their
    units only (never the machine, never the costs)."""
    out: dict[str, list[str]] = {}
    for n in sorted(names):
        out.setdefault(unit_of.get(n, "shared"), []).append(n)
    return dict(sorted(out.items()))


def driver(members: list[str]) -> str:
    out = ["# generated by tools/ops/native_testsuite_groups.py (never tracked): one program for these TestSuite",
           "# check files; MOJOLEARN_TS_FILE names the file whose tests run.",
           "from std.os import getenv"]
    out += [f"from ts_{n} import main as _main_{i}" for i, n in enumerate(members)]
    out += ["", "", "def main() raises:", '    var which = getenv("MOJOLEARN_TS_FILE")']
    for i, n in enumerate(members):
        out += [f'    if which == "{n}":', f"        _main_{i}()", "        return"]
    out += ['    raise Error("MOJOLEARN_TS_FILE=" + which + " names no file of this group: '
            + " ".join(members) + '")', ""]
    return "\n".join(out)


def _entries(path: str) -> list[tuple[str, str]]:
    return [tuple(line.split()[:2]) for line in Path(path).read_text().splitlines() if len(line.split()) >= 2]


def unaccounted(plan: list[str], names: list[str]) -> list[str]:
    """THE ACCOUNTING (lane w46-plan, 2026-12-13): one line per planned check that is not in exactly one program of the
    plan (a `group` member or a `single`), and per program member that is no planned check; [] when every check is
    planned once. Both forms of plan refuse to write a plan that drops or doubles a check: a check missing from the plan
    would read as not run in no result at all, never as a failure."""
    seen: dict[str, int] = {}
    for line in plan:
        f = line.split()
        held = f[2:] if f[:1] == ["group"] else f[1:2] if f[:1] == ["single"] else []
        for m in held:
            seen[m] = seen.get(m, 0) + 1
    wanted: dict[str, int] = {}
    for n in names:
        wanted[n] = wanted.get(n, 0) + 1
    out = [f"{n}: listed {wanted[n]} times" for n in sorted(wanted) if wanted[n] > 1]
    out += [f"{n}: in no program" for n in sorted(wanted) if n not in seen]
    out += [f"{n}: in {seen[n]} programs" for n in sorted(seen) if seen[n] > 1]
    out += [f"{n}: in a program but not a planned check" for n in sorted(seen) if n not in wanted]
    return out


def finish_plan(gen: Path, plan: list[str], names: list[str]) -> int:
    """Write and print the plan when THE ACCOUNTING holds; else name every check it loses or doubles and fail."""
    bad = unaccounted(plan, names)
    if bad:
        print(f"testsuite plan: REFUSED: {len(bad)} checks not planned exactly once ({len(names)} listed): "
              + "; ".join(bad[:20]) + (f"; and {len(bad) - 20} more" if len(bad) > 20 else ""), file=sys.stderr)
        return 3
    (gen / "plan.txt").write_text("\n".join(plan) + "\n")
    print("\n".join(plan))
    return 0


def write_program(gen: Path, gid: str, members: list[str], copies: dict[str, str], dirs: dict[str, list[str]],
                  plan: list[str]) -> str:
    """One group program into DIR (its members' copies and its driver) and its `group` line onto `plan`; returns the
    top directories its members reach, for its `why` line (both forms of plan)."""
    reach: dict[str, int] = {}
    for m in members:
        (gen / f"ts_{m}.mojo").write_text(copies[m])
        for d in dirs.get(m, [])[:3]:
            reach[d] = reach.get(d, 0) + 1
    (gen / f"ts_group_{gid}.mojo").write_text(driver(members))
    plan.append(f"group {gid} " + " ".join(members))
    return ",".join(sorted(reach, key=lambda d: (-reach[d], d))[:4]) or "-"


# ---- THE UNIT FRONT FOR CHECKS (lane w44-unit-checks, 2026-12-13; tools/ops/check_overlay.py) -----------------------
# With --tree (the check tree native_testsuite.sh build stages), a core check is compiled against the split stage: its
# own imports and the front's resolver and seams, never every family (the other families run in the built unit
# libraries). Measured before, box job cpc1-0101: about 30 checks that make or fit a state by name compiled at 19.6 to
# 25.4 GB for 1,580 to 3,840 s each, the native programs 160,000 core-seconds against the library's 17,268. So:
# - ONE PROGRAM PER LIBRARY UNIT (Andrew, 2026-12-13: "split the checks to line up with the library"): a unit's checks
#   share one program, named after the unit, so the unit's code the checks reach compiles once for all of them and a
#   change in one unit recompiles that unit's program (and `shared`'s when shared code changed). A unit's program is
#   split when its ESTIMATE (below; measured or not, lane w46-plan: the big units are split from the first run, never
#   one 83-minute compile waiting for a measurement) is over FRONT_SPLIT_FACTOR x the unit's own library compile (or
#   TARGET_SECONDS, whichever is more), into the fewest programs within it (at most one a check), dealt by `deal`
#   (`front_bins`). No core-count floor: the 26 unit programs and the light ones fill the cores, and a
#   floor would compile a unit's code once per extra program. The checks of NO library unit (`shared`: they share no
#   unit's code) are split for wall time as the whole-core plan splits light checks (split_bins: TARGET_SECONDS, at
#   least the cores the unit programs leave), DEFAULT_CHECK_SECONDS each until measured.
# - THE ESTIMATES: a program measured before with exactly these members takes its own last runs; otherwise the unit's
#   library compile (the store's peaks.tsv, --lib-peaks: the closure the unit's program reaches at most) plus
#   FRONT_MEMBER_SECONDS a member for its own test code, at the unit library's peak; members measured in front
#   programs on this box add their measured own part instead (their program's seconds beyond the base, over its
#   members), and once every member is measured their programs' peak replaces the library's. The record keeps these programs apart from the whole-core
#   ones (column `<column>/front`): the same members cost an order of magnitude less here.
# - WHOLE_CORE: the checks that cannot run against the built units, each with its reason, compiled alone as before.
#: a unit program is split when its estimate is over this many times its unit's own library compile
FRONT_SPLIT_FACTOR = 2.0
#: a member's own test code inside a unit program: cpc1-0098's trees program, 157 checks in 3,796 s, about 24 s each
#: beside the code they share
FRONT_MEMBER_SECONDS = 25.0
#: a unit with no library measurement: its seconds the longest unit compile of box job cpc1-0101 (nnrt 1,888 s: it starts
#: early), its memory the MEDIAN of the measured units (`unit_base`; lane w976, 2026-12-28, as tools/ops/compile_sched.py
#: THE RESERVATION OF A COMPILE NEVER MEASURED), with none measured compile_sched.UNMEASURED_PEAK_GIB, 2 GiB. It was
#: 12 GiB, the most any unit took; round r50's program plan had no library measurement in time and reserved 28 of its
#: 268 programs at 10.5 GiB each (the 10 GiB default and the margin)
FRONT_DEFAULT = (1888.0, compile_sched.UNMEASURED_PEAK_GIB * 1048576)
#: A MEASUREMENT OF ANOTHER CUT, KNOWN BY ITS SIZE (lane w976, 2026-12-28). THE CHECKS' SHAPES below tells a check that
#: compiles other code than its record from the shapes kept beside the record; a row written before shapes were kept has
#: none to compare, and is taken. Round r50's record still held such rows of round r40, of before prep's stages left the
#: closures: decomposition_2 at 57.4 GiB and five trees programs at 58, and every check of decomposition_2, measured
#: nowhere since, lent that peak to its new programs. 11 programs were reserved at 60.2 GiB each, so THREE of them
#: filled the box's 202.7 GiB. A front program compiles its unit's closure and its members' own test code, so its peak
#: stands near its unit's library compile: in that record 635 programs of 21 units peaked at no more than 3.71 times it,
#: and those 6 at 13.7 to 18.3 times. A row over this many times the largest MEASURED library peak of its
#: members' units is left out of the plan, and said; a unit with no measurement leaves nothing out. A program that
#: really grew so far is admitted low once and measured again; the gate reads the memory there is
#: (capi_split.MemoryGate), and a compile the machine stops is compiled again at more (OOM_RETRY_FACTOR)
FRONT_STALE_FACTOR = compile_sched.OTHER_CUT_FACTOR
#: the checks that stay whole-core, with the reason (by name; the define readers are found by `whole_core_reason`)
WHOLE_CORE: dict[str, str] = {}


def whole_core_reason(column: str, name: str, text: str) -> str:
    """Why check `name` (source `text`) cannot run against the built units on `column`, "" when it can: a WHOLE_CORE
    name, or, on the GPU column, a reader of the resident upload counters (core/resident_upload_count.mojo: compiled
    only under -D MOJOLEARN_RESIDENT_UPLOAD_COUNT=1, the native checks' GPU define; the library units are built without
    it and note nothing, so the counters would read 0 around a fit that ran in a unit). The device hand-off's counts
    (`handoff_crossings` / `handoff_slots`, kept in every build, the units included) are not such a counter: their
    reader (checks/native_tests/w25_pipeline.mojo) is planned in the unit front and asserts them there (lane
    w80-handoff-count, 2026-12-14)."""
    if name in WHOLE_CORE:
        return WHOLE_CORE[name]
    if column == "gpu" and "resident_upload_copies" in text:
        return "reads_the_resident_upload_counters:_the_built_units_are_compiled_without_MOJOLEARN_RESIDENT_UPLOAD_COUNT"
    return ""


def library_costs(path: str) -> dict[str, tuple[float, float]]:
    """{library unit ("front" included): (compile seconds, peak kB)} from a split build's peaks.tsv (tools/ops/
    capi_split.py: `unit seconds peak_gib est_gib rc`; a failed compile's peak is a lower bound, kept as one); {} when
    there is none. A row of 0 seconds is a plan's reservation of a unit never measured (compile_sched.py
    write_planned_peaks), no measurement: left out."""
    p = Path(path) if path else None
    if p is None or not p.is_file():
        return {}
    out = {}
    for line in p.read_text(errors="replace").splitlines()[1:]:
        f = line.split("\t")
        try:
            if float(f[1]) > 0:
                out[f[0]] = (float(f[1]), float(f[2]) * 1048576)
        except (IndexError, ValueError):
            continue
    return out


def unit_base(lib: dict[str, tuple[float, float]], unit: str) -> tuple[float, float]:
    """(seconds, peak kB) of library `unit` in `lib` (library_costs); one never measured: FRONT_DEFAULT's seconds and the
    median of the measured peaks (FRONT_DEFAULT's when none is)."""
    if unit in lib:
        return lib[unit]
    return FRONT_DEFAULT[0], statistics.median([p for _, p in lib.values()]) if lib else FRONT_DEFAULT[1]


def drop_other_cuts(rows, unit_of: dict[str, str], lib: dict[str, tuple[float, float]]) -> tuple[list, list]:
    """(the rows of `rows` (read_costs) the plan takes, those left out as measurements of another cut:
    FRONT_STALE_FACTOR). `unit_of`: the planned checks' units; the bound of a row is the largest library peak of its
    planned members' units ("shared": the front's), and a row of an unmeasured unit or of no planned check is taken."""
    kept, out = [], []
    for row in rows:
        units = {"front" if unit_of[m] == "shared" else unit_of[m] for m in row[0] if m in unit_of}
        known = units and all(u in lib for u in units)
        (out if known and row[2] > FRONT_STALE_FACTOR * max(lib[u][1] for u in units) else kept).append(row)
    return kept, out


class FrontRecord:
    """The box's record of unit-front programs (read_costs over `<column>/front`): a program measured with exactly
    some members, and per member the programs it was measured in (seconds, members, peak: a member never peaks above
    its program). A member's OWN part of a program is the program's seconds beyond its unit's base, over its members
    (lane w46-plan: the share was the program's seconds over its members, the unit's base included, so a measured
    member taken into a smaller program carried only a fraction of the base the smaller program compiles again: a
    third of a unit measured at 5,000 s read 1,667 s instead of the base plus its part)."""

    def __init__(self, rows):
        self.program: dict[tuple[str, ...], list[tuple[float, float]]] = {}
        self.share: dict[str, list[tuple[float, int, float]]] = {}
        order: list[tuple[str, ...]] = []
        for members, secs, peak in rows:
            _keep_recent(self.program.setdefault(members, []), (secs, peak))
            for m in members:
                _keep_recent(self.share.setdefault(m, []), (secs, len(members), peak))
            order.append(members)
        # each recorded program's members once, newest first (THE DEALING HOLDS); appended then reversed once (was an
        # insert at the front per row, quadratic in a record of up to COSTS_COMPACT_BYTES, with every repeat kept)
        self.newest: list[tuple[str, ...]] = list(dict.fromkeys(reversed(order)))

    def measured(self, m: str) -> bool:
        return m in self.share

    def own(self, m: str, base: float, default: float) -> float:
        """A member's own seconds beside its unit's `base` (its newest program's), else `default`."""
        got = self.share.get(m)
        if not got:
            return default
        secs, n, _peak = got[-1]
        return max(0.0, secs - base) / n

    def estimate(self, members, base: tuple[float, float], member: float = FRONT_MEMBER_SECONDS) -> tuple[float, float]:
        """(seconds, peak kB) of one program of `members` whose unit compiles in `base`: a program measured with
        exactly these members, its own newest run; else the base plus each member's own part (`member` seconds an
        unmeasured one), at the largest of the base's and the members' programs' peaks (THE ESTIMATES above)."""
        got = self.program.get(tuple(sorted(members)))
        if got:
            return got[-1]
        secs = base[0] + sum(self.own(m, base[0], member) for m in members)
        # the reservation is the unit library's peak UNTIL MEASURED (lane w46-plan): every member measured, the largest
        # of their own peaks; else that and the library's, whichever is more.
        # A MEMBER'S OWN PEAK IS THE SMALLEST OF ITS RECENT PROGRAMS' (2026-12-15, box job cpc1c-0004). A program peaks
        # at its largest member's (module note MEMORY-BOUND CHECKS), so every program a member was compiled in bounds
        # that member's peak from above, and the smallest of them is the tightest bound measured. Before, the largest:
        # one heavy member lent its peak to every program-mate for RECENT_RUNS runs, and the re-dealt mates carried it
        # into every program of their unit. cpc1c-0004 admitted decomposition_0..3 at 13.6 GiB each and measured 2.3,
        # 1.7, 11.9 and 2.6 GiB; nnsession_0..10 at 9.4 GiB each against 3.1 to 5.8 GiB. Its first 19 programs reserved
        # 191.5 of the box's 202.7 GiB for about 98 GiB of peaks, so the library ran 3 units while 26 waited 150 to
        # 417 s (logs/lib-cpu.log `wait=`).
        # WHAT THE RECORD CAN SAY (audit, 2026-12-15): peaks are recorded per PROGRAM (compile_unit: /usr/bin/time's
        # maximum resident set of the one compiler), never per check, so a member's own peak is unknown. The smallest
        # program it was in is still an upper bound of it (that program compiled its whole closure); a program's peak is
        # not shared among its members (memory is not additive: the module note's trees programs peaked at their largest
        # member's), so no division. What is NOT bounded is a NEW mix whose closures' union compiles larger than any
        # program measured. Guards: PEAK_MARGIN; the gate's reading at each admission (capi_split.MemoryGate counts what
        # running compiles hold now, not what they will grow to; it neither waits on nor kills a running compile); and
        # a compile the out-of-memory killer stops is a machine fault, never a check's (OOM_RETRY_FACTOR,
        # CHECK_COMPILE_OOM_SCORE_ADJ, native_checks_report.py OUT OF MEMORY). Most programs are not new mixes: THE
        # DEALING HOLDS keeps recorded programs, which take their own measured peak (above).
        seen = [min(p for _, _, p in self.share[m]) for m in members if m in self.share]
        peak = max(seen) if seen and len(seen) == len(members) else max([base[1]] + seen)
        return secs, peak


def front_bins(members: list[str], rec: FrontRecord, base: tuple[float, float], target: float) -> list[list[str]]:
    """A unit's checks in programs (ONE PROGRAM PER LIBRARY UNIT above): the fewest programs, dealt by `deal`, whose
    every estimate is within max(target, FRONT_SPLIT_FACTOR x the unit's library compile), measured or not (lane
    w46-plan: split only after a measurement, the first run compiled trees' 158 checks as one program of about 4,970 s,
    1,021 s base plus 25 s a check, against a limit of 2,042 s: now four programs of about 2,000 s from the first run);
    one a check when even that is over. `deal` places each member in exactly one program (THE ACCOUNTING checks it).
    The programs recorded on this box are kept as they were dealt (`dealing_holds`), the rest dealt so."""
    limit = max(target, FRONT_SPLIT_FACTOR * base[0])

    def fresh(ms: list[str]) -> list[list[str]]:
        secs = {m: rec.own(m, base[0], FRONT_MEMBER_SECONDS) for m in ms}
        for k in range(1, len(ms) + 1):
            bins = [b for b in deal(ms, secs, k) if b]
            if all(rec.estimate(b, base)[0] <= limit for b in bins):
                return bins
        return [[m] for m in sorted(ms)]
    return dealing_holds(members, rec, limit, fresh)


#: THE DEALING HOLDS (2026-12-15): a recorded program is dealt again as it was while its measured compile is within
#: this many times the limit a new program is dealt to (a re-deal would miss every program of the unit in the cache)
REUSE_SLACK = 1.5
#: ... and while the programs kept plus those dealt for the rest are at most this many times a fresh dealing's count.
#: Each program compiles its unit's code once, so more programs cost compiler seconds (never wall time: no kept
#: program is over REUSE_SLACK x the limit, and they compile side by side); the factor bounds the piecemeal programs a
#: run of changing selections could pile up. One added check beside three kept programs where a fresh dealing makes
#: two is four: kept.
REUSE_PROGRAM_FACTOR = 2


def dealing_holds(members: list[str], rec: FrontRecord, limit: float, fresh, rest=None) -> list[list[str]]:
    """A unit's programs (THE DEALING HOLDS, 2026-12-15): the programs recorded on this box (FrontRecord, newest first)
    whose members are all among `members`, none in an earlier kept one, of more than one check (a single's record is a
    failed group's file compiled alone, never a dealing) unless it is the unit's only check, and measured within
    REUSE_SLACK x `limit`; the members no kept program holds dealt by `rest` (members -> programs; default `fresh`, the
    dealing of before). The fresh dealing of all `members` instead when nothing is kept or when keeping would make more
    than REUSE_PROGRAM_FACTOR times its programs.

    Why: a program's cache key holds its member list (native_testsuite_cache.py: the generated driver), and the dealing
    read the box's record of compiles, which every build moves. Box jobs cpc1c-0002 and cpc1c-0003 planned the same
    416 checks, one file apart (src/capi/split/unit_nntrain.mojo, a library unit's root); 0002 dealt them into 32
    programs, 0003 into 39, and only 9 member lists were the same. 29 of 0003's 30 cache misses were `first differing
    field generated.driver` (native/logs/build-cpu.log): the programs of the split units (shared, prepsel,
    decomposition, nnsession) compiled again, 12,966 compiler seconds and 18:43 of wall; the units dealt as one program
    (stats, cluster, trees ...) were reused. A program kept here has the members it had, so its key moves only with its
    sources. Deterministic from the record and the names."""
    wanted = set(members)
    taken: set[str] = set()
    kept: list[list[str]] = []
    for prog in rec.newest:
        held = set(prog)
        if not held <= wanted or held & taken or (len(prog) == 1 and len(wanted) > 1):
            continue
        if rec.program[prog][-1][0] > REUSE_SLACK * limit:   # (its newest run: module note THE ESTIMATES)
            continue
        kept.append(sorted(prog))
        taken |= held
        if taken == wanted:
            break
    new = fresh(sorted(members))
    if not kept:
        return new
    left = sorted(wanted - taken)
    bins = kept + ((rest or fresh)(left) if left else [])
    return bins if len(bins) <= REUSE_PROGRAM_FACTOR * len(new) else new


def plan_front(a, repo: Path, gen: Path, entries, copies: dict[str, str], grouped: list[str],
               singles: list[tuple[str, str]], tree: Path) -> int:
    """The plan of THE UNIT FRONT FOR CHECKS (block note above). Lines beside the core plan's: `tree <dir>` (the import
    root every front program compiles against), `form <id> front|core` per program and single, `units <id>` for a
    program a member of which reaches the split runtime (it runs from its run directory, beside the built units:
    tools/ops/check_overlay.py THE RUN DIRECTORY; native_testsuite.sh unit_ready)."""
    paths = dict(entries)
    core_only = {}
    for n, p in entries:
        why = whole_core_reason(a.column, n, copies.get(n) or (repo / p).read_text(errors="replace"))
        if why:
            core_only[n] = why
    grouped = [n for n in grouped if n not in core_only]
    front_singles = [(n, why) for n, why in singles if n not in core_only]
    walked = grouped + [n for n, _ in front_singles]
    shapes: dict[str, str] = {}
    unit_of, dirs, reach = check_units(repo, [(n, paths[n]) for n in walked], tree, shapes) if walked else ({}, {}, set())
    lib = library_costs(a.lib_peaks)
    # THE CHECKS' SHAPES: the measurements of checks that compile other code now leave the record first
    moved = drop_moved_rows(a.costs, f"{a.column}/front", shapes)
    if moved:
        print(f"{len(moved)} checks compile another cut of the library than the record measured: planned "
              f"as never measured ({', '.join(moved[:12])}{', ...' if len(moved) > 12 else ''})", file=sys.stderr)

    rows, left_out = drop_other_cuts(read_costs(a.costs, f"{a.column}/front"), unit_of, lib)
    if left_out:
        print(f"{len(left_out)} recorded programs are of another cut of the library (over {FRONT_STALE_FACTOR:g} times "
              "their unit's compile): left out of the plan: "
              + ", ".join(f"{m[0]}.. {len(m)} checks at {peak / 1048576:.1f} GiB" for m, _s, peak in left_out[:6]),
              file=sys.stderr)
    rec = FrontRecord(rows)
    light_peak = DEFAULT_CHECK_PEAK_MB[a.column] * 1024

    def base(u: str, members=()) -> tuple[float, float]:
        """A program's base: a unit's own library compile; a `shared` program none (its members are light checks of no
        unit, DEFAULT_CHECK_SECONDS each), at the front library's peak when a member reaches the front's code"""
        if u == "shared":
            front = unit_base(lib, "front")[1]
            return 0.0, front if any(m in reach for m in members) else light_peak
        return unit_base(lib, u)

    def estimate(u: str, members) -> tuple[float, float]:
        return rec.estimate(members, base(u, members), DEFAULT_CHECK_SECONDS if u == "shared" else FRONT_MEMBER_SECONDS)
    units = unit_groups(grouped, unit_of)
    bins = {u: front_bins(ms, rec, base(u), a.target_seconds) for u, ms in units.items() if u != "shared"}
    if units.get("shared"):
        # the checks of no library unit share no unit's code: split for wall time as the whole-core plan splits its
        # light checks (split_bins: the target, and the cores the unit programs leave); THE DEALING HOLDS as for a
        # unit's programs, the checks no kept program holds split by the target alone (no core floor: a floor would
        # deal two new checks into two programs and outnumber a fresh dealing)
        def shared_secs(m):
            return rec.own(m, 0.0, DEFAULT_CHECK_SECONDS)
        left = max(1, a.cores - sum(len(b) for b in bins.values()))
        bins["shared"] = dealing_holds(
            units["shared"], rec, a.target_seconds,
            lambda ms: split_bins({"shared": ms}, shared_secs, left, a.target_seconds)["shared"],
            lambda ms: split_bins({"shared": ms}, shared_secs, 1, a.target_seconds)["shared"])
    programs = name_programs(bins)
    plan, est, progs = [f"tree {tree}"], [], []
    for gid, members in programs.items():
        u = unit_of.get(members[0], "shared")
        for m in members:
            secs, peak = with_margin(estimate(u, [m]))
            est.append(f"est {m} {round(secs)} {round(peak)}")
        top = write_program(gen, gid, members, copies, dirs, plan)
        plan.append(f"form {gid} front")
        if any(m in reach for m in members):
            plan.append(f"units {gid}")
        plan.append(f"why {gid} {u} unit-front:_its_members'_own_imports_({top})_and_the_front's_resolver,_the_other"
                    f"_families_from_the_built_unit_libraries")
        secs, peak = with_margin(estimate(u, members))
        progs.append((secs, peak))
        plan.append(f"cost {gid} {round(secs)} {round(peak)} {sum(rec.measured(m) for m in members)}/{len(members)}")
    for n, why in front_singles:
        u = unit_of.get(n, "shared")
        plan += [f"single {n} {why.replace(' ', '_')}", f"form {n} front"] + ([f"units {n}"] if n in reach else [])
        secs, peak = with_margin(estimate(u, [n]))
        progs.append((secs, peak))
        est.append(f"est {n} {round(secs)} {round(peak)}")
    # the whole-core checks (WHOLE_CORE): alone, from the record of whole-core compiles, as the core plan sizes them
    core = Estimates(read_costs(a.costs, a.column), DEFAULT_CHECK_PEAK_MB[a.column] * 1024)
    for n in sorted(core_only):
        plan += [f"single {n} whole-core:{core_only[n]}", f"form {n} core"]
        secs, peak = with_margin(core.check(n))
        progs.append((secs, peak))
        est.append(f"est {n} {round(secs)} {round(peak)}")
    budget = budget_kb(a.budget_gib)
    plan.append(f"memory {round(budget)} 0 0 0 {round(simulate(progs, a.cores, budget))}")
    plan += est
    return finish_plan(gen, plan, [n for n, _ in entries])


def cmd_plan(a) -> int:
    entries = _entries(a.list)
    if a.select:  # only the selected checks are planned (module note ONLY THE SELECTED CHECKS ARE PLANNED)
        selected = {n for n, _ in _entries(a.select)}
        entries = [(n, p) for n, p in entries if n in selected]
    repo = Path(a.repo).resolve()
    gen = Path(a.gen)
    gen.mkdir(parents=True, exist_ok=True)
    for old in gen.glob("ts_*.mojo"):
        old.unlink()
    (gen / "plan.txt").unlink(missing_ok=True)   # a refused plan (finish_plan) leaves none, never the last build's
    grouped: list[str] = []
    copies: dict[str, str] = {}
    singles: list[tuple[str, str]] = []
    for name, path in entries:
        if name in SINGLES:
            singles.append((name, SINGLES[name]))
            continue
        text, why = copy_source((repo / path).read_text() if not Path(path).is_absolute() else Path(path).read_text())
        if text is None:
            singles.append((name, why))
            continue
        copies[name] = text
        grouped.append(name)
    if a.tree:
        return plan_front(a, repo, gen, entries, copies, grouped, singles, Path(a.tree).resolve())
    unit_of, dirs, _ = check_units(repo, [(n, p) for n, p in entries if n in copies]) if grouped else ({}, {}, set())
    # the estimates (module note THE ESTIMATES): the box's record, else the defaults; a check whose peak is above the
    # memory per core is memory-bound (module note MEMORY-BOUND CHECKS)
    budget = budget_kb(a.budget_gib)
    bound = budget / max(1, a.cores) if budget > 0 else math.inf
    ests = Estimates(read_costs(a.costs, a.column), DEFAULT_CHECK_PEAK_MB[a.column] * 1024, bound)
    units = unit_groups(grouped, unit_of)
    light = split_bins({u: [m for m in ms if not ests.bound(m)] for u, ms in units.items()},
                       lambda m: ests.check(m)[0], a.cores, a.target_seconds)
    light_progs = [with_margin(ests.program_estimate(b)) for bins in light.values() for b in bins]
    heavy, wall = memory_programs({u: [m for m in ms if ests.bound(m)] for u, ms in units.items()}, ests, light_progs,
                                  a.cores, budget)
    programs = name_programs({u: light.get(u, []) + heavy.get(u, []) for u in set(light) | set(heavy)})
    plan, est = [], []
    for gid, members in programs.items():
        for m in members:
            secs, peak = with_margin(ests.check(m))
            est.append(f"est {m} {round(secs)} {round(peak)}")
        top = write_program(gen, gid, members, copies, dirs, plan)
        plan.append(f"why {gid} {unit_of.get(members[0], 'shared')} core-compiled:_its_members_import_the_core's_own"
                    f"_modules_({top}),_not_only_the_C_library's_public_surface")
        # the program's estimate and the peak it is admitted with (module note THE ESTIMATES)
        secs, peak = with_margin(ests.program_estimate(members))
        plan.append(f"cost {gid} {round(secs)} {round(peak)} {sum(ests.measured(m) for m in members)}/{len(members)}")
    # a check over the target alone: measured in a program of its own, or its share already over the target
    slow = [f"slow {m} {round(ests.check(m)[0])} {'measured-alone' if m in ests.alone else 'share'}"
            for m in sorted(copies) if ests.measured(m) and ests.check(m)[0] > a.target_seconds]
    plan += [f"single {n} {why.replace(' ', '_')}" for n, why in singles]
    n_bound = sum(len(ms) for bins in heavy.values() for ms in bins)
    plan.append(f"memory {round(budget)} {round(bound) if bound != math.inf else 0} {n_bound} "
                f"{sum(len(bins) for bins in heavy.values())} {round(wall)}")
    plan += slow + est
    return finish_plan(gen, plan, [n for n, _ in entries])


def plan_estimates(gen: Path) -> tuple[list[str], dict[str, tuple[float, float]], dict[str, list[str]]]:
    """(the plan's lines, {unit or check: (estimated seconds, peak kB)} from its `cost` lines, else its `est` lines,
    {group id: its member checks})."""
    plan = (gen / "plan.txt").read_text().splitlines()
    cost: dict[str, tuple[float, float]] = {}
    groups: dict[str, list[str]] = {}
    for line in plan:
        f = line.split()
        if len(f) >= 4 and f[0] in ("cost", "est"):
            if f[0] == "cost" or f[1] not in cost:
                cost[f[1]] = (float(f[2]), float(f[3]))
        elif len(f) >= 3 and f[0] == "group":
            groups[f[1]] = f[2:]
    return plan, cost, groups


def longest_first(units: list[tuple[str, str]], cost: dict[str, tuple[float, float]]):
    return sorted(((k, i) + cost.get(i, (0.0, 0.0)) for k, i in units), key=lambda u: (-u[2], u[1]))


def compile_units(gen: Path, units_file: str = "") -> list[tuple[str, str, float, float]]:
    """[(kind, id, estimated seconds, estimated peak kB)], longest first (ties by id): the plan's `group` and `single`
    units, or UNITS_FILE's `<kind> <id>` lines (a failed group's files, `single <name>`). A unit's estimate is its
    `cost` line, else its check's `est` line, else 0 s and 0 kB (the gate then admits it on the memory it reads)."""
    plan, cost, _groups = plan_estimates(gen)
    rows = Path(units_file).read_text().splitlines() if units_file else plan
    return longest_first([(f[0], f[1]) for f in (r.split() for r in rows) if len(f) >= 2 and f[0] in ("group", "single")],
                         cost)


#: compile_unit's own line for a group (tools/ops/native_testsuite.sh): `testsuite build group <k> rc=<rc> ...`
_GROUP_RC = re.compile(r"^testsuite build group (\S+) rc=(\d+)", re.M)
#: ... and for a single the out-of-memory killer stopped (`testsuite build single <name> rc=<rc> ... killed for memory`)
_SINGLE_KILLED = re.compile(r"^testsuite build single (\S+) rc=\d+ .* killed for memory$", re.M)
#: A SINGLE KILLED FOR MEMORY IS COMPILED ONCE MORE (audit of the per-member peaks, 2026-12-15): at this many times the
#: reservation it was killed at (a unit alone always starts, so a reservation above the memory waits until nothing
#: else of this build runs). A group killed so is already compiled again, one file at a time (A FAILED GROUP'S FILES IN
#: THE SAME PASS). A second kill writes the check's row as OUT OF MEMORY (tools/ops/native_checks_report.py): not run,
#: never failed, run again by the next job.
OOM_RETRY_FACTOR = 2.0
#: ... and every check compile asks the kernel to pick it first when the box runs out of memory: the library's units
#: (unit lib-cpu, the job's longest path, whose loss ends every front check NOT RUN) are not chosen while a check
#: compile is there to free the memory. Raising one's own oom_score_adj needs no privilege; 500 of 1000.
CHECK_COMPILE_OOM_SCORE_ADJ = 500

GIB_KB = 1048576

#: THE CHECK COMPILES YIELD THE CPU TO THE LIBRARY (2026-12-15). Each check compile runs at this `nice` value. On the
#: CPU box the library build (unit lib-cpu: one single-threaded compile per library unit) runs beside these compiles,
#: and the library is the job's longest path: the linked checks, the adapters and every check that opens the built
#: units wait for it. Box job cpc1c-0004 ran 29 library units beside 32 check compiles on 32 vCPUs (16 cores); its
#: longest unit, nnrt, took real 1,206 s for 947 s of its own CPU (logs/lib-cpu.log), while every check compile ended
#: before the library did (build-cpu 27:38, lib-cpu 29:47). A lower priority changes only who runs first when there are
#: more compiles than cores: the box stays as busy, and no compile is held back while a core is free.
CHECK_COMPILE_NICE = 10


def nice_step(own: int) -> int:
    """What a check compile adds to this runner's niceness OWN: CHECK_COMPILE_NICE, never past 19, Linux's
    last value (macOS takes 20: a runner already at nice 10 gave its compiles that)."""
    return min(CHECK_COMPILE_NICE, max(0, 19 - own))


class LibraryClaim:
    """What a library build on this box still wants (module note LIBRARY FIRST), kept in $SCHED_HOME/claim/<its ledger
    entry's name> as `<pid> <kB> <ledger entry>` by the library's build (tools/ops/check_tiers.py lib): `need_kb`, every
    unit not yet compiled by its peak. `line(text)` reads the build's output and drops a unit at its
    `capi_split: <unit> rc=` line (tools/ops/capi_split.py prints one per unit); `close()` removes the claim."""

    _DONE = re.compile(r"^capi_split: (\S+)\s+rc=-?\d")

    def __init__(self, entry: str, need_kb: dict[str, int]):
        self.entry = Path(entry)
        self.need = dict(need_kb)
        self.path = self.entry.parent.parent / "claim" / self.entry.name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write()

    def _write(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(f"{os.getpid()} {sum(self.need.values())} {self.entry}\n")
        os.replace(tmp, self.path)

    def want(self, need_kb: dict[str, int]) -> None:
        """Claim `need_kb` from now on (the library's plan, once known: tools/ops/check_tiers.py cmd_lib)."""
        self.need = dict(need_kb)
        self._write()

    def line(self, text: str) -> None:
        m = self._DONE.match(text)
        if m and self.need.pop(m.group(1), None) is not None:
            self._write()

    def close(self) -> None:
        self.path.unlink(missing_ok=True)


def claimed_gib(home: Path) -> float:
    """GiB the live claims under `home` (the box's SCHED_HOME) want beyond their claimants' own ledger entries
    (module note LIBRARY FIRST). A claim whose process is gone counts nothing."""
    import capi_split as bmg
    d = Path(home) / "claim"
    total = 0
    for path in (d.iterdir() if d.is_dir() else ()):
        if path.name.endswith(".tmp") or bmg.BoxLedger._live(path) is None:
            continue
        try:
            _pid, kb, entry = path.read_text().split()[:3]
        except (OSError, ValueError):
            continue
        held = bmg.BoxLedger._live(Path(entry))
        total += max(0, int(kb) - (held[1] if held else 0))
    return total / float(GIB_KB)


class LibraryFirst:
    """The box ledger (tools/ops/capi_split.py BoxLedger) as the check compiles see it (module note LIBRARY FIRST): its
    room less what the library builds on the box still claim beyond their own entries. Read once per admission, as
    the ledger itself is."""

    def __init__(self, ledger):
        self.ledger = ledger

    def locked(self):
        return self.ledger.locked()

    def publish(self, gib, compiles=None):
        # (no count: BoxLedger's count is the LIBRARY builds' share of the cores, which the check compiles, at a lower
        # priority, do not take from)
        self.ledger.publish(gib)

    def room_gib(self):
        return self.ledger.room_gib() - claimed_gib(self.ledger.home)

    def core_free(self, mine):
        """Always: --workers caps the check compiles at the cores, and their lower priority gives a library's first."""
        return True


class LibraryRed:
    """THE LIBRARY IS RED: COMPILE NO PROGRAM THAT CANNOT RUN (lane w590, 2026-12-21; tools/ops/cpu_box_checks_job.sh
    THE STAGE ORDER). Box job cpc1-0001 (e7142351c7): the library build had failed units within 165 s, yet build-cpu
    compiled 61 groups of programs for 25 more minutes, 737 of whose checks open the built units and could not run, and
    most of the rest stopped on the library's own first error (core/member_state_ops.mojo:93, 104 times).

    The box job writes `path` (--lib-red) as soon as a library unit has failed: line 1 the reason, then one line per
    module named by a failed unit's errors (src-relative, `core/member_state_ops.mojo`). From then on a waiting unit is
    taken off the queue, not compiled, when its program opens the built unit libraries (the plan's `units <id>`, or a
    member of such a group, as native_testsuite.sh unit_loads reads it) or its import closure (the program key's
    `source` fields, gen/keys.txt and gen/keys/<key>.json, when the build keyed its units) holds such a module. Its
    members are written to --skipped and the box job reports them NOT RUN (never failed: the next job runs them). A
    program already compiling finishes. The file is read by one stat per decision; the queue is scanned again only when
    the file changed."""

    def __init__(self, path: str, gen: Path):
        self.path = Path(path) if path else None
        self.gen = Path(gen)
        self.stamp = None
        self.modules: tuple[str, ...] = ()
        self.reason_line = ""
        self.loads: set[str] | None = None
        self.groups: dict[str, list[str]] = {}
        self.keys: dict[tuple[str, str], str] = {}
        self.sources: dict[str, tuple[str, ...]] = {}

    def changed(self) -> bool:
        """True when the file exists and changed since the last call (its modules re-read)."""
        if self.path is None:
            return False
        try:
            st = self.path.stat()
        except OSError:
            return False
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp == self.stamp:
            return False
        self.stamp = stamp
        lines = self.path.read_text(errors="replace").splitlines()
        self.reason_line = lines[0].strip() if lines else "the library build failed"
        self.modules = tuple(sorted({s.strip() for s in lines[1:] if s.strip().endswith(".mojo")}))
        return True

    def _plan(self) -> None:
        if self.loads is not None:
            return
        self.loads = set()
        plan = self.gen / "plan.txt"
        for line in (plan.read_text().splitlines() if plan.is_file() else []):
            f = line.split()
            if len(f) >= 2 and f[0] == "units":
                self.loads.add(f[1])
            elif len(f) >= 3 and f[0] == "group":
                self.groups[f[1]] = f[2:]
        keys = self.gen / "keys.txt"
        for line in (keys.read_text().splitlines() if keys.is_file() else []):
            f = line.split()
            if len(f) == 3:
                self.keys[(f[0], f[1])] = f[2]

    def members(self, kind: str, ident: str) -> list[str]:
        self._plan()
        return list(self.groups.get(ident, [])) if kind == "group" else [ident]

    def _closure(self, kind: str, ident: str) -> tuple[str, ...]:
        key = self.keys.get((kind, ident))
        if key is None:
            return ()
        if key not in self.sources:
            try:
                src = json.loads((self.gen / "keys" / f"{key}.json").read_text()).get("source", {})
                self.sources[key] = tuple(src) if isinstance(src, dict) else ()
            except (OSError, ValueError, AttributeError):
                self.sources[key] = ()
        return self.sources[key]

    def why(self, kind: str, ident: str) -> str:
        """The reason this unit is not compiled, or "" (compile it)."""
        self._plan()
        if ident in self.loads or (kind == "single" and any(g in self.loads and ident in m
                                                             for g, m in self.groups.items())):
            return "it opens the built unit libraries"
        for p in self._closure(kind, ident):
            for mod in self.modules:
                if p == mod or p.endswith("/" + mod):
                    return f"its import closure holds {mod}, which did not compile in the library build"
        return ""


def cmd_compile(a) -> int:
    """THE COMPILES SIDE BY SIDE (lane w30-groups, 2026-12-12; AGENTS.md hard rules: 100 percent of rented CPU, parallel
    by default). Every unit is one `compile_unit <kind> <id>` (tools/ops/native_testsuite.sh, exported to this process's
    environment), one compiler thread each. Up to --workers at once (the allocation's cores, or NC_TS_JOBS), longest
    estimate first so the long compiles start at once, each admitted by its MEASURED peak (the plan's `cost` line: the
    box's record of compiles) through THE memory gate the split library's units are admitted with (tools/ops/
    capi_split.py MemoryGate and BoxLedger, imported from there: one gate. Not moved into a module of its own: capi_split.py
    is in the library's build key, capi_split.KEY_BUILD, so moving them out would rebuild every library unit and rerun
    every adapter and verify lane once for no changed byte): within the memory this allocation has, and, when
    this build is a unit of a box job (SCHED_LEDGER_ENTRY / SCHED_BUDGET_KB, tools/ops/box_mem_sched.sh UNIT MEMORY THAT
    GROWS), within the box's budget less every other job's entries, its own ledger entry kept at what its compiles
    reserve. A unit alone always starts. Every minute: busy cores of total (the allocation's CPU counter,
    tools/ops/allocation.py), running, waiting and done. Each unit's own line goes to stdout when it ends. --state FILE
    holds `running <n> done <n> of <n>`, rewritten at every start and end: the box job reads it to give the cores the
    compiles leave to the checks already built (tools/ops/cpu_box_checks_job.sh THE CHECKS RUN AS THEIR PROGRAMS ARE
    BUILT).

    A FAILED GROUP'S FILES IN THE SAME PASS (w34-tools, 2026-12-12): when a group does not compile, its member files
    are queued at once as singles (longest first) beside the compiles still running, so each failing file gets its own
    red row without a second pass. Job cpc1-0101 rebuilt them in a second pass after the whole first one: 60 minutes
    of the first pass's straggler tail (25 falling to 1 busy core of 32) and then the second pass's own tail (18 to 1)
    ran with nothing else to start; the run averaged 17.7 of 32. --no-regroup keeps a failed group's files unbuilt.

    THE FIRST UNIT THAT FITS (w38-tools, 2026-12-12). At every start and end a worker takes the first waiting unit, in
    longest-first order, whose peak fits now: a smaller one passes a larger one that does not fit, and a larger one is
    asked first again at the next decision. Before, a pool of --workers threads each took the next unit in order and
    waited for ITS memory: in cpc1-0102 the first 32 units were 21 GB compiles, 10 fitted, 22 threads held the next 22
    and waited, and none of the 286 light units behind them could start (13 busy cores of 32, "running 10 done 3 of
    296"). A pass asks the gate once per distinct smaller need (a unit needing at least what just did not fit is
    skipped), so a decision reads the memory a few times, never once per waiting unit. The library build on the box goes
    first (module note LIBRARY FIRST: the ledger is seen through LibraryFirst)."""
    import subprocess
    import threading
    import allocation
    import capi_split as bmg  # the gate (docstring); tools/ops/ is on the path (module top)
    _plan, cost, groups = plan_estimates(Path(a.gen))
    units = compile_units(Path(a.gen), a.units)
    if not units:
        return 0
    workers = max(1, a.workers or a.cores)
    box = bmg.BoxLedger.from_env()
    gate = bmg.MemoryGate(a.reserve_gib, ledger=LibraryFirst(box) if box is not None else None)
    pending = list(units)   # longest first (compile_units)
    cond = threading.Condition()
    out_lock = threading.Lock()
    state = {"running": 0, "done": 0, "total": len(units)}
    stop = threading.Event()
    retried: set[str] = set()   # the singles compiled once more after an out-of-memory kill (OOM_RETRY_FACTOR)
    red = LibraryRed(getattr(a, "lib_red", ""), Path(a.gen))   # THE LIBRARY IS RED (LibraryRed)
    skipped_out = getattr(a, "skipped", "")
    red_dirty = [False]   # a failed group's files were queued after the last scan (they are scanned too)

    def drop_red():  # under cond: the waiting units LibraryRed takes off the queue, once per change of its file
        if not red.changed() and not (red.stamp is not None and red_dirty[0]):
            return
        red_dirty[0] = False
        keep, lines, notes = [], [], []
        for unit in pending:
            why = red.why(unit[0], unit[1])
            if not why:
                keep.append(unit)
                continue
            members = red.members(unit[0], unit[1])
            lines.extend(members)
            notes.append(f"testsuite build {unit[0]} {unit[1]} not compiled: library red ({red.reason_line}): {why}")
            state["done"] += 1
        if not notes:
            return
        pending[:] = keep
        publish()
        if skipped_out:
            with open(skipped_out, "a") as fh:
                fh.write("".join(m + "\n" for m in lines))
        with out_lock:
            print("\n".join(notes), flush=True)

    def publish():  # under cond: the running count for the box job (docstring)
        if a.state:
            tmp = Path(a.state + ".tmp")
            tmp.write_text(f"running {state['running']} done {state['done']} of {state['total']}\n")
            tmp.replace(a.state)
    with cond:
        publish()
    print(f"testsuite compile: {len(units)} units, up to {workers} at once ({a.cores} cores), longest first, each "
          f"admitted by its measured peak (memory for compiles now {gate.base:.1f} GiB"
          f"{', within the box ledger' if gate.ledger is not None else ''})", flush=True)

    def report():
        before = allocation.usage_sample()
        while not stop.wait(a.report_seconds):
            now = allocation.usage_sample()
            busy = allocation.busy_cores(before, now)
            before = now
            with cond:
                line = (f"testsuite compile: BUSY {busy if busy is not None else '?'} of {a.cores} cores; running "
                        f"{state['running']}, waiting {state['total'] - state['running'] - state['done']}, done "
                        f"{state['done']} of {state['total']}; {gate.gib:.1f} GiB reserved by these compiles")
            with out_lock:
                print(line, flush=True)

    def take():  # under cond: the first waiting unit that fits now (docstring THE FIRST UNIT THAT FITS), or None
        drop_red()
        refused_kb = math.inf
        for i, unit in enumerate(pending):
            if gate.n >= workers:
                return None
            if unit[3] >= refused_kb:
                continue
            if gate.admit(unit[3] / 1048576.0):
                return pending.pop(i)
            refused_kb = unit[3]
        return None

    crashed = []  # a worker's own error (not a compile's): the step must never end green with units not compiled

    def worker():
        try:
            compile_waiting()
        except BaseException as err:  # noqa: BLE001 -- reported below, the step ends red
            with cond:
                crashed.append(f"{type(err).__name__}: {err}")
                cond.notify_all()
            raise

    # ONE TOTAL OF COMPILERS AND TESTS ON THE BOX (audit w670a; tools/ops/compile_sched.py module note): on a box job
    # (MOJOLEARN_COMPILE_SLOTS_DIR set) every compile first holds one of the box's compile cores, in the job's order of
    # work (MOJOLEARN_COMPILE_PRIORITY: 1 the CPU check programs, 3 the GPU-target fast ones), and only then asks the
    # memory gate, so a compile waiting for a core reserves no memory; the core is given back while no waiting unit's
    # memory fits. The wait is outside compile_unit's timed span, so the recorded seconds (and the programs sized from
    # them) hold none of it. Unset (the laptop, any other caller): no core is held, the loop of before.
    slots_on = bool(os.environ.get("MOJOLEARN_COMPILE_SLOTS_DIR"))
    holder_py = str(Path(__file__).resolve().parent / "compile_sched.py")

    def hold_core(took: float):
        if not slots_on:
            return None
        p = subprocess.Popen([sys.executable or "python3", "-B", holder_py, "hold", "--name", "check",
                              "--took", "%.0f" % took], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        line = p.stdout.readline()
        if not line.startswith("held"):
            p.kill()
            p.wait()
            raise RuntimeError(f"compile_sched.py hold ended without a core of the box: {line.strip()!r}")
        return p

    def free_core(p) -> None:
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        p.wait()

    asking = [0]  # workers waiting for a box core or holding one without a unit: never more than the waiting units

    def compile_waiting():
        while True:
            with cond:
                if not pending and state["running"] == 0:
                    cond.notify_all()
                    return
                # a running group may still queue its files (A FAILED GROUP'S FILES); and no more holders of a box core
                # than units wait (32 workers of a 3-unit tail would hold 29 waiting processes for nothing)
                if not pending or (slots_on and asking[0] >= len(pending)):
                    cond.wait(timeout=30.0)
                    continue
                took = pending[0][2]
                asking[0] += 1
            try:
                core = hold_core(took)  # outside the lock: the wait for a core of the box (ONE TOTAL above)
            except BaseException:
                with cond:
                    asking[0] -= 1
                raise
            with cond:
                asking[0] -= 1
                unit = take()
                if unit is None:
                    free_core(core)
                    if not pending and state["running"] == 0:
                        cond.notify_all()
                        return
                    cond.wait(timeout=30.0)  # woken when a compile ends; the timeout re-reads memory other jobs freed
                    continue
                state["running"] += 1
                publish()
            kind, ident, secs, kb = unit
            last = kind == "single" and ident in retried
            text = ""
            try:
                # at a lower CPU priority (CHECK_COMPILE_NICE): the library units beside these compiles go first; and
                # the first the kernel kills when the box's memory runs out (CHECK_COMPILE_OOM_SCORE_ADJ)
                r = subprocess.run(["nice", "-n", str(nice_step(os.nice(0))), "bash", "-c",
                                    f'{{ echo {CHECK_COMPILE_OOM_SCORE_ADJ} > /proc/self/oom_score_adj; }} 2> /dev/null; '
                                    'compile_unit "$0" "$1" "$2"', kind, ident, "last" if last else ""],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                text = r.stdout.decode(errors="replace")
            finally:
                failed = (kind == "group" and not a.no_regroup and bool(groups.get(ident))
                          and any(g == ident and rc != "0" for g, rc in _GROUP_RC.findall(text)))
                # a failed group's files, beside the compiles still running (docstring), queued in the same decision
                # as this unit's end so no worker sees an empty queue in between
                extra = longest_first([("single", n) for n in groups.get(ident, [])], cost) if failed else []
                # a single the out-of-memory killer stopped, once more at OOM_RETRY_FACTOR x its reservation
                killed = kind == "single" and not last and ident in _SINGLE_KILLED.findall(text)
                if killed:
                    retried.add(ident)
                    extra = [("single", ident, secs, kb * OOM_RETRY_FACTOR)]
                free_core(core)  # (ONE TOTAL: the box's core is free for the next waiting compile)
                with cond:
                    gate.finish(kb / 1048576.0)
                    state["running"] -= 1
                    state["done"] += 1
                    if extra:
                        state["total"] += len(extra)
                        pending.extend(extra)
                        pending.sort(key=lambda u: (-u[2], u[1]))
                        red_dirty[0] = True
                    publish()
                    cond.notify_all()
            if failed:
                text += (f"testsuite: group {ident} did not compile (logs/build-ts-group-{ident}.log); its "
                         f"{len(groups[ident])} files one at a time, queued now\n")
            if killed:
                text += (f"testsuite: single {ident} was killed for memory at {kb / 1048576.0:.1f} GiB reserved; "
                         f"compiled once more at {kb * OOM_RETRY_FACTOR / 1048576.0:.1f} GiB, queued now\n")
            with out_lock:
                sys.stdout.write(text if text.endswith("\n") or not text else text + "\n")
                sys.stdout.flush()

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    threads = [threading.Thread(target=worker) for _ in range(workers)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        stop.set()
    if crashed or pending or state["done"] != state["total"]:
        print(f"testsuite compile: REFUSED: {state['done']} of {state['total']} units compiled, {len(pending)} never "
              f"started; {len(crashed)} workers stopped by an error of the scheduler itself: "
              f"{crashed[0] if crashed else 'none named'}", flush=True)
        return 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile", help="compile the plan's units side by side (cmd_compile)")
    c.add_argument("--gen", required=True)
    c.add_argument("--units", default="", help="`<kind> <id>` lines to compile instead of the plan's units")
    c.add_argument("--cores", type=int, required=True, help="the allocation's cores")
    c.add_argument("--workers", type=int, default=0, help="at most this many at once (NC_TS_JOBS; default the cores)")
    c.add_argument("--reserve-gib", type=float, default=2.0, help="memory kept free of compiles (the job's own shell)")
    c.add_argument("--report-seconds", type=float, default=60.0)
    c.add_argument("--state", default="", help="rewrite `running N done N of N` here at every start and end")
    c.add_argument("--no-regroup", action="store_true",
                   help="a group that fails leaves its files unbuilt (default: they compile alone in the same pass)")
    c.add_argument("--lib-red", default="", help="the box job's library-red file (LibraryRed): watched, may not exist")
    c.add_argument("--skipped", default="", help="append the members of every unit LibraryRed took off the queue here")
    pl = sub.add_parser("plan")
    pl.add_argument("--column", required=True, choices=("cpu", "gpu"))
    pl.add_argument("--list", required=True, help="the core-compiled checks this run runs (`<name> <path>`)")
    pl.add_argument("--select", default="", help="narrows --list (same form; default all of it)")
    pl.add_argument("--repo", default=".")
    pl.add_argument("--gen", required=True)
    pl.add_argument("--costs", default="", help="the box's record of compiles (NC_TS_COSTS; absent: the defaults)")
    pl.add_argument("--cores", type=int, default=1, help="the allocation's cores: never fewer programs while there are checks")
    pl.add_argument("--target-seconds", type=float, default=TARGET_SECONDS)
    pl.add_argument("--budget-gib", type=float, default=0.0,
                    help="memory the compiles fit in (default: SCHED_BUDGET_KB, else the allocation's available memory)")
    pl.add_argument("--tree", default="",
                    help="the check tree (tools/ops/check_overlay.py stage): plan THE UNIT FRONT FOR CHECKS against it")
    pl.add_argument("--lib-peaks", default="",
                    help="the split library's peaks.tsv (each unit's compile seconds and peak: the front programs' base)")
    w = sub.add_parser("whole-core", help="exit 0 and print the reason when a check stays whole-core (WHOLE_CORE)")
    w.add_argument("--column", required=True, choices=("cpu", "gpu"))
    w.add_argument("--name", required=True)
    w.add_argument("--file", required=True)
    a = p.parse_args()
    if a.cmd == "whole-core":   # tools/ops/native_testsuite.sh one: the plan's rule, one source
        why = whole_core_reason(a.column, a.name, Path(a.file).read_text(errors="replace"))
        print(why)
        return 0 if why else 1
    return cmd_compile(a) if a.cmd == "compile" else cmd_plan(a)


if __name__ == "__main__":
    sys.exit(main())
