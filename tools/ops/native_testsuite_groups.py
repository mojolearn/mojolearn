#!/usr/bin/env python3
"""The GROUPED build of the TestSuite check files (lane ts-build, 2026-11-22; tools/ops/native_testsuite.sh build).

Why: one binary per file recompiled the code the files share (core/, bindings/, the family's own modules) once per
file: the 361 GPU-column files took 4,741 s on the 14-core L40S (job nvc1-0004) against about 50 min for the old one
`run_gpu` program. Here the files of a column are dealt into group programs; each group is ONE compile, so what its
members share is compiled once per group.

    plan --column C --list LIST [--select SEL] --gen DIR [--costs TSV] [--cores N] [--target-seconds S] [--repo R]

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
    cost <id> <seconds> <peak kB> <m>/<n>  (per built group: its estimated compile seconds and peak, m of its n members
                                     measured on this box; PROGRAMS SIZED FOR WALL TIME)
    est <name> <seconds> <peak kB>   (per planned check: its share, for a failed group's files rebuilt alone)
    slow <name> <seconds> <how>      (a check over the target alone: `measured-alone` or `share`)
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
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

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
#: A SHARE IS TRUSTED ONLY FROM A SMALL PROGRAM (lane w32-tools-audit, 2026-12-12). A check's share of a program of more
#: members than this is never taken below the defaults: compile cost is not linear in the members, so a share of a large
#: program says little about the check alone (box job cpc1-0101: the programs planned at 5 minutes and about 2 GB each
#: compiled for 30 minutes and more at 10 to 12 GB each, the box at 11 busy cores of 32). The plan's programs hold about
#: three checks at the defaults, so after one run every check's share comes from a program this small.
SHARE_TRUST_MEMBERS = 4


def read_costs(path: str, column: str) -> dict[str, tuple[float, float, int]]:
    """{check: (seconds share, peak share kB, members of the program it was measured in)} from the box's record of
    compiles (module note PROGRAMS SIZED FOR WALL TIME): the NEWEST row holding the check. Rows are
    `column<TAB>kind<TAB>id<TAB>seconds<TAB>peak kB<TAB>member,member,...`; a malformed row is skipped. A record past
    COSTS_COMPACT_BYTES is rewritten with only the rows still newest for some check (a row another job appends in
    that instant may be lost: one estimate, never a result)."""
    p = Path(path) if path else None
    if p is None or not p.is_file():
        return {}
    rows = p.read_text(errors="replace").splitlines()
    newest: dict[tuple[str, str], int] = {}
    out: dict[str, tuple[float, float, int]] = {}
    for i, line in enumerate(rows):
        f = line.split("\t")
        if len(f) != 6:
            continue
        try:
            secs, peak = float(f[3]), float(f[4])
        except ValueError:
            continue
        members = [m for m in f[5].split(",") if m]
        for m in members:
            newest[(f[0], m)] = i
            if f[0] == column:
                out[m] = (secs / len(members), peak / len(members), len(members))
    if p.stat().st_size > COSTS_COMPACT_BYTES:
        keep = sorted(set(newest.values()))
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text("".join(rows[i] + "\n" for i in keep))
        tmp.replace(p)
    return out


def estimators(costs: dict[str, tuple[float, float, int]], peak_default: float):
    """(seconds(check), peak kB(check)): its share from the record (read_costs), never below the defaults when the
    program it was measured in had more than SHARE_TRUST_MEMBERS members; DEFAULT_CHECK_SECONDS and peak_default for a
    check never compiled here."""
    def pick(m: str, i: int, default: float) -> float:
        if m not in costs:
            return default
        share = costs[m][i]
        return share if costs[m][2] <= SHARE_TRUST_MEMBERS else max(share, default)
    return (lambda m: pick(m, 0, DEFAULT_CHECK_SECONDS)), (lambda m: pick(m, 1, peak_default))


def split_programs(units: dict[str, list[str]], seconds, cores: int, target: float = TARGET_SECONDS) -> dict[str, list[str]]:
    """{program id: its members, sorted} (module note PROGRAMS SIZED FOR WALL TIME): each unit's checks in
    ceil(estimated seconds / target) programs (at most one a check), one more for the unit with the longest programs
    until there are min(cores, checks) programs, members dealt longest first (ties by name) into the least loaded
    program (ties by index). `seconds(name)` is a check's estimate. Deterministic from the names and the estimates."""
    est = {m: float(seconds(m)) for ms in units.values() for m in ms}
    total = {u: sum(est[m] for m in ms) for u, ms in units.items()}
    k = {u: max(1, min(len(ms), math.ceil(total[u] / target))) for u, ms in units.items() if ms}
    want = min(max(1, cores), sum(len(ms) for ms in units.values()))
    while sum(k.values()) < want:
        u = max((u for u in k if k[u] < len(units[u])), key=lambda u: (total[u] / k[u], u))
        k[u] += 1
    out: dict[str, list[str]] = {}
    for u in sorted(k):
        load = [0.0] * k[u]
        bins: list[list[str]] = [[] for _ in range(k[u])]
        for m in sorted(units[u], key=lambda m: (-est[m], m)):
            i = min(range(k[u]), key=lambda j: (load[j], j))
            load[i] += est[m]
            bins[i].append(m)
        for i, members in enumerate(bins):
            out[u if k[u] == 1 else f"{u}_{i}"] = sorted(members)
    return out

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


def unit_roots(repo: Path) -> list[tuple[str, Path]]:
    m = json.loads((repo / "tools" / "ops" / "capi_units.json").read_text())
    return [(u["unit"], repo / "src" / u["root"]) for u in m.get("units", []) if (repo / "src" / u["root"]).is_file()]


def unit_owned_dirs(repo: Path, sources=None) -> dict[str, str]:
    """{top-level source directory under src/: the C library unit that OWNS it} (module note GROUPS BY PRODUCT UNIT):
    the directories of a unit's rows and hook modules (tools/ops/capi_units.json), and the directories exactly one
    unit root's import closure reaches (the same walk as the program keys: native_testsuite_cache.Sources). A
    directory two units claim belongs to neither (shared)."""
    import native_testsuite_cache as ntc
    m = json.loads((repo / "tools" / "ops" / "capi_units.json").read_text())
    src = repo / "src"
    claims: dict[str, set[str]] = {}
    for u in m.get("units", []):
        own = {r.split("/", 1)[0] for r in u.get("member_rows", []) + u.get("function_rows", [])}
        own |= {h.split(".", 1)[0] for h in u.get("hook_modules", [])}
        for d in own:
            claims.setdefault(d, set()).add(u["unit"])
    explicit = {d: next(iter(us)) for d, us in claims.items() if len(us) == 1}
    roots = unit_roots(repo)
    reach: dict[str, set[str]] = {}
    if roots:
        # one parse of the graph for the unit roots and the checks (check_units passes it)
        sources = sources or ntc.Sources(repo, [r for _, r in roots])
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


def check_units(repo: Path, entries: list[tuple[str, str]]) -> tuple[dict[str, str], dict[str, list[str]]]:
    """({check: its unit or "shared"}, {check: the core directories its closure reaches, most files first}), from
    each check's import closure: the unit owning most of its files (ties: the unit name)."""
    import native_testsuite_cache as ntc
    roots = unit_roots(repo) if (repo / "tools" / "ops" / "capi_units.json").is_file() else []
    sources = ntc.Sources(repo, [r for _, r in roots] + [repo / p for _, p in entries])
    owned = unit_owned_dirs(repo, sources) if roots else {}
    src = repo / "src"
    units, dirs = {}, {}
    for name, path in entries:
        files, _ = sources.closure(repo / path)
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
    return units, dirs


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
    unit_of, dirs = check_units(repo, [(n, p) for n, p in entries if n in copies]) if grouped else ({}, {})
    # the estimates (module note PROGRAMS SIZED FOR WALL TIME): the box's record, else the defaults
    costs = read_costs(a.costs, a.column)
    peak_default = DEFAULT_CHECK_PEAK_MB[a.column] * 1024
    secs, peak = estimators(costs, peak_default)
    programs = split_programs(unit_groups(grouped, unit_of), secs, a.cores, a.target_seconds) if grouped else {}
    plan, est = [], []
    for gid, members in programs.items():
        for m in members:
            (gen / f"ts_{m}.mojo").write_text(copies[m])
            est.append(f"est {m} {round(secs(m))} {round(peak(m))}")
        (gen / f"ts_group_{gid}.mojo").write_text(driver(members))
        plan.append(f"group {gid} " + " ".join(members))
        reach: dict[str, int] = {}
        for m in members:
            for d in dirs.get(m, [])[:3]:
                reach[d] = reach.get(d, 0) + 1
        top = ",".join(sorted(reach, key=lambda d: (-reach[d], d))[:4]) or "-"
        plan.append(f"why {gid} {unit_of.get(members[0], 'shared')} core-compiled:_its_members_import_the_core's_own"
                    f"_modules_({top}),_not_only_the_C_library's_public_surface")
        # the peak of a program: its members' shares, never below one check alone (the code they share)
        plan.append(f"cost {gid} {round(sum(secs(m) for m in members))} "
                    f"{round(max(peak_default, sum(peak(m) for m in members)))} "
                    f"{sum(m in costs for m in members)}/{len(members)}")
    # a check over the target alone: measured in a program of its own, or its share already over the target
    slow = [f"slow {m} {round(costs[m][0])} {'measured-alone' if costs[m][2] == 1 else 'share'}"
            for m in sorted(costs) if m in copies and costs[m][0] > a.target_seconds]
    plan += [f"single {n} {why.replace(' ', '_')}" for n, why in singles]
    plan += slow + est
    (gen / "plan.txt").write_text("\n".join(plan) + "\n")
    print("\n".join(plan))
    return 0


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
    ran with nothing else to start; the run averaged 17.7 of 32. --no-regroup keeps a failed group's files unbuilt."""
    import subprocess
    import threading
    import time
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    import allocation
    import capi_split as bmg  # the gate (docstring); tools/ops/ is on the path (module top)
    _plan, cost, groups = plan_estimates(Path(a.gen))
    units = compile_units(Path(a.gen), a.units)
    if not units:
        return 0
    workers = max(1, a.workers or a.cores)
    gate = bmg.MemoryGate(a.reserve_gib, ledger=bmg.BoxLedger.from_env())
    cond = threading.Condition()
    out_lock = threading.Lock()
    state = {"running": 0, "done": 0, "total": len(units)}
    stop = threading.Event()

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

    def run(unit):
        kind, ident, _, kb = unit
        need = kb / 1048576.0
        with cond:
            while gate.n >= workers or not gate.admit(need):
                cond.wait(timeout=30.0)  # woken when a compile ends; the timeout re-reads memory other jobs freed
            state["running"] += 1
            publish()
        try:
            r = subprocess.run(["bash", "-c", 'compile_unit "$0" "$1"', kind, ident], stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            text = r.stdout.decode(errors="replace")
        finally:
            with cond:
                gate.finish(need)
                state["running"] -= 1
                state["done"] += 1
                publish()
                cond.notify_all()
        failed = kind == "group" and any(g == ident and rc != "0" for g, rc in _GROUP_RC.findall(text))
        if failed and not a.no_regroup and groups.get(ident):
            text += (f"testsuite: group {ident} did not compile (logs/build-ts-group-{ident}.log); its "
                     f"{len(groups[ident])} files one at a time, queued now\n")
        with out_lock:
            sys.stdout.write(text if text.endswith("\n") or not text else text + "\n")
            sys.stdout.flush()
        return longest_first([("single", n) for n in groups.get(ident, [])], cost) \
            if failed and not a.no_regroup else []

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(run, u) for u in units}
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in finished:
                    extra = f.result()
                    if extra:   # a failed group's files, beside the compiles still running (docstring)
                        with cond:
                            state["total"] += len(extra)
                            publish()
                        pending |= {pool.submit(run, u) for u in extra}
    finally:
        stop.set()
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
    pl = sub.add_parser("plan")
    pl.add_argument("--column", required=True, choices=("cpu", "gpu"))
    pl.add_argument("--list", required=True, help="the core-compiled checks this run runs (`<name> <path>`)")
    pl.add_argument("--select", default="", help="narrows --list (same form; default all of it)")
    pl.add_argument("--repo", default=".")
    pl.add_argument("--gen", required=True)
    pl.add_argument("--costs", default="", help="the box's record of compiles (NC_TS_COSTS; absent: the defaults)")
    pl.add_argument("--cores", type=int, default=1, help="the allocation's cores: never fewer programs while there are checks")
    pl.add_argument("--target-seconds", type=float, default=TARGET_SECONDS)
    a = p.parse_args()
    return cmd_compile(a) if a.cmd == "compile" else cmd_plan(a)


if __name__ == "__main__":
    sys.exit(main())
