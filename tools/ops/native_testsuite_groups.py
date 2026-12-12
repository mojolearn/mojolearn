#!/usr/bin/env python3
"""The GROUPED build of the TestSuite check files (lane ts-build, 2026-11-22; tools/ops/native_testsuite.sh build).

Why: one binary per file recompiled the code the files share (core/, bindings/, the family's own modules) once per
file: the 361 GPU-column files took 4,741 s on the 14-core L40S (job nvc1-0004) against about 50 min for the old one
`run_gpu` program. Here the files of a column are dealt into group programs; each group is ONE compile, so what its
members share is compiled once per group.

    plan --column C --list LIST [--select SEL] --gen DIR [--costs TSV] [--part-seconds S] [--repo R]

LIST is `native_checks_report.py testsuite` output (`<name> <path>` per line) of EVERY core-compiled check of the
column: the groups are planned over all of them, so a group's members (and its program key) do not depend on which
checks a run selects. SEL (same form; default LIST) is what this run runs: only the groups holding a selected check
are written and built (their other members are built with them and not run), and only selected singles. DIR (in the
build tree, never tracked) receives, per member of a built group, `ts_<name>.mojo`: a copy of the check file whose
`main()` lists its tests by name (see "Why a copy" below), per built group `ts_group_<id>.mojo`: the generated driver,
and `plan.txt`:

    group <id> <name> <name> ...     (one compile; `bin/ts/<name>` is a wrapper running `ts_group_<id>` for <name>)
    single <name> <reason>           (compiled alone from its own file, as before)
    why <id> <unit> <what>           (per built group: the product unit it exercises and why it is core-compiled)
    idle <id> <n>                    (a group none of whose n members is selected: not built)

GROUPS BY PRODUCT UNIT (lane w9-test-tiers, 2026-12-12). Before, the files were dealt by compile cost into G groups,
G from the box's cores: every added file, and every box of another core count, moved members between groups, so the
generated drivers changed and every program key missed (cpc1-0083: 31 misses of 31, the first differing field
`generated.driver` in 29 of them, 5,698 s of its 8,080 s). Now a check belongs to the C library unit it exercises
(tools/ops/capi_units.json: a unit OWNS the top-level source directories its rows and hook modules live in, and
those only its root's import closure reaches; a check's unit is the one owning most files of its closure; none:
`shared`). ONE GROUP PER UNIT, named after it (Andrew, 2026-12-12: "the check groups line up exactly with the library
units"), so a change in one unit's sources recompiles that unit's group only (and `shared`'s when shared code
changed), and no membership depends on the machine. A large unit is one long compile: its peak and seconds are
measured per unit in the build's unit lines (the next jobs' estimates). Every group is core-compiled: no core check imports only the C library's public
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
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Files that cannot share a program, with the reason (measured; empty until one is found).
SINGLES: dict[str, str] = {}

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
    selected = {n for n, _ in _entries(a.select)} if a.select else {n for n, _ in entries}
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
    plan, idle = [], []
    for gid, members in (unit_groups(grouped, unit_of) if grouped else {}).items():
        if not selected.intersection(members):
            idle.append(f"idle {gid} {len(members)}")
            continue
        for m in members:
            (gen / f"ts_{m}.mojo").write_text(copies[m])
        (gen / f"ts_group_{gid}.mojo").write_text(driver(members))
        plan.append(f"group {gid} " + " ".join(members))
        reach: dict[str, int] = {}
        for m in members:
            for d in dirs.get(m, [])[:3]:
                reach[d] = reach.get(d, 0) + 1
        top = ",".join(sorted(reach, key=lambda d: (-reach[d], d))[:4]) or "-"
        plan.append(f"why {gid} {unit_of.get(members[0], 'shared')} core-compiled:_its_members_import_the_core's_own"
                    f"_modules_({top}),_not_only_the_C_library's_public_surface")
    plan += [f"single {n} {why.replace(' ', '_')}" for n, why in singles if n in selected]
    plan += idle
    (gen / "plan.txt").write_text("\n".join(plan) + "\n")
    print("\n".join(plan))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--column", required=True, choices=("cpu", "gpu"))
    pl.add_argument("--list", required=True, help="every core-compiled check of the column (`<name> <path>`)")
    pl.add_argument("--select", default="", help="the checks this run runs (same form; default --list)")
    pl.add_argument("--repo", default=".")
    pl.add_argument("--gen", required=True)
    a = p.parse_args()
    return cmd_plan(a)


if __name__ == "__main__":
    sys.exit(main())
