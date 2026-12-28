#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHAT AN EDIT REBUILDS, BEFORE ANYTHING IS COMPILED (lane w976, 2026-12-28; AGENTS.md part 5 "Compilation and
verification are untangled": "Before a compile is started, the orchestrator says which units the change reaches and
why"). Given changed files, or the commit the last build was made at, it prints per column

    LIBRARIES <mode>        the libraries whose build key the edit moves, with their recorded compile seconds
    VIA                     for the libraries of the first mode, the import that brings each changed file in: the last
                            importer of the shortest chain from the library's root, with the libraries behind it (the
                            import to cut when the set is larger than it should be); --chains prints each whole chain
    CHECK PROGRAMS          the native checks whose own program compiles a changed file, and is compiled again
    CHECKS THAT RUN AGAIN   those and the ones whose process opened a library that rebuilds (the evidence table's record:
                            tools/ops/verdict_table.py CARRIED BY WHAT IT OPENED); a check that answers through the
                            library and has no record yet runs, and is counted apart
    VERIFY ROWS             the units whose verify row goes stale at the release: those whose lanes opened a library that
                            rebuilds (the table's record, as the checks'), and, counted apart, those with no record yet
                            whose key holds one: the front, the unit's own and every unit its lanes can reach, through
                            a seam too (check_tiers.unit_reach); then the ones a verify table names by a class or a
                            function

    rebuild_sets.py FILE [FILE ...]      repository paths, as if each were edited (one line of code)
    rebuild_sets.py --since SHA          the files changed between SHA and HEAD
      [--target T] [--mode M]            one column (default: the host and every target of tools/ops/release_targets.py)
      [--libraries-only] [--chains] [--history FILE ...] [--table DIR] [--json OUT]
      (--table: the evidence table to read, a fetched job's verdict-table/table; default docs/tests/latest)

Run in a checkout whose build-written sources exist (bash tools/ops/write_build_sources.sh). Nothing is compiled,
fetched or written but OUT; a few minutes at most.

HOW. The answer is read from what the keys read, never from a second walk: the staged tree and its closures are
capi_split.stage's and core_reach.tree_facts's (the walk every library build key is made of), the checks' closures
native_testsuite_cache.Sources over the check tree (the program keys'), the reached units capi_split._reached_units (the
verify keys'). A column's stage does not depend on its target, so one closure answers for every target of a mode;
an `identical` key leaves out the marked fast-only files and what only they import, a `fast` key holds them.
  A FILE THAT EVERY KEY HOLDS (the toolchain pin, a build step of capi_split.KEY_BUILD, the unit map) reaches everything,
and is said. A generator's INPUT (a schema JSON) is not a staged file: run the generators first and give their outputs, or
measure the edit in a scratch copy (tools/ops/untangle_demo.sh).
  A COMMENT. Every key reads a Mojo file's code (tools/ops/core_reach.py BY THEIR CODE: the library keys, the check
programs' and native checks', the verify rows'), so a comment edit rebuilds nothing and runs nothing again. A FILE named
on the command line counts as a code edit; with --since each changed file whose code did not move is named (COMMENT) and
is in no set.

IN NO KEY, and it decides nothing: every build decides each library by its own key. Orchestrator only.

PARALLEL PLAN: the parses and walks are core_reach's and Sources' (worker processes over the allocation's cores); the
library walk and the check walk run one after the other, each over every core.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import check_tiers as CT  # noqa: E402  (the changed files' staged names, the selection of the checks)
import compile_sched  # noqa: E402  (the recorded seconds of each library's compile)

MODES = ("identical", "fast")


def columns_of(target: str = "", mode: str = "") -> list[tuple[str, str]]:
    """[(target, mode)] asked for: the host (identical alone, as it is built) and every target of the release in the modes
    it ships (tools/ops/release_targets.py); `target` / `mode` keep those that match."""
    import release_targets
    every = [("host", "identical")] + [(t, m) for t in release_targets.targets() for m in release_targets.modes_of(t)]
    return [c for c in dict.fromkeys(every) if target in ("", c[0]) and mode in ("", c[1])]


def compiled_changes(changed: list[str], m: dict) -> list[str]:
    """`changed` without the files the split stage replaces by the front's form (the map's overlay: the stage writes
    src/capi/split/front/X over X, so the original is in no library and in no check tree)."""
    replaced = {"src/" + target for target in (m.get("front") or {}).get("overlay") or {}}
    return [p for p in changed if p not in replaced]


def rows_reached(changed_in: set[str], reach: dict[str, set[str]]) -> list[str]:
    """The units whose verify row goes stale when the libraries `changed_in` hold a changed file: every unit when the
    front does, else each of them and each unit whose lanes reach one (`reach`: {unit: the units reached})."""
    if "front" in changed_in:
        return sorted(reach)
    return sorted(u for u in reach if u in changed_in or reach[u] & changed_in)


def via(adj: dict, roots: list[tuple[str, str]], libraries, staged: set[str]) -> dict[tuple[str, str], list]:
    """{(the changed file, the module that imports it on the shortest chain from the library's root):
    [(library, the chain)]} for the libraries that hold it. A file that is a root has no importer: "(root)"."""
    import core_reach
    out: dict[tuple[str, str], list] = {}
    for name, root in roots:
        if name not in libraries:
            continue
        _order, parent = core_reach.bfs(adj, root)
        for f in sorted(staged & set(parent)):
            chain = core_reach.chain(parent, f)
            out.setdefault((f, chain[-2] if len(chain) > 1 else "(root)"), []).append((name, chain))
    return out


def via_lines(groups: dict, chains: bool = False) -> list[str]:
    """`via` as lines, the import behind the most libraries first."""
    out = []
    for (f, importer), got in sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]), kv[0][1])):
        out.append("VIA %s <- %s: %d: %s" % (f, importer, len(got), ",".join(sorted(n for n, _c in got))))
        if chains:
            out += ["  CHAIN %s: %s" % (n, " <- ".join(reversed(c))) for n, c in sorted(got)]
    return out


def library_reach(m: dict, workers: int):
    """({mode: {library: the staged files its build key holds}}, the import graph, the roots, {unit: the units its verify
    row's key holds (check_tiers.unit_reach)}, {unit: those its verify table names by a class or a function}) of this
    checkout: one staging, one graph, two cuts of it."""
    import capi_split
    import core_reach
    tree = Path(tempfile.mkdtemp(prefix="rebuild_sets_")).resolve()
    try:
        roots = capi_split.stage(m, tree)
        adj = core_reach.import_graph(tree, [r for _n, r in roots], workers)
        skip = capi_split.identical_key_skip(tree, "identical", [w for d in capi_split.IDENTICAL_DEFINES
                                                                 for w in ("-D", d)])
        sets = {}
        for mode, cut in (("identical", skip), ("fast", frozenset())):
            # (the column part of a key is no closure file: any bytes serve here)
            keys = core_reach.keys_from_tree(tree, roots, b"", workers, adj=adj, skip=cut)
            sets[mode] = {n: set(v["paths"]) for n, v in keys.items()}
        class_unit = capi_split._class_units(m)
        class_unit.update(capi_split._function_units(m, tree))
        units = {n: None for n, _r in roots if n != "front"}
        named = {u: set(capi_split._reached_units(u, class_unit, units)) for u in units}
        # (the closures the evidence keys' reach is read from hold every file, the fast-only ones too)
        reach = CT.unit_reach(m, units, sets["fast"], {u: sorted(r) for u, r in named.items()})
        return sets, adj, roots, {u: set(r) for u, r in reach.items()}, named
    finally:
        shutil.rmtree(tree, ignore_errors=True)


def check_programs(m: dict, changed: list[str], staged: set[str]) -> list[str]:
    """The native checks (CPU column) whose own program compiles a changed file: a linked check's closure read in the
    checkout, any other in the check tree (tools/ops/check_overlay.py), as their program keys read them."""
    import check_overlay
    import native_checks_report as ncr
    import native_testsuite_cache as ntc
    paths = {n: REPO / rel for n, (rel, cols) in ncr.testsuite_paths(REPO).items() if cols[ncr.COLUMNS.index("cpu")]}
    work = Path(tempfile.mkdtemp(prefix="rebuild_sets_checks_")).resolve()
    try:
        tree = check_overlay.stage_tree(work / "tree", m)
        linked = {n for n in paths if ntc.is_linked(paths[n])}
        own = {(REPO / p).resolve() for p in changed}
        in_tree = own | {(tree / s).resolve() for s in staged} | {
            check_overlay.tree_path(tree, REPO / p, REPO / "src").resolve() for p in compiled_changes(changed, m)
            if p.startswith("src/")}
        hit = []
        for names, src, wanted in ((sorted(linked), None, own), (sorted(set(paths) - linked), tree, in_tree)):
            roots = {n: paths[n] if src is None else check_overlay.tree_path(tree, paths[n], REPO / "src") for n in names}
            sources = ntc.Sources(REPO, list(roots.values()), src=src)
            hit += [n for n, got in zip(names, ntc.fork_map(lambda n: bool(sources.key_closure(roots[n])[0] & wanted),
                                                            names)) if got]
        return sorted(hit)
    finally:
        shutil.rmtree(work, ignore_errors=True)


#: why check_tiers.select_native named a check that the library may have moved and its own program did not
THROUGH_LIBRARY = ("a linked check", "it runs part of its answer", "imports ")


def stale_checks(why: dict[str, str], programs, libraries: set[str], opened_of) -> tuple[list[str], list[str]]:
    """(the checks of WHY ({check: check_tiers.select_native's reason}) that run again, those of them that run only
    because nothing says what they open). One whose own PROGRAMS file changed, or selected for its data, an import that
    does not resolve or the toolchain, runs. Any other answers through the built libraries: it runs when `opened_of(name)`
    (the table's record: a comma list, "none", or "" for no record) holds one of LIBRARIES. A unit-front check's own
    program stands in the front's place, so the front is not among its libraries."""
    stale, unknown = [], []
    for name, reason in sorted(why.items()):
        if name in programs or not reason.startswith(THROUGH_LIBRARY):
            stale.append(name)
            continue
        opened = opened_of(name)
        if not opened:
            unknown.append(name)
            stale.append(name)
            continue
        names = set() if opened == "none" else set(opened.split(","))
        if reason.startswith("it runs part"):
            names.discard("front")
        if names & libraries:
            stale.append(name)
    return stale, unknown


def stale_rows(rebuilt: set[str], reach: dict[str, set[str]], opened_of) -> tuple[list[str], list[str]]:
    """(the units whose verify row goes stale when the libraries REBUILT do, those of them that do only because nothing
    says what they open). `opened_of(unit)`: the table's record (a comma list, "none", or "" for no record). A row with one
    goes stale with a library it names; one without, with any library its key holds: the front, its own and REACH's."""
    stale, wide = [], []
    for unit in sorted(reach):
        opened = opened_of(unit)
        if opened:
            if set(opened.split(",")) & rebuilt:
                stale.append(unit)
        elif ({"front", unit} | set(reach[unit])) & rebuilt:
            stale.append(unit)
            wide.append(unit)
    return stale, wide


def comment_only(since: str, changed: list[str]) -> list[str]:
    """The changed .mojo files whose code (tools/ops/mojo_code.py) is the same at SINCE and at HEAD."""
    import mojo_code
    out = []
    for p in changed:
        if not p.endswith(".mojo"):
            continue
        sides = []
        for rev in (since, "HEAD"):
            got = subprocess.run(["git", "-C", str(REPO), "show", "%s:%s" % (rev, p)], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL)
            sides.append(mojo_code.code_digest(p[len("src/"):] if p.startswith("src/") else p, got.stdout)
                         if got.returncode == 0 else None)
        if sides[0] is not None and sides[0] == sides[1]:
            out.append(p)
    return out


def recorded_seconds(target: str, mode: str, more=()) -> dict[str, float]:
    """{library: its last good compile's seconds} of the column from the histories this checkout has and `more`."""
    return {u: row["compiler_s"] for u, row in compile_sched.history_for(target, mode, None, REPO, more=more).items()}


def library_lines(columns, sets: dict, changed: list[str], generated: dict, every: tuple, seconds) -> tuple[list, dict]:
    """(the LIBRARIES lines, {mode: the libraries}) of `columns`; `seconds(target, mode)`: {library: seconds}."""
    lines, by_mode = [], {}
    for target, mode in columns:
        if mode not in by_mode:
            by_mode[mode] = CT.changed_units(changed, sets[mode], generated, every)
        hit, why = by_mode[mode]
        took = seconds(target, mode)
        known = [took[u] for u in hit if u in took]
        lines.append("LIBRARIES %s %s: %d of %d%s: %s" % (
            target, mode, len(hit), len(sets[mode]),
            " (%d compiler seconds recorded for %d of them)" % (sum(known), len(known)) if known else "",
            ",".join(hit) or "none"))
    lines += ["LIBRARIES why (%s): %s" % (mode, why) for mode, (_hit, why) in by_mode.items()]
    return lines, {mode: hit for mode, (hit, _why) in by_mode.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="repository paths, as if each were edited")
    ap.add_argument("--since", default="", help="the files changed between this commit and HEAD")
    ap.add_argument("--target", default="", help="one target (default: the host, metal and every release target)")
    ap.add_argument("--mode", default="", choices=("",) + MODES)
    ap.add_argument("--libraries-only", action="store_true", help="no check and no verify row is read")
    ap.add_argument("--chains", action="store_true", help="each library's whole import chain to the changed file")
    ap.add_argument("--history", action="append", default=[], help="a compile_history.tsv to read as well (repeatable)")
    ap.add_argument("--table", default="", help="the evidence table that says what each check opened (default: "
                    "docs/tests/latest)")
    ap.add_argument("--workers", type=int, default=0, help="0: the allocation's cores")
    ap.add_argument("--json", default="", help="also write the sets here")
    a = ap.parse_args(argv)
    if bool(a.files) == bool(a.since):
        print("rebuild_sets: name the changed files, or --since SHA", file=sys.stderr)
        return 2
    columns = columns_of(a.target, a.mode)
    if not columns:
        print("rebuild_sets: no column %s %s" % (a.target, a.mode), file=sys.stderr)
        return 2
    import capi_split
    import core_reach
    import native_testsuite_cache as ntc
    changed = sorted(set(a.files)) if a.files else CT.changed_files(REPO, a.since, "HEAD")
    lost = [p for p in a.files if not (REPO / p).is_file()]
    if lost:
        print("rebuild_sets: not a file of this checkout (repository paths): %s" % " ".join(lost), file=sys.stderr)
        return 2
    workers = a.workers or capi_split.fanout.cores_allowed()
    m = capi_split.load_map()
    generated = ntc.generated_inputs()
    every = capi_split.KEY_TOOLCHAIN + core_reach.build_steps()
    sets, adj, roots, reach, named = library_reach(m, workers)
    print("CHANGED %d files: %s%s" % (len(changed), " ".join(changed[:12]), " ..." if len(changed) > 12 else ""))
    comments = set(comment_only(a.since, changed)) if a.since else set()
    for p in sorted(comments):
        print("COMMENT %s: its code did not move: it rebuilds nothing and runs nothing again" % p)
    # what is left: every file whose code or data moved, and of those the ones the split stage compiles
    edited = [p for p in changed if p not in comments]
    code = compiled_changes(edited, m)
    for p in sorted(set(edited) - set(code)):
        print("REPLACED %s: the split stage writes the front's form over it: in no library" % p)
    lines, libraries = library_lines(columns, sets, code, generated, every,
                                     lambda t, mode: recorded_seconds(t, mode, a.history))
    first = columns[0][1]
    lines += via_lines(via(adj, roots, set(libraries[first]), CT.staged_names(code, generated)), a.chains)
    doc = {"changed": changed, "libraries": libraries}
    if not a.libraries_only:
        programs = check_programs(m, edited, CT.staged_names(code, generated))
        lines.append("CHECK PROGRAMS: %d compile a changed file: %s" % (len(programs), ",".join(programs) or "none"))
        import verdict_table as VT
        rebuilt = set(CT.changed_units(code, sets["identical"], generated, every)[0])
        why, names, _fallback = CT.select_native(REPO, "cpu", edited,
                                                CT.library_changed(code) if rebuilt else [])
        table = Path(a.table) if a.table else REPO / VT.LATEST

        def opened_of(name):
            try:
                text = (table / "logs" / "native" / (name + ".txt")).read_text(errors="replace")
            except OSError:
                return ""
            return VT.head_line(text, VT.OPENED_LINE)
        stale, unknown = stale_checks(why, set(programs), rebuilt, opened_of)
        lines.append("CHECKS THAT RUN AGAIN: %d of %d (their own program, or a library their process opened)%s" % (
            len(stale), len(names), "; %d of them only because the table does not say yet what they open" % len(unknown)
            if unknown else ""))
        table_rows, logs = VT.read_table(table)[1], {}

        def unit_opened(unit):
            row = table_rows.get(("verify", "cpu/" + unit)) or {}
            return VT.unit_opened(table, row, logs) if VT._DETAIL_KEY.match(row.get("detail") or "") else ""
        rows, wide = stale_rows(rebuilt, reach, unit_opened)
        lines.append("VERIFY ROWS: %d of %d%s%s: %s" % (
            len(rows), len(reach), " (the front holds a changed file, and it runs every lane)"
            if "front" in rebuilt else "", "; %d of them only because the table does not say yet what they open" % len(wide)
            if wide else "", ",".join(rows) or "none"))
        by_name = rows_reached(rebuilt, named)
        lines.append("VERIFY ROWS whose table names a class or function of a rebuilt library, their own among them: %d: %s"
                     % (len(by_name), ",".join(by_name) or "none"))
        doc.update(check_programs=programs, checks=stale, checks_unrecorded=unknown, verify_rows=rows,
                   verify_rows_unrecorded=wide,
                   verify_rows_named=by_name)
    print("\n".join(lines))
    if a.json:
        Path(a.json).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
