#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE TEST TIERS of a change (lane w9-test-tiers, 2026-12-12; tools/cpu_central.sh check <sha> affected|release).

Andrew, 2026-12-12: "our iterative process is too slow ... we should mostly be using UNIT tests and the end to end tests
are ad hoc ... RENTING BOXES ... just to run tests we have already run". Measured (cpc1-0083): one native run 8,080 s on
32 cores, 5,698 s of it compiling 31 group programs of which 31 missed the cache; the adapter job replayed every case
through all ten adapters and ran every one of the ~3,600 verify lanes twice (C smoke, Lean). Two tiers:

  affected  (per change; the default) what the change can reach, decided by code from `git diff --name-only
            <since>..<sha>` (since: the last `release` run recorded on this box, else --since): the native checks whose
            import closure (the program keys' walk, tools/ops/native_testsuite_cache.py Sources: ONE implementation)
            holds a changed file or whose run-time data changed, then of those only the ones without a stored verdict
            for their unchanged key (native_testsuite_cache.py VERDICT REUSE); the library units whose sources changed
            (`lib`: tools/ops/capi_split.py keys against this box's last build, only those rebuilt); the adapters
            whose own files, generator template or shared value-form code changed, and the C runner alone for a core
            change (the core is tested once, not ten times); the verify lanes of the changed units only, plus the
            tamper check (MOJOLEARN_VERIFY_UNITS: src/capi/tests/smoke_verify.h, lean/Tests/Main.lean). Every check
            it skips is printed with the sha it last really ran at (`last`), so staleness is visible. FIRST, for every
            selected adapter (every adapter when the stub or its tier changed): its FORMS test over the stub core
            library (tools/ops/adapter_forms.sh, lane w18-stub: no library build, no Mojo toolchain), DIR/forms.txt.
  release   once, on the frozen source (Andrew says when): every native check, every adapter replaying every case,
            the strict verify of every lane (MOJOLEARN_VERIFY_STRICT=1, MOJOLEARN_VERIFY_UNITS=all). Its record on the
            box is the next `affected` run's <since>; its verdict table, committed under docs/tests/latest/release/, is
            what the release tool's gate reads (`gate`).

THE CASE SCOPE (affected only; `cases`). Every record of the case file names the estimators and functions it calls;
THE ONE MAPPING of those names to library units is tools/ops/capi_split.py's (`_class_units`: the manifest's family ->
tools/ops/capi_units.json; `_function_units`: the function table's route table -> the unit routing it), used by both
scopes below. A record naming nothing known, or a name of no unit (a front-routed function, an unresolved family), is
kept in every scope where any unit changed (a miss would skip a case the change reaches; an extra only replays it).
  the C runner  the records of the units the library rebuilt (`lib`'s changed-units: all = the whole file), plus every
                record whose text changed since <since>; its own code changed (src/capi/tests/*.c|h, capi_smoke.sh): all.
                F and V (the fixtures, the verify lanes) are always kept; a kind left with no record is allowed by the
                C loaders only under the scoped file's `# filter` line (src/capi/tests/conformance_reader.h)
  an adapter    the records of the forms its changed files read: an estimators file (its name says estimator) the
                estimator forms (S, M), a functions file the function form (X), a file named after one estimator or
                function (MATLAB's classdefs and function files) the records naming it; any other own file, its
                template or a shared input: all. F, V and E (the construct and refusal entries the adapters' runtime
                tests read: cpp/tests/runtime.cpp's KMeans refusal, python_capi/tests/test_runtime.py) are always kept

    select --sha S [--since S] [--tier affected|release] --out DIR [--column cpu]
        DIR/native.txt (check names), DIR/adapters.txt (one comma line), DIR/forms.txt (one comma line: the forms
        tests to run first, tools/ops/adapter_forms.sh), DIR/tools.txt (tool test files),
        DIR/selection.txt (what was selected and skipped, and why); the same lines on stdout
    tools --sha S [--since S] [--all] --out FILE
        the tool test files alone, by the same selection (select_tools; .github/workflows/tool-tests.yml): FILE one a
        line, empty when none; --all or no --since: every file
    lib --store DIR --out-dir DIR [--target host] [--mode identical] [--all]
        the column's split library with only its changed units rebuilt (a lock unit's body: the caller holds the box's
        build lock); OUT/changed-units.txt the units rebuilt ("all" / "none" / a comma list)
    ran --ledger FILE --results DIR --sha S       append each check really run here (not reused)
    last --ledger FILE --names FILE --sha S       per check named: the sha it last really ran at (or never)
    since --store DIR [--set SHA --tier T]        the last recorded release run on this box (one small file)
    cases --sha S [--since S] [--tier T] --adapters a,b --units U --out-dir DIR
        THE CASE SCOPE of each selected adapter (the affected tier; module note below): DIR/<adapter>.cases, a copy of
        src/capi/tests/conformance.cases holding only the records that adapter replays (its MOJOLEARN_CASES, which
        every runner reads), and DIR/scope.tsv (adapter, `all` or `N of M records: why`); release: every adapter all
    latest --run DIR [--repo R] [--tag TAG] [--column-report COLUMN=FILE ...]
        THE ONE FIXED PLACE (AGENTS.md "Test results in the repository: the latest release run only"):
        docs/tests/latest/release/ holds the FULL logs of the latest RELEASE run (every check's result and log, every
        adapter's log, the build logs, the summary) plus THE VERDICT TABLE verdicts.tsv (VERDICT_FORMAT) and SOURCE.txt,
        and docs/tests/latest/README.md (the commit and date of the logs, how to reproduce them); docs/tests/latest/ is
        deleted and written fresh each time: idempotent, never a dated or sha-named path, no pile-up; credential lines
        dropped, box paths made repository-relative, a file over 20 MB refused. A run of any other tier is refused: an
        `affected` run is never written into the repository (its logs stay in R2 and the fetch directory). The
        release's device columns (--column-report: a column's core verify evidence document) join the table as
        `verify` rows (tools/release_capi.py admit). The orchestrator runs it and commits; the run history stays
        outside the repo (R2 and ~/mojolearn-evidence/)
    gate --sha S [--columns cpu,metal,cuda,ptx,hip] [--repo R]
        THE RELEASE GATE (tools/release_capi.py freeze-commit and publish): exit 0 only when the release run's verdict
        table is of exactly S and shows every native check of the CPU column passed in that run (the linked suites of
        tests/native included), all ten adapters green with every conformance case replayed, and the strict verify of
        every column named passed; otherwise exit 1 and one line per thing missing or failed. No waiver.

Parallel: the selection is one pass over a parsed import graph (check_sources.SourceGraph parses its frontier across
worker processes and hashes across threads, workers from the allocation's cores); `lib` hands the units to
capi_split.py, which compiles them side by side as the memory admits. Nothing here is a serial loop over expensive
units. Python is a testing tool here (it drives builds and reads files; no product logic).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

ADAPTERS = ("c", "python", "cpp", "go", "rust", "julia", "r", "lean", "matlab", "mojo")
#: an adapter's own files (its tree, its tests, its runner)
ADAPTER_PATHS = {
    "c": ("src/capi/tests/", "tools/ops/capi_smoke.sh"),
    "python": ("python_capi/",),
    "cpp": ("cpp/",),
    "go": ("go/",),
    "rust": ("rust/",),
    "julia": ("julia/",),
    "r": ("r/",),
    "lean": ("lean/",),
    "matlab": ("matlab/",),
    "mojo": ("src/mojo_api/",),
}
#: generator template -> its adapter (tools/ops/adapter_templates/)
TEMPLATE_ADAPTER = {"python_template.py": "python", "cpp_template.py": "cpp", "go_template.py": "go",
                    "rust_template.py": "rust", "julia_template.py": "julia", "r_template.py": "r",
                    "lean_template.py": "lean", "matlab_template.py": "matlab", "mojo_template.py": "mojo",
                    "matlab_own_names.txt": "matlab", "r_attached_names.txt": "r"}
#: what every adapter reads or is generated from (the shared value forms, the ABI, the generator, the case format)
ALL_ADAPTERS = ("tools/ops/gen_adapters.py", "tools/ops/adapter_templates/", "src/capi/mojolearn_api.json",
                "src/capi/mojolearn_core.h", "src/capi/mojolearn_functions.h", "src/capi/mojolearn_estimators.h",
                "src/core/schema/", "tools/ops/conformance_cases.py", "tools/ops/adapter_tests_job.sh")
#: THE LIGHT FORMS TIER (lane w18-stub, 2026-12-12; tools/ops/adapter_forms.sh): the adapters with a forms test over
#: the stub core library, run FIRST for every selected adapter (no library, no Mojo toolchain: seconds to minutes)
FORMS_ADAPTERS = ("python", "cpp", "go", "rust", "julia", "r", "lean", "matlab", "mojo")
#: the stub and its tier: a change here runs every adapter's forms test (and only those)
FORMS_ALL = ("src/capi/tests/stub/", "tools/ops/adapter_forms.sh", "tools/ops/gen_capi_stub.py")
#: the case values the core answers: a change here is a change of the core's expectations, replayed by the C runner
CASES = ("src/capi/tests/conformance.cases",)
#: the check machinery: a change here may change any check's program or run, so every native check is selected
MACHINERY = ("tools/ops/native_testsuite.sh", "tools/ops/native_testsuite_groups.py", "tools/ops/native_testsuite_cache.py",
             "tools/ops/native_checks_report.py", "tools/ops/native_checks_steps.sh", "tools/ops/check_sources.py",
             "tools/bincache.py", "tools/generated_sources.py", "tools/ops/embed_framework_tables.py",
             "tools/fixture_packs.py", "tools/ops/box_cores_lib.sh", "tools/ops/check_tiers.py", "pixi.toml", "pixi.lock")
#: the library's build inputs besides its Mojo sources
LIBRARY_BUILD = ("tools/ops/capi_build.sh", "tools/ops/capi_split.py", "tools/ops/capi_units.json",
                 "tools/ops/host_math.py", "pixi.toml", "pixi.lock")
#: a tool test change of these runs every tool test file
TOOL_TESTS_ALL = ("tools/run_tool_tests.sh", "tools/conftest.py", "pixi.toml", "pixi.lock")


def _under(path: str, prefixes) -> bool:
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in prefixes)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True).stdout


def changed_files(repo: Path, since: str, sha: str) -> list[str]:
    return sorted(p for p in git(repo, "diff", "--name-only", since, sha).splitlines() if p)


def library_changed(changed: list[str]) -> list[str]:
    """The changed files the C library is built from: its Mojo sources (src/ outside the checks and the Mojo
    adapter), its schema and header, its build steps."""
    out = []
    for p in changed:
        if p.endswith(".mojo") and p.startswith("src/") and not p.startswith(("src/checks/", "src/mojo_api/")):
            out.append(p)
        elif _under(p, LIBRARY_BUILD) or (p.startswith("src/capi/") and not p.startswith("src/capi/tests/")
                                          and p.endswith((".json", ".h"))):
            out.append(p)
    return out


def select_adapters(changed: list[str], lib: list[str]) -> dict[str, str]:
    """{adapter: why} (module note: affected)."""
    why: dict[str, str] = {}
    for p in changed:
        if _under(p, ALL_ADAPTERS) and not (p.startswith("tools/ops/adapter_templates/")
                                            and Path(p).name in TEMPLATE_ADAPTER):
            for a in ADAPTERS:
                why.setdefault(a, f"shared adapter input {p}")
            continue
        if p.startswith("tools/ops/adapter_templates/"):
            why.setdefault(TEMPLATE_ADAPTER[Path(p).name], f"its generator template {p}")
            continue
        if _under(p, CASES):
            why.setdefault("c", f"the core's case values {p} (replayed once, by the C runner)")
        for a, prefixes in ADAPTER_PATHS.items():
            if _under(p, prefixes):
                why.setdefault(a, f"its own file {p}")
    if lib:
        why.setdefault("c", f"a library change ({lib[0]}{' and %d more' % (len(lib) - 1) if len(lib) > 1 else ''}): "
                            "the core is replayed once, by the C runner")
    return why


def select_native(repo: Path, column: str, changed: list[str], lib: list[str]) -> tuple[dict[str, str], list[str]]:
    """({check: why selected}, [every check of the column]) (module note: affected)."""
    import native_checks_report as ncr
    import native_testsuite_cache as ntc
    paths = {n: repo / rel for n, (rel, cols) in ncr.testsuite_paths(repo).items() if cols[ncr.COLUMNS.index(column)]}
    names = sorted(paths)
    hit = [p for p in changed if _under(p, MACHINERY)]
    if hit:
        return {n: f"the check machinery changed ({hit[0]})" for n in names}, names
    mojo = {(repo / p).resolve(): p for p in changed if p.endswith(".mojo")}
    data_changed = [p for p in changed if not p.endswith(".mojo") and _under(p, [r + "/" for r in ntc.DATA_ROOTS])]
    sources = ntc.Sources(repo, list(paths.values()))
    index = ntc.DataIndex(repo, data_changed) if data_changed else None
    why: dict[str, str] = {}
    named_data: set[str] = set()
    for n in names:
        closure, unresolved = sources.closure(paths[n])
        touched = sorted(mojo[f] for f in closure if f in mojo)
        if touched:
            why[n] = f"imports {touched[0]}" + (f" and {len(touched) - 1} more changed" if len(touched) > 1 else "")
            continue
        if unresolved and mojo:
            why[n] = "an import it cannot resolve, and a .mojo file changed"
            continue
        if index is not None:
            refs = index.named(closure)
            if refs:
                named_data |= refs
                why[n] = f"reads {sorted(refs)[0]}"
                continue
        if lib and ntc.is_linked(paths[n]):
            why[n] = f"a linked check, and the library changed ({lib[0]})"
    stray = [p for p in data_changed if p not in named_data and p.startswith(("src/checks/", "tests/native/"))]
    if stray:
        for n in names:
            why.setdefault(n, f"checks' data {stray[0]} changed and no check names it: every check")
    return why, names


def select_tools(repo: Path, changed: list[str]) -> dict[str, str]:
    """{tool test file: why}: a changed test file; else a test whose text names a changed file's stem or path."""
    tests = sorted(str(p.relative_to(repo)) for p in list((repo / "tools").glob("test_*.py"))
                   + list((repo / "tools" / "tests").glob("test_*.py")))
    if any(_under(p, TOOL_TESTS_ALL) for p in changed):
        return {t: "the tool test runner changed" for t in tests}
    why: dict[str, str] = {}
    probes = []
    for p in changed:
        if p in tests:
            why[p] = "changed"
        elif p.startswith(("tools/", ".github/")):
            probes.append((p, Path(p).stem))
    if probes:
        for t in tests:
            if t in why:
                continue
            text = (repo / t).read_text(errors="replace")
            for p, stem in probes:
                if p in text or (len(stem) > 3 and stem in text):
                    why[t] = f"names {p}"
                    break
    return why


def cmd_select(a) -> int:
    repo = Path(a.repo).resolve()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    since = a.since or ""
    if a.tier == "release":
        lines.append(f"TIER release at {a.sha[:10]}: every native check, every adapter, every tool test, every verify lane")
        changed = None
    elif not since:
        lines.append(f"TIER affected at {a.sha[:10]}: no recorded release run on this box and no --since: everything is "
                     "selected (verdicts are still reused)")
        changed = None
    else:
        changed = changed_files(repo, since, a.sha)
        lines.append(f"TIER affected at {a.sha[:10]} since {since[:10]}: {len(changed)} changed files")
    if changed is None:
        import native_checks_report as ncr
        names = sorted(n for n, (_, cols) in ncr.testsuite_paths(repo).items() if cols[ncr.COLUMNS.index(a.column)])
        native = {n: "every check" for n in names}
        adapters = {x: "every adapter" for x in ADAPTERS}
        tools = select_tools(repo, ["tools/run_tool_tests.sh"])
    else:
        lib = library_changed(changed)
        native, names = select_native(repo, a.column, changed, lib)
        adapters = select_adapters(changed, lib)
        tools = select_tools(repo, changed)
        lines.append(f"library: {'changed (' + str(len(lib)) + ' files)' if lib else 'unchanged'}")
    # THE LIGHT FORMS TIER first (FORMS_ADAPTERS): every selected adapter's forms test over the stub library, and every
    # adapter's when the stub or its tier changed; the release runs them all
    forms = [x for x in FORMS_ADAPTERS
             if x in adapters or changed is None or any(_under(p, FORMS_ALL) for p in changed)]
    (out / "forms.txt").write_text(",".join(forms) + "\n")
    (out / "native.txt").write_text("".join(n + "\n" for n in sorted(native)))
    (out / "adapters.txt").write_text(",".join(x for x in ADAPTERS if x in adapters) + "\n")
    (out / "tools.txt").write_text("".join(t + "\n" for t in sorted(tools)))
    skipped = [n for n in names if n not in native]
    (out / "native-skipped.txt").write_text("".join(n + "\n" for n in skipped))
    lines.append(f"native: {len(native)} of {len(names)} checks selected; {len(skipped)} skipped (no changed file in "
                 "their import closure or run-time data)")
    lines += [f"  SELECT {n}: {w}" for n, w in sorted(native.items())]
    lines.append(f"adapters: {','.join(x for x in ADAPTERS if x in adapters) or 'none'}; skipped: "
                 f"{','.join(x for x in ADAPTERS if x not in adapters) or 'none'} (none of their own files, templates "
                 "or shared inputs changed)")
    lines += [f"  SELECT adapter {x}: {w}" for x, w in sorted(adapters.items())]
    lines.append(f"forms (FIRST: tools/ops/adapter_forms.sh over the stub library, no core build): {','.join(forms) or 'none'}")
    lines.append(f"tool tests: {len(tools)} files selected")
    lines += [f"  SELECT {t}: {w}" for t, w in sorted(tools.items())]
    (out / "selection.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def cmd_tools(a) -> int:
    """THE TOOL TESTS of a change alone (.github/workflows/tool-tests.yml; lane w13-ci, 2026-12-12): select_tools over
    the files changed since --since, the same selection the box's affected tier makes (no second selector, and no
    native import graph parsed); --all, or no --since, every tool test file. One file a line in --out (empty when none
    is selected); the reasons on stdout."""
    repo = Path(a.repo).resolve()
    if a.all or not a.since:
        tools = select_tools(repo, ["tools/run_tool_tests.sh"])
        head = "every tool test file (" + ("--all" if a.all else "no --since") + ")"
    else:
        changed = changed_files(repo, a.since, a.sha)
        tools = select_tools(repo, changed)
        head = f"{len(changed)} files changed since {a.since[:10]}"
    Path(a.out).write_text("".join(t + "\n" for t in sorted(tools)))
    print(f"check_tiers tools at {a.sha[:10]}: {head}: {len(tools)} tool test files selected")
    for t, w in sorted(tools.items()):
        print(f"  SELECT {t}: {w}")
    return 0


# ---- THE CASE SCOPE: which conformance records a selected adapter replays (module note) ----------------------------

CASES_FILE = "src/capi/tests/conformance.cases"
#: kept in every scoped file: the fixtures and the verify lanes (the C runner's), and for the adapters also E
ALWAYS_C = ("F", "V")
ALWAYS_ADAPTER = ("F", "V", "E")
ESTIMATOR_FORMS = ("S", "M")
FUNCTION_FORMS = ("X",)


def unit_maps() -> tuple[dict, dict]:
    """({estimator: unit or None}, {function path: unit or None}): THE ONE MAPPING of a case's names to library units,
    tools/ops/capi_split.py's (module note)."""
    import capi_split
    m = capi_split.load_map()
    return capi_split._class_units(m), capi_split._function_units(m)


def _strings(value, out: set) -> set:
    if isinstance(value, str):
        out.add(value)
    elif isinstance(value, list):
        for v in value:
            _strings(v, out)
    elif isinstance(value, dict):
        for v in value.values():
            _strings(v, out)
    return out


def case_index(text: str, classes: dict, functions: dict) -> list[tuple[str, str, frozenset, frozenset | None]]:
    """[(line, kind, names, units)] for every record of the case file text: names, the known estimators and function
    paths the record names anywhere in its value; units, their library units, None when it names nothing known or a
    name of no unit (kept wherever any unit changed). F and V records carry no names (they are kept whole)."""
    import conformance_cases as cc
    out = []
    for line in text.split("\n"):
        if not line or line.startswith("#"):
            continue
        toks = line.split("\t")
        kind = toks[0]
        if kind in ("F", "V"):
            out.append((line, kind, frozenset(), None))
            continue
        value, _ = cc._value(toks, 1)
        names = frozenset(s for s in _strings(value, set()) if s in classes or s in functions)
        units: set | None = set()
        for n in names:
            u = classes[n] if n in classes else functions[n]
            if u is None:
                units = None
                break
            units.add(u)
        out.append((line, kind, names, frozenset(units) if units else None))
    return out


def scoped_text(text: str, index, keep, why: str) -> tuple[str, int, int]:
    """(the case file holding only the records `keep(kind, names, units, line)` takes, kept, of): the header's comment
    lines, `# filter <why>` (the C loaders accept a kind with no record only under it), the count of each kind
    restated, then the kept records in file order."""
    import conformance_cases as cc
    head = [ln for ln in text.split("\n") if ln.startswith("#") and not ln.startswith("# count ")]
    kept = [(line, kind) for line, kind, names, units in index if keep(kind, names, units, line)]
    counts = [f"# count {k} {sum(1 for _, kind in kept if kind == k)}" for k in cc.KINDS]
    body = head + [f"# filter {why}"] + counts + [line for line, _ in kept]
    return "\n".join(body) + "\n", len(kept), len(index)


def c_keep(units: str, changed_lines: set):
    """The C runner's records (module note): those of the rebuilt UNITS (a comma list; `none` none), every record
    naming no unit when any unit was rebuilt, and every record whose text changed. None: the whole file (`all`)."""
    if units == "all":
        return None
    rebuilt = {u for u in units.split(",") if u and u != "none"}

    def keep(kind, names, u, line):
        return kind in ALWAYS_C or line in changed_lines or (bool(rebuilt) and (u is None or bool(u & rebuilt)))
    return keep


def adapter_forms(adapter: str, changed: list[str], classes: dict, functions: dict):
    """(kinds, names, why) of the records ADAPTER's changed files read (module note), or None when it replays all."""
    leaf: dict[str, set] = {}
    for path in functions:
        leaf.setdefault(path.rsplit(".", 1)[-1], set()).add(path)
    kinds: set = set()
    names: set = set()
    why = []
    for p in changed:
        name = Path(p).name
        if _under(p, ALL_ADAPTERS) and not (p.startswith("tools/ops/adapter_templates/") and name in TEMPLATE_ADAPTER):
            return None
        if p.startswith("tools/ops/adapter_templates/"):
            if TEMPLATE_ADAPTER.get(name) == adapter:
                return None
            continue
        if not _under(p, ADAPTER_PATHS[adapter]):
            continue
        if p.endswith(".md"):
            continue  # a document reads no case
        stem, low = Path(p).stem, name.lower()
        if stem in classes or stem in functions or stem in leaf:
            names |= {stem} if (stem in classes or stem in functions) else leaf[stem]
            why.append(p)
        elif "estimator" in low:
            kinds |= set(ESTIMATOR_FORMS)
            why.append(p)
        elif "function" in low:
            kinds |= set(FUNCTION_FORMS)
            why.append(p)
        else:
            return None
    return kinds, names, why


def adapter_keep(kinds: set, names: set):
    def keep(kind, rec_names, u, line):
        return kind in ALWAYS_ADAPTER or kind in kinds or bool(rec_names & names)
    return keep


def cmd_cases(a) -> int:
    """`cases` (module note): DIR/<adapter>.cases for each adapter replaying a scope, DIR/scope.tsv for every adapter."""
    repo = Path(a.repo).resolve()
    out = Path(a.out_dir)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    adapters = [x for x in a.adapters.split(",") if x]
    rows = []
    if a.tier == "release" or not a.since:
        rows = [f"{x}\tall" for x in adapters]
        (out / "scope.tsv").write_text("".join(r + "\n" for r in rows))
        print(f"check_tiers cases: {a.tier}{'' if a.since else ' (no <since>)'}: every adapter replays every case")
        return 0
    changed = changed_files(repo, a.since, a.sha)
    text = (repo / CASES_FILE).read_text(encoding="utf-8")
    classes, functions = unit_maps()
    index = case_index(text, classes, functions)
    for x in adapters:
        if x == "c":
            # its runner's own code, or what every runner reads (the case file and the case sources beside it are
            # values, scoped below)
            if any(p == "tools/ops/capi_smoke.sh" or (p.startswith("src/capi/tests/") and p.endswith((".c", ".h")))
                   or (_under(p, ALL_ADAPTERS) and Path(p).name not in TEMPLATE_ADAPTER) for p in changed):
                keep, why = None, "its own files or a shared adapter input changed"
            else:
                moved: set = set()
                if CASES_FILE in changed:
                    try:
                        old = git(repo, "show", f"{a.since}:{CASES_FILE}")
                    except subprocess.CalledProcessError:
                        old = ""   # the file is new since <since>: every record changed
                    moved = set(text.split("\n")) - set(old.split("\n")) - {""}
                keep = c_keep(a.units or "none", moved)
                why = f"the cases of units {a.units or 'none'}" + (f" and {len(moved)} changed records" if moved else "")
        else:
            forms = adapter_forms(x, changed, classes, functions)
            if forms is None:
                keep, why = None, "a file every form reads changed"
            else:
                kinds, names, files = forms
                keep = adapter_keep(kinds, names)
                why = (f"forms {','.join(sorted(kinds)) or '-'} and {len(names)} named of {', '.join(files[:3]) or 'no case-reading file'}"
                       " (E, F and V always)")
        if keep is None:
            rows.append(f"{x}\tall")
            continue
        scoped, kept, of = scoped_text(text, index, keep, f"{x}: {why}")
        (out / f"{x}.cases").write_text(scoped, encoding="utf-8")
        rows.append(f"{x}\t{kept} of {of} records: {why}")
    (out / "scope.tsv").write_text("".join(r + "\n" for r in rows))
    print("\n".join(f"check_tiers cases: {r.replace(chr(9), ': ', 1)}" for r in rows))
    return 0


# ---- the library: only the changed units rebuilt -----------------------------------------------------------------

def unit_keys(repo: Path, target: str, mode: str) -> dict[str, str]:
    """{unit: its reuse key} (tools/ops/capi_split.py verify_keys: the unit's closure, the front's, its tables and
    references, the flags, the toolchain; the one keying of a unit)."""
    import capi_split
    keys = capi_split.verify_keys(capi_split.load_map(), target, mode)
    return {u: v["key"] for u, v in keys.items()}


def plan_units(now: dict[str, str], before: dict[str, str]) -> str:
    """"all" (no record, or every unit's key moved: the front's closure is in every key), "none", or the changed
    units as a comma list (the front kept: its closure did not move, so its seams did not either)."""
    if not before:
        return "all"
    moved = sorted(u for u in now if before.get(u) != now[u])
    if not moved:
        return "none"
    if len(moved) == len(now):
        return "all"
    return ",".join(moved)


def cmd_lib(a) -> int:
    repo = Path(a.repo).resolve()
    store, out = Path(a.store), Path(a.out_dir)
    store.mkdir(parents=True, exist_ok=True)
    record = store / "build-keys.json"
    now = unit_keys(repo, a.target, a.mode)
    before = {} if a.all or not record.is_file() else json.loads(record.read_text()).get("units", {})
    have = any(store.glob("libmojolearn_core*"))
    plan = "all" if not have else plan_units(now, before)
    t0 = time.time()
    print(f"check_tiers lib: {a.target} {a.mode}: units to build: {plan} ({len(now)} units keyed; store {store})")
    if plan != "none":
        record.unlink(missing_ok=True)  # a failed or partial build leaves no record: the next build is whole
        cmd = ["pixi", "run", "bash", "tools/ops/capi_build.sh", "--target", a.target, "--mode", a.mode, "--split",
               "--out-dir", str(store)]
        if plan != "all":
            cmd += ["--split-args", "--units " + plan]
        env = dict(os.environ, MOJOLEARN_COMPILE_JOBS="1")
        rc = subprocess.run(cmd, cwd=repo, env=env).returncode
        if rc != 0:
            print(f"check_tiers lib: the build failed (rc {rc}) after {int(time.time() - t0)}s")
            return rc
        record.write_text(json.dumps({"target": a.target, "mode": a.mode, "units": now}, sort_keys=True, indent=1))
    if out.resolve() != store.resolve():
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(store, out, symlinks=True)
    (out / "changed-units.txt").write_text(plan + "\n")
    print(f"check_tiers lib: ready in {out} after {int(time.time() - t0)}s (rebuilt: {plan})")
    return 0


# ---- the ledger: when each check last really ran -----------------------------------------------------------------

def cmd_ran(a) -> int:
    import native_checks_report as ncr
    rows = []
    now = int(time.time())
    for r in ncr.read_results(Path(a.results)):
        if r.get("reused"):
            continue
        rows.append(f"{r['task']}\t{a.sha}\t{now}\t{r['rc']}\n")
    ledger = Path(a.ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a") as fh:
        fh.write("".join(rows))
    print(f"check_tiers ran: {len(rows)} checks really ran at {a.sha[:10]}")
    return 0


def last_ran(ledger: Path) -> dict[str, tuple[str, int, str]]:
    """{check: (sha, epoch, rc)} of its newest line."""
    out = {}
    if ledger.is_file():
        for line in ledger.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 4 and parts[2].isdigit():
                if parts[0] not in out or int(parts[2]) >= out[parts[0]][1]:
                    out[parts[0]] = (parts[1], int(parts[2]), parts[3])
    return out


def cmd_last(a) -> int:
    seen = last_ran(Path(a.ledger))
    names = [ln.strip() for ln in Path(a.names).read_text().splitlines() if ln.strip()] if Path(a.names).is_file() else []
    never = 0
    for n in names:
        if n in seen:
            sha, at, rc = seen[n]
            print(f"LAST {n}: last really ran at {sha[:10]} ({time.strftime('%Y-%m-%d', time.gmtime(at))}, rc {rc})")
        else:
            never += 1
            print(f"LAST {n}: never really ran on this box")
    print(f"check_tiers last: {len(names)} checks not run in this job; {never} never really ran on this box")
    return 0


def cmd_since(a) -> int:
    path = Path(a.store) / "last-release.json"
    if a.set:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"sha": a.set, "tier": a.tier, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
        print(a.set)
        return 0
    try:
        print(json.loads(path.read_text())["sha"])
    except (OSError, ValueError, KeyError):
        print("")
    return 0


# ---- THE ONE FIXED PLACE in the repo for the latest run of a tier --------------------------------------------------

LATEST = Path("docs") / "tests" / "latest"
#: the largest single file the repo copy takes (Andrew, 2026-12-12: a whole run is ~11 MB in ~970 files)
LATEST_MAX_BYTES = 20 * 1024 * 1024
#: run directories that hold binaries or build trees, never logs: not copied
LATEST_SKIP_DIRS = {"libs", "dist", "adapters.work", "ts-uploads", "bin", "check-keys", "verdicts", "plan"}
#: a line naming a credential is dropped whole (an environment dump, a token, an R2 or cloud key, a presigned URL)
#: (an environment variable naming a secret in an env dump, `NAME=`; an HTTP credential header; a presigned URL's
#: signature or credential; an AWS-style key id; a private key block; a JSON credential field. Narrow on purpose: a
#: log line about a tokenizer or a "key" of a table is not a credential and stays)
_SECRET = re.compile(
    r"\b[A-Z0-9_]*(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY|R2_KEY)[A-Z0-9_]*="
    r"|(?i:authorization:\s|bearer\s+[A-Za-z0-9._~+/-]{12,}|x-amz-(credential|signature|security-token)"
    r"|[?&](signature|x-amz-signature|sig)=|\"(access_key_id|secret_access_key|session_token|token)\"\s*:)"
    r"|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY")
#: a box's worktree path of the run (`/root/cpu-checks/wt/<tag>/`): replaced by the repository-relative path
_BOX_PATH = re.compile(r"/root/cpu-checks/wt/[^/\s'\"]+/")


def clean_text(text: str) -> tuple[str, int]:
    """(the text with every credential line dropped and box worktree paths made repository-relative, lines dropped)."""
    out, dropped = [], 0
    for line in text.splitlines():
        if _SECRET.search(line):
            dropped += 1
            continue
        out.append(_BOX_PATH.sub("", line))
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), dropped


def _is_text(path: Path) -> bool:
    with open(path, "rb") as fh:
        return b"\0" not in fh.read(8192)


#: THE VERDICT TABLE (docs/tests/latest/release/verdicts.tsv; the one record format the release gate reads): line 1
#: `# <VERDICT_FORMAT> tier <tier> sha <40 hex> run <tag>`, line 2 the column names, then one row per check:
#: kind (native | adapter | verify), name (the check, the adapter, the device column), verdict (passed | failed |
#: not-run | reused), ran_at (`this run` or the sha a reused verdict really ran at), detail (an adapter's `cases ...`
#: scope and time, a verify column's counts, a failure's first line)
VERDICT_FORMAT = "mojolearn.test-tier-verdicts.v1"
VERDICT_COLUMNS = ("kind", "name", "verdict", "ran_at", "detail")
#: the release's device columns (tools/release_capi.py COLUMNS): the strict verify of each must pass before publication
DEVICE_COLUMNS = ("cpu", "metal", "cuda", "ptx", "hip")
_SOURCE_LINE = re.compile(r"^- source ([0-9a-f]{40})\b", re.M)
_TIER_LINE = re.compile(r"^# CPU box checks \S+ suite \S+ tier (\S+)", re.M)
_ADAPTER_LINE = re.compile(r"^- ([a-z]+): (green|red|skipped)\b(.*)$", re.M)
_C_VERIFY = re.compile(r"capi_smoke: verify (\d+) lanes: (\d+) matched, (\d+) differ, (\d+) owed, (\d+) refused")


def _cell(text) -> str:
    return " ".join(str(text).split())[:240]


def verdict_rows(run: Path, column_reports: dict | None = None) -> list[tuple[str, str, str, str, str]]:
    """The verdict table's rows of a fetched run directory (VERDICT_FORMAT): every native result, every adapter of the
    adapters' SUMMARY.md with its case scope, the CPU column's strict verify from the C runner's log, and the strict
    verify of each COLUMN_REPORTS column (its core verify evidence document) the run itself does not give."""
    import native_checks_report as ncr
    rows = []
    for r in (ncr.read_results(run / "native") if (run / "native").is_dir() else []):
        verdict = "reused" if r.get("reused") else "passed" if r["rc"] == 0 else "failed"
        rows.append(("native", r["task"], verdict, (r.get("reused") or "").split(" ")[0] or "this run",
                     _cell(r.get("first_error") or "")))
    summary = run / "adapters" / "SUMMARY.md"
    words = {"green": "passed", "red": "failed", "skipped": "not-run"}
    for name, word, rest in _ADAPTER_LINE.findall(summary.read_text(errors="replace") if summary.is_file() else ""):
        rows.append(("adapter", name, words[word], "this run", _cell(rest.strip(" :"))))
    c_log = run / "adapters" / "logs" / "c.log"
    m = _C_VERIFY.search(c_log.read_text(errors="replace")) if c_log.is_file() else None
    if m:
        lanes, matched, differ, owed, refused = (int(x) for x in m.groups())
        c_green = any(r[:3] == ("adapter", "c", "passed") for r in rows)
        ok = c_green and lanes > 0 and matched > 0 and differ == owed == refused == 0
        rows.append(("verify", "cpu", "passed" if ok else "failed", "this run",
                     f"{lanes} lanes: {matched} matched, {differ} differ, {owed} owed, {refused} refused"
                     + ("" if c_green else "; the C runner is not green")))
    given = {r[1] for r in rows if r[0] == "verify"}
    for column, path in sorted((column_reports or {}).items()):
        if column in given:
            continue
        try:
            doc = json.loads(Path(path).read_text())
        except (OSError, ValueError) as e:
            rows.append(("verify", column, "not-run", "-", _cell(f"no evidence document ({e})")))
            continue
        cells = doc.get("cells") or []
        bad = sorted({c.get("outcome") for c in cells} - {"MATCHED", "NOT_ON_COLUMN"})
        ok = doc.get("exit") == 0 and bool(cells) and not bad
        rows.append(("verify", column, "passed" if ok else "failed", "this release",
                     _cell(f"{len(cells)} lanes, exit {doc.get('exit')}" + (f"; outcomes {', '.join(map(str, bad))}"
                                                                           if bad else ""))))
    return rows


def run_identity(run: Path) -> tuple[str, str]:
    """(tier, the full source sha) of a fetched run, from its SUMMARY.md ("" when unknown)."""
    text = (run / "SUMMARY.md").read_text(errors="replace") if (run / "SUMMARY.md").is_file() else ""
    tier, sha = _TIER_LINE.search(text), _SOURCE_LINE.search(text)
    return (tier.group(1) if tier else ""), (sha.group(1) if sha else "")


def write_latest(repo: Path, run: Path, tag: str = "", column_reports: dict | None = None) -> tuple[int, str]:
    """docs/tests/latest/ from a fetched RELEASE run directory (module note `latest`): (0, what was written) or
    (1, why nothing was written). docs/tests/latest/ is DELETED and written fresh, so no file of an older run (and no
    tier other than release) survives; the same run written twice gives the same bytes; nothing dated or sha-named."""
    repo, run = Path(repo).resolve(), Path(run).resolve()
    latest = (repo / LATEST).resolve()
    if run == latest / "release":
        # the repository copy itself as the run (the release tool adding the admitted columns when it holds no fetched
        # run): read from a copy, since the directory is rewritten whole (copy2 keeps SUMMARY.md's time)
        import tempfile
        with tempfile.TemporaryDirectory(prefix="check-tiers-latest-") as tmp:
            shutil.copytree(run, Path(tmp) / "run")
            return write_latest(repo, Path(tmp) / "run", tag or read_verdicts(repo)[0].get("run", ""), column_reports)
    tier, sha = run_identity(run)
    if tier != "release":
        return 1, (f"REFUSED: {run} is a run of tier '{tier or '?'}': only the release run is written into the "
                   "repository (an affected run's logs stay in R2 and the fetch directory)")
    if not sha:
        return 1, f"REFUSED: {run}/SUMMARY.md names no full source sha (its `- source <sha>` line)"
    files = []
    for path in sorted(run.rglob("*")):
        rel = path.relative_to(run)
        if not path.is_file() or path.is_symlink() or any(p in LATEST_SKIP_DIRS for p in rel.parts[:-1]):
            continue
        if path.stat().st_size > LATEST_MAX_BYTES:
            return 1, f"REFUSED: {rel} is {path.stat().st_size} bytes, over {LATEST_MAX_BYTES} (20 MB): nothing written"
        if _is_text(path):
            files.append((rel, path))
    rows = verdict_rows(run, column_reports)
    shutil.rmtree(repo / LATEST, ignore_errors=True)
    dest = repo / LATEST / "release"
    dest.mkdir(parents=True)
    dropped = 0
    for rel, path in files:
        text, n = clean_text(path.read_text(errors="replace"))
        dropped += n
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_text(text)
    tag = tag or run.name
    table = [f"# {VERDICT_FORMAT} tier release sha {sha} run {tag}", "\t".join(VERDICT_COLUMNS)]
    table += ["\t".join(r) for r in rows]
    (dest / "verdicts.tsv").write_text("\n".join(table) + "\n")
    stamp = run / "SUMMARY.md"
    when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(stamp.stat().st_mtime))
    (dest / "SOURCE.txt").write_text(f"run {tag} ({when}) of commit {sha}\nfetch: tools/box_persist.py fetch --tag {tag}\n"
                                     f"files: {len(files)}; credential lines dropped: {dropped}\n")
    result = next((ln for ln in stamp.read_text(errors="replace").splitlines() if ln.startswith("result:")), "")
    failing = [f"{k} {n}" for k, n, v, _, _ in rows if v != "passed"]
    (repo / LATEST / "README.md").write_text("\n".join([
        "# Latest release test run", "",
        f"The complete logs of the test run of the latest release: commit `{sha}`, run on {when} (run `{tag}`).",
        "A new release run replaces this directory whole; older runs are not kept here.", "",
        "The run is the release tier: every native check (the linked suites of `tests/native` included), every",
        "language adapter replaying every conformance case, and the strict verify of every lane; the device columns",
        "of the release's verification join it when the release admits them.", "",
        f"- {result or 'result: see release/SUMMARY.md'}",
        f"- verdicts: `release/verdicts.tsv`, {len(rows)} rows, {len(failing)} not passed"
        + (f" ({', '.join(failing[:10])}{' and more' if len(failing) > 10 else ''})" if failing else ""),
        "- the summary: `release/SUMMARY.md`; every check's log under `release/native/`, every adapter's under "
        "`release/adapters/logs/`",
        f"- reproduce: check out `{sha}` and run `MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh check {sha} release` "
        "(the project's CPU box; it writes these same files)", ""]) + "\n")
    return 0, (f"{dest.relative_to(repo)} rewritten from {run} ({len(files)} files, {len(rows)} verdict rows, "
               f"{len(failing)} not passed, {dropped} credential lines dropped)")


def cmd_latest(a) -> int:
    reports = dict(x.split("=", 1) for x in a.column_report)
    rc, line = write_latest(Path(a.repo), Path(a.run), a.tag, reports)
    print(f"check_tiers latest: {line}")
    return rc


# ---- THE RELEASE GATE: the release tool reads the verdict table, nothing else ----------------------------------------

def read_verdicts(repo: Path) -> tuple[dict, list[tuple[str, ...]]]:
    """({format, tier, sha, run} of line 1, the rows) of docs/tests/latest/release/verdicts.tsv; ({}, []) when absent."""
    path = Path(repo) / LATEST / "release" / "verdicts.tsv"
    if not path.is_file():
        return {}, []
    lines = path.read_text(errors="replace").splitlines()
    words = lines[0].lstrip("# ").split() if lines else []
    head = {"format": words[0] if words else ""}
    head.update(dict(zip(words[1::2], words[2::2])))
    rows = [tuple(ln.split("\t")) for ln in lines[2:] if ln.strip()]
    return head, [r for r in rows if len(r) == len(VERDICT_COLUMNS)]


def release_gate(repo: Path, sha: str, columns=("cpu",)) -> tuple[bool, list[str]]:
    """(ok, what is missing or failed) of the release run's verdict table for EXACTLY `sha` (module note `gate`). The
    native checks expected are every check of the CPU column at the checkout (native_checks_report.testsuite_paths:
    src/checks/native_tests, src/checks and the linked suites of tests/native); a reused or not-run verdict is not a
    pass; an adapter passes only with `cases all`. No waiver: a missing or older record is a refusal naming it."""
    import native_checks_report as ncr
    head, rows = read_verdicts(repo)
    rerun = f"MOJOLEARN_ORCHESTRATOR=1 tools/cpu_central.sh check {sha} release, then tools/ops/check_tiers.py latest"
    if not head:
        return False, [f"no release run record ({LATEST}/release/verdicts.tsv): {rerun}"]
    if head.get("format") != VERDICT_FORMAT or head.get("tier") != "release":
        return False, [f"{LATEST}/release/verdicts.tsv is not a release verdict table ({head}): {rerun}"]
    if head.get("sha") != sha:
        return False, [f"the release run record is of {head.get('sha', '?')[:12]}, not {sha[:12]}: {rerun}"]
    got = {(r[0], r[1]): r for r in rows}
    problems = []

    def need(kind, name, extra=None):
        r = got.get((kind, name))
        if r is None:
            problems.append(f"{kind} {name}: no verdict in the release run")
        elif r[2] != "passed" or r[3] not in ("this run", "this release"):
            problems.append(f"{kind} {name}: {r[2]} ({r[4] or r[3]})")
        elif extra and not extra(r):
            problems.append(f"{kind} {name}: passed without every conformance case replayed ({r[4]})")
    expected = sorted(n for n, (_, cols) in ncr.testsuite_paths(Path(repo)).items() if cols[ncr.COLUMNS.index("cpu")])
    for n in expected:
        need("native", n)
    for x in ADAPTERS:
        need("adapter", x, lambda r: re.search(r"\bcases all\b", r[4]) is not None)
    for c in columns:
        need("verify", c)
    return not problems, problems


def cmd_gate(a) -> int:
    columns = tuple(c for c in a.columns.split(",") if c)
    ok, problems = release_gate(Path(a.repo).resolve(), a.sha, columns)
    for line in problems:
        print(f"GATE {line}")
    print(f"check_tiers gate: {a.sha[:12]} {'PASSED' if ok else 'REFUSED (%d)' % len(problems)}: native checks, the "
          f"ten adapters, verify {','.join(columns)}")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", default=".")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--sha", required=True)
    s.add_argument("--since", default="")
    s.add_argument("--tier", default="affected", choices=("affected", "release"))
    s.add_argument("--column", default="cpu", choices=("cpu", "gpu"))
    s.add_argument("--out", required=True)
    s = sub.add_parser("tools")
    s.add_argument("--sha", required=True)
    s.add_argument("--since", default="")
    s.add_argument("--all", action="store_true", help="every tool test file")
    s.add_argument("--out", required=True, help="the selected tool test files, one a line")
    s = sub.add_parser("lib")
    s.add_argument("--store", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--target", default="host")
    s.add_argument("--mode", default="identical")
    s.add_argument("--all", action="store_true", help="rebuild every unit (the release)")
    s = sub.add_parser("ran")
    s.add_argument("--ledger", required=True)
    s.add_argument("--results", required=True)
    s.add_argument("--sha", required=True)
    s = sub.add_parser("last")
    s.add_argument("--ledger", required=True)
    s.add_argument("--names", required=True)
    s = sub.add_parser("since")
    s.add_argument("--store", required=True)
    s.add_argument("--set", default="")
    s.add_argument("--tier", default="release")
    s = sub.add_parser("cases")
    s.add_argument("--sha", required=True)
    s.add_argument("--since", default="")
    s.add_argument("--tier", default="affected", choices=("affected", "release"))
    s.add_argument("--adapters", required=True)
    s.add_argument("--units", default="none", help="the units the library rebuilt (lib's changed-units.txt)")
    s.add_argument("--out-dir", required=True)
    s = sub.add_parser("latest")
    s.add_argument("--run", required=True)
    s.add_argument("--tag", default="")
    s.add_argument("--column-report", action="append", default=[], metavar="COLUMN=FILE",
                   help="a device column's core verify evidence document (the release's admit)")
    s = sub.add_parser("gate")
    s.add_argument("--sha", required=True)
    s.add_argument("--columns", default="cpu", help="the device columns whose strict verify must have passed")
    a = p.parse_args(argv)
    return {"select": cmd_select, "tools": cmd_tools, "lib": cmd_lib, "ran": cmd_ran, "last": cmd_last, "since": cmd_since,
            "cases": cmd_cases, "latest": cmd_latest, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
