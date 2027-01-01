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
            holds a changed file or whose run-time data changed, then of those only the ones whose key has no row in
            the evidence table (tools/ops/verdict_table.py plan); the library units whose sources changed
            (`lib`: tools/ops/capi_split.py keys against this box's last build, only those rebuilt); the adapters
            whose own files, generator template or shared value-form code changed, and the C runner alone for a core
            change (the core is tested once, not ten times), replaying the cases of the changed units and of the units
            reaching them (THE SEAM REACH, changed_scope); THE VERIFY SMOKE when its key moved, never the per-unit
            verify lanes (VERIFICATION IS RECORDED ONCE, AT THE RELEASE: tools/ops/verdict_table.py; the C runner's
            verify refusals and tamper check run whenever it runs: MOJOLEARN_VERIFY_UNITS, src/capi/tests/
            smoke_verify.h). Every check
            it skips is printed with the sha it last really ran at (verdict_table.py last), so staleness is visible.
            An adapter replaying a scope is not its suite: only its failure joins the table.
  main    THE GATE FOR MERGING TO MAIN (tools/cpu_central.sh check <sha> main, lane w26-evidence): every native check,
            every adapter replaying every case and THE VERIFY SMOKE (one row, `verify-smoke cpu`: the verify lanes of
            one unit and THE MODEL-IMPORT LANES (lane w621: the data file src/capi/tests/verify_smoke_lanes.txt the C
            runner reads, keyed by their units too: tools/ops/verdict_table.py smoke_model_units), the refusals and
            the tamper check; the per-unit verify rows are the release's, lane
            w99-verify-release-only) are CONSIDERED, and THE EVIDENCE TABLE
            (tools/ops/verdict_table.py) decides what really runs: only the rows whose key is stale or missing; every
            other row is carried with the sha it was proven at. Green, `tools/cpu_central.sh evidence <id>` writes
            docs/tests/latest/ for the orchestrator to commit with the merge.
  release   once, on the frozen source (Andrew says when): `main` with every unit's verify lanes (`verify cpu/<unit>`,
            in place of the smoke) under the strict verify (MOJOLEARN_VERIFY_STRICT=1);
            rows proven at an earlier sha with the same key are carried, not rerun (`check <sha> release --all` carries
            nothing). Its record on the box is the next `affected` run's <since>; the evidence table it leaves,
            committed under docs/tests/latest/, is what the release tool's gate reads (verdict_table.py gate).
            THE RELEASE CHECKS (2026-12-15): a check whose marker carries `release` (native_checks_report.py
            RELEASE_WORD: multi-GPU training, real tree-model import, the 128-step byte LM, the six pretrained
            networks) is planned by this tier only; affected and main leave it out and name it in selection.txt.
Every tier, `affected` included, keys what it considers, carries what the table holds at the same key and updates the
table with what it really ran (tools/ops/verdict_table.py: the one store of verdicts).
NO TIER SELECTS TOOL TESTS OR ADAPTER FORMS (AGENTS.md part 5, Andrew 2026-12-14: "Our own tooling's tests do not run on
a rented box. They run on the laptop before every push."; lane w131-tools-off-box): the tool tests (tools/run_tool_tests.sh)
and the forms over the stub library (tools/ops/adapter_forms.sh: no core library, no Mojo build) are the laptop's; the
forms are the `forms` rows of the evidence table, recorded from the laptop's run (tools/ops/verdict_table.py forms),
never a box's. `tools` below still selects tool test files for .github/workflows/tool-tests.yml.
THE ADAPTERS A BOX RUNS (2026-12-14) are the one replay of the conformance cases over the built library, the C
program's (ADAPTERS); every language's adapter, Mojo's included, is tested by its forms test (FORMS_ADAPTERS).

THE CASE SCOPE (affected only; `cases`). Every record of the case file names the estimators and functions it calls;
THE ONE MAPPING of those names to library units is tools/ops/capi_split.py's (`_class_units`: the manifest's family ->
tools/ops/capi_units.json; `_function_units`: the function table's route table -> the unit routing it), used by both
scopes below. A record that gives an opt-in unit's parameter its value (tools/ops/opt_in_units.py: operand_format='fp8')
is that unit's too. A record naming nothing known, or a name of no unit (a front-routed function, an unresolved family), is
kept in every scope where any unit changed (a miss would skip a case the change reaches; an extra only replays it).
  the C runner  the records of the units the library rebuilt (`lib`'s changed-units: all = the whole file), plus every
                record whose text changed since <since>; its own code changed (src/capi/tests/*.c|h, capi_smoke.sh): all.
                F and V (the fixtures, the verify lanes) are always kept; a kind left with no record is allowed by the
                C loaders only under the scoped file's `# filter` line (src/capi/tests/conformance_reader.h)
  an adapter    the records of the forms its changed files read: an estimators file (its name says estimator) the
                estimator forms (S, M), a functions file the function form (X), a file named after one estimator or
                function (MATLAB's classdefs and function files) the records naming it; any other own file, its
                template or a shared input: all. F, V and E (the construct and refusal entries the adapters' tests
                read) are always kept

    select --sha S [--since S] [--tier affected|main|release] --out DIR [--column cpu]
        DIR/native.txt (check names), DIR/adapters.txt (one comma line),
        DIR/selection.txt (what was selected and skipped, and why, and the count of tree-hash fallbacks: checks with
        an import the walker cannot resolve, each named); the same lines on stdout
    tools --sha S [--since S] [--all] --out FILE
        the tool test files a change reaches (select_tools; .github/workflows/tool-tests.yml): FILE one a line, empty
        when none; --all or no --since: every file
    lib --store DIR --out-dir DIR [--target host] [--mode identical] [--all] [--unit-keys FILE] [--unit-reach FILE]
        [--lib-facts FILE] [--reference FILE] [--system-out FILE]
        the column's split library, each library the box's store lacks at its BUILD key (plan_build; a lock unit's
        body: the caller holds the box's build lock) fetched by its store key where a store holds it, else compiled;
        OUT/changed-units.txt the libraries whose CODE changed against the evidence (--reference: the record of the
        library the C runner last replayed every case over, evidence_scope) and the units reaching them ("all" /
        "none" / a comma list; "all" when the front's code changed); --unit-keys, --unit-reach, --lib-facts: the unit
        (verify) keys, the seam reach and the library facts verdict_table.py keys already computed for this checkout
        (not computed twice; the facts' verify keys write the directory's key record)
    since --store DIR [--set SHA --tier T]        the last recorded release run on this box (one small file)
    units --since SHA [--sha S]
        one comma line: the library units (front included) whose staged closure holds a file changed since SHA
        (cmd_units; every unit when a build input changed). The orchestrator's local compile check builds exactly
        those (tools/ops/capi_split.py header, THE LAPTOP'S PART). Compiles nothing
(`ran` and `last`, a ledger of every check's runs on the box that only grew, and `latest` and `gate`, a table written
from release runs only, went with THE EVIDENCE TABLE, lane w26-evidence 2026-12-12: tools/ops/verdict_table.py
update / last / write / gate.)
    cases --sha S [--since S] [--tier T] --adapters a,b --units U --out-dir DIR
        THE CASE SCOPE of each selected adapter (the affected tier; module note below): DIR/<adapter>.cases, one
        whole file of the cases (src/capi/tests/conformance.d) holding only the records that adapter replays (its
        MOJOLEARN_CASES, which every runner reads), and DIR/scope.tsv (adapter, `all` or `N of M records: why`); main
        and release: every adapter all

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
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import release_targets  # noqa: E402  (THE ONE LIST of GPU targets: FAST_TARGETS, each rented vendor's one fast library)

TIERS = ("affected", "main", "release")
#: THE ONE REPLAY OF THE CONFORMANCE CASES over the built library (2026-12-14, Andrew: the forms test is the adapter
#: test, the Mojo adapter as every other): the C program (src/capi/tests/capi_smoke.c, function_smoke.c). Every
#: language's end-to-end suite, the Mojo adapter's replay included, is deleted: each adapter is tested by its FORMS test
#: over the stub library (FORMS_ADAPTERS, tools/ops/adapter_forms.sh, on the laptop), recorded as the `forms` rows of
#: the evidence table (tools/ops/verdict_table.py forms)
ADAPTERS = ("c",)
#: the languages whose forms test over the stub library is their adapter's test (tools/ops/adapter_forms.sh)
FORMS_ADAPTERS = ("python", "go", "rust", "cpp", "julia", "r", "matlab", "lean", "mojo")
#: an adapter's own files (its tree, its tests, its runner): the C runner's replay inputs, and every language's forms
#: key (tools/ops/verdict_table.py forms_key)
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
                    "matlab_own_names.txt": "matlab", "r_attached_names.txt": "r",
                    # lane w140: the R C glue's generator and its fixed text
                    "r_glue.py": "r", "r_glue.c.in": "r"}
#: what every adapter reads or is generated from (the shared value forms, the ABI, the generator, the case format)
ALL_ADAPTERS = ("tools/ops/gen_adapters.py", "tools/ops/adapter_templates/", "tools/ops/method_bodies.py",
                "src/capi/mojolearn_api.json",
                "src/capi/mojolearn_core.h", "src/capi/mojolearn_functions.h", "src/capi/mojolearn_estimators.h",
                "src/core/schema/", "tools/ops/conformance_cases.py", "tools/ops/adapter_tests_job.sh",
                "tools/ops/adapter_toolchains.sh")
#: (THE LIGHT FORMS TIER's FORMS_ADAPTERS and FORMS_ALL, lane w18-stub, went 2026-12-14 with the box's forms unit, lane
#: w131-tools-off-box: the forms run on the laptop, module note)
#: the case values the core answers: a change here is a change of the core's expectations, replayed by the C runner
CASES = ("src/capi/tests/conformance.d/",)
#: THE CHECK MACHINERY (lane w26-evidence, item 6: a change to any of the old list selected every check, 880 of 880).
#: A file is now selected for what it can affect. RUN_MACHINERY is the toolchain pin: the compiler is in every key, so a
#: change there may reach every check (the keys then decide: a check whose compiler did not move is carried).
#: MACHINERY decides which checks run, how they are grouped, compiled side by side, run, kept or read, or where a
#: program is cached, and is in no check's key (lane w32-tools-audit, 2026-12-12: keys depend on check inputs, compiler
#: and flags only; the build and run scripts were RUN_MACHINERY, in every verdict key, and box job cpc1-0101 compiled and
#: ran all 884 checks for a tooling change): it selects no native check (its own tests, the tool tests that name it,
#: are the laptop's: module note). What a script changes in what a check COMPILES is keyed where it lands (the flags,
#: the member copy, the generated sources by their inputs, native_testsuite_cache.generated_inputs). A check that failed runs again
#: whatever its key (verdict_table.plan), so a machinery fix reruns the red rows.
RUN_MACHINERY = ("pixi.toml", "pixi.lock")
MACHINERY = ("tools/ops/native_testsuite_cache.py", "tools/ops/native_checks_report.py", "tools/ops/check_sources.py",
             "tools/bincache.py", "tools/generated_sources.py", "tools/ops/box_cores_lib.sh", "tools/ops/check_tiers.py",
             "tools/ops/verdict_table.py", "tools/ops/native_testsuite.sh", "tools/ops/native_checks_steps.sh",
             "tools/ops/opened_lib.sh", "tools/ops/fork_map.py",
             "tools/ops/native_testsuite_groups.py", "tools/fixture_packs.py", "tools/ops/cpu_box_checks_job.sh",
             "tools/ops/box_mem_sched.sh",
             # THE UNIT FRONT FOR CHECKS (lane w44-unit-checks): the check tree's staging; what it changes in what a
             # check compiles is keyed where it lands (the tree's bytes in the program keys, the library key in the
             # verdict of a check that reaches a front-replaced module)
             "tools/ops/check_overlay.py",
             # THE UNIT STORE (lane w101-unit-store): where a library's units come from (fetched by key, else built);
             # what it places is judged by the same key guard as a fresh build (check_overlay.py library_keys_problem)
             "tools/ops/unit_store.py", "tools/ops/unit_store_mint.sh")
#: the library's build inputs besides its Mojo sources
LIBRARY_BUILD = ("tools/ops/capi_build.sh", "tools/ops/capi_split.py", "tools/ops/capi_units.json",
                 "tools/ops/host_math.py", "tools/ops/write_build_sources.sh", "pixi.toml", "pixi.lock")
#: audit w14xa (2026-12-14): the text file of a generated header (tools/ops/gen_core_header.py's template; the
#: functions' C blocks are in the library root, a library file) is no library or adapter input: only that generator
#: reads it, and what it changes reaches everything through the header it writes (src/capi/mojolearn_core.h, in
#: ALL_ADAPTERS and a library file; `merge_checks.sh schema` refuses a header that is not its render), so a change of
#: its prose alone rebuilds no library and replays no adapter
HEADER_DATA_ONLY = ("src/capi/mojolearn_core.h.in",)
#: a tool test change of these runs every tool test file
TOOL_TESTS_ALL = ("tools/run_tool_tests.sh", "tools/conftest.py", "pixi.toml", "pixi.lock")
#: the selection's one line for what no tier runs on a rented box (module note; the box job's summary says the same)
TOOLS_OFF_BOX = ("tools and forms: not run on a rented box (AGENTS.md part 5); run on the laptop before the push "
                 "(tools/run_tool_tests.sh, tools/ops/adapter_forms.sh)")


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
        elif p in HEADER_DATA_ONLY:
            continue  # read by its header's generator alone: the header it writes is the change that counts
        elif _under(p, LIBRARY_BUILD) or (p.startswith("src/capi/") and not p.startswith("src/capi/tests/")
                                          and p.endswith((".json", ".h"))):
            out.append(p)
    return out


def select_adapters(changed: list[str], lib: list[str], repo=None) -> dict[str, str]:
    """{adapter: why} (module note: affected). REPO: the checkout whose C runner's fixtures (c_runner_data) select it;
    none: this file's checkout."""
    why: dict[str, str] = {}
    runner_data = c_runner_data(repo if repo is not None else HERE.parent.parent)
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
        if runner_data and _under(p, runner_data):   # (audit w679a: an oracle the C runner opens, C_RUNNER_DATA)
            why.setdefault("c", f"a fixture the C runner reads at run time {p}")
        for a, prefixes in ADAPTER_PATHS.items():
            if _under(p, prefixes):
                why.setdefault(a, f"its own file {p}")
    if lib:
        why.setdefault("c", f"a library change ({lib[0]}{' and %d more' % (len(lib) - 1) if len(lib) > 1 else ''}): "
                            "the core is replayed once, by the C runner")
    # (only the replays run on a box: an adapter's other files are its forms test's, on the laptop)
    return {a: w for a, w in why.items() if a in ADAPTERS}


def select_native(repo: Path, column: str, changed: list[str], lib: list[str]) -> tuple[dict[str, str], list[str], dict]:
    """({check: why selected}, [every check of the column], {check: its unresolved imports}: the tree-hash fallbacks)
    (module note: affected). A changed file reaches a check through its key closure (generated sources by their
    inputs), its named data, the library (a linked check) or RUN_MACHINERY (every check)."""
    import native_checks_report as ncr
    import native_testsuite_cache as ntc
    paths = {n: repo / rel for n, (rel, cols) in ncr.testsuite_paths(repo).items() if cols[ncr.COLUMNS.index(column)]}
    names = sorted(paths)
    sources = ntc.Sources(repo, list(paths.values()))
    hit = [p for p in changed if _under(p, RUN_MACHINERY)]
    files = {(repo / p).resolve(): p for p in changed}
    mojo = [p for p in changed if p.endswith(".mojo")]
    data_changed = [p for p in changed if not p.endswith(".mojo") and _under(p, [r + "/" for r in ntc.DATA_ROOTS])]
    index = ntc.DataIndex(repo, data_changed) if data_changed else None
    # THE UNIT FRONT FOR CHECKS (lane w46-plan): a core check reaching a module through which its program asks the built
    # units (native_testsuite_cache.overlay_targets: the front overlay, the schema hooks, the split runtime) holds the
    # library key in its verdict, so a library change (a unit's source, the front's forms under src/capi/split/, the
    # build steps: none of them in its own closure) moves its key; it is selected as a linked check is, or the affected
    # tier would skip a check whose answer the change reaches
    front = {(repo / "src" / t).resolve() for t in ntc.overlay_targets(repo)} if lib else set()

    def one(n):
        """(check N's unresolved imports, why it is selected or None, the data files it was selected for reading)."""
        closure, unresolved = sources.key_closure(paths[n])
        if hit:
            return unresolved, None, ()
        touched = sorted(files[f] for f in closure if f in files)
        if touched:
            return unresolved, f"imports {touched[0]}" + (
                f" and {len(touched) - 1} more changed" if len(touched) > 1 else ""), ()
        if unresolved and mojo:
            return unresolved, f"an import it cannot resolve ({unresolved[0]}), and a .mojo file changed", ()
        if index is not None:
            refs = index.named(f for f in closure if f.suffix == ".mojo")
            if refs:
                return unresolved, f"reads {sorted(refs)[0]}", tuple(sorted(refs))
        if lib and ntc.is_linked(paths[n]):
            return unresolved, f"a linked check, and the library changed ({lib[0]})", ()
        if lib and closure & front:
            return unresolved, f"it runs part of its answer in the built units, and the library changed ({lib[0]})", ()
        return unresolved, None, ()
    # each check decided on its own, its closure walked once for its fallback and its reason (was walked for the
    # fallbacks, then read again): split over the cores (native_testsuite_cache.fork_map, answers in the names' order;
    # the parsed graph is the workers' by the fork)
    answers = ntc.fork_map(one, names)
    fallback = {n: u for n, (u, _reason, _refs) in zip(names, answers) if u}
    if hit:
        return {n: f"the toolchain pin changed ({hit[0]}): the compiler is in every check's key" for n in names}, names, \
            fallback
    why: dict[str, str] = {}
    named_data: set[str] = set()
    for n, (_u, reason, refs) in zip(names, answers):
        if reason is not None:
            why[n] = reason
            named_data.update(refs)
    stray = [p for p in data_changed if p not in named_data and p.startswith(("src/checks/", "tests/native/"))]
    if stray:
        for n in names:
            why.setdefault(n, f"checks' data {stray[0]} changed and no check names it: every check")
    return why, names, fallback


#: where a check file is looked for besides native_checks_report.TESTSUITE_DIRS (THE ACCOUNTING below)
CHECK_ROOTS = ("src", "tests")


#: the fault arms' drivers (`<driver>\t<patch>` rows): a TestSuite file there without a marker is run by the fault
#: runner, never by a tier (tools/ops/native_fault_runner.py)
FAULT_ROWS = "tools/identity_lanes/native_faults.checks"
_MISPLACED_MARK = re.compile(r"^# native-check:", re.M)
_TEST_FN = re.compile(r"^def test_\w+\(", re.M)
_MAIN_FN = re.compile(r"^def main\(", re.M)


def _import_name(rel: str) -> str:
    """The dotted module a check file is imported as (under src/ or tests/, the two import roots)."""
    parts = Path(rel).with_suffix("").parts
    return ".".join(parts[1:])


def undiscovered(repo: Path) -> list[str]:
    """THE ACCOUNTING OF CHECK FILES (lane w46-plan, 2026-12-13): the check files no tier can plan, each as
    `<repository-relative path> (<why>)`. Two kinds, both in no plan and no evidence row, run by nothing and named by
    nothing until now:
    - MARKED, NOT DISCOVERED: a .mojo file under CHECK_ROOTS carrying `# native-check:` (native_checks_report.
      _SUITE_MARK, its head) outside native_checks_report.TESTSUITE_DIRS (each read flat). Found 2026-12-13 and
      cleared 2026-12-12 (w47-orphans, w48-finish): causal_device_check_main moved into native_tests; the family
      quantiles_fast_check keeps its body as run_checks() with no marker (its entry is native_tests/
      quantiles_fast_check); run_survx_checks and run_rsf_checks deleted (native_tests/survx_check and
      survx_rsf_check run the same suites).
    - DISCOVERED, NOT MARKED: a file of TESTSUITE_DIRS with `def main(` and a `def test_*` function but no marker, that
      no other Mojo file imports (not a helper) and FAULT_ROWS does not name as a driver. Found (the orchestrator named
      the first, 2026-12-13): src/checks/native_tests/meta_cross_check.mojo, meta_rest_check, mf_door7_serving_search,
      mf_rfe7_sources, vdf2_gbdtcat_fold, vdl_gbdt_ctr_importances.
    Every .mojo file of CHECK_ROOTS is read once on a thread pool sized from the cores (independent file reads)."""
    import concurrent.futures
    import native_checks_report as ncr
    import allocation
    found = set(ncr.TESTSUITE_DIRS)
    files = []
    for root in CHECK_ROOTS:
        for top, dirs, names in os.walk(repo / root):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
            files += [os.path.join(top, n) for n in names if n.endswith(".mojo")]

    def read(path: str) -> str:
        try:
            with open(path, errors="replace") as f:
                return f.read()
        except OSError:
            return ""
    workers = max(1, min(len(files) or 1, allocation.cores()[0]))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        texts = dict(zip(files, pool.map(read, files)))
    rows = (repo / FAULT_ROWS).read_text(errors="replace") if (repo / FAULT_ROWS).is_file() else ""
    drivers = {Path(ln.split("\t")[0].strip()).stem for ln in rows.splitlines() if ln.strip() and not ln.startswith("#")}
    out, unmarked = [], []
    for path, text in texts.items():
        rel = os.path.relpath(path, repo)
        marked = bool(ncr._SUITE_MARK.match("".join(text.splitlines(keepends=True)[:3])))
        discovered = os.path.dirname(rel) in found
        if marked and not discovered:
            out.append(f"{rel} (marked, outside the discovered directories)")
        elif discovered and _MAIN_FN.search(text) and _MISPLACED_MARK.search(text) and not marked:
            # (2026-12-17: two seed checks held the mark on line 3 and were fault drivers, so nothing ran them and
            # nothing said so)
            out.append(f"{rel} (its `# native-check:` line is not line 2: the planner does not read it there)")
        elif (discovered and not marked and _MAIN_FN.search(text) and _TEST_FN.search(text)
              and Path(rel).stem not in drivers):
            unmarked.append(rel)
    if unmarked:
        pattern = {r: re.compile(r"\b" + re.escape(_import_name(r)) + r"\b") for r in unmarked}
        imported = {r for r, pat in pattern.items()
                    if any(pat.search(t) for p, t in texts.items() if os.path.relpath(p, repo) != r)}
        out += [f"{r} (TestSuite file, no `# native-check:` marker, imported by nothing, no fault driver)"
                for r in unmarked if r not in imported]
    return sorted(out)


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
    fallback: dict = {}
    # THE ACCOUNTING OF CHECK FILES (undiscovered): a marked check no tier can plan fails the gate tiers by name, and is
    # named in every affected selection; it never passes silently
    lost = undiscovered(repo)
    if lost:
        msg = (f"UNPLANNED: {len(lost)} files carry `# native-check:` outside the discovered directories "
               f"(native_checks_report.TESTSUITE_DIRS), so no tier plans them: {', '.join(lost[:10])}"
               + (f" and {len(lost) - 10} more" if len(lost) > 10 else ""))
        if a.tier in ("main", "release"):
            print(f"check_tiers select: REFUSED: {msg}", file=sys.stderr)
            return 2
        lines.append(msg)
    if a.tier in ("release", "main"):
        # every row is considered; the evidence table (tools/ops/verdict_table.py plan) decides which really run
        lines.append(f"TIER {a.tier} at {a.sha[:10]}: every native check, every adapter, "
                     + ("every verify unit" if a.tier == "release" else "the verify smoke (the per-unit verify is the "
                                                                         "release's)")
                     + " considered (the evidence table carries the rows whose key is unchanged)")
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
    else:
        lib = library_changed(changed)
        native, names, fallback = select_native(repo, a.column, changed, lib)
        adapters = select_adapters(changed, lib, repo)
        lines.append(f"library: {'changed (' + str(len(lib)) + ' files)' if lib else 'unchanged'}")
        # THE TREE-HASH FALLBACKS (item 6): a check with an import the walker cannot resolve is keyed by the whole
        # tree, so any .mojo change reaches it; each is named, never silent (the evidence plan prints the same count)
        lines.append(f"tree-hash fallbacks: {len(fallback)}"
                     + (f" ({'; '.join(f'{n}: {u[0]}' for n, u in sorted(fallback.items())[:5])})" if fallback else ""))
    # THE RELEASE CHECKS (native_checks_report.RELEASE_WORD, 2026-12-15): a check marked `release` runs at the release
    # tier only (two GPUs, model files kept outside the repository, the long byte-LM trajectory); the affected and main
    # tiers leave it out and name it, so it is never silently missing from what a tier reports
    import native_checks_report as ncr
    held = sorted(n for n in ncr.release_only(repo) if n in native) if a.tier != "release" else []
    for n in held:
        del native[n]
    if held:
        lines.append(f"release tier only: {len(held)} checks not run by the {a.tier} tier ({', '.join(held)}); "
                     "`check <sha> release` runs them")
    (out / "native.txt").write_text("".join(n + "\n" for n in sorted(native)))
    (out / "adapters.txt").write_text(",".join(x for x in ADAPTERS if x in adapters) + "\n")
    skipped = [n for n in names if n not in native and n not in held]
    (out / "native-skipped.txt").write_text("".join(n + "\n" for n in skipped))
    lines.append(f"native: {len(native)} of {len(names)} checks selected; {len(skipped)} skipped (no changed file in "
                 "their import closure or run-time data)")
    lines += [f"  SELECT {n}: {w}" for n, w in sorted(native.items())]
    lines.append(f"adapters: {','.join(x for x in ADAPTERS if x in adapters) or 'none'}; skipped: "
                 f"{','.join(x for x in ADAPTERS if x not in adapters) or 'none'} (none of their own files, templates "
                 "or shared inputs changed)")
    lines += [f"  SELECT adapter {x}: {w}" for x, w in sorted(adapters.items())]
    lines.append(TOOLS_OFF_BOX)
    (out / "selection.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def cmd_tools(a) -> int:
    """THE TOOL TESTS of a change alone (.github/workflows/tool-tests.yml; lane w13-ci, 2026-12-12): select_tools over
    the files changed since --since (the one tool test selector; no tier runs tool tests on a rented box, module note;
    no native import graph parsed); --all, or no --since, every tool test file. One file a line in --out (empty when none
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

#: the cases' index: it lists every part's sha256, so it is among the changed files whenever a part is (tools/ops/
#: conformance_cases.py ONE PART A UNIT; its `read_cases_text` reads the parts)
CASES_FILE = CASES[0] + "case_index.cases"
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


def case_index(text: str, classes: dict, functions: dict,
               opt_in: list | None = None) -> list[tuple[str, str, frozenset, frozenset | None]]:
    """[(line, kind, names, units)] for every record of the case file text: names, the known estimators and function
    paths the record names anywhere in its value; units, their library units, and each OPT-IN unit whose parameter the
    record gives its value (OPT_IN: tools/ops/opt_in_units.py `entries`, default the checkout's unit map: no reach
    leads from the units of its names to that unit, unit_reach, so the record says so itself); None when it names
    nothing known or a name of no unit (kept wherever any unit changed). F and V records carry no names (they are kept
    whole)."""
    import conformance_cases as cc
    import opt_in_units
    if opt_in is None:
        import capi_split
        opt_in = opt_in_units.entries(capi_split.load_map())
    out = []
    for line in text.split("\n"):
        if not line or line.startswith("#"):
            continue
        toks = line.split("\t")
        kind = toks[0]
        if kind in ("F", "V"):
            out.append((line, kind, frozenset(), None))
            continue
        record, _ = cc._value(toks, 1)
        names = frozenset(s for s in _strings(record, set()) if s in classes or s in functions)
        units: set | None = set()
        for n in names:
            unit = classes[n] if n in classes else functions[n]
            if unit is None:
                units = None
                break
            units.add(unit)
        if units:  # (a record of no known unit stays None, kept wherever any unit changed)
            units |= {u for u, _seam, param, value in opt_in if opt_in_units.asks(record, param, value)}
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


#: AUDIT w679a (2026-12-23): THE UNITS WHOSE CASES RUN OTHER UNITS' CODE BY A VALUE. A case is attributed to the units of
#: every estimator and function it NAMES (case_index), but a meta-estimator, a search, a cross-validation, a conformal
#: wrapper (meta: Ensemble, Split, Conformal, CrossVendor), a recipe run (recipe) or a single-cell run
#: (formats: adapters.single_cell.run reaching prepsel, decomposition, cluster) also runs estimators it does not name
#: (a default base estimator, a recipe's steps), through the member-reference door, which no import edge shows. Their
#: records are kept whenever any library changed (an extra replay only runs; a miss would leave a changed path unreplayed)
WRAPPING_UNITS = frozenset({"meta", "recipe", "formats"})
#: AUDIT w679a: data the C runner reads at run time outside its own directory (src/capi/tests/): the oracle fixtures its
#: hand-written parts and its case records open (src/checks/oracle_fixtures/tokenizer_lm1/ranks.tsv, blocks/*.oracle,
#: survival/*.oracle, cnn/, ...). They were in no key of the `adapter c` row (tools/ops/verdict_table.py adapter_reads),
#: so an edited oracle kept the row carried at its old verdict. Read from the runner's own text (c_runner_data: every
#: fixture directory its C sources and the case file name), so a part that opens a new directory is followed without a
#: list kept by hand. Not C_RUNNER (every verify row's runner): only the replay reads them.
_C_RUNNER_FIXTURE = re.compile(r"(?:src/)?checks/oracle_fixtures/([A-Za-z0-9_]+)")
_C_RUNNER_DATA_CACHE: dict = {}


def c_runner_data(repo) -> tuple[str, ...]:
    """The fixture directories the C runner reads (C_RUNNER_DATA above), as path prefixes: each `checks/oracle_fixtures/
    <dir>` that src/capi/tests/*.c, *.h or the conformance cases name, in REPO's checkout (read once per process)."""
    import conformance_cases as cc
    root = Path(repo).resolve() / "src" / "capi" / "tests"
    if root in _C_RUNNER_DATA_CACHE:
        return _C_RUNNER_DATA_CACHE[root]
    dirs: set = set()
    for path in sorted(root.glob("*.c")) + sorted(root.glob("*.h")) if root.is_dir() else []:
        try:
            dirs |= set(_C_RUNNER_FIXTURE.findall(path.read_text(errors="replace")))
        except OSError:
            continue
    cases = Path(repo).resolve() / CASES_FILE
    if cases.is_file():
        dirs |= set(_C_RUNNER_FIXTURE.findall(cc.read_cases_text(cases)))
    out = tuple(f"src/checks/oracle_fixtures/{d}/" for d in sorted(dirs))
    _C_RUNNER_DATA_CACHE[root] = out
    return out


def c_keep(units: str, changed_lines: set):
    """The C runner's records (module note): those of the rebuilt UNITS (a comma list; `none` none), every record
    naming no unit when any unit was rebuilt, every record of a WRAPPING_UNITS unit when any unit was rebuilt, and every
    record whose text changed. None: the whole file (`all`)."""
    if units == "all":
        return None
    rebuilt = {u for u in units.split(",") if u and u != "none"}

    def keep(kind, names, u, line):
        return kind in ALWAYS_C or line in changed_lines or (bool(rebuilt) and (
            u is None or bool(u & rebuilt) or bool(u & WRAPPING_UNITS)))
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
    if a.tier in ("release", "main") or not a.since:
        rows = [f"{x}\tall" for x in adapters]
        (out / "scope.tsv").write_text("".join(r + "\n" for r in rows))
        print(f"check_tiers cases: {a.tier}{'' if a.since else ' (no <since>)'}: every adapter replays every case")
        return 0
    changed = changed_files(repo, a.since, a.sha)
    import conformance_cases as cc

    def at(ref):
        """What reads a file of commit REF: its bytes, None when that commit has none of the name."""
        def show(rel):
            out = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{rel}"], capture_output=True)
            return out.stdout if out.returncode == 0 else None
        return show
    text = cc.read_cases_text(repo / CASES_FILE)
    classes, functions = unit_maps()
    index = case_index(text, classes, functions)
    # AUDIT w679a (2026-12-23): ONE REFERENCE FOR THE C RUNNER'S SCOPE. Its units (--units, lib's changed-units.txt) are
    # decided against the library of the evidence's last whole replay (evidence_scope), but its own files and its
    # changed records were read against <since> only, another commit: a runner or case edit between the evidence's
    # replay and <since> was replayed by nobody. With --reference (the table's library-bytes.json) the changes since
    # that replay's commit join <since>'s; that commit not in this checkout's history: the whole file
    c_refs = [a.since]
    ref_doc = None
    if getattr(a, "reference", ""):
        import verdict_table as VT
        ref_doc = VT.read_library_bytes(a.reference)
    ran = (ref_doc or {}).get("ran_sha", "")
    c_changed: list[str] | None = changed
    if ran and ran != a.since:
        try:
            c_changed = sorted(set(changed) | set(changed_files(repo, ran, a.sha)))
            c_refs.append(ran)
        except (subprocess.CalledProcessError, OSError):
            c_changed = None
    for x in adapters:
        if x == "c":
            # its runner's own code, or what every runner reads (the case file and the case sources beside it are
            # values, scoped below)
            if c_changed is None:
                keep, why = None, f"the evidence's replay commit {ran[:10]} is not in this checkout's history"
            elif any(p == "tools/ops/capi_smoke.sh" or (p.startswith("src/capi/tests/") and p.endswith((".c", ".h")))
                     or (_under(p, ALL_ADAPTERS) and Path(p).name not in TEMPLATE_ADAPTER) for p in c_changed):
                keep, why = None, "its own files or a shared adapter input changed"
            else:
                moved: set = set()
                if CASES_FILE in c_changed:
                    for ref in c_refs:
                        # (a commit before the split is read from its one file: the same records, so the split itself
                        # changes none; no case file at all: every record changed)
                        old = cc.cases_text_at(at(ref)) or ""
                        moved |= set(text.split("\n")) - set(old.split("\n")) - {""}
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

def unit_facts(repo: Path, target: str, mode: str) -> dict[str, dict]:
    """{unit: capi_split.verify_keys's row} (its "key" and the units its table's classes reach, "reaches")."""
    import capi_split
    return capi_split.verify_keys(capi_split.load_map(), target, mode)


def unit_keys(repo: Path, target: str, mode: str) -> dict[str, str]:
    """{unit: its reuse key} (tools/ops/capi_split.py verify_keys: the unit's closure, the front's, its tables and
    references, the flags, the toolchain; the one keying of a unit)."""
    return {u: v["key"] for u, v in unit_facts(repo, target, mode).items()}


# THE SEAM REACH (lane w80-verify-stack-keys, 2026-12-14; follow-up of audit w60a-verify-units). A unit's code calls
# another unit's code through a SEAM: the front's split form of a seam module (tools/ops/capi_units.json
# front.overlay, staged over the original for EVERY library) calls `split_unit_seam(SPLIT_UNIT_<NAME>, ...)`, so the
# caller's staged closure holds the split form and never the callee's source. capi_split.verify_keys keys a unit by
# its own closure, the front's, and the units its verify table's CLASSES reach; a STACK UNIT (linalg, nnrt, nnseq,
# nnkern, nntrain, prep, nbr: no member family, no rows, so no class and no lane of its own) is reached by no class. So
# an edit inside a stack unit (a GEMM of x_decomp, the neural runtime) moved only that unit's key: every caller's verify
# row was carried at its old key (main), and the affected tier's verify scope was the stack unit alone, which holds no lane (zero lanes,
# recorded failed). The planning tools now take each unit's REACH: the units whose code its lanes can run, read from
# the staged closures, and a verify row's key holds the keys of its reach (verdict_table.compute_keys) and the
# affected scope adds every unit that reaches a rebuilt one (changed_scope). capi_split's keys are not changed (their
# bytes are in every unit key: _common80.md).
#: a split form's call into a unit (core/split_unit_names.mojo `SPLIT_UNIT_<NAME>`, capi_split.gen_names)
_SPLIT_UNIT_WORD = re.compile(r"\bSPLIT_UNIT_([A-Z0-9_]+)\b")
#: AUDIT w80a-tools (2026-12-14): a split form's call into the unit of a NAMED family (core/split_unit.mojo
#: `split_unit_of_family(MEMBER_FAMILY_<NAME>)`: src/capi/split/front/core/seam_door_family.mojo:26 calls the neighbors'
#: unit, seam_split.mojo:22 the split family's, seam_seq_steps.mojo:17, seam_capi_results.mojo:20, seam_admit.mojo:165).
#: The lane read only SPLIT_UNIT_<NAME>, so these edges were missed: a caller of such a split form kept its verify row
#: when the family's unit changed. A family given by a variable (`split_unit_of_family(family)`) is the member's own
#: class, which the class reach covers.
_SPLIT_FAMILY_CALL = re.compile(r"\bsplit_unit_of_family\(\s*MEMBER_FAMILY_([A-Z0-9_]+)\s*\)")


def classless_units(m: dict) -> set[str]:
    """The units that hold no member family (no class): the STACK units (no family and no rows: linalg, nnrt, nnseq,
    nnkern, nntrain, prep, its eight host-stage units stagebase .. stagelast and stagefunctions, its twelve
    stage-kernel units launchbase .. launchcensored, launchfunctions, launchcensoredmaps and launchcensoredlast, nbr, specialmore, speciallast, kalman,
    kalmanwide, kalmanfit, operandsnn, lmunpack, and lane w1434's linprog) and the function-only units (metricsfn, statfn, statfit,
    the tail table's and the summaries' three each, laws, filters, special, optimize, optsearch, integrate, recipe, evidence,
    operands, doubles). The front never calls
    one of them to serve a class, so any lane may run its code. (Audit w80a-tools: replaces the lane's `stack_units`, which only the front's rule read.)"""
    return {u["unit"] for u in m.get("units", []) if not u.get("families")}


def seam_callees(m: dict, read=None, families: dict | None = None) -> dict[str, set[str]]:
    """{staged path of each front split form (front.overlay's key): the units it calls by name or by a named family}.
    READ(source path under src/) gives a split form's text (default: the checkout's file; a file that cannot be read
    calls nothing). FAMILIES: {family name: number} (default: core/member_families.mojo, capi_split.family_names)."""
    import capi_split
    if read is None:
        def read(rel):
            try:
                return (capi_split.SRC / rel).read_text(errors="replace")
            except OSError:
                return ""
    if families is None:
        try:
            families = {name: n for n, name in capi_split.family_names().items()}
        except OSError:
            families = {}
    by_word = {u["unit"].upper(): u["unit"] for u in m.get("units", [])}
    unit_of_family = {int(f): u["unit"] for u in m.get("units", []) for f in u.get("families") or []}
    out = {}
    for target, source in ((m.get("front") or {}).get("overlay") or {}).items():
        text = read(source)
        called = {by_word[w] for w in _SPLIT_UNIT_WORD.findall(text) if w in by_word}
        called |= {unit_of_family[families[f]] for f in _SPLIT_FAMILY_CALL.findall(text)
                   if f in families and families[f] in unit_of_family}
        if called:
            out[target] = called
    return out


def unit_reach(m: dict, units, closures: dict | None, class_reach: dict | None = None,
               callees: dict | None = None) -> dict[str, list[str]]:
    """{unit: the other units its verify lanes can run (sorted)}. DIRECT reach of a library: the units the split forms
    in its staged closure call (`closures`: {"front" and each unit: its files}, core_reach.key_walk). A unit reaches
    its direct units, its table's class reach (`class_reach`, capi_split.verify_keys "reaches"), and every CLASSLESS
    unit the front reaches (classless_units: the front runs every lane, core/verify_run.mojo, and calls such a unit for
    no class, so which lanes pass through it is not known: all may); then, transitively, the direct units of each unit
    reached (their code runs inside the lane). A unit missing from `closures` (its root not written), or every unit
    when `closures` is None (the staging failed), reaches every unit: a miss would carry a stale verdict, an extra
    only runs it.
    AUDIT w80a-tools (2026-12-14): the lane took the front's STACK units only. A function-only unit is classless too:
    the front's member door scores every estimator through metricsfn (src/core/member_host_door.mojo:4010
    `seam_score_accuracy`, :4072 `seam_score_r2_weighted`; capi/split/front/core/seam_metrics.mojo calls SPLIT_UNIT_METRICSFN),
    and the verify lanes call `score` (their packed rows, python_capi/mojolearn_capi/models/verify_table_linear.rows since
    lane w591), so a metricsfn edit kept every score
    lane's row. And a unit with no closure took the stack units only, though its seams may call any unit. The front's
    calls into a unit WITH a family are the class dispatch of the lane's own or nested classes (the class reach).
    AN OPT-IN UNIT'S SEAM IS NO EDGE (tools/ops/opt_in_units.py, the unit map's "opt_in"): only a state built with the
    stated parameter value enters it (the reduced-format model tables of unit operandsnn, called by nnmodels), and the lanes and cases
    that give that value belong to the opt-in unit themselves (gen_verify_table.py verify_units, case_index). So its
    edit re-runs its own lanes and no other unit's. Its own lanes enter it through a library that holds the seam, so
    the opt-in unit reaches every such library, beside the units of the classes its lanes name. A library with no
    closure still reaches every unit, the opt-in ones included."""
    every = {u["unit"] for u in m.get("units", [])} | set(units)
    classless = classless_units(m)
    callees = seam_callees(m) if callees is None else callees
    class_reach = class_reach or {}
    import opt_in_units
    opt_in = opt_in_units.edges(m)

    def direct(lib: str) -> set[str]:
        if closures is None or lib not in closures:
            return every - {lib}
        return {v for p in closures[lib] for v in callees.get(p, ()) if (p, v) not in opt_in} - {lib}
    edges = {lib: direct(lib) for lib in set(units) | {"front"}}
    front_generic = edges["front"] & classless
    # {opt-in unit: the libraries its lanes enter it through} (the front's code is in every row's key already)
    through: dict[str, set[str]] = {}
    for seam, unit in opt_in:
        through.setdefault(unit, set()).update(
            lib for lib, files in (closures or {}).items() if lib != "front" and seam in files)
    out = {}
    for u in units:
        seen, todo = set(), sorted(edges[u] | set(class_reach.get(u) or ()) | front_generic | through.get(u, set()))
        while todo:
            v = todo.pop()
            if v == u or v in seen:
                continue
            seen.add(v)
            todo.extend(sorted(edges[v] if v in edges else direct(v)))
        out[u] = sorted(seen)
    return out


def library_facts(m: dict, target: str, mode: str, workers: int | None = None, seams_out: dict | None = None
                  ) -> tuple[dict, dict]:
    """({"front" and every built unit: its library build key}, {library: the files its staged closure reads}) from ONE
    staging: core_reach.library_build_keys's keys (the same inputs), and the closures the seam reach reads. SEAMS_OUT,
    when given, receives every unit's seam with the front from the same walk (write_lib_facts)."""
    import tempfile
    import capi_split
    import core_reach
    workers = workers or capi_split.fanout.cores_allowed()
    flags = capi_split.target_flags(target, mode)
    tree = Path(tempfile.mkdtemp(prefix="check_tiers_facts_")).resolve()
    try:
        roots = capi_split.stage(m, tree)
        # one walk (core_reach.tree_facts): the closures are the ones the keys were made of (was: walked a second time)
        keys, closures, seams = core_reach.tree_facts(tree, roots, core_reach.build_common(target, mode, flags), workers,
                                                      skip=capi_split.identical_key_skip(tree, mode, flags),
                                                      raw=bool(core_reach.raw_flags(flags)))
        if seams_out is not None:
            seams_out.update(seams)
        return {n: v["key"] for n, v in keys.items()}, closures
    finally:
        shutil.rmtree(tree, ignore_errors=True)


# ONE STAGING OF THE LIBRARY PER JOB (2026-12-15; the open doubt of the 2026-12-15 keys-once change). A CPU box job
# staged and walked the library's closure in `verdict_table.py keys` (library_facts: the evidence keys and THE SEAM
# REACH), then again in `lib` (the build-written sources run again, then unit_store.checkout_keys): 194 s of box job
# cpc1c-0004's library step and 220 s of cpc1c-0003's (logs/lib-cpu.log: the step's wall less "ready ... after N s")
# before any compile, on the job's longest path. The keys step now writes what `lib` needs (LIB_FACTS: the library
# build keys and the seams of the same walk, with the key environment they were made under) and `lib --lib-facts`
# reads it. Valid because both read one checkout in one job after one run of the build-written sources
# (tools/ops/cpu_box_checks_job.sh), and the file is used only when its target, mode, every KEY_ENV value, the C
# compiler and THE TREE (tree_identity: the checkout, its commit and the bytes of every build-written source) are this
# process's; anything else (no file, another environment or tree, unreadable) stages and walks as before.
# THE TREE (audit of this change, 2026-12-15): the keys step runs tools/ops/write_build_sources.sh with the job's
# python3 and `lib` used to run it again under `pixi run`. Read: every build-written file is a function of tracked
# inputs whatever the interpreter (the Unicode tables are written only by a Python whose unicodedata is the pinned
# version, else by `pixi exec` of the pinned CPython, and tools/generated_sources.py verifies their pinned sha256; the
# catalog and framework tables are renderings of tracked JSON), so the two cannot differ. The digest makes that a
# check instead of a reading: a library is built from the bytes the evidence keys were made of, or it stages again.
LIB_FACTS = "mojolearn.library-facts.v2"


def key_environment() -> dict[str, str]:
    """{KEY_ENV name: the value every library build key reads, and "cc": the C compiler's identity the build key
    reads (capi_split._cc_identity)} in this process (capi_split.key_env_value)."""
    import capi_split
    out = {n: capi_split.key_env_value(n) for n in capi_split.KEY_ENV}
    out["cc"] = capi_split._cc_identity()
    return out


def tree_identity(repo) -> dict:
    """THE TREE a LIB_FACTS file was made of (above): the checkout's path, its commit (`git rev-parse HEAD`, "" when git
    cannot say) and {build-written source (native_testsuite_cache.generated_inputs): its sha256, "-" when absent}. A
    few small files and one git call; Popen, so a caller's stand-in for subprocess.run (the tool tests) is not asked."""
    import hashlib
    import native_testsuite_cache as ntc
    root = Path(repo).resolve()
    try:
        with subprocess.Popen(["git", "-C", str(root), "rev-parse", "HEAD"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True) as proc:
            out = proc.communicate()[0]
        head = out.strip() if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        head = ""
    generated = {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() if (root / rel).is_file() else "-"
                 for rel in sorted(ntc.generated_inputs())}
    return {"repo": str(root), "commit": head, "generated": generated}


def write_lib_facts(path, target: str, mode: str, build: dict, seams: dict, repo, verify: dict | None = None) -> None:
    """THE LIBRARY FACTS of the keys step (above). VERIFY (lane w679): capi_split.verify_keys's rows of the same tree and
    key environment (the keys step computes them for the evidence keys), so `lib` writes the directory's key record
    from them (unit_store.write_unit_keys units=) instead of staging and walking a second time."""
    doc = {"schema": LIB_FACTS, "target": target, "mode": mode, "env": key_environment(), "tree": tree_identity(repo),
           "build": build, "seams": seams}
    if verify:
        doc["verify"] = verify
    Path(path).write_text(json.dumps(doc, sort_keys=True, indent=1))


def read_lib_verify(path) -> dict | None:
    """The verify keys' rows a LIB_FACTS file carries (write_lib_facts VERIFY), None when it has none or cannot be read.
    Only read after read_lib_facts accepted the same file for this tree, column and key environment."""
    try:
        doc = json.loads(Path(path).read_text()) if path else None
    except (OSError, ValueError):
        return None
    verify = doc.get("verify") if isinstance(doc, dict) else None
    if not isinstance(verify, dict) or not verify or not all(isinstance(v, dict) and v.get("key") for v in verify.values()):
        return None
    return verify


def read_lib_facts(path, target: str, mode: str, repo) -> tuple[dict, dict] | None:
    """(build keys, seams) of a LIB_FACTS file made for TARGET and MODE under this process's key environment, of THIS
    tree (tree_identity of REPO: same checkout, same known commit, same build-written bytes), else None (then the caller
    stages and walks)."""
    try:
        doc = json.loads(Path(path).read_text()) if path else None
    except (OSError, ValueError):
        return None
    try:
        if not isinstance(doc, dict) or doc.get("schema") != LIB_FACTS or (doc.get("target"), doc.get("mode")) != (
                target, mode) or doc.get("env") != key_environment():
            return None
        tree = doc.get("tree")
        if not isinstance(tree, dict) or not tree.get("commit") or tree != tree_identity(repo):
            return None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    build, seams = doc.get("build"), doc.get("seams")
    if not isinstance(build, dict) or not build or not isinstance(seams, dict):
        return None
    return dict(build), dict(seams)


def read_reach(path) -> dict | None:
    """The reach `verdict_table.py keys --unit-reach-out` wrote ({unit: [units]}); None when absent or unreadable."""
    try:
        doc = json.loads(Path(path).read_text()) if path else None
    except (OSError, ValueError):
        return None
    return {u: list(v) for u, v in doc.items()} if isinstance(doc, dict) else None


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


# THE REBUILD IS DECIDED BY THE LIBRARY BUILD KEY (lane w53-core-reach, 2026-12-13; Andrew: why does a narrow core edit
# rebuild all 26 units?). Measured cause: `lib` compared capi_split.verify_keys, the VERIFY's reuse key, and every unit's
# verify key holds the FRONT's whole closure (the front runs every lane, so the verify's verdict needs it), less only the
# verify index. Any edit of a file the C root reaches (nearly all of src/core) therefore moved all 26 keys and plan_units
# answered "all", although a unit's compile reads only its own closure. tools/ops/core_reach.py library_build_keys keys
# each library by what decides ITS bytes: its own staged closure, a unit's seam with the front (the digest capi_split
# build --units checks a kept unit against), the flags, environment, C compiler, toolchain pin and the byte-changing build
# steps. The verify keys stay as they were: the record's "units" (what check_overlay.library_keys_problem compares) and
# the verdicts and verify rows that hold them do not change.
def plan_build(now: dict[str, str], before: dict[str, str]) -> str:
    """The libraries to rebuild by their build keys ({"front" and each unit: key}): "all" (no record, or every library
    moved), "none", or a comma list ("front" first when the front moved; a unit only when its own key moved)."""
    if not before:
        return "all"
    moved = sorted(u for u in now if before.get(u) != now[u])
    if not moved:
        return "none"
    if len(moved) == len(now):
        return "all"
    return ",".join((["front"] if "front" in moved else []) + [u for u in moved if u != "front"])


def with_missing(plan: str, missing: list[str], names: list[str]) -> str:
    """`plan` (plan_build / plan_units) with every library of `missing` (its file not in the store) added: "all" when
    that is every library of `names`, else the comma list ("front" first)."""
    if plan == "all" or not missing:
        return plan
    got = (set() if plan == "none" else set(plan.split(","))) | set(missing)
    if got >= set(names):
        return "all"
    return ",".join((["front"] if "front" in got else []) + sorted(got - {"front"}))


def record_of(doc: dict, units_keep: set, build_keep: set) -> dict:
    """The store's record `doc` (build-keys.json: target, mode, "units" the verify keys, "build" the library build
    keys) naming only what it may still name (cmd_lib, A RED BUILD KEEPS WHAT BUILT): the verify keys of `units_keep`
    and, when `build_keep` is not empty, the build keys of `build_keep` (no "build" otherwise: the next plan is then
    the verify keys', plan_units, which rebuilds every unit the record does not name)."""
    out = {"target": doc["target"], "mode": doc["mode"],
           "units": {u: k for u, k in (doc.get("units") or {}).items() if u in units_keep}}
    if "build" in doc and build_keep:
        out["build"] = {n: k for n, k in doc["build"].items() if n in build_keep}
    return out


def changed_scope(plan: str, reach: dict | None = None) -> str:
    """What changed-units.txt says for a build `plan` (the verify lanes and C runner records that follow it,
    cpu_box_checks_job.sh VERIFY_UNITS and `cases --units`): "all" when the front was rebuilt (every lane runs through
    the front, as when the front's move re-keyed every unit), else the rebuilt units AND every unit whose REACH
    (unit_reach: {unit: units}) holds one of them (THE SEAM REACH: a rebuilt stack unit holds no lane; its callers'
    lanes are the ones that run its code), "all" when that is every unit of `reach`."""
    if "front" in plan.split(","):
        return "all"
    if plan in ("all", "none") or not reach:
        return plan
    rebuilt = {u for u in plan.split(",") if u}
    scope = rebuilt | {u for u, r in reach.items() if rebuilt & set(r)}
    return "all" if set(reach) <= scope else ",".join(sorted(scope))


# CHANGED AGAINST THE EVIDENCE, NOT AGAINST THE BOX (lane w679, 2026-12-23). Round 6 (box-r6-4d2f5ce6fa, a new box):
# every library was FETCHED from R2 and the step said "rebuilt: all; scope ... all": `plan` (plan_build / plan_units
# against the box store's own record, build-keys.json) is what the box must PLACE, and on a new box with an empty store
# that is everything, so every case of the C runner was in scope. The other direction was wrong too: a box whose store
# already held this tree's keys (built by a job that never reached its adapters) planned "none", and the scope of a
# scoped replay was then empty although no replay had ever run on those bytes. The scope of the C records that follow a
# library is therefore decided against THE EVIDENCE'S BYTES: the record of the built library the C runner last replayed
# EVERY case over and passed (tools/ops/verdict_table.py LIBRARY BYTES: <table>/library-bytes.json, written by
# `update` with that row, carried into docs/tests/latest/ so a new box seeds it). A library whose code digest
# (tools/ops/built_bytes.py) equals the evidence's is the code the evidence ran on; any other is changed. The front
# changed, or a helper library (the owned host math, the selector: every case loads them): every case. No evidence
# record, or a digest missing on either side: every case (nothing is known to be unchanged).
# AUDIT w679a (2026-12-23): THE RUNTIME THE LIBRARIES LOAD. The built bytes are the units' and the helpers' own; the Mojo
# runtime libraries every unit loads at run time (MOJOLEARN_RUNTIME_LIB_DIR, the pixi environment's lib/) are in no
# library's bytes, so a pixi update that moved the runtime under unchanged unit code read "none" and the scoped replay
# kept no case. `pins` is (this checkout's toolchain pin, the evidence's: verdict_table.toolchain_pin, recorded in
# library-bytes.json): another pin, or none recorded, is every case. And an unknown reach (no seam reach) with a changed
# library is every case: the callers whose lanes run the changed code are not known.
def evidence_scope(now: dict | None, evidence: dict | None, reach: dict | None,
                   pins: tuple | None = None) -> tuple[str, str]:
    """(changed-units.txt's scope, why) of the library just placed (`now`, built_bytes.directory_record) against the
    record of the library the evidence ran on (`evidence`, the same form; CHANGED AGAINST THE EVIDENCE above), widened
    by THE SEAM REACH (changed_scope). PINS: (the toolchain pin now, the evidence's), compared when given (THE RUNTIME
    THE LIBRARIES LOAD above; tools/ops/check_tiers.py lib always gives it)."""
    import built_bytes
    if not now or not evidence:
        return "all", "no record of the library the C runner's evidence last ran on: every case"
    if pins is not None and (not pins[1] or pins[0] != pins[1]):
        return "all", "the toolchain pin (the runtime the libraries load) is not the evidence's: every case"
    have, then = now.get("libraries") or {}, evidence.get("libraries") or {}
    if (now.get("target"), now.get("mode"), now.get("front")) != (evidence.get("target"), evidence.get("mode"),
                                                                   evidence.get("front")):
        return "all", "the evidence's library is of another column: every case"
    if not built_bytes.same(have.get("front"), then.get("front")):
        return "all", "the front's code is not the code the evidence ran on: every case"
    helpers_now, helpers_then = now.get("helpers") or {}, evidence.get("helpers") or {}
    if helpers_now != helpers_then or any(not h or h == built_bytes.NO_DIGEST for h in helpers_now.values()):
        return "all", "a helper library (owned host math, selector) is not the evidence's: every case"
    changed = sorted(n for n in set(have) | set(then) if n != "front" and not built_bytes.same(have.get(n), then.get(n)))
    if not changed:
        return "none", "every library's code is the code the evidence ran on"
    if not reach:
        return "all", "code changed against the evidence's library (%s) and the seam reach is not known: every case" % (
            ",".join(changed))
    scope = changed_scope(",".join(changed), reach)
    return scope, "code changed against the evidence's library: %s" % ",".join(changed)


def library_need_kb(store: Path, plan: str, now: dict[str, str], target: str = "host",
                    mode: str = "identical") -> dict[str, int]:
    """{library unit: the kB its compile reserves} of a build of `plan` ("all": the front and every unit of `now`; else
    the comma list), by the table the build itself plans from (tools/ops/compile_sched.py THE CARRIED MEASUREMENT AND
    THE UNIT'S SHAPE: the box's compile history, restored to a new box, at the units' present shapes; a unit it holds
    no measurement of at the median of the measured ones). With no history of the column, the store's own peaks.tsv,
    read the same way; with neither, UNMEASURED_PEAK_GIB each.

    THE CLAIM ON A NEW BOX (lane w873, 2026-12-25). Before, only the store's peaks.tsv was read, and a new box's store
    is empty: every one of round r41's 61 libraries was claimed at the fallback, 12 GiB, 732 GiB in all against a
    budget of 202.7. While a claim stands the check compiles are admitted in the room it leaves
    (native_testsuite_groups.py LibraryFirst), so there was none and they ran one at a time until the library was
    done, 38 minutes; the library's compiles measure about 130 GiB together, at most 32 of them at once."""
    import capi_split
    import compile_sched
    names = ["front", *sorted(now)] if plan == "all" else [u for u in plan.split(",") if u]
    rows = [r for path in compile_sched.history_files(store) for r in compile_sched.read_history(path)]
    stale: dict = {}
    got = compile_sched.match(rows, target, mode, compile_sched.toolchain(),
                              compile_sched.read_shapes(os.environ.get(compile_sched.SHAPES_ENV, "")), stale)
    table = store / "peaks.tsv"
    if got or stale:
        need = compile_sched.carried_peaks(names, got, stale, compile_sched.failed_peaks(table))
        return {n: int(need[n][0] * 1048576) for n in names}
    peaks = capi_split.read_peaks(str(table)) if table.is_file() else {}
    default = statistics.median(peaks.values()) if peaks else compile_sched.UNMEASURED_PEAK_GIB
    return {n: int((peaks.get(n) or default) * 1048576) for n in names}


def run_claiming(cmd: list[str], repo: Path, env: dict[str, str], need_kb: dict[str, int]) -> int:
    """Run the library's build, its output passed through line by line, holding THE LIBRARY'S CLAIM on the box while it
    runs (tools/ops/native_testsuite_groups.py module note LIBRARY FIRST: the check compiles leave the memory of the units
    not yet compiled, `need_kb`, beyond the library's own ledger entry), when this build is a box job's unit
    (SCHED_LEDGER_ENTRY); the claim falls as each unit's line passes and is removed at the end."""
    import native_testsuite_groups as ntg
    entry = env.get("SCHED_LEDGER_ENTRY", "")
    claim = ntg.LibraryClaim(entry, need_kb) if entry and Path(entry).parent.is_dir() else None
    try:
        proc = subprocess.Popen(cmd, cwd=repo, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace")
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if claim is not None:
                claim.line(line)
        return proc.wait()
    finally:
        if claim is not None:
            claim.close()


#: The Mojo compiler writes the absolute directory of ITS environment's runtime libraries into each library it builds
#: (DT_RUNPATH `<worktree>/.pixi/envs/default/lib`). The box's store keeps units across jobs and each job has its own
#: worktree, deleted when the job ends: a unit carried from the store names a directory that no longer exists. Box job
#: cpc1-0007 (2026-12-14, fb3812923c) was the first to carry the front (`libmojolearn_core.so`): the C, C++, Go and R
#: adapters could not link or load ("libKGENCompilerRTShared.so ... not found"; glibc ignores the loading program's
#: DT_RPATH for a library that has a DT_RUNPATH: tools/ops/host_math.py `_ensure_origin_elf`). The job's COPY of the
#: store is repointed at this checkout's runtime directory; the store's bytes are not changed (their keys stand).
#: IN PLACE FIRST (lane w506, 2026-12-18; `repoint_in_place`). LIEF does not patch the path: `binary.write` writes the
#: whole file again in its own layout. So a library shipped by the job that COMPILED it (never rewritten) and the same
#: stored library shipped by a later job that FETCHED it (rewritten by LIEF) were different bytes: measured on the
#: 0.9.1 release builds of 52e3809cde and a0bed0ba0e, 17 libraries of unchanged store keys shipped other bytes (the
#: cluster unit of sm_80 fast: same size, same recorded code digest, 2.8 million bytes moved), and every content key
#: over the shipped bytes moved with no source change. A job's worktree is `<home>/wt/<job tag>` and every job tag has
#: the same length, so the new runtime directory is as long as the old one: its characters are written over the old
#: ones in the dynamic string table and NOTHING ELSE in the file changes. A fetched library is then the compiled bytes
#: but for the characters of that one path, and the wheel pack overwrites exactly that string with `$ORIGIN`
#: (tools/ops/capi_wheel.py relocate: strip, then patchelf, which writes a shorter path over the old one in place): the
#: SAME shipped bytes whether a library was compiled in the job or fetched, by construction. Only a path of another
#: length (a pod whose home differs from the builder's) still goes through LIEF, and that is said loudly.
_REPOINT = r"""
import sys, lief
new, path = sys.argv[1], sys.argv[2]
SUFFIX = "/.pixi/envs/default/lib"
binary = lief.parse(path)
changed = 0
if binary is not None and isinstance(binary, lief.ELF.Binary):
    tags = lief.ELF.DynamicEntry.TAG
    for tag in (tags.RUNPATH, tags.RPATH):
        if binary.has(tag):
            entry = binary.get(tag)
            paths = list(entry.paths)
            want = [new if p.endswith(SUFFIX) and p != new else p for p in paths]
            if want != paths:
                entry.paths = want
                changed = 1
    if changed:
        binary.write(path)
print(changed)
"""
#: the end of the runtime directory the Mojo compiler writes into a library (the `_REPOINT` script's SUFFIX)
RUNTIME_SUFFIX = "/.pixi/envs/default/lib"


def repoint_in_place(path, runtime: str) -> str:
    """The runtime directory of the ELF library PATH set to RUNTIME by writing the new characters over the old ones,
    when both are the same length (the note above `_REPOINT`): "1" written, "0" nothing to change (no runtime directory
    of this form, or already RUNTIME), "layout" when a path of another length would be needed (nothing is written: the
    caller uses LIEF), "not ELF64" for another file. Reads the section headers as tools/ops/capi_wheel.py elf_dynamic
    does: the dynamic section, its string table, each DT_RUNPATH / DT_RPATH string (a colon list). The file is written
    through a temporary name beside it."""
    import struct
    path = Path(path)
    data = bytearray(path.read_bytes())
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return "not ELF64"
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)
    secs = []
    for i in range(e_shnum):
        (_n, sh_type, _f, _a, sh_offset, sh_size, sh_link, _i, _al, _es) = struct.unpack_from(
            "<IIQQQQIIQQ", data, e_shoff + i * e_shentsize)
        secs.append((sh_type, sh_offset, sh_size, sh_link))
    dyn = [s for s in secs if s[0] == 6]   # SHT_DYNAMIC
    if not dyn:
        return "0"
    _t, off, size, link = dyn[0]
    str_off, str_size = secs[link][1], secs[link][2]
    changed = False
    done = set()
    for i in range(size // 16):
        tag, val = struct.unpack_from("<qQ", data, off + i * 16)
        if tag == 0:   # DT_NULL
            break
        if tag not in (15, 29) or val in done:   # DT_RPATH, DT_RUNPATH
            continue
        done.add(val)
        start = str_off + val
        end = data.index(b"\0", start, str_off + str_size)
        old = bytes(data[start:end]).decode("utf-8", "surrogateescape")
        new = ":".join(runtime if p.endswith(RUNTIME_SUFFIX) and p != runtime else p for p in old.split(":"))
        if new == old:
            continue
        raw = new.encode("utf-8", "surrogateescape")
        if len(raw) != end - start:
            return "layout"
        data[start:end] = raw
        changed = True
    if not changed:
        return "0"
    tmp = path.with_name(".%s.%d.repoint" % (path.name, os.getpid()))
    tmp.write_bytes(bytes(data))
    shutil.copymode(path, tmp)
    os.replace(tmp, path)
    return "1"


def canonical_runtime(path) -> str:
    """THE SAME RUN PATH BYTES IN EVERY PACK (lane w506, 2026-12-19). A library's run path holds its build job's own
    directory (`<job worktree>/.pixi/envs/default/lib`), and the pack sets it to $ORIGIN with patchelf, which writes
    the short new string over the start of the old one: the rest of the old string, the job's directory, stayed in the
    shipped file (measured at 0.9.1: one library fetched from the store in two freezes shipped with 10 different
    bytes, the characters of the job's name). Before patchelf runs, each runtime directory entry of PATH is written
    over, in place and at the same length, with one fixed word (`/` and underscores, then the same ending), so what
    patchelf leaves behind is the same bytes whichever job built or fetched the library. Only the characters of the
    job's directory change, and only in the copy that is being packed; the string keeps its length and its ending, so
    a string of the table that shares its tail still reads the same. Returns repoint_in_place's word for the last
    entry it wrote ("0": nothing to write; "not ELF64": another file)."""
    import struct
    path = Path(path)
    data = path.read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return "not ELF64"
    e_shoff = struct.unpack_from("<Q", data, 0x28)[0]
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
    dyn = [s for s in secs if s[1] == 6]   # SHT_DYNAMIC
    if not dyn:
        return "0"
    off, size, link = dyn[0][4], dyn[0][5], dyn[0][6]
    str_off, str_size = secs[link][4], secs[link][5]
    word = "0"
    seen = set()
    for i in range(size // 16):
        tag, val = struct.unpack_from("<qQ", data, off + i * 16)
        if tag == 0:
            break
        if tag not in (15, 29) or val in seen:   # DT_RPATH, DT_RUNPATH
            continue
        seen.add(val)
        start = str_off + val
        end = data.index(b"\0", start, str_off + str_size)
        for entry in data[start:end].decode("utf-8", "surrogateescape").split(":"):
            fixed = "/" + "_" * (len(entry) - len(RUNTIME_SUFFIX) - 1) + RUNTIME_SUFFIX
            if entry.endswith(RUNTIME_SUFFIX) and len(entry) > len(RUNTIME_SUFFIX) and entry != fixed:
                word = repoint_in_place(path, fixed)
    return word


def repoint_macos(out: Path, runtime: Path, run=subprocess.run) -> list[str]:
    """The macOS form of `repoint_runtime` (lane w976a, 2026-12-28): every library of OUT whose LC_RPATH is another
    checkout's runtime directory gets RUNTIME there, by the tools the wheel pack uses (tools/ops/capi_wheel.py relocate:
    install_name_tool, whose room the link reserves with -headerpad_max_install_names, then the ad hoc signature, which
    arm64 checks against the pages). A library that names RUNTIME already is NOT TOUCHED: what the release's own tree
    built and fetches again stays byte for byte what the linker wrote. In a rewritten one the run path, the signature
    and the padding after the load commands change, no code and no data; LC_UUID stays the builder's. Returns the names
    not repointed (each a miss). A library with no such path, or a file that is no Mach-O image, has nothing to
    repoint. The libraries side by side on a thread pool (each waits on its own two small processes)."""
    import concurrent.futures
    from struct import error as struct_error
    import capi_wheel
    libs = sorted(f for f in Path(out).glob("*.dylib") if f.is_file() and not f.is_symlink())

    def one(path: Path) -> tuple[str, str]:
        try:
            rpaths = capi_wheel.macho_dynamic(path.read_bytes())[1]
        except (OSError, ValueError, struct_error):
            return path.name, "0"
        old = [p for p in rpaths if p.endswith(RUNTIME_SUFFIX) and p != str(runtime)]
        if not old:
            return path.name, "0"
        if not Path(runtime).is_dir():
            return path.name, "failed: no runtime directory %s" % runtime
        edits, there = [], str(runtime) in rpaths
        for p in old:
            edits += ["-delete_rpath", p] if there else ["-rpath", p, str(runtime)]
            there = True
        for cmd in (["install_name_tool", *edits, str(path)], ["codesign", "--force", "--sign", "-", str(path)]):
            try:
                done = run(cmd, capture_output=True, text=True)
            except OSError as exc:
                return path.name, "failed: %s" % exc
            if done.returncode != 0:
                return path.name, "failed: " + (done.stderr or "").strip()[-200:]
        return path.name, "1"
    if not libs:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(libs), os.cpu_count() or 1))) as pool:
        results = dict(pool.map(one, libs))
    failed = {n: said for n, said in sorted(results.items()) if said not in ("0", "1")}
    if failed or "1" in results.values():
        print("check_tiers: run path pointed at %s in %d of %d fetched libraries%s" % (
            runtime, sum(said == "1" for said in results.values()), len(libs),
            "; FAILED " + "; ".join("%s: %s" % kv for kv in failed.items()) if failed else ""))
    return sorted(failed)


def repoint_runtime(out: Path, repo: Path) -> list[str]:
    """Point the copied libraries' runtime search path at this checkout's Mojo runtime (module note above `_REPOINT`).
    macOS: `repoint_macos`. Linux ELF: IN PLACE where the new directory
    is as long as the old one (`repoint_in_place`: the file's layout is untouched, so the bytes that ship are the
    compiling job's); only the others go through LIEF, one process per library (each is one parse and one write of a 2
    to 40 MB file; separate processes, because Python 3.14's default process pool cannot run a `-c` script's functions),
    and are named in a loud line: their layout changes. All of it side by side on a thread pool sized from the
    allocation's cores. A missing LIEF Python is said only when a library needs it; a library that fails is named.
    Returns the file names NOT repointed (every library when this checkout has no runtime directory; the libraries that
    needed LIEF when there is no LIEF Python): tools/ops/unit_store.py fetch treats each as a miss and builds it (audit
    w101a-unit-store); cmd_lib below keeps its old behaviour (said, not refused)."""
    runtime = repo / ".pixi" / "envs" / "default" / "lib"
    if sys.platform == "darwin":
        return repoint_macos(out, runtime)
    if not sys.platform.startswith("linux"):
        return []
    import concurrent.futures
    libs = sorted(str(f) for f in out.glob("*.so") if f.is_file() and not f.is_symlink())
    if not libs:
        return []
    if not runtime.is_dir():
        return [Path(p).name for p in libs]
    workers = max(1, min(len(libs), len(os.sched_getaffinity(0))))

    def in_place(path: str) -> tuple[str, str]:
        try:
            return path, repoint_in_place(path, str(runtime))
        except (OSError, ValueError, IndexError, struct_error) as exc:
            return path, "layout"   # (a file this reader cannot follow: LIEF reads it, or names it failed)
    from struct import error as struct_error
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(in_place, libs))
    rewrite = sorted(p for p, said in results.items() if said not in ("0", "1"))
    if rewrite:
        found = subprocess.run([sys.executable, str(repo / "tools" / "ops" / "host_math.py"), "require"],
                               cwd=repo, capture_output=True, text=True)
        python = found.stdout.strip().splitlines()[-1] if found.returncode == 0 and found.stdout.strip() else ""
        if not python:
            print("check_tiers lib: WARNING: no Python with LIEF (tools/ops/host_math.py require): %d copied libraries "
                  "keep the runtime directory of the job that built them" % len(rewrite))
            return [Path(p).name for p in rewrite]

        def one(path: str) -> tuple[str, str]:
            done = subprocess.run([python, "-c", _REPOINT, str(runtime), path], capture_output=True, text=True)
            return path, (done.stdout.strip() if done.returncode == 0 else "failed: " + done.stderr.strip()[-200:])
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results.update(dict(pool.map(one, rewrite)))
        written = [Path(p).name for p in rewrite if results[p] == "1"]
        if written:
            print("check_tiers lib: LAYOUT REWRITTEN in %d copied libraries (their builder's runtime directory has "
                  "another length than %s, so LIEF wrote the files again): these are not the bytes the job that "
                  "compiled them had, and a wheel packed from them ships other bytes: %s"
                  % (len(written), runtime, ", ".join(written[:8]) + (", ..." if len(written) > 8 else "")))
    failed = [f"{Path(path).name}: {said}" for path, said in sorted(results.items()) if said not in ("0", "1")]
    print("check_tiers lib: runtime directory repointed in %d of %d copied libraries (%s; %d in place)%s"
          % (sum(said == "1" for said in results.values()), len(results), runtime,
             sum(said == "1" for p, said in results.items() if p not in rewrite),
             "; FAILED " + "; ".join(failed) if failed else ""))
    return [Path(path).name for path, said in sorted(results.items()) if said not in ("0", "1")]


def early_claim(store: Path, given: Path | None):
    """THE LIBRARY'S CLAIM FROM ITS FIRST SECOND (2026-12-15), when this process is a box job's unit (SCHED_LEDGER_ENTRY;
    tools/ops/native_testsuite_groups.py module note LIBRARY FIRST): the front and the units of GIVEN (verdict_table.py
    keys' unit keys; none given: the units the store's peaks.tsv measured), by library_need_kb; None outside a box job.
    cmd_lib narrows it to the plan once the plan is known and run_claiming keeps it while the build runs.

    Why: the claim was written only when the build command started, after the build-written sources, the keys, the
    shared store's lookups and the pkg environment (in box job cpc1c-0004 about five minutes into the step), while the
    check compiles started beside it within a minute or two; they took 191.5 of the box's 202.7 GiB first
    (native/logs/build-cpu.log, the first BUSY line), so the library ran nnrt, series and trees (11.1 GiB) and its
    other 26 units waited 150 to 417 s (logs/lib-cpu.log `wait=`), its second longest unit, nnseq, 150 s of them."""
    entry = os.environ.get("SCHED_LEDGER_ENTRY", "")
    if not entry or not Path(entry).parent.is_dir():
        return None
    import capi_split
    import compile_sched
    import native_testsuite_groups as ntg
    table = store / "peaks.tsv"
    # (a failed compile's row read at its reservation, never its low peak: compile_sched.fold_failed_peaks, audit w590a)
    compile_sched.fold_failed_peaks(table)
    peaks = capi_split.read_peaks(str(table)) if table.is_file() else {}
    try:
        names = json.loads(given.read_text()) if given is not None and given.is_file() else {}
    except (OSError, ValueError):
        names = {}
    names = names if isinstance(names, dict) and names else {u: "" for u in peaks if u != "front"}
    return ntg.LibraryClaim(entry, library_need_kb(store, "all", names))


def cmd_lib(a) -> int:
    claim = early_claim(Path(a.store), Path(a.unit_keys) if a.unit_keys else None)
    try:
        return _lib(a, claim)
    finally:
        if claim is not None:
            claim.close()


def _lib(a, claim) -> int:
    t_start = time.time()
    repo = Path(a.repo).resolve()
    store, out = Path(a.store), Path(a.out_dir)
    store.mkdir(parents=True, exist_ok=True)
    record = store / "build-keys.json"
    given = Path(a.unit_keys) if a.unit_keys else None
    # the keys verdict_table.py keys computed for this checkout and this target (host identical), never walked twice
    facts = None
    if given is not None and given.is_file() and (a.target, a.mode) == ("host", "identical"):
        now = json.loads(given.read_text())
    else:
        facts = unit_facts(repo, a.target, a.mode)
        now = {u: v["key"] for u, v in facts.items()}
    try:
        kept = {} if a.all or not record.is_file() else json.loads(record.read_text())
    except ValueError:
        kept = {}
    before = kept.get("units", {})
    # THE REBUILD BY THE LIBRARY BUILD KEY (above plan_build); a record written before it (no "build") decides by the
    # verify keys once, as before
    import capi_split
    import unit_store
    m = capi_split.load_map()
    # the build runs with one compiler thread per unit (`env` below); the keys read the same value
    os.environ["MOJOLEARN_COMPILE_JOBS"] = "1"
    env = dict(os.environ)
    # THE KEYS ONCE PER CHECK (2026-12-15; the 2026-12-14 checks' "keys 152-175 s"): the sources a build writes, then ONE
    # staging and walk (unit_store.checkout_keys, core_reach.tree_facts) give the library build keys, the store keys,
    # the seams and the closures THE SEAM REACH reads; `assemble` takes them and runs no generator and no staging of
    # its own. Was: `library_facts` here, then write_build_sources.sh and checkout_keys again inside `assemble`. The
    # record's build keys moved once with it (MOJOLEARN_COMPILE_JOBS unset is "1", capi_split.KEY_ENV_DEFAULTS).
    # ONE STAGING OF THE LIBRARY PER JOB (above LIB_FACTS): with the keys step's facts and its reach, neither the
    # build-written sources nor the staging and walk run again here
    keys = None
    reach = read_reach(a.unit_reach)
    facts_path = getattr(a, "lib_facts", "")
    held = read_lib_facts(facts_path, a.target, a.mode, repo) if reach is not None else None
    if facts_path and reach is not None and held is None:
        print(f"check_tiers lib: the keys step's library facts ({facts_path}) are absent or not of this tree, column "
              f"and key environment: staging here")
    # THE VERIFY KEYS ONCE PER JOB (lane w679; unit_store.write_unit_keys UNITS): the keys step's verify rows of this
    # same tree, taken only with the build keys of the same accepted file; none: the key record stages as before
    verify = None
    if held is not None:
        try:
            held_flags = capi_split.target_flags(a.target, a.mode)
            keys = unit_store.Keys(a.target, a.mode, held[0], held[1], held_flags,
                                   code=unit_store.by_code(held_flags))
            built = dict(keys.build)
            verify = read_lib_verify(facts_path)
            print(f"check_tiers lib: the library build keys and seams of the keys step ({facts_path}): no second "
                  f"staging" + ("; its verify keys write the key record" if verify else
                                "; no verify keys in it: the key record stages its own"))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"check_tiers lib: WARNING: the keys step's library facts are not usable here ({exc}): staging here")
            keys, held, verify = None, None, None
    if held is None:
        if subprocess.run(["pixi", "run", "bash", "tools/ops/write_build_sources.sh", "check_tiers"], cwd=repo,
                          env=env).returncode:
            print("check_tiers lib: the build-written sources failed (tools/ops/write_build_sources.sh): nothing built")
            return 1
        try:
            keys = unit_store.checkout_keys(a.target, a.mode, m=m)
            built = dict(keys.build)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            # never a wrong reuse: without build keys the plan is the verify keys' (wider), and the record keeps none
            print(f"check_tiers lib: WARNING: no library build keys ({exc}); deciding by the verify keys")
            built = None
    # THE SEAM REACH (above unit_reach): the one verdict_table.py keys wrote, else read here from the same walk as the
    # build keys (the import graph does not depend on the target or mode)
    if reach is None:
        facts = facts if facts is not None else unit_facts(repo, a.target, a.mode)
        reach = unit_reach(m, facts, keys.closures if keys is not None else None,
                           {u: v.get("reaches") or [] for u, v in facts.items()})
    if built is None:
        plan = plan_units(now, before)
    elif "build" in kept:
        plan = plan_build(built, kept.get("build") or {})
    else:
        plan = plan_units(now, before)
    # every library of the column whose file is not in the store is built, whatever the record says (was: only an
    # empty store, no front file, planned "all": a red build that lost its front then rebuilt every unit)
    names = keys.names if keys is not None else unit_store.column_names(m)
    plan = with_missing(plan, [n for n in names if not (store / unit_store.library_file(n, a.target, a.mode)).is_file()],
                        names)
    # A COMMENT EDIT MOVES A RECORDED SEAM AND NO KEY (unit_store.reseam): the kept libraries' rows are brought to this
    # tree's seams, or the build would refuse them as stale. Only those the build keys judged equal
    if keys is not None and built is not None and "build" in kept and plan != "all":
        planned_now = set() if plan == "none" else set(plan.split(","))
        unit_store.reseam(store, keys, [n for n in names if n not in planned_now])
    # THE SEAMS (capi_split.py build): a unit rebuilt beside a front that is not rebuilt is refused unless its seam is
    # the one recorded for that front. A unit's seam can move while the front's build key holds (the unit's own
    # closure reaches one more module of the front's), so the front is planned whenever a planned unit's seam is not
    # the recorded one (audit 2026-12-15: with the record kept after a red build, that refusal would otherwise be
    # planned again by every later build; before, the record was deleted and the next build was whole)
    if keys is not None and plan not in ("all", "none") and "front" not in plan.split(","):
        fronts = unit_store.read_units(store)[1]
        recorded = (fronts.get(unit_store.front_file(a.target, a.mode)) or {}).get("seams") or {}
        stale = [u for u in plan.split(",") if keys.seams.get(u) != recorded.get(u)]
        if stale:
            print(f"check_tiers lib: the front is built too: the seam of {','.join(stale)} with it is not the one its "
                  f"record names")
            plan = with_missing(plan, ["front"], names)
    if claim is not None:   # the claim from the first second (early_claim) narrowed to the plan
        claim.want(library_need_kb(store, plan, now, a.target, a.mode) if plan != "none" else {})
    t_facts = time.time() - t_start
    t0 = time.time()
    by = ("the build keys of %d libraries" % len(built)) if built is not None and "build" in kept else "the verify keys"
    # (lane w679: what this box must PLACE, each fetched by its store key where a store holds it, else compiled; it says
    # nothing about what changed against the evidence: CHANGED AGAINST THE EVIDENCE, at the end)
    print(f"check_tiers lib: {a.target} {a.mode}: libraries to place in this box's store: {plan} (by {by} against this "
          f"box's record; store {store}; each fetched by its store key, else compiled)")
    doc = {"target": a.target, "mode": a.mode, "units": now}
    if built is not None:
        doc["build"] = built
    # THE UNIT STORE (tools/ops/unit_store.py, lane w101-unit-store): this store is the box's front cache of the shared
    # one. The libraries of the plan whose store key the shared store holds are fetched into it, only the rest are built
    # (`[pixi run] bash tools/ops/capi_build.sh ... --split --out-dir <store> [--split-args "--units <rest>"]`, as
    # before, holding the library's claim), and every library of the store the shared store lacks is put (plan none
    # included: the libraries this box built before the store existed seed it). With no shared store configured
    # (MOJOLEARN_UNIT_STORE_URLS, MOJOLEARN_UNIT_STORE) the build is exactly the one of before and nothing is put.
    # AUDIT w101a-unit-store: the libraries this store KEEPS (not rebuilt now) are put under this checkout's store keys
    # only when they were judged by the library build keys, the store key's own input (`by_build`), or when every
    # library is built now. Judged by the verify keys (a record written before the build keys), a kept library is not
    # shown to hold this checkout's build inputs (the build key's closure is the wider one: THE REBUILD BY THE LIBRARY
    # BUILD KEY), so only what this job built is put; the lane put every kept library in both cases.
    by_build = built is not None and "build" in kept
    if plan != "none":
        planned = set(names) if plan == "all" else set(plan.split(","))
        # A RED BUILD KEEPS WHAT BUILT (2026-12-15; check cpc1-0027 failed on one unit, its record was deleted before
        # the build and never written back, so cpc1-0028 rebuilt all 26 although 25 had built). The record never names
        # a library this build is about to replace (written so BEFORE the build: a build that stops early leaves the
        # kept libraries' keys and no planned one's), and after a failed build it names the kept libraries and the
        # planned ones this build wrote and that passed every check of their own (unit_store.present_libraries with the
        # front's recorded sha256: unit_store.assemble removes the planned files first, capi_split.py build records
        # only a library that passed). Each is valid by its own key whatever another library did; a set is consistent
        # when every unit's seam is the front's, which the next build checks (capi_split.py judge_kept_rows).
        kept_now = set(names) - planned
        record.write_text(json.dumps(record_of(doc, kept_now, kept_now if by_build else set()), sort_keys=True,
                                     indent=1))
        rc = unit_store.assemble(a.target, a.mode, store, repo=repo, env=env, prefix=("pixi", "run"),
                                 put_all=by_build or plan == "all",
                                 wanted=None if plan == "all" else plan.split(","), keys=keys, generated=True,
                                 run=lambda cmd, e, left: run_claiming(
                                     cmd, repo, e, library_need_kb(store, left, now, a.target, a.mode)),
                                 record=(lambda d, k, r, e: unit_store.write_unit_keys(d, k, r, e, units=verify))
                                 if verify else None)
        if rc != 0:
            # every library of the column, kept ones included, counts only when the store holds the bytes its record
            # names (a unit's units.json row, the front's recorded sha256): a kept unit the build refused (its library
            # gone or changed, its seam stale beside the front: capi_split.py judge_kept_rows drops its row) or a
            # units.json lost between jobs leaves the record too, so the next build rebuilds it instead of planning the
            # same refused build again (audit 2026-12-15). A kept library judged by the verify keys never gains a
            # build key here (AUDIT w101a-unit-store, above)
            present = set()
            if keys is not None:
                present = set(unit_store.present_libraries(store, keys, sorted(names), front_recorded=True)[0])
            good = present & planned
            kept_ok = present & kept_now
            record.write_text(json.dumps(record_of(doc, kept_ok | good, (kept_ok if by_build else set()) | good),
                                         sort_keys=True, indent=1))
            print(f"check_tiers lib: the build failed (rc {rc}) after {int(time.time() - t0)}s; the record keeps the "
                  f"{len(kept_ok)} of {len(kept_now)} kept and the {len(good)} built and passed: "
                  f"{','.join(sorted(good)) or 'none'}; left out: {','.join(sorted(set(names) - present)) or 'none'} "
                  f"(the next build rebuilds only what is left out)")
            return rc
        record.write_text(json.dumps(doc, sort_keys=True, indent=1))
    else:
        if built is not None and "build" not in kept:
            # nothing rebuilt by the verify keys: the record gains the build keys (no build needed to know them)
            record.write_text(json.dumps(doc, sort_keys=True, indent=1))
        stores = unit_store.stores_from_env(env) if by_build else []
        if not by_build and unit_store.stores_from_env(env):
            print("check_tiers lib: nothing put into the shared store (the store's libraries were judged by the verify "
                  "keys, not the library build keys)")
        if stores and keys is not None:  # (by_build: the keys were computed above)
            try:
                said = unit_store.put(stores, keys, store, keys.names)
                print(f"check_tiers lib: the store's libraries into the shared store: {unit_store.put_summary(said)}")
            except (OSError, ValueError, subprocess.SubprocessError) as exc:  # the library stands; only the put is lost
                print(f"check_tiers lib: WARNING: nothing put into the shared store ({exc})")
    t_place = time.time() - t0
    # what this job compiled: the placed libraries the store's fetched record does not hold under this key
    # (unit_store FETCHED); informational, for the line below
    compiled = []
    if plan != "none" and keys is not None:
        fetched = unit_store.read_fetched(store)
        compiled = [n for n in (names if plan == "all" else plan.split(","))
                    if (fetched.get(unit_store.library_file(n, a.target, a.mode)) or {}).get("key") != keys.key.get(n)]
    t1 = time.time()
    copied = out.resolve() != store.resolve()
    if copied:
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(store, out, symlinks=True)
    t_copy = time.time() - t1
    # THE BUILT BYTES of the library this job's checks run in (tools/ops/built_bytes.py; tools/ops/verdict_table.py
    # CARRIED BY BUILT BYTES): each library's digest as its build recorded it, taken only for a file of this directory
    # that still has its row's bytes, so read here, BEFORE the copy's runtime directory is repointed (other bytes).
    # A library without a digest leaves the rows that run in it to their keys; a failure here does the same for all
    t1 = time.time()
    import built_bytes
    bytes_now = None
    try:
        bytes_now = built_bytes.directory_record(out, unit_store.library_file("front", a.target, a.mode), names,
                                                 a.target, a.mode)
        built_bytes.write_record(out, bytes_now)
        without = sorted(n for n, d in bytes_now["libraries"].items() if not built_bytes.usable(d))
        print(f"check_tiers lib: built bytes of {len(bytes_now['libraries']) - len(without)} of "
              f"{len(bytes_now['libraries'])} libraries recorded ({out / built_bytes.RECORD_NAME})"
              + (f"; no digest: {','.join(without)}" if without else ""))
    except (OSError, ValueError) as exc:
        bytes_now = None
        (out / "built-bytes.json").unlink(missing_ok=True)
        print(f"check_tiers lib: WARNING: no built-bytes record ({exc}): no row is carried by built bytes")
    t_bytes = time.time() - t1
    t1 = time.time()
    if copied:
        repoint_runtime(out, repo)
    t_repoint = time.time() - t1
    # THE STORE KEYS RECORD (lane w679; unit_store.write_store_keys, read by unit_store.py decide for compile_sched.py
    # plan --explain): this commit, the box's system fields, each library's build key and store key, so the laptop can
    # say before the next box is rented which libraries R2 still holds for a box of this kind
    if getattr(a, "system_out", "") and keys is not None:
        try:
            unit_store.write_store_keys(a.system_out, keys, repo)
        except OSError as exc:
            print(f"check_tiers lib: WARNING: the store keys record was not written ({exc})")
    # CHANGED AGAINST THE EVIDENCE (evidence_scope): the scope of the C records that follow is the libraries whose code is
    # not the code the C runner's evidence last ran on (--reference: the evidence table's library-bytes.json), never what
    # this box had to place. Without --reference (a caller outside the tiers) the box's own plan, as before
    if getattr(a, "reference", ""):
        import verdict_table as VT
        doc = VT.read_library_bytes(a.reference)
        scope, why = evidence_scope(bytes_now, doc["record"] if doc else None, reach,
                                    pins=(VT.toolchain_pin(repo), (doc or {}).get("toolchain")))
        if doc:
            why += f" (the evidence's library: the C runner's whole replay at {doc.get('ran_sha', '?')[:10]})"
    else:
        scope, why = changed_scope(plan, reach), "against this box's own record (no --reference)"
    (out / "changed-units.txt").write_text(scope + "\n")
    print(f"check_tiers lib: TIMES facts {t_facts:.0f} s; place {t_place:.0f} s (fetch, compile, the directory's own "
          f"steps, the key record and the put: the unit_store line above names each); copy {t_copy:.0f} s; built bytes "
          f"{t_bytes:.0f} s; repoint {t_repoint:.0f} s; total {time.time() - t_start:.0f} s")
    print(f"check_tiers lib: ready in {out} after {int(time.time() - t0)}s (placed: {plan}; compiled here: "
          f"{','.join(compiled) or 'none'}; scope of the verify lanes and C records that follow, the libraries whose "
          f"code changed against the evidence and the units reaching them: {scope} ({why}))")
    return 0


# ---- THE FAST CHECKS ----------------------------------------------------------------------------------------------
# WHY (2026-12-16): every check is built as an identical library is, so code only a `fast` build compiles was first
# compiled by the release's fast libraries and first run at the GPU gates; an AMD break of 2026-12-07 was found on
# 2026-12-16. A break in COMPILING is caught by the product itself: the `main` tier builds the changed units of the two
# fast libraries (tools/ops/cpu_box_checks_job.sh THE FAST LIBRARIES). What RUNS it is a small cover of the native
# checks, at the release's GPU gates.
#
# THE FAST FILES, derived and never listed by hand: the files a library compiles that are marked fast-only
# (tools/ops/fast_only_lint.py MARKER) or have a compile-time branch on a condition of that lint's table (`comptime if
# FAST_BUILD`, an `elif` on a named switch; the files that define the mode itself are left out).
# THE CHECKS THAT CAN STAND FOR THEM: those of the device column whose program's import closure (in the check tree, what
# it compiles: tools/ops/check_overlay.py) holds one, less those of identical bits only:
#   - the check, or a check module it imports, asserts the identical mode at compile time (a fast build of it cannot
#     compile), or
#   - it says in one line after its marker that a fast build only compiles:  # fast-check: compile only: <reason>
# A linked check (it imports the Mojo adapter) compiles no core and reaches none.
# NEAR AND DISTANT: a check is near a file when it, or a check module it imports, imports the file itself or a module of
# the file's own family (its top directory under src/; core/ and checks/ are no family). Where any check is near a file
# only the near ones stand for it: a check that reaches a solver's file through five other families tests it by accident.
# THE COVER (fast_cover): the fewest checks such that every fast file some check can stand for has one that does: the
# check that adds the most files first, the cheaper by its recorded seconds on a tie, then every check whose files the
# others hold is dropped. (Greedy: the exact minimum is not worth a solver; the list is at most a little longer.)
# The gates ask whether the checks that PASSED cover the files (fast_gaps), never for one list, so new seconds change
# which checks are picked and make no proof stale. `--all` picks every check that can run (a hand run).
# Parallel: one parse of the import graph across the cores (check_sources.SourceGraph), the files read on a thread pool.

#: the target of each rented vendor's ONE fast library, the one its gate machine runs the fast checks beside
#: (tools/ops/release_targets.py GATE; lane w521, 2026-12-20): NVIDIA's is sm_80's PTX on every card of sm_80 or newer
#: (the release ships no sm_89 fast library since 2026-12-16), so the L40S's gate runs the sm_80 one. Another fast
#: target of a vendor (sm_75's PTX) is not here: more targets add no checks.
FAST_TARGETS = release_targets.fast_gate_targets("linux")
#: what a refusal says of a fast file nothing stands for
FAST_LIST = "`tools/ops/check_tiers.py fast --out DIR` names the check that does"
FAST_LINE_HEAD = "# fast-check:"
_FAST_LINE = re.compile(r"^# fast-check: compile only: (\S.*)$", re.M)
_FAST_BRANCH = re.compile(r"^[ \t]*(?:comptime (?:if|elif)|elif)\b([^:]*):", re.M)
_IDENTICAL_ASSERT = re.compile(
    r'^[ \t]*comptime assert \(?(?:GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL|is_defined\["MOJOLEARN_NUMERIC_IDENTICAL"\]\(\))'
    r"(?!\s+or\b)", re.M)


def fast_conditions() -> tuple[re.Pattern, frozenset]:
    """(what finds a name of the lint's table in a branch's condition, the src-relative files that define the mode)."""
    import fast_only_lint as fol
    names = set()
    for row in fol.CONDITIONS:
        word = row["name"].split(" ", 1)[0]
        names.add(re.escape(word[:-1]) + r"\w+" if word.endswith("*") else re.escape(word))
    return (re.compile(r"(?<![\w.])(?:%s)(?!\w)" % "|".join(sorted(names))),
            frozenset(home for row in fol.CONDITIONS for home, _text in row["facts"]))


def fast_reason(rel: str, text: str, names: re.Pattern, mode_files) -> str:
    """Why the file REL (src-relative) holds code only a fast build compiles, "" when it holds none."""
    import fast_only_lint as fol
    if fol.is_marked(text):
        return "fast-only"
    if rel in mode_files:
        return ""
    for m in _FAST_BRANCH.finditer(text):
        hit = names.search(m.group(1))
        if hit:
            return f"branches on {hit.group(0)}"
    return ""


class FastTier:
    """THE FAST CHECKS of one tree (block note). `files`: {fast file: why it is one}; `reach`: {check that can run:
    {fast file it reaches: whether it is near}}; `identical`: {check of identical bits only that reaches one: why}."""

    def __init__(self, files: dict, reach: dict, identical: dict):
        self.files, self.reach, self.identical = files, reach, identical
        near = {f for got in reach.values() for f, is_near in got.items() if is_near}
        #: {check: the files it stands for}
        self.holds = {n: frozenset(f for f, is_near in got.items() if is_near or f not in near)
                      for n, got in reach.items()}

    @property
    def covered(self) -> frozenset:
        """The fast files some check can stand for."""
        return frozenset().union(*self.holds.values())


def fast_checks(repo, tree=None) -> FastTier:
    """THE FAST CHECKS of REPO (block note). TREE: the check tree, staged here when none is given (src/ itself for a
    checkout that is not this tool's own). Empty for a tree with no mode policy. A `# fast-check:` line of another form
    is refused: it would silently change nothing."""
    import tempfile
    import fast_only_lint as fol
    import native_checks_report as ncr
    import native_testsuite_cache as ntc
    repo = Path(repo).resolve()
    if not (repo / "src/checks/mode_policy.mojo").is_file():
        return FastTier({}, {}, {})
    import check_overlay
    if tree is None and repo == check_overlay.REPO.resolve():
        import core_reach
        with tempfile.TemporaryDirectory(prefix="fast_check_tree_") as tmp:
            # (the gate reads this in a checkout no build has written its generated sources into)
            return fast_checks(repo, check_overlay.stage_tree(Path(tmp) / "tree", unbuilt=core_reach.unbuilt_modules()))
    src = (repo / "src").resolve()
    tree = Path(tree).resolve() if tree is not None else src
    gpu = ncr.COLUMNS.index("gpu")
    marks = ncr.testsuite_paths(repo)
    paths = {n: repo / rel for n, (rel, cols) in sorted(marks.items()) if cols[gpu]}
    roots = {n: check_overlay.tree_path(tree, p, src).resolve() for n, p in paths.items() if not ntc.is_linked(p)}
    # what a library compiles: the split build's front and unit roots (a tree without the map: every file)
    libraries = []
    if (repo / "tools/ops/capi_units.json").is_file():
        import capi_split
        import native_testsuite_groups as ntg
        libraries = [p.resolve() for p in [tree / capi_split.ROOT_MODULE, *(r for _u, r in ntg.unit_roots(repo, tree))]
                     if p.is_file()]
    sources = ntc.Sources(repo, list(roots.values()) + libraries, src=tree)
    shipped = frozenset().union(*(sources.closure(p)[0] for p in libraries)) if libraries else None
    names, mode_files = fast_conditions()
    tests = {rel for rel, _cols in marks.values()}   # a check file is no product code, whatever its path
    texts = fol.staged_files(tree)
    files = {}
    for rel, text in texts.items():
        if (shipped is None or tree / rel in shipped) and "src/" + rel not in tests:
            why = fast_reason(rel, text, names, mode_files)
            if why:
                files[rel] = why

    def direct(path):
        """(the tree files PATH imports itself, those of them that are check modules)."""
        own = [p.relative_to(tree).as_posix() for p in sources.graph.nodes.get(path, ((), ()))[0]
               if p.is_relative_to(tree) and p.name != "__init__.mojo"]
        return own, sorted(rel for rel in own if fol.is_check_program("src/" + rel))

    def asserts(name, text):
        m = _IDENTICAL_ASSERT.search(text)
        return f"{name}:{text.count(chr(10), 0, m.start()) + 1} asserts the identical mode" if m else ""

    reach, identical = {}, {}
    for n, root in roots.items():
        own = root.read_text(errors="replace")
        line = _FAST_LINE.search(own)
        stray = [ln for ln in own.splitlines() if ln.startswith(FAST_LINE_HEAD) and not _FAST_LINE.match(ln)]
        if stray:
            raise ValueError(f"{n}: `{stray[0]}` is not `{FAST_LINE_HEAD} compile only: <reason>`")
        got = sorted(rel for p in sources.closure(root)[0] if p.is_relative_to(tree)
                     for rel in [p.relative_to(tree).as_posix()] if rel in files)
        if not got:
            continue
        imports, helpers = direct(root)
        why = next((a for name, text in [(root.name, own), *((rel, texts[rel]) for rel in helpers)]
                    for a in [asserts(name, text)] if a), "") or (line.group(1) if line else "")
        if why:
            identical[n] = why
            continue
        near = set(imports).union(*(direct(tree / rel)[0] for rel in helpers))
        families = {rel.split("/", 1)[0] for rel in near} - {"core", "checks"}
        reach[n] = {rel: rel in near or rel.split("/", 1)[0] in families for rel in got}
    return FastTier(files, reach, identical)


def fast_gaps(tier: FastTier, names) -> list[str]:
    """The fast files some check can stand for that none of the checks NAMES stands for."""
    return sorted(tier.covered - frozenset().union(*(tier.holds.get(n, frozenset()) for n in names)))


def recorded_seconds(repo) -> dict[str, float]:
    """{check: the seconds of its last recorded run}: a fast column's table first, then a device column's, then the CPU
    column's (docs/tests/latest; tools/ops/verdict_table.py). A row with no seconds ran in under one."""
    import verdict_table as VT
    dest = Path(repo) / VT.LATEST
    columns = VT.device_columns_in(dest)
    out: dict[str, float] = {}
    for column in sorted(c for c in columns if c.endswith("_fast")) + sorted(
            c for c in columns if not c.endswith("_fast")) + ["cpu"]:
        for (kind, name), row in VT.read_table(dest, VT.column_table(column))[1].items():
            if kind == "native" and row["verdict"] == "passed":
                out.setdefault(name, float(row["seconds"]) if row["seconds"].isdigit() else 0.5)
    return out


def fast_cover(tier: FastTier, seconds: dict) -> dict[str, list[str]]:
    """THE COVER (block note): {check: the fast files it stands for that no check picked before it does}, in the order
    picked. A check with no recorded seconds counts the table's default for a check never timed."""
    import verdict_table as VT

    def cost(n):
        return seconds.get(n, VT.DEFAULT_SECONDS["native"])
    left, picked = set(tier.covered), []
    while left:
        best = min((n for n in tier.holds if tier.holds[n] & left), key=lambda n: (-len(tier.holds[n] & left), cost(n), n))
        picked.append(best)
        left -= tier.holds[best]
    for n in sorted(picked, key=lambda n: (-cost(n), n)):   # the dearest first
        rest = [p for p in picked if p != n]
        if not fast_gaps(tier, rest):
            picked = rest
    out, seen = {}, set()
    for n in picked:
        out[n] = sorted(tier.holds[n] - seen)
        seen |= tier.holds[n]
    return out


#: THE FAST PROGRAMS' BUILD INPUTS besides the checks' own closures (lane w503, 2026-12-18; fast_reach): what a change
#: of decides how every fast check program compiles (the library's build steps and flags, the toolchain pin, the check
#: tree's staging, the group planner's driver and member copies, the generated sources, the fast build's own script,
#: the lint whose table decides which files are fast). The verdict tiers key none of the machinery (MACHINERY above);
#: compiling the fast programs early is about COMPILING, so a change of these compiles them again
FAST_BUILD_INPUTS = LIBRARY_BUILD + ("tools/ops/native_testsuite.sh", "tools/ops/native_testsuite_groups.py",
                                     "tools/ops/check_overlay.py", "tools/generated_sources.py",
                                     "tools/ops/fast_checks_build.sh", "tools/ops/fast_only_lint.py")


def fast_reach(repo, names, since: str, sha: str) -> tuple[bool, str]:
    """(whether the change since..sha reaches a program of the fast checks NAMES, why): COMPILE EARLY (lane w503). The
    affected and main tiers compile the fast programs only when it does; the release tier always does. Reached when a
    FAST_BUILD_INPUTS file changed, or a check of NAMES is selected on the device column for the change (select_native:
    its import closure, its run-time data, the library it runs part of its answer in). No since: reached (nothing is
    known to be unchanged). The cover can also move when the recorded seconds move (recorded_seconds) and pick a check
    that was never compiled for fast: that is not seen here; the release tier compiles every program of the cover."""
    repo = Path(repo).resolve()
    if not since:
        # THE INCREMENTAL REFERENCE IS EACH PROGRAM'S KEY (lane w679). Round 6 (box-r6-4d2f5ce6fa, a new box, tier main:
        # logs/fast-select.log "no recorded release run and no --since: every fast program compiles"): the box job takes
        # <since> from the box's own last release run (cpu_box_checks_job.sh `check_tiers.py since --store $TIERS`),
        # which a new box does not have, and the main tier is given none. No <since> is still "reached": nothing is
        # known unchanged by the diff. But reached is not compiled: the set is taken whole from the set store by its
        # content key (fast_check_sets.py), and each program by its own key from the box's program cache, then R2,
        # where every job now puts the fast programs it compiles (tools/ops/fast_checks_build.sh, lane w679), as the CPU
        # programs; only a program whose key no store holds compiles. With no store holding any key: every one does
        return True, ("no <since> (no release run recorded on this box, none given): every fast program is planned and "
                      "taken by its key where a store holds it (the set store, the program cache, R2); only the "
                      "programs whose key no store holds compile")
    if not names:
        return False, "the cover names no check"
    changed = changed_files(repo, since, sha)
    hit = [p for p in changed if _under(p, FAST_BUILD_INPUTS)]
    if hit:
        return True, f"a build input of every fast program changed ({hit[0]}" + (
            f" and {len(hit) - 1} more)" if len(hit) > 1 else ")")
    why, _all, _fallback = select_native(repo, "gpu", changed, library_changed(changed))
    reached = [n for n in names if n in why]
    if reached:
        return True, f"{reached[0]}: {why[reached[0]]}" + (
            f"; {len(reached) - 1} more fast checks reached" if len(reached) > 1 else "")
    return False, (f"none of the {len(names)} fast checks reaches a file changed since {since[:10]} ({len(changed)} "
                   "changed files), and no build input of theirs changed")


def cmd_fast(a) -> int:
    """OUT/fast-run.txt (the cover, or with --all every check that can run, one name a line), OUT/fast-cover.tsv (`<fast
    file>\\t<why it is one>\\t<the check that stands for it, - for none>\\t<near|distant|->`) and OUT/fast-identical.tsv
    (`<check>\\t<why it is of identical bits only>`). Prints which check stands for which files, and the files no check
    reaches. With --sha (and --since), also OUT/fast-reach.txt: `reached: yes|no` and why (fast_reach), and the line
    `FAST REACH: ...` on stdout."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        tier = fast_checks(a.repo)
        seconds = recorded_seconds(a.repo)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"check_tiers fast: REFUSED: {exc}", file=sys.stderr)
        return 2
    import native_testsuite_groups as ntg
    cover = fast_cover(tier, seconds)
    run = sorted(tier.reach if a.all else cover)
    stands = {f: n for n, files in cover.items() for f in files}
    (out / "fast-run.txt").write_text("".join(n + "\n" for n in run))
    (out / "fast-cover.tsv").write_text("".join(
        "\t".join((f, why, stands.get(f, "-"), "-" if f not in stands else "near" if tier.reach[stands[f]][f] else "distant"))
        + "\n" for f, why in sorted(tier.files.items())))
    (out / "fast-identical.tsv").write_text("".join(f"{n}\t{why}\n" for n, why in sorted(tier.identical.items())))
    unreached = sorted(set(tier.files) - tier.covered)
    print(f"FAST CHECKS: {len(run)} to run ({'every check that can, --all' if a.all else 'the cover'}) of {len(tier.reach)} "
          f"device checks that reach fast-only code and can run; {len(tier.identical)} of identical bits only; "
          f"{len(tier.covered)} of {len(tier.files)} fast files covered; about "
          f"{round(len(run) * ntg.DEFAULT_CHECK_SECONDS / 60)} core minutes of compiles a target at "
          f"{ntg.DEFAULT_CHECK_SECONDS} s a check, {round(sum(seconds.get(n, 0) for n in run))} s of recorded runs")
    for n, files in cover.items():
        print(f"  COVER {n}: " + ", ".join(f + ("" if tier.reach[n][f] else " (distant)") for f in files))
    for f in unreached:
        print(f"  UNREACHED {f} ({tier.files[f]}): no check that can run reaches it")
    if a.sha:
        try:
            reached, why = fast_reach(a.repo, run, a.since, a.sha)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            # a reach that cannot be computed is no proof of an unchanged program: they compile
            reached, why = True, f"the reach could not be computed ({exc}): every fast program compiles"
        (out / "fast-reach.txt").write_text(f"reached: {'yes' if reached else 'no'}\nwhy: {why}\n")
        print(f"FAST REACH: {'yes' if reached else 'no'}: {why}")
    return 0


# ---- the box's last release run (the affected tier's <since>) -----------------------------------------------------

def staged_names(changed: list[str], generated: dict | None = None, overlay_dir: str = "src/capi/split/front/"
                 ) -> set[str]:
    """The files of the staged tree the changed library files are (`changed_units`; also tools/ops/rebuild_sets.py): a
    file of the front overlay under the name it is staged as, any other src/ file under its own, a build-written
    source when one of its inputs changed."""
    staged = set()
    for p in library_changed(changed):
        if p.startswith(overlay_dir):
            staged.add(p[len(overlay_dir):])
        elif p.startswith("src/"):
            staged.add(p[len("src/"):])
    for out, inputs in (generated or {}).items():
        if out.startswith("src/") and any(_under(p, [i, i.rstrip("/") + "/"]) for p in changed for i in inputs if i):
            staged.add(out[len("src/"):])
    return staged


def changed_units(changed: list[str], closures_by_unit: dict[str, set[str]], generated: dict | None = None,
                  every: tuple[str, ...] = (), overlay_dir: str = "src/capi/split/front/") -> tuple[list[str], str]:
    """(the library units whose staged closure holds a changed file, why) for `units --since` (lane w590). `changed`:
    repository paths; `closures_by_unit`: {unit (front included): its staged closure, tree-relative}. A build input
    of every library changed: every unit (LIBRARY_BUILD: the build steps, the unit map, the toolchain pin; `every`: the
    files the library build key reads besides the sources, capi_split.KEY_BUILD and KEY_TOOLCHAIN; and a library input
    that is not a Mojo source, the C library's schema JSON under src/capi/, which the staging's generated forms are
    made from). A file of the front overlay (src/capi/split/front/X) is staged as X; any other src/ file as its path
    under src/; a BUILD-WRITTEN source (`generated`: {its repository path: the tracked files and directories that
    decide it}, native_testsuite_cache.generated_inputs) as its own path when one of its inputs changed. (AUDIT w590a:
    the lane mapped only changed .mojo paths, so a change of a generator's input, a schema JSON, or a KEY_BUILD step
    outside LIBRARY_BUILD such as host_math's C sources or a GPU contract reached no unit, and the laptop's check
    would have compiled none of the units it rebuilds.)"""
    names = sorted(closures_by_unit)
    lib = library_changed(changed)
    build = sorted({p for p in lib if _under(p, LIBRARY_BUILD)} | {p for p in changed if p in every}
                   | {p for p in lib if p.startswith("src/capi/") and p.endswith(".json")})
    if build:
        return names, "a build input of every library changed (%s): every unit" % " ".join(build[:3])
    staged = staged_names(changed, generated, overlay_dir)
    hit = [u for u in names if closures_by_unit[u] & staged]
    return hit, "%d changed library files reach %d of %d units" % (len(staged), len(hit), len(names))


def cmd_units(a) -> int:
    """THE UNITS A CHANGE REBUILDS, for the orchestrator's local compile check (lane w590; tools/ops/capi_split.py
    header THE LAPTOP'S PART): one comma line of the units (front included) whose staged closure holds a file changed
    in `git diff <since> <sha>`, then the reason on stderr. The closures are the library build keys' own
    (library_facts: one staging and one walk, core_reach.tree_facts, the walk every library build key and THE SEAM
    REACH read; audit w590a: the lane staged and walked a second way here): run it in a checkout at <sha> whose
    build-written sources exist (bash tools/ops/write_build_sources.sh). Compiles nothing."""
    units, why = units_since(Path(a.repo).resolve(), a.since, a.sha)
    print(",".join(units) if units else "none")
    print("check_tiers units: %s (since %s)" % (why, a.since[:10]), file=sys.stderr)
    return 0


def units_since(repo: Path, since: str, sha: str, target: str = "host", mode: str = "identical"
                ) -> tuple[list[str], str]:
    """cmd_units' answer for one column (the library build keys' own staged closures of TARGET and MODE: a fast column
    holds its fast-only files, which an identical key skips); also tools/ops/unit_store.py decide's (lane w679)."""
    import capi_split
    import core_reach
    import native_testsuite_cache as ntc
    keyed = capi_split.KEY_TOOLCHAIN + core_reach.build_steps()   # what every library build key reads of a step
    changed = []
    for p in changed_files(repo, since, sha):
        # a build step or the pin as the keys read it (capi_split.key_file_bytes: without its comments): a comment-only
        # edit of capi_split.py moves no key, so it rebuilds nothing and is no reason to compile every unit here
        if p in keyed:
            try:
                old, new = (subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{p}"], check=True,
                                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
                            for rev in (since, sha))
                if capi_split.key_file_bytes(p, old) == capi_split.key_file_bytes(p, new):
                    continue
            except (subprocess.CalledProcessError, OSError, ValueError, UnicodeDecodeError):
                pass   # added, removed or unreadable: counted as changed
        changed.append(p)
    m = capi_split.load_map()
    _keys, sets = library_facts(m, target, mode)
    return changed_units(changed, sets, ntc.generated_inputs(), keyed)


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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", default=".")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--sha", required=True)
    s.add_argument("--since", default="")
    s.add_argument("--tier", default="affected", choices=TIERS)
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
    s.add_argument("--all", action="store_true", help="rebuild every unit (check <sha> release --all)")
    s.add_argument("--unit-keys", default="", help="the unit keys verdict_table.py keys wrote (host identical)")
    s.add_argument("--unit-reach", default="", help="the unit reach verdict_table.py keys wrote (THE SEAM REACH)")
    s.add_argument("--lib-facts", default="",
                   help="the library build keys and seams verdict_table.py keys wrote (LIB_FACTS: one staging per job)")
    s.add_argument("--reference", default="",
                   help="the record of the library the C runner's evidence last ran on (the evidence table's "
                        "library-bytes.json): changed-units.txt is decided against it (CHANGED AGAINST THE EVIDENCE)")
    s.add_argument("--system-out", default="",
                   help="write THE STORE KEYS RECORD here (unit_store.write_store_keys), for unit_store.py decide")
    s = sub.add_parser("since")
    s.add_argument("--store", required=True)
    s.add_argument("--set", default="")
    s.add_argument("--tier", default="release")
    s = sub.add_parser("cases")
    s.add_argument("--sha", required=True)
    s.add_argument("--since", default="")
    s.add_argument("--tier", default="affected", choices=TIERS)
    s.add_argument("--adapters", required=True)
    s.add_argument("--units", default="none", help="the units the library rebuilt (lib's changed-units.txt)")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--reference", default="",
                   help="the evidence table's library-bytes.json: the C runner's own files and records are also read "
                        "against its whole replay's commit (ONE REFERENCE FOR THE C RUNNER'S SCOPE)")
    s = sub.add_parser("fast")
    s.add_argument("--out", required=True, help="the directory of fast-run.txt, fast-cover.tsv and fast-identical.tsv")
    s.add_argument("--all", action="store_true", help="every check that can run in place of the cover (a hand run)")
    s.add_argument("--sha", default="", help="also decide whether the change since --since reaches a fast program "
                                             "(OUT/fast-reach.txt; tools/ops/cpu_box_checks_job.sh, lane w503)")
    s.add_argument("--since", default="")
    s = sub.add_parser("units", help="the library units a change since --since reaches (cmd_units; compiles nothing)")
    s.add_argument("--since", required=True)
    s.add_argument("--sha", default="HEAD")
    a = p.parse_args(argv)
    return {"select": cmd_select, "tools": cmd_tools, "lib": cmd_lib, "since": cmd_since,
            "cases": cmd_cases, "fast": cmd_fast, "units": cmd_units}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
