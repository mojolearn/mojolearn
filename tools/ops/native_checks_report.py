#!/usr/bin/env python3
"""Native Mojo checks (TestSuite files): list, summarize and report.

The unit of work is a check NAME: a TestSuite file (lane ts-pilot, 2026-11-22; docs/plans/TESTSUITE_CONVERSION.md).
A file `checks/native_tests/<name>.mojo` (or, for the older standalone checks other checks import, `checks/<name>.mojo`)
whose second line is `# native-check: cpu`, `# native-check: gpu` or `# native-check: cpu gpu` is a check named
`<name>` on those columns: `test_*` functions run by the standard library's `TestSuite` from the file's own `main()`.
The word `release` beside the columns marks a check that only the release tier runs (RELEASE_WORD, release_only).
The names and columns are read from the sources here (no compile). `tools/ops/native_testsuite.sh build` compiles a
column's files as group programs, `run` runs one file as one process, so one crashing check never hides the others;
its `Summary [ ms ] N tests run: P passed , F failed , S skipped` line gives the result file's cases, failed_cases and
skipped. (The registry, its runner and the one `run_<column>` program are gone, lane ts-build 2026-11-22.)

One module serves both runners of the checks, so a results directory from either source reads the same way:

- `tools/ops/cpu_box_checks_job.sh` (CPU column on the rented CPU box, through tools/ops/native_checks_steps.sh):
  `list` gives the matching names (planned.txt), one unit builds the column's programs once, the check slices run
  them and write `results/<check>.txt`, and `summary` writes SUMMARY.md and exits non-zero when any check failed or
  never reported (a failed build is the row `build-<column>`). (`plan`, which dealt the names into a GitHub job
  matrix, went with .github/workflows/native-checks.yml, lane w13-ci 2026-12-12.)
- `tools/ops/native_checks_gpu_job.sh` (GPU column on the rented L40S pod): builds the column's programs once, `list` gives the
  names, the job writes the same `results/<check>.txt` files, and `summary` writes SUMMARY.md.

`report <results-dir>` prints the failing checks grouped by their first error message, so one compile-fix lane gets
one list. Tooling test: tools/test_native_checks_ci.py.

Result file format (written by both runners; `key: value` header lines, then the first error block). `cases`,
`failed_cases` and `skipped` come from the runner's `CHECK <name> column=.. cases=.. failed=.. skipped=..` line:

    check: spectral_prediction
    rc: 1
    seconds: 41
    cases: 6
    failed_cases: 1
    skipped: 0
    maxrss_kb: 3145728          (optional; the GPU job records it from /usr/bin/time -v)
    not_asserted: <line>        (optional; the first `NOT ASSERTED on this build` line the check printed)
    opened: front,linear        (optional; the built libraries the check's process opened, `none` when it opened none,
                                on a device column `cpu:<library>` for the CPU column's beside it: tools/ops/
                                native_testsuite.sh run; read by verdict_table.py CARRIED BY WHAT IT OPENED)
    --- first error ---
    <grep -m5 -B2 -A8 'error:|FAIL' of the check's log>

Python is a testing tool here (AGENTS.md "No Python in the runtime": test controllers are not product execution).
Every command reads small text files; nothing here is a serial loop over expensive units.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import sys
from pathlib import Path

COLUMNS = ("cpu", "gpu")
TIMEOUT_RC = 124  # GNU timeout's status when the per-task limit fired
_ERROR_HEADER = "--- first error ---"
_ERROR_LINE = re.compile(r"\berror:\s*(.*)")
# Normalizes a message for grouping: paths with line/column, hex addresses and numbers vary between sites of one error.
_LOCATION = re.compile(r"(?:[\w./-]+\.(?:mojo|🔥|py|c|h|cpp)):\d+(?::\d+)?")
_NUMBER = re.compile(r"\b0x[0-9a-fA-F]+\b|\b\d+\b")
# The TestSuite summary (std.testing, Mojo 1.2.0): `Summary [ 0.010 ] 3 tests run: 2 passed , 1 failed , 0 skipped`
_SUITE_LINE = re.compile(r"^Summary \[ *[\d.]+ *\] (\d+) tests run: (\d+) passed , (\d+) failed , (\d+) skipped", re.M)
# AN ASSERTION A BUILD CANNOT MAKE (audit w72a-w25, 2026-12-14): a check that skips one of its assertions on this build
# prints a line holding this phrase (raised for w25_pipeline's hand-off counters in the unit front, which it asserts in
# every form since lane w80-handoff-count; no check prints it today, the net stays for the next one); the result keeps
# the first such line (`not_asserted:`) and SUMMARY.md names it on the check's row and in a note, so a pass never reads
# as the whole proof.
NOT_ASSERTED = "NOT ASSERTED on this build"
# TestSuite check files live in checks/native_tests/ and, for the older standalone checks other checks import from
# there, at the top of checks/ (lane ts-b9, 2026-11-22). One name in two directories is refused. tests/native/ holds
# the native checks that import a Python adapter module (an image root's publication): checks/ is the core's own test
# tree and imports nothing from bindings/ (lane SPLIT, 2026-12-05).
# repository-relative: the core's checks are under the import root src/ (2026-12-09, the move under src/)
# src/capi/tests (lane w13-ci, 2026-12-12): the C layer's own Mojo checks, core-compiled, which may import capi/
# (nothing outside src/capi may: tools/ops/check_python_only_in_adapter.py --adapter-imports)
TESTSUITE_DIRS = ("src/checks/native_tests", "src/checks", "tests/native", "src/capi/tests")
# THE MARKED COLUMNS (lane w48-finish, 2026-12-12): COLUMNS are the columns a runner plans (cpu: the CPU box job, gpu:
# the device job); `apple` marks a check that only the Apple Metal column can run (the int8 exact-chunk gate raises on
# any other column by design). No runner plans the apple column yet, so such a check is listed by the cpu and gpu plans
# and summaries as NOT RUN ON THIS COLUMN (other_columns) instead of being invisible.
MARK_COLUMNS = COLUMNS + ("apple",)
# THE RELEASE TIER WORD (2026-12-15; AGENTS.md part 2 "All testing is in verify": the four heavy things are Mojo checks
# run at the release). `release` beside the columns (`# native-check: cpu gpu release`) is not a column: it marks a
# check that only the release tier runs (tools/ops/check_tiers.py select: the affected and main tiers leave it out and
# name it; the release tier and the device jobs, which run only at the release, run it). Such a check needs what a merge
# does not have: two GPUs, model files kept outside the repository, a long trajectory.
RELEASE_WORD = "release"
_SUITE_MARK = re.compile(
    r"\A[^\n]*\n(?:# Copyright[^\n]*\n)?# native-check:((?: (?:cpu|gpu|apple|release))+)[ \t]*\n")


def _marks(root: Path) -> dict[str, tuple[str, list[str]]]:
    """{name: (repo-relative path, the marker's words)} of every TestSuite check file (second line `# native-check:
    <words>`) in TESTSUITE_DIRS. A name marked in two directories is refused."""
    out: dict[str, tuple[str, list[str]]] = {}
    for d in TESTSUITE_DIRS:
        for path in sorted((Path(root) / d).glob("*.mojo")):
            with path.open(errors="replace") as f:
                head = f.readline() + f.readline() + f.readline()  # the marker is line 2, or 3 after a copyright line
            m = _SUITE_MARK.match(head)
            if m:
                if path.stem in out:
                    raise ValueError(f"{path.stem}: a TestSuite file in both {out[path.stem][0]} and {d}/")
                out[path.stem] = (f"{d}/{path.name}", m.group(1).split())
    return out


def testsuite_paths(root: Path) -> dict[str, tuple[str, tuple[bool, ...]]]:
    """{name: (repo-relative path, (cpu, gpu, apple))} of every TestSuite check file (second line `# native-check:
    <columns>`) in TESTSUITE_DIRS, the flags in MARK_COLUMNS order (the release word is no column: release_only)."""
    return {name: (rel, tuple(c in words for c in MARK_COLUMNS)) for name, (rel, words) in _marks(root).items()}


def release_only(root: Path) -> set[str]:
    """The names of the checks marked with RELEASE_WORD: run by the release tier only (module note above)."""
    return {name for name, (_, words) in _marks(root).items() if RELEASE_WORD in words}


def testsuite_checks(root: Path) -> dict[str, tuple[bool, ...]]:
    """{name: (cpu, gpu, apple)} of every TestSuite check file (its second line `# native-check: <columns>`)."""
    return {name: cols for name, (_, cols) in testsuite_paths(root).items()}


def load_checks(root: Path) -> dict[str, tuple[bool, ...]]:
    """{name: (cpu, gpu, apple)} of every check: the TestSuite files."""
    return testsuite_checks(Path(root))


def column_names(checks: dict[str, tuple[bool, ...]], column: str) -> list[str]:
    if column not in COLUMNS:
        raise ValueError(f"column must be one of {COLUMNS}, not {column!r}")
    i = COLUMNS.index(column)
    return sorted(n for n, cols in checks.items() if cols[i])


def other_columns(checks: dict[str, tuple[bool, ...]], column: str) -> dict[str, str]:
    """{name: its marked columns} of the checks no runner plans (marked for none of COLUMNS, e.g. `apple` only): what
    the `column` plan lists as NOT RUN ON THIS COLUMN. A check on the other runnable column is not listed (its own
    job runs it)."""
    if column not in COLUMNS:
        raise ValueError(f"column must be one of {COLUMNS}, not {column!r}")
    run = len(COLUMNS)
    return {n: " ".join(c for c, on in zip(MARK_COLUMNS, cols) if on)
            for n, cols in sorted(checks.items()) if not any(cols[:run])}


def select(tasks: list[str], filters: str) -> list[str]:
    """Names matching any of the comma separated globs. `%` reads as `*` because `tools/nvidia_central.sh submit
    --env` refuses `*` in a value."""
    globs = [g.strip().replace("%", "*") for g in filters.split(",") if g.strip()]
    return sorted(t for t in tasks if any(fnmatch.fnmatchcase(t, g) for g in globs))


def check_line(log_text: str) -> dict:
    """A TestSuite file's `Summary ...` line as {cases, failed_cases, skipped} (empty when the check never reported:
    a crash before the summary)."""
    m = _SUITE_LINE.search(log_text)
    if m:
        return {"cases": int(m.group(1)), "failed_cases": int(m.group(3)), "skipped": int(m.group(4))}
    return {}


_INT_KEYS = ("rc", "seconds", "maxrss_kb", "cases", "failed_cases", "skipped")


def parse_result(path: Path) -> dict:
    """One results/<check>.txt as a dict: task (the check name), rc (int or None), seconds, maxrss_kb, cases,
    failed_cases, skipped, error (block text), first_error."""
    head, _, block = path.read_text(errors="replace").partition(_ERROR_HEADER)
    out: dict = {"task": path.stem, "reused": "", "not_asserted": ""}
    out.update({k: None for k in _INT_KEYS})
    for line in head.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key, value = key.strip(), value.strip()
        if key in ("check", "task") and value:
            out["task"] = value
        elif key in _INT_KEYS:
            try:
                out[key] = int(float(value))
            except ValueError:
                pass
        elif key == "reused":
            # a verdict carried for an unchanged verdict key (the evidence table, tools/ops/verdict_table.py plan):
            # `<sha> <date>` it really ran at; its rc and counts are that run's
            out["reused"] = value
        elif key == "not_asserted":
            out["not_asserted"] = value
    out["error"] = block.strip("\n")
    out["first_error"] = first_error(out["error"], out["rc"])
    return out


#: a TestSuite line of the test's own outcome, or the end of its output (never a failing test's message)
_SUITE_OUTCOME = re.compile(r"^\s*(?:PASS|FAIL|SKIP)\s*\[|^\s*Summary \[|^-{4,}\s*$|^Test suite'|^Running \d+ tests")
_FAIL_HEAD = re.compile(r"^\s*FAIL\s*\[[^\]]*\]\s*(\S+)")


def fail_line(lines: list[str], i: int) -> str:
    """THE FIRST ASSERTION LINE OF THE FAILING TEST (lane w503, 2026-12-18). TestSuite prints `FAIL [ ms ] <test>` and,
    on the lines after it, the error the test raised; the report grouped every such row under `FAIL [ N ] test_run_checks`
    (0.9.1's fast gate: mcrisk_copula, umap_device_checks and gbdt_ordered_ctr_host_check read alike there, the bound and
    the measured value only in each result file). Now: `FAIL <test>: <its first message line>`, the line the check
    raised (a tolerance check says its bound and its measured value there), or the FAIL line alone when no message
    follows it."""
    m = _FAIL_HEAD.match(lines[i])
    name = m.group(1) if m else lines[i].strip()
    for line in lines[i + 1:]:
        if not line.strip():
            continue
        if _SUITE_OUTCOME.search(line):
            break
        return f"FAIL {name}: {line.strip()}"
    return lines[i].strip()


def first_error(block: str, rc: int | None) -> str:
    for line in block.splitlines():
        if line.startswith("CRASHED"):
            return line.strip()
    for line in block.splitlines():
        m = _ERROR_LINE.search(line)
        if m:
            return line.strip()
    lines = block.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().startswith("FAIL"):
            return fail_line(lines, i)
    if rc == TIMEOUT_RC:
        return "TIMEOUT (per-task limit)"
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    if lines:
        return lines[-1]
    return "no error line (see the task log)" if rc else ""


def group_key(message: str) -> str:
    return _NUMBER.sub("N", _LOCATION.sub("<loc>", message)).strip()


def read_results(results_dir: Path) -> list[dict]:
    """Every result in `results_dir` (or its `results/` subdirectory), sorted by task name."""
    base = results_dir / "results" if (results_dir / "results").is_dir() else results_dir
    return sorted((parse_result(p) for p in base.glob("*.txt")), key=lambda r: r["task"])


# (not_run, a NOT RUN row for a linked check on a runner with no C library, went with .github/workflows/native-checks.yml,
# its only writer: lane w13-ci, 2026-12-12)
#: A check that stopped because the MACHINE's disk was full (job cpc1-0101: ten checks, `mojo: error: cannot write to file
#: to filesystem cache since available space(271814656) is not enough to write 464238908 bytes`) says nothing about the
#: check: it is a named DISK row, counted not run (never failed), kept out of the evidence table (verdict_table.ran_rows)
#: so it runs again in the next job, and the job's free-disk guard (cpu_box_checks_job.sh FREE DISK) names the cause.
_DISK_FULL = re.compile(r"cannot write to file to filesystem cache|No space left on device|ENOSPC|Disk quota exceeded")


def disk_full(result: dict) -> bool:
    """True for a non-zero result whose error is the machine's full disk (_DISK_FULL), not the check's."""
    return result["rc"] != 0 and bool(_DISK_FULL.search(result.get("error") or "")
                                      or _DISK_FULL.search(result.get("first_error") or ""))


#: A check whose compile the MACHINE's out-of-memory killer stopped twice (tools/ops/native_testsuite.sh compile_unit
#: writes the line; native_testsuite_groups.py compile retries a first kill at twice its reservation; audit of the
#: per-member peaks, 2026-12-15) says nothing about the check either: an OUT OF MEMORY row, counted not run (never
#: failed), kept out of the evidence table like a DISK row, so it runs again in the next job.
_OUT_OF_MEMORY = re.compile(r"^OUT OF MEMORY: ", re.M)


def out_of_memory(result: dict) -> bool:
    """True for a non-zero result whose compile was killed for memory (_OUT_OF_MEMORY), not the check's."""
    return result["rc"] != 0 and bool(_OUT_OF_MEMORY.search(result.get("error") or ""))


def machine_stopped(result: dict) -> bool:
    """True when the machine, not the check, stopped it (disk_full, out_of_memory): not run, never failed."""
    return disk_full(result) or out_of_memory(result)


def failed(result: dict) -> bool:
    return result["rc"] != 0 and not machine_stopped(result)


def summarize(results: list[dict], planned: list[str] | None = None, notes: list[str] | None = None,
              elsewhere: dict[str, str] | None = None, column: str = "") -> tuple[str, int]:
    """SUMMARY.md text and the number of failing tasks (a planned task without a result counts as MISSING). ELSEWHERE
    ({name: marked columns}, other_columns) is listed as NOT RUN ON THIS COLUMN rows: never passed, never failed."""
    elsewhere = elsewhere or {}
    seen = {r["task"] for r in results}
    missing = sorted(set(planned or []) - seen)
    bad = [r for r in results if failed(r)]
    disk = [r for r in results if disk_full(r)]
    oom = [r for r in results if out_of_memory(r) and not disk_full(r)]
    stopped = len(disk) + len(oom)
    reused = [r for r in results if r.get("reused")]
    # a disk or out-of-memory row is not run (counted with the missing: the job's NOT RUN), never passed, never failed
    lines = [
        "# Native checks",
        "",
        f"checks: {len(results) + len(missing)}  passed: {len(results) - len(bad) - stopped}  failed: {len(bad)}"
        f"  missing: {len(missing) + stopped}  reused: {len(reused)}"
        + (f"  not run on this column: {len(elsewhere)}" if elsewhere else ""),
        "",
    ]
    notes = list(notes or [])
    if disk:
        notes.append(f"DISK: {len(disk)} checks stopped on the machine's full disk (not run, not a check failure; they "
                     f"run again in the next job): {', '.join(r['task'] for r in disk)}")
    if oom:
        notes.append(f"OUT OF MEMORY: {len(oom)} checks whose compile the machine's out-of-memory killer stopped twice "
                     f"(not run, not a check failure; they run again in the next job): "
                     f"{', '.join(r['task'] for r in oom)}")
    partial = [r for r in results if r.get("not_asserted")]
    if partial:
        notes.append(f"NOT ASSERTED: {len(partial)} checks skipped an assertion this build cannot make (named on their "
                     f"rows): {', '.join(r['task'] for r in partial)}")
    lines += [f"- {n}" for n in notes]
    if notes:
        lines.append("")
    lines += ["| check | rc | seconds | cases | failed cases | first error |", "|---|---|---|---|---|---|"]
    order = sorted(results, key=lambda r: (not failed(r), r["task"]))

    def cell(v):
        return "" if v is None else v

    for r in order:
        msg = r["first_error"].replace("|", "\\|")[:200]
        if disk_full(r):
            msg = "DISK FULL (not run): " + msg
        elif out_of_memory(r):
            msg = "OUT OF MEMORY (not run): " + msg
        elif r.get("not_asserted") and not failed(r):
            msg = r["not_asserted"].replace("|", "\\|")[:200]
        if r.get("reused"):
            # never read as a fresh run: the verdict and the sha it really ran at
            msg = f"reused from {r['reused'][:40]}" + (f": {msg}" if msg else "")
        rc = "none" if r["rc"] is None else r["rc"]
        lines.append(f"| {r['task']} | {rc} | {cell(r['seconds'])} | {cell(r['cases'])} | {cell(r['failed_cases'])}"
                     f" | {msg} |")
    for name in missing:
        lines.append(f"| {name} | MISSING |  |  |  | no result file (the build failed, or the shard died or never ran it) |")
    for name, marks in elsewhere.items():
        lines.append(f"| {name} | NOT RUN ON THIS COLUMN |  |  |  | marked `{marks}` only; this job runs the "
                     f"{column or 'other'} column and no runner plans `{marks}` yet |")
    return "\n".join(lines) + "\n", len(bad) + len(missing) + stopped


def report(results: list[dict]) -> str:
    """Failing tasks grouped by normalized first error, largest group first."""
    groups: dict[str, list[dict]] = {}
    disk = [r["task"] for r in results if disk_full(r)]
    oom = [r["task"] for r in results if out_of_memory(r) and not disk_full(r)]
    for r in results:
        if failed(r):
            groups.setdefault(group_key(r["first_error"]), []).append(r)
    head = ([f"DISK: {len(disk)} checks stopped on the machine's full disk (not run, not a check failure): "
             + ", ".join(disk), ""] if disk else [])
    head += ([f"OUT OF MEMORY: {len(oom)} checks whose compile the machine's out-of-memory killer stopped twice (not "
              "run, not a check failure): " + ", ".join(oom), ""] if oom else [])
    if not groups:
        stopped = len(disk) + len(oom)
        tail = f"all {len(results) - stopped} other checks passed" if stopped else f"all {len(results)} checks passed"
        return "\n".join(head + [tail]) + "\n"
    out = head + [f"{sum(len(v) for v in groups.values())} of {len(results)} checks failed, {len(groups)} distinct "
                  "first errors", ""]
    for key, rs in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        out.append(f"## {len(rs)} x {key}")
        for r in rs:
            out.append(f"  {r['task']} (rc {r['rc']}): {r['first_error'][:240]}")
        out.append("")
    return "\n".join(out)


def only_named(tasks: list[str], filter_file: str | None) -> list[str]:
    """`tasks` limited to the names of `filter_file` (one a line: the per-change tier's selection,
    tools/ops/check_tiers.py; a file, since 881 names do not fit an --env value); unchanged without one."""
    if not filter_file:
        return tasks
    allowed = {ln.strip() for ln in Path(filter_file).read_text().splitlines() if ln.strip()}
    return [t for t in tasks if t in allowed]


def _names(a) -> list[str]:
    return only_named(select(column_names(load_checks(Path(a.root)), a.column), a.filter), a.filter_file)


def _cmd_list(a) -> int:
    """The matching names, one a line; nothing at all when none match (an empty file: the box job tests `-s`)."""
    names = _names(a)
    if names:
        print("\n".join(names))
    return 0


def _cmd_testsuite(a) -> int:
    """The TestSuite check files of a column (filtered), one `<name> <path>` per line: what
    tools/ops/native_testsuite.sh builds and runs."""
    paths = testsuite_paths(Path(a.root))
    suites = {name: cols for name, (_, cols) in paths.items()}
    for name in only_named(select(column_names(suites, a.column), a.filter), a.filter_file):
        print(name, paths[name][0])
    return 0


def _cmd_elsewhere(a) -> int:
    """One line naming the checks no runner plans (other_columns), for the plan's log; nothing when there are none."""
    other = other_columns(load_checks(Path(a.root)), a.column)
    if other:
        print(f"{len(other)} checks not run on this column (no runner plans their column): "
              + ", ".join(f"{n} ({marks})" for n, marks in other.items()))
    return 0


def _cmd_summary(a) -> int:
    planned = None
    if a.planned:
        planned = [ln.strip() for ln in Path(a.planned).read_text().splitlines() if ln.strip()]
    notes = [ln.rstrip() for ln in Path(a.notes).read_text().splitlines() if ln.strip()] if a.notes else None
    elsewhere = other_columns(load_checks(Path(a.root)), a.column) if a.column else None
    text, n_bad = summarize(read_results(Path(a.results_dir)), planned, notes, elsewhere, a.column or "")
    Path(a.out).write_text(text)
    print(text.splitlines()[2])
    return 1 if n_bad else 0


def _cmd_result(a) -> int:
    """Write results/<check>.txt from one run's log: the header (rc, seconds, the CHECK line's counts) and the first
    error block. Used by both runners so the format has one writer."""
    log = Path(a.log).read_text(errors="replace") if Path(a.log).exists() else ""
    head = [f"check: {a.check}", f"rc: {a.rc}", f"seconds: {a.seconds}"]
    for key, value in check_line(log).items():
        head.append(f"{key}: {value}")
    if a.maxrss_kb:
        head.append(f"maxrss_kb: {a.maxrss_kb}")
    if a.opened:
        head.append(f"opened: {a.opened}")
    lines = log.splitlines()
    skipped_proof = next((ln.strip() for ln in lines if NOT_ASSERTED in ln), "")
    if skipped_proof:
        head.append(f"not_asserted: {skipped_proof[:300]}")
    picks: list[int] = []
    for i, line in enumerate(lines):
        if "error:" in line or line.lstrip().startswith(("FAIL", "CRASHED")):
            picks.append(i)
            if len(picks) == 5:
                break
    block: list[str] = []
    if picks:
        keep: set[int] = set()
        for i in picks:
            keep.update(range(max(0, i - 2), min(len(lines), i + 9)))
        block = [lines[i] for i in sorted(keep)]
    else:
        block = lines[-15:]
    out = Path(a.out_dir) / f"{a.check}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(head) + "\n" + _ERROR_HEADER + "\n" + "\n".join(block) + "\n")
    return 0


def _cmd_report(a) -> int:
    results = read_results(Path(a.results_dir))
    sys.stdout.write(report(results))
    return 1 if any(r["rc"] != 0 for r in results) else 0   # a disk row is not green either


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("list", "testsuite", "elsewhere"):
        s = sub.add_parser(name)
        s.add_argument("--root", default=".", help="repository root (holds src/checks/native_tests/)")
        s.add_argument("--column", default="cpu", choices=COLUMNS)
        s.add_argument("--filter", default="*", help="comma separated globs over check names")
        s.add_argument("--filter-file", dest="filter_file", default="",
                       help="file of check names, one a line: only those (with --filter)")
    s = sub.add_parser("summary")
    s.add_argument("results_dir")
    s.add_argument("--out", default="SUMMARY.md")
    s.add_argument("--planned", help="file of planned check names; a planned check without a result is MISSING")
    s.add_argument("--notes", help="file of lines to list under the counts (host, cores, memory, peak RSS)")
    s.add_argument("--column", choices=COLUMNS, default="",
                   help="the job's column: list the checks no runner plans (other_columns) as NOT RUN ON THIS COLUMN")
    s.add_argument("--root", default=".", help="repository root, read with --column")
    s = sub.add_parser("result")
    s.add_argument("check")
    s.add_argument("--log", required=True)
    s.add_argument("--rc", type=int, required=True)
    s.add_argument("--seconds", type=int, required=True)
    s.add_argument("--maxrss-kb", dest="maxrss_kb", type=int)
    s.add_argument("--opened", default="", help="the built libraries the check's process opened (a comma list, or none)")
    s.add_argument("--out-dir", required=True)
    s = sub.add_parser("report")
    s.add_argument("results_dir")
    a = p.parse_args(argv)
    cmds = {"testsuite": _cmd_testsuite, "list": _cmd_list, "elsewhere": _cmd_elsewhere, "summary": _cmd_summary, "result": _cmd_result, "report": _cmd_report}
    return cmds[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
