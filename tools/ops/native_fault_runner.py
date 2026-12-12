#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE NATIVE FAULT ARMS, RUN WITHOUT THE OLD PYTHON HARNESS (lane verify-in-core, 2026-12-08; Andrew: "MOVE
EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE").

Every row of the `.checks` listings (tools/identity_lanes/*.checks: `<driver>\\t<patch>`, a native Mojo check driver
and a sabotage patch of one arithmetic step) is a fault arm: the driver must PASS on the clean tree and FAIL with the
patch applied (CAUGHT); NOT-SEEN (passes sabotaged), BROKEN-ARM (no build or a signal), CLEAN-<status> (the clean
driver does not pass), NOAPPLY (the patch does not apply) are failures. Until this tool, the rows ran through
tools/algos_lane_check.py, the old harness's lane check (`--native-faults`), and the family listings only beside their
old Python lanes; this runs every row of every listing on its own (the same build flags, worktrees and verdicts: the
functions below are algos_lane_check.py's native-fault part, moved).

    python3 tools/ops/native_fault_runner.py [--checks FILE ...] [--column cpu|gpu] [--rows TEXT] [--jobs N] [--out DIR]

Default listings: every tools/identity_lanes/*.checks (native_faults_apple.checks on the Apple GPU column only: pass it
with --checks there). A row's column is its driver's `# native-check:` words, or the row's `# column:` note.
Parallel plan: one worker per core of this allocation (affinity / cgroup), each with its own scratch worktree at HEAD
prepared once; rows sorted by driver so a worker builds a driver's clean binary once; one compiler thread per unit.
Prints one `NATIVE-FAULT <verdict> <driver> <patch>` line per row and `RESULT: PASS|FAIL (<caught> of <rows> caught)`;
exit 0 only when every row is CAUGHT.
"""
import argparse
import os
import platform
import queue
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LISTINGS = ROOT / "tools" / "identity_lanes"
APPLE_ONLY = "native_faults_apple.checks"


class Fail(Exception):
    pass


def native_columns(driver, root=ROOT / "src"):  # driver: import-root-relative
    """The columns a driver runs on: the words of its `# native-check: <cpu|gpu|cpu gpu>` line in its first lines
    (the native checks' own marker, tools/ops/native_checks_report.py), else `("cpu",)`."""
    with open(Path(root) / driver, errors="replace") as fh:
        head = [next(fh, "") for _ in range(3)]
    for line in head:
        if line.strip().startswith("# native-check:"):
            words = tuple(w for w in line.split(":", 1)[1].split() if w in ("cpu", "gpu"))
            if words:
                return words
    return ("cpu",)


def native_rows(listing):
    """[(driver, patch, line number, columns)] of a .checks file. A row's columns are the driver's (`native_columns`)
    unless the row ends with a `# column: cpu` or `# column: gpu` comment."""
    rows = []
    for n, line in enumerate(Path(listing).read_text().splitlines(), 1):
        body, _, note = line.partition("#")
        parts = [x.strip() for x in body.split("\t") if x.strip()]
        if len(parts) != 2:
            if parts:
                raise Fail(f"{Path(listing).name}:{n}: a row is `<driver>\\t<patch>`, not {body.strip()!r}")
            continue
        for x in parts:
            if not (ROOT / "src" / x).is_file():  # rows are import-root-relative (the sources under src/)
                raise Fail(f"{Path(listing).name}:{n} lists {x}, which does not exist")
        tag = note.strip()
        cols = (tag.split(":", 1)[1].strip(),) if tag.startswith("column:") else native_columns(parts[0])
        rows.append((parts[0], parts[1], f"{Path(listing).stem}-{n}", cols))
    return rows


def native_flags(column):
    """The column's native-check defines and target: the same words as tools/ops/native_testsuite.sh `column_flags`
    (identical, plus MOJOLEARN_COLUMN_CPU=1 on the host column or MOJOLEARN_RESIDENT_UPLOAD_COUNT=1 on the device
    column; the wheel's x86-64-v3 baseline on x86_64). NC_DEFINES / NC_TARGET override, as there."""
    d = "-D MOJOLEARN_NUMERIC_IDENTICAL=1 " + (
        "-D MOJOLEARN_COLUMN_CPU=1" if column == "cpu" else "-D MOJOLEARN_RESIDENT_UPLOAD_COUNT=1")
    t = ("--target-cpu x86-64-v3 --target-features +avx,+avx2,+bmi,+bmi2,+cx16,+f16c,+fma,+lzcnt,+movbe,+popcnt,"
         "+sahf,+sse3,+sse4.1,+sse4.2,+ssse3,+xsave") if platform.machine() == "x86_64" else ""
    return os.environ.get("NC_DEFINES", d), os.environ.get("NC_TARGET", t)


def host_cores():
    """The cores this process may use (the cgroup / affinity allocation, not the host's visible count)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS has no affinity call
        return os.cpu_count() or 1


_GIT = threading.Lock()


class Worker:
    """One worker: its own scratch worktree at HEAD, prepared once; rows run in it one after another."""

    def __init__(self, k, out, head, column):
        self.k, self.column = k, column
        self.dir = Path(out) / f"worker-{k}"
        self.tree = self.dir / "tree"
        self.log = self.dir / "worker.log"
        self.head = head
        self.clean = {}  # driver -> (status, why), built and run once on this worker's clean tree
        self.prefix = ["pixi", "run", "--manifest-path", str(ROOT / "pixi.toml")]

    def sh(self, command, log, env=None):
        with open(log, "a") as fh:
            fh.write(f"\n$ {command}\n")
            fh.flush()
            return subprocess.run(self.prefix + ["bash", "-c", f"cd {shlex.quote(str(self.tree))} && {command}"],
                                  cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode

    def prepare(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        with _GIT:  # git worktree add shares the tree's administrative files
            rc = subprocess.run(["git", "worktree", "add", "--detach", "--force", str(self.tree), self.head],
                                cwd=ROOT, capture_output=True).returncode
        if rc:
            raise Fail(f"worker {self.k}: git worktree add failed")
        for step in ("python tools/generated_sources.py prepare --repo .",
                     # the AnnData / MuData tables the planner embeds (gitignored; extras-into-core audit 2026-12-09)
                     "python tools/ops/embed_framework_tables.py",
                     "if [ -f tools/fixture_packs.py ]; then python tools/fixture_packs.py unpack; fi"):
            if self.sh(step, self.log):
                raise Fail(f"worker {self.k}: `{step}` failed; see {self.log}")

    def remove(self):
        with _GIT:
            subprocess.run(["git", "worktree", "remove", "--force", str(self.tree)], cwd=ROOT, capture_output=True)

    def driver(self, driver, log, why):
        """(status, why): PASS, FAIL (built, ran, exited nonzero) or BROKEN (no build, or a signal)."""
        defines, target = native_flags(self.column)
        exe = self.dir / (driver.replace("/", "__") + ".bin")
        env = dict(os.environ, MOJOLEARN_NUMERIC_MODE="identical")
        env.pop("MACOSX_DEPLOYMENT_TARGET", None)
        jobs = os.environ.get("MOJOLEARN_COMPILE_JOBS") or "1"   # one compiler thread per unit (AGENTS.md "Compiles")
        with open(log, "a") as fh:
            fh.write(f"\n[{why}]\n")
        # the import root src/, then the repository root (bench/); the driver and the patch are import-root-relative
        src_driver = shlex.quote("src/" + driver)
        rc = self.sh(f"mojo build -j {jobs} {defines} {target} -I src -I . -o {shlex.quote(str(exe))} {src_driver}",
                     log, env)
        if rc:
            return "BROKEN", f"did not build (exit {rc})"
        rc = self.sh(f"exec {shlex.quote(str(exe))}", log, env)
        if rc < 0 or rc > 128:
            return "BROKEN", f"killed by a signal (exit {rc})"
        return ("PASS", "exit 0") if rc == 0 else ("FAIL", f"exit {rc}")

    def row(self, driver, patch, n):
        """One row's verdict: CAUGHT, NOT-SEEN, BROKEN-ARM, CLEAN-<status>, NOAPPLY; a patch that does not reverse
        stops the run."""
        log = self.dir / f"row-{n}.log"
        if driver not in self.clean:
            self.clean[driver] = self.driver(driver, log, "clean")
        status, why = self.clean[driver]
        if status != "PASS":
            return f"CLEAN-{status}", why
        # a patch's paths are import-root-relative: applied with --directory=src (2026-12-09, the move under src/)
        p = shlex.quote("src/" + patch)
        if self.sh(f"git apply --directory=src --check {p} && git apply --directory=src {p}", log):
            return "NOAPPLY", "the patch does not apply to HEAD"
        try:
            sab, sab_why = self.driver(driver, log, f"sabotaged by {patch}")
        finally:
            reversed_ok = self.sh(f"git apply --directory=src -R {p} && git diff --quiet", log) == 0
        if not reversed_ok:
            raise Fail(f"worker {self.k}: {patch} did not reverse to the clean tree; see {log}")
        return {"FAIL": "CAUGHT", "PASS": "NOT-SEEN", "BROKEN": "BROKEN-ARM"}[sab], sab_why


def run(listings, column, rows_filter, jobs, out):
    rows = []
    for listing in listings:
        rows += [(d, p, n) for d, p, n, cols in native_rows(listing)
                 if column in cols and (not rows_filter or rows_filter in d or rows_filter in p)]
    if not rows:
        raise Fail(f"no {column} row selected")
    rows.sort(key=lambda r: r[0])   # one driver's rows together, so a worker reuses its clean build
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    work = queue.Queue()
    for r in rows:
        work.put(r)
    workers = max(1, min(jobs or host_cores(), len(rows)))
    print(f"native faults: {len(rows)} {column} row(s) of {len(listings)} listing(s) at {head[:10]}, "
          f"{workers} worker(s), out={out}", flush=True)
    verdicts = {}

    def run_worker(k):
        w = Worker(k, out, head, column)
        try:
            w.prepare()
            while True:  # driver-loop: over the queue's rows
                try:
                    d, p, n = work.get_nowait()
                except queue.Empty:
                    return
                v, why = w.row(d, p, n)
                verdicts[(d, p, n)] = v
                print(f"NATIVE-FAULT {v} {d} {p} ({why}; {w.dir}/row-{n}.log)", flush=True)
        finally:
            w.remove()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in [pool.submit(run_worker, k) for k in range(workers)]:
            f.result()
    caught = sum(1 for v in verdicts.values() if v == "CAUGHT")
    ok = caught == len(rows)
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({caught} of {len(rows)} caught)", flush=True)
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checks", action="append", default=[], metavar="FILE",
                    help="a .checks listing (repeatable; default every tools/identity_lanes/*.checks but %s)"
                         % APPLE_ONLY)
    ap.add_argument("--column", choices=("cpu", "gpu"), default="cpu", help="the rows of this column (default cpu)")
    ap.add_argument("--rows", default="", help="only rows whose driver or patch contains this")
    ap.add_argument("--jobs", type=int, default=0, help="workers (default: the cores this process may use)")
    ap.add_argument("--out", default="", help="default ~/mojolearn-evidence/native-faults/<stamp>")
    a = ap.parse_args(argv)
    listings = [Path(x) for x in a.checks] or sorted(p for p in LISTINGS.glob("*.checks") if p.name != APPLE_ONLY)
    out = Path(a.out or Path.home() / "mojolearn-evidence" / "native-faults" / time.strftime("%Y%m%dT%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        return run(listings, a.column, a.rows, a.jobs, out)
    except Fail as e:
        print(f"native_fault_runner: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
