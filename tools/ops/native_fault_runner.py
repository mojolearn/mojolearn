#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE NATIVE FAULT ARMS, RUN WITHOUT THE OLD PYTHON HARNESS (lane verify-in-core, 2026-12-08; Andrew: "MOVE
EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE").

Every row of the `.checks` listings (tools/identity_lanes/*.checks: `<driver>\\t<patch>`, a native Mojo check driver
and a sabotage patch of one arithmetic step) is a fault arm: the driver must PASS on the clean tree and FAIL with the
patch applied (CAUGHT; a row may name a define instead, `<driver>\\t-D MOJOLEARN_<X>=1`: _DEFINE_ARM); NOT-SEEN (passes sabotaged), BROKEN-ARM (no build or a signal), CLEAN-<status> (the clean
driver does not pass), NOAPPLY (the patch does not apply) are failures. Until this tool, the rows ran through
tools/algos_lane_check.py, the old harness's lane check (`--native-faults`), and the family listings only beside their
old Python lanes; this runs every row of every listing on its own (the same build flags, worktrees and verdicts: the
functions below are algos_lane_check.py's native-fault part, moved).

    python3 tools/ops/native_fault_runner.py [--checks FILE ...] [--column cpu|gpu] [--rows TEXT] [--jobs N] [--out DIR]
                                             [--lib-dir DIR] [--whole-core]

Default listings: every tools/identity_lanes/*.checks (native_faults_apple.checks on the Apple GPU column only: pass it
with --checks there). A row's column is its driver's `# native-check:` words, or the row's `# column:` note.
Parallel plan: one worker per core of this allocation (affinity / cgroup), each with its own scratch worktree at HEAD
prepared once; rows sorted by driver so a worker builds a driver's clean binary once; one compiler thread per unit.
Prints one `NATIVE-FAULT <verdict> <driver> <patch>` line per row and `RESULT: PASS|FAIL (<caught> of <rows> caught)`;
exit 0 only when every row is CAUGHT.

THE UNIT FRONT (lane w44-unit-checks, 2026-12-13; tools/ops/check_overlay.py). A driver is compiled the way the native
checks are: against the check tree of its worker's tree (the split library's stage over src/), so it holds its own
imports and the front's resolver, never every family (a driver that made a state by name compiled the whole product,
19.6 to 25.4 GB and 25 to 85 minutes, once clean and once per patch). A driver that reaches the split runtime runs from
its run directory beside the built unit libraries: the clean run beside --lib-dir (default MOJOLEARN_LIB_DIR, else
build/capi: the column's split library), a sabotaged run beside a scratch copy of it in which ONLY the libraries whose
staged closure holds a patched file are rebuilt from the patched tree (`capi_split.py build --units`: usually one unit;
the front too when a unit is rebuilt and the file is also the front's; never the front alone, whose code the driver
compiles itself and whose file it never loads), the others hard links of the built ones. The flags and library names
are tools/ops/native_testsuite.sh's (`flags`, `lib`: the column's C library flags), so the driver's copy of the front
code matches the units it opens. So a sabotaged core file still
reaches the driver wherever it runs (in the program, or in the unit that compiles it), and a row compiles one unit, not
the product. --whole-core keeps the old form (every driver against src/, no library), until the front form is measured.
"""
import argparse
import os
import queue
import re
import shlex
import shutil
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


def _linked(driver):
    """A LINKED driver (2026-12-16): a check of tests/native, named repository-root-relative (`tests/native/<x>.mojo`),
    which reaches the product through the column's BUILT library as every language does (tools/ops/native_testsuite.sh
    THE LINKED CHECKS): compiled against an include root of checks/, mojo_api/ and tests/native as `native` only, linked
    against the clean library or, sabotaged, against a scratch copy with every library the patch reaches rebuilt
    (`Worker.linked`). Every other driver is import-root-relative (under src/)."""
    return driver.startswith("tests/")


def _target_words(flags):
    """The column's target words of its check flags, its defines left out: a linked driver compiles no core."""
    out, skip = [], False
    for w in flags.split():
        if skip:
            skip = False
        elif w == "-D":
            skip = True
        elif not w.startswith("-D"):
            out.append(w)
    return " ".join(out)


def native_columns(driver, root=None):  # driver: import-root-relative, or repository-root-relative when `_linked`
    """The columns a driver runs on: the words of its `# native-check: <cpu|gpu|cpu gpu>` line in its first lines
    (the native checks' own marker, tools/ops/native_checks_report.py), else `("cpu",)`."""
    root = root or (ROOT if _linked(driver) else ROOT / "src")
    with open(Path(root) / driver, errors="replace") as fh:
        head = [next(fh, "") for _ in range(3)]
    for line in head:
        if line.strip().startswith("# native-check:"):
            words = tuple(w for w in line.split(":", 1)[1].split() if w in ("cpu", "gpu"))
            if words:
                return words
    return ("cpu",)


#: A DEFINE ARM (lane w50-tools, wave48-mainonly-programs: gemm_int15_tuned_check's five sabotage arms were pixi tasks
#: only, `-D MOJOLEARN_<X>_SABOTAGE=1` on the clean driver, run by nothing): a row's second column may be such a define
#: instead of a patch. The driver is built with it and must FAIL, as with a patch. A define reaches only the program it
#: is compiled into, never the built unit libraries, so a define arm is always built whole-core (against src/).
_DEFINE_ARM = re.compile(r"-D\s*MOJOLEARN_[A-Z0-9_]+(?:=[A-Za-z0-9_.]+)?")


def native_rows(listing):
    """[(driver, patch, line number, columns)] of a .checks file. A row's columns are the driver's (`native_columns`)
    unless the row ends with a `# column: cpu` or `# column: gpu` comment."""
    rows = []
    for n, line in enumerate(Path(listing).read_text().splitlines(), 1):
        body, _, note = line.partition("#")
        parts = [x.strip() for x in body.split("\t") if x.strip()]
        if len(parts) != 2:
            if parts:
                raise Fail(f"{Path(listing).name}:{n}: a row is `<driver>\\t<patch>` or `<driver>\\t-D <DEFINE>`, "
                           f"not {body.strip()!r}")
            continue
        if parts[1].startswith("-D") and not _DEFINE_ARM.fullmatch(parts[1]):
            raise Fail(f"{Path(listing).name}:{n}: a define arm is `-D MOJOLEARN_<NAME>[=<value>]`, not {parts[1]!r}")
        for i, x in enumerate(parts[:1] if _DEFINE_ARM.fullmatch(parts[1]) else parts):
            # rows are import-root-relative (the sources under src/); a linked driver repository-root-relative
            base = ROOT if i == 0 and _linked(x) else ROOT / "src"
            if not (base / x).is_file():
                raise Fail(f"{Path(listing).name}:{n} lists {x}, which does not exist")
        tag = note.strip()
        cols = (tag.split(":", 1)[1].strip(),) if tag.startswith("column:") else native_columns(parts[0])
        rows.append((parts[0], parts[1], f"{Path(listing).stem}-{n}", cols))
    return rows


def _testsuite(*args):
    """One line of tools/ops/native_testsuite.sh (`flags` / `lib`), split into words."""
    try:
        return subprocess.run(["bash", str(ROOT / "tools/ops/native_testsuite.sh")] + list(args), cwd=ROOT,
                              check=True, capture_output=True, text=True).stdout.split()
    except subprocess.CalledProcessError as e:
        raise Fail(f"tools/ops/native_testsuite.sh {' '.join(args)} failed: {(e.stderr or e.stdout).strip()[-300:]}")


def native_flags(column):
    """The column's native-check compile flags, one string: tools/ops/native_testsuite.sh `flags <column>` (its
    column_flags: the column's C library flags, capi_build.sh --print-flags, plus the device column's check define;
    NC_DEFINES / NC_TARGET override there) less its `-j` word, which the build line names itself. Audit w46-build: this
    was a copy of the defines and the x86-64-v3 pin, with no device target, so a driver's copy of the front code could
    differ from the units it opens; one definition now."""
    words = _testsuite("flags", column)
    return " ".join(words[2:] if words[:1] == ["-j"] else words)


def library_names(column):
    """(the split library's target for capi_split.py build, the column's front library file name): tools/ops/
    native_testsuite.sh `lib <column>` (its lib_target and front_lib: the names the checks open)."""
    words = _testsuite("lib", column)
    return words[0], words[-1]


def scratch_library(base, scratch, rebuilt, front_name):
    """`scratch` holding the built library of `base` but the files of the libraries in `rebuilt` (names as capi_split
    builds them: "front" or a unit), which a `capi_split.py build --units` writes next: every other library a hard link
    (a copy across file systems), the manifests (units.json, peaks.tsv) copies, since that build rewrites them in place.
    A rebuilt library's old file is left out, so no write of the build reaches the built one through a link."""
    suffix = front_name[len("libmojolearn_core"):]
    skip = {front_name if r == "front" else f"libmojolearn_unit_{r}{suffix}" for r in rebuilt}
    Path(scratch).mkdir(parents=True, exist_ok=True)
    for f in Path(base).iterdir():
        if not f.is_file() or f.name in skip:
            continue
        dst = Path(scratch) / f.name
        if f.name in ("units.json", "peaks.tsv"):
            shutil.copy2(f, dst)
            continue
        try:
            os.link(f, dst)
        except OSError:
            shutil.copy2(f, dst)


def host_cores():
    """The cores this process may use (the cgroup / affinity allocation, not the host's visible count)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS has no affinity call
        return os.cpu_count() or 1


_GIT = threading.Lock()


class Worker:
    """One worker: its own scratch worktree at HEAD, prepared once; rows run in it one after another."""

    def __init__(self, k, out, head, column, lib_dir=None, whole_core=False):
        self.k, self.column = k, column
        # absolute: every command runs after `cd` into the worker's tree, and a front driver finds the units from the
        # path it was started by
        self.dir = (Path(out) / f"worker-{k}").resolve()
        self.tree = self.dir / "tree"
        self.stage = self.dir / "tsstage"    # the check tree of this worker's tree as it stands (THE UNIT FRONT)
        self.log = self.dir / "worker.log"
        self.head = head
        self.clean = {}  # driver -> (status, why), built and run once on this worker's clean tree
        self.prefix = ["pixi", "run", "--manifest-path", str(ROOT / "pixi.toml")]
        self.lib_dir = Path(lib_dir or os.environ.get("MOJOLEARN_LIB_DIR") or ROOT / "build" / "capi").resolve()
        self.whole_core = whole_core
        self.target, self.front = library_names(column)
        self.flags = native_flags(column)   # read once per worker (one bash call), the same words for every row

    def staged(self, log):
        """The check tree of this worker's tree as it stands now (clean or patched): its own tools/ops/check_overlay.py,
        so the stage is the tree's own capi_split.py over its own sources."""
        if self.sh(f"python tools/ops/check_overlay.py stage --dest {shlex.quote(str(self.stage))}", log):
            raise Fail(f"worker {self.k}: the check tree could not be staged; see {log}")

    def loads_units(self, driver, log):
        """Whether `driver`'s closure in the staged check tree reaches the split runtime (it opens unit libraries)."""
        return self.sh(f"python tools/ops/check_overlay.py reaches --tree {shlex.quote(str(self.stage))} "
                       f"{shlex.quote('src/' + driver)}", log) == 0

    def holders(self, patch, log):
        """The libraries of the split build (front, units) whose staged closure holds a file `patch` changes."""
        import check_overlay  # tools/ops (this file's directory is on the path when run as a script)
        files = check_overlay.patched_files((ROOT / "src" / patch).read_text(errors="replace"))
        out = self.dir / "holders.txt"
        rc = self.sh(f"python tools/ops/check_overlay.py holders --tree {shlex.quote(str(self.stage))} "
                     f"--files {shlex.quote(','.join(files))} > {shlex.quote(str(out))}", log)
        if rc:
            raise Fail(f"worker {self.k}: the libraries {patch} reaches could not be read; see {log}")
        return out.read_text().split()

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

    def whole(self, driver):
        """Whether `driver` compiles whole-core: --whole-core, or a driver the native checks keep whole-core on this
        column (native_testsuite_groups.py whole_core_reason: a reader of the resident upload counters on the device
        column, which the built units never note; audit w46-build: the runner ran such a driver in the front form). A
        linked driver never: it links the library."""
        if _linked(driver):
            return False
        if self.whole_core:
            return True
        import native_testsuite_groups as ntg   # tools/ops (this file's directory is on the path when run as a script)
        text = (ROOT / "src" / driver).read_text(errors="replace")
        return bool(ntg.whole_core_reason(self.column, Path(driver).stem, text))

    def driver(self, driver, log, why, lib_dir=None, staged=False, define=""):
        """(status, why): PASS, FAIL (built, ran, exited nonzero) or BROKEN (no build, or a signal). THE UNIT FRONT
        (module note): compiled against the check tree (staged now unless `staged`), run from its run directory beside
        `lib_dir` (default --lib-dir) when it opens unit libraries; --whole-core: against src/, run alone. DEFINE (a
        define arm, _DEFINE_ARM): added to the build line, always whole-core. A linked driver: `linked`."""
        if _linked(driver):
            return self.linked(driver, log, why, lib_dir)
        exe = self.dir / (driver.replace("/", "__") + ".bin")
        env = dict(os.environ, MOJOLEARN_NUMERIC_MODE="identical")
        env.pop("MACOSX_DEPLOYMENT_TARGET", None)
        jobs = os.environ.get("MOJOLEARN_COMPILE_JOBS") or "1"   # one compiler thread per unit (AGENTS.md "Compiles")
        with open(log, "a") as fh:
            fh.write(f"\n[{why}]\n")
        # the import root (src/, or the check tree), then the repository root (bench/); the driver and the patch are
        # import-root-relative
        root, run, whole = "src", exe, bool(define) or self.whole(driver)
        if not whole:
            if not staged:
                self.staged(log)
            root = str(self.stage)
        src_driver = shlex.quote(f"{root}/{driver}")
        rc = self.sh(f"mojo build -j {jobs} {self.flags} {define} -I {shlex.quote(root)} -I . "
                     f"-o {shlex.quote(str(exe))} {src_driver}", log, env)
        if rc:
            return "BROKEN", f"did not build (exit {rc})"
        if not whole and self.loads_units(driver, log):
            lib = Path(lib_dir or self.lib_dir)
            if not (lib / self.front).is_file():
                return "BROKEN", f"opens the built unit libraries and {lib} has no {self.front} (--lib-dir)"
            import check_overlay
            run = check_overlay.run_dir(exe, self.dir / "run", lib, self.front, check_overlay.unit_names())
            env["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib), str(ROOT / ".pixi" / "envs" / "default" / "lib")]
                                                     + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
        rc = self.sh(f"exec {shlex.quote(str(run))}", log, env)
        if rc < 0 or rc > 128:
            return "BROKEN", f"killed by a signal (exit {rc})"
        return ("PASS", "exit 0") if rc == 0 else ("FAIL", f"exit {rc}")

    def linked(self, driver, log, why, lib_dir=None):
        """(status, why) of a LINKED driver (`_linked`), compiled as tools/ops/native_testsuite.sh `link_compile`
        compiles it: an include root holding only this worker tree's src/checks, src/mojo_api and tests/native (as the
        package `native`), the column's target words and no define, linked against the column's front library in
        `lib_dir` (default --lib-dir: the clean library; a sabotaged row's scratch copy) with -rpath to it and to the
        Mojo runtime; run from this worker's tree."""
        exe = self.dir / (driver.replace("/", "__") + ".bin")
        env = dict(os.environ, MOJOLEARN_NUMERIC_MODE="identical")
        env.pop("MACOSX_DEPLOYMENT_TARGET", None)
        jobs = os.environ.get("MOJOLEARN_COMPILE_JOBS") or "1"   # one compiler thread per unit (AGENTS.md "Compiles")
        with open(log, "a") as fh:
            fh.write(f"\n[{why}, linked]\n")
        lib = Path(lib_dir or self.lib_dir)
        if not (lib / self.front).is_file():
            return "BROKEN", f"links the built library and {lib} has no {self.front} (--lib-dir)"
        inc = self.dir / "tslink-inc"
        inc.mkdir(parents=True, exist_ok=True)
        for name, rel in (("checks", "src/checks"), ("mojo_api", "src/mojo_api"), ("native", "tests/native")):
            link = inc / name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(self.tree / rel)
        name = re.sub(r"^lib|\.(so|dylib)$", "", self.front)
        runtime = ROOT / ".pixi" / "envs" / "default" / "lib"
        dtags = "-Xlinker --disable-new-dtags" if sys.platform.startswith("linux") else ""
        q = shlex.quote
        rc = self.sh(f"mojo build -j {jobs} {_target_words(self.flags)} -Xlinker -L{q(str(lib))} -Xlinker -l{name} "
                     f"{dtags} -Xlinker -rpath -Xlinker {q(str(lib))} -Xlinker -rpath -Xlinker {q(str(runtime))} "
                     f"-I {q(str(inc))} -o {q(str(exe))} {q(str(inc / 'native' / driver[len('tests/native/'):]))}",
                     log, env)
        if rc:
            return "BROKEN", f"did not build (exit {rc})"
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib), str(runtime)]
                                                 + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
        rc = self.sh(f"exec {q(str(exe))}", log, env)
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
        if _DEFINE_ARM.fullmatch(patch):
            # a define arm: the clean tree, the driver built whole-core with the define (nothing to apply or reverse)
            sab, sab_why = self.driver(driver, log, f"sabotaged by {patch}", define=patch)
            return {"FAIL": "CAUGHT", "PASS": "NOT-SEEN", "BROKEN": "BROKEN-ARM"}[sab], sab_why
        # a patch's paths are import-root-relative: applied with --directory=src (2026-12-09, the move under src/)
        p = shlex.quote("src/" + patch)
        if self.sh(f"git apply --directory=src --check {p} && git apply --directory=src {p}", log):
            return "NOAPPLY", "the patch does not apply to HEAD"
        scratch = self.dir / f"lib-{n}"
        try:
            lib = None
            whole = self.whole(driver)
            if not whole:
                # THE UNIT FRONT (module note): the patched tree's check tree; a driver that opens the units runs beside
                # the built library with exactly the libraries holding a patched file rebuilt from this tree
                self.staged(log)
                linked = _linked(driver)   # (it links the front library itself: every library the patch reaches)
                rebuilt = self.holders(patch, log) if linked or self.loads_units(driver, log) else []
                if rebuilt == ["front"] and not linked:
                    # the patched files are the front's only: the driver IS the front (its program compiles the
                    # patched front code; the front library file is never loaded beside it), so nothing is rebuilt
                    # (audit w46-build: a whole front library compile, ~900 s, for a file no loaded library holds)
                    rebuilt = []
                if rebuilt:
                    # (the front with a unit: capi_split.py refuses a unit rebuilt beside a front whose shared code it
                    # no longer matches, so both are rebuilt; each library one compile, side by side)
                    scratch_library(self.lib_dir, scratch, rebuilt, self.front)
                    with open(log, "a") as fh:
                        fh.write(f"\n[the libraries {patch} reaches, rebuilt from the patched tree: {' '.join(rebuilt)}]\n")
                    rc = self.sh(f"python tools/ops/capi_split.py build --target {self.target} --mode identical "
                                 f"--units {','.join(rebuilt)} --workers {len(rebuilt)} "
                                 f"--out-dir {shlex.quote(str(scratch))}", log)
                    if rc:
                        return "BROKEN-ARM", f"the patched libraries ({' '.join(rebuilt)}) did not build (exit {rc})"
                    lib = scratch
            sab, sab_why = self.driver(driver, log, f"sabotaged by {patch}", lib, staged=not whole)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            reversed_ok = self.sh(f"git apply --directory=src -R {p} && git diff --quiet", log) == 0
        if not reversed_ok:
            raise Fail(f"worker {self.k}: {patch} did not reverse to the clean tree; see {log}")
        return {"FAIL": "CAUGHT", "PASS": "NOT-SEEN", "BROKEN": "BROKEN-ARM"}[sab], sab_why


def run(listings, column, rows_filter, jobs, out, lib_dir=None, whole_core=False):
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
        w = Worker(k, out, head, column, lib_dir, whole_core)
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
    ap.add_argument("--lib-dir", default="", help="the column's built split library (default MOJOLEARN_LIB_DIR, else "
                                                  "build/capi): the units a driver opens (THE UNIT FRONT)")
    ap.add_argument("--whole-core", action="store_true",
                    help="every driver against src/, run alone (the old form, kept until the front form is measured)")
    a = ap.parse_args(argv)
    listings = [Path(x) for x in a.checks] or sorted(p for p in LISTINGS.glob("*.checks") if p.name != APPLE_ONLY)
    out = Path(a.out or Path.home() / "mojolearn-evidence" / "native-faults" / time.strftime("%Y%m%dT%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        return run(listings, a.column, a.rows, a.jobs, out, a.lib_dir or None, a.whole_core)
    except Fail as e:
        print(f"native_fault_runner: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
