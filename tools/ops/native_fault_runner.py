#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE NATIVE FAULT ARMS, RUN WITHOUT THE OLD PYTHON HARNESS (lane verify-in-core, 2026-12-08; Andrew: "MOVE
EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY CODE").

Every row of the `.checks` listings (tools/identity_lanes/*.checks: `<driver>\\t<patch>`, a native Mojo check driver
and a sabotage patch of one arithmetic step) is a fault arm: the driver must PASS on the clean tree and FAIL with the
patch applied (CAUGHT; a row may name a define instead, `<driver>\\t-D MOJOLEARN_<X>=1`: _DEFINE_ARM; or, in a third column, the
defines its driver is built with, clean and patched: _BUILT_WITH); NOT-SEEN (passes sabotaged), BROKEN-ARM (no build or a signal), CLEAN-<status> (the clean
driver does not pass), NOAPPLY (the patch does not apply) are failures. Until this tool, the rows ran through
tools/algos_lane_check.py, the old harness's lane check (`--native-faults`), and the family listings only beside their
old Python lanes; this runs every row of every listing on its own (the same build flags, worktrees and verdicts: the
functions below are algos_lane_check.py's native-fault part, moved).

    python3 tools/ops/native_fault_runner.py [--checks FILE ...] [--column cpu|gpu] [--rows TEXT] [--jobs N] [--out DIR]
                                             [--lib-dir DIR] [--whole-core] [--build-gib G]
    python3 tools/ops/native_fault_runner.py --arms A,B --print-patches        (one library with several arms' patches:
    python3 tools/ops/native_fault_runner.py --arms A,B --lib-dir CLEAN --faulted-lib-dir DIR --out DIR   `judge_library`)

THE ONE FAULT RUNNER (lane w520-c1, 2026-12-20: C5 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md). Every
fault arm of the repository is run here, on the column given: the `.checks` rows above (a native check driver that must
FAIL) and the verify-lane arms of tools/identity_lanes/coverage_sabotage.tsv (arm, patch, bindings, side, lanes, why:
the column's C library built from the patched tree, and every verify lane the arm names must MOVE: its digest differs
from the clean build's, the lane is refused, or its answer is judged WRONG where the clean build's was not). Both kinds take one verdict (VERDICT): the check the arm aims at failed
(CAUGHT), passed (NOT-SEEN) or could not run (BROKEN-ARM). tools/ops/core_fault_runner.py (the verify-lane arms, with
an explicit --target) and tools/ops/gpu_fault_gate.py (four pixi `check-*-sabotage` tasks and `verify --tamper-test`
once per pod job) were folded in and deleted: their arms are rows here (the define tasks are define rows of the
listings, tools/sabotage_patches_apply_check.py NOROW), the tamper self-test is the verify smoke's
(tools/ops/wheel_verify_smoke.sh), and the column's target is tools/ops/native_testsuite.sh's (`lib <column>`; NC_TARGET
/ NC_LIB_TARGET override there), as for the `.checks` rows. RELEASE ONLY (AGENTS.md part 1, "RELEASE-ONLY WORK"): no
round, pod job or measurement runs this.

Default listings: every tools/identity_lanes/*.checks and coverage_sabotage.tsv (native_faults_apple.checks on the
Apple GPU column only: pass it with --checks there; a `.tsv` given to --checks is read as the verify-lane arm table).
A row's column is its driver's `# native-check:` words, or the row's `# column:` note; an arm's is its side
(`cpu`, `gpu`, `cpu+gpu`). An arm whose old lanes map to no verify lane (tools/identity_lanes/old_to_core_lanes.tsv
status PROPERTY / UNSERVED / NOLANE) is NO-LANE, a failure. A map cell and an arm's `core:` word name FULL verify test
names only (`map_core_names`: no brace list, `.suffix` shorthand or wildcard); verify refuses a whole selection that
holds one unknown name, so tools/sabotage_patches_apply_check.py (LANENAME) proves every name against the verify index
before any build.
Parallel plan: the `.checks` rows first, one worker per core of this allocation (affinity / cgroup), each with its own
scratch worktree at HEAD prepared once; rows sorted by driver so a worker builds a driver's clean binary once; one
compiler thread per unit. Then the verify-lane arms, one worker per --build-gib of available memory (a whole C library
build's measured peak; default 48 GiB) capped by the cores, after one clean build whose digests are the comparison;
arms sorted by patch so a worker's consecutive builds share most compiled units.
Prints one `FAULT <verdict> <driver or lanes> <patch>` line per row or arm and
`RESULT: PASS|FAIL (<caught> of <rows> caught, <no-lane> without a verify lane)`; exit 0 only when every row and arm
is CAUGHT.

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
import json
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
#: AN ARM OF CODE BEHIND A DEFINE (lane w1176a, 2026-12-30): a patch of statements only a build with an experiment's
#: define reaches would change nothing in the default driver. Such a row has a third column, the defines its driver is
#: built with, `<driver>\t<patch>\t-D MOJOLEARN_<X>=1 -D MOJOLEARN_<Y>=1`: the CLEAN driver is built with them and must
#: PASS, the patched one is built with them and must FAIL. Whole-core both times, as a define arm.
_BUILT_WITH = re.compile(_DEFINE_ARM.pattern + r"(?:\s+" + _DEFINE_ARM.pattern + r")*")


def native_rows(listing):
    """[(driver, patch, line number, columns)] of a .checks file. A row's columns are the driver's (`native_columns`)
    unless the row ends with a `# column: cpu` or `# column: gpu` comment. A row of code behind a define
    (`_BUILT_WITH`) answers its patch with the defines after it, one space between (`Worker.row` takes them apart)."""
    rows = []
    for n, line in enumerate(Path(listing).read_text().splitlines(), 1):
        body, _, note = line.partition("#")
        parts = [x.strip() for x in body.split("\t") if x.strip()]
        if len(parts) not in (2, 3):
            if parts:
                raise Fail(f"{Path(listing).name}:{n}: a row is `<driver>\\t<patch>` or `<driver>\\t-D <DEFINE>`, "
                           f"not {body.strip()!r}")
            continue
        if parts[1].startswith("-D") and not _DEFINE_ARM.fullmatch(parts[1]):
            raise Fail(f"{Path(listing).name}:{n}: a define arm is `-D MOJOLEARN_<NAME>[=<value>]`, not {parts[1]!r}")
        if len(parts) == 3 and (parts[1].startswith("-D") or _linked(parts[0]) or not _BUILT_WITH.fullmatch(parts[2])):
            raise Fail(f"{Path(listing).name}:{n}: a third column is the defines (`-D MOJOLEARN_<NAME>[=<value>] ...`) a "
                       f"patch row's driver under src/ is built with, not {parts[2]!r}")
        for i, x in enumerate(parts[:1] if _DEFINE_ARM.fullmatch(parts[1]) else parts[:2]):
            # rows are import-root-relative (the sources under src/); a linked driver repository-root-relative
            base = ROOT if i == 0 and _linked(x) else ROOT / "src"
            if not (base / x).is_file():
                raise Fail(f"{Path(listing).name}:{n} lists {x}, which does not exist")
        tag = note.strip()
        cols = (tag.split(":", 1)[1].strip(),) if tag.startswith("column:") else native_columns(parts[0])
        rows.append((parts[0], " ".join(parts[1:]), f"{Path(listing).stem}-{n}", cols))
    return rows


# THE VERIFY-LANE ARMS (moved from tools/ops/core_fault_runner.py, lane w520-c1). coverage_sabotage.tsv: arm, patch,
# bindings (unused here), side, lanes, why. Those lanes were the old Python harness's (deleted with it);
# old_to_core_lanes.tsv (old_file, old_lane, checks, core_lane, status, note) names each one's verify lane; an arm may
# also name a verify lane itself as `core:<lane>` (lane fault-arms, 2026-12-09).
ARM_TABLE = LISTINGS / "coverage_sabotage.tsv"
LANE_MAP = LISTINGS / "old_to_core_lanes.tsv"
CORE_PREFIX = "core:"


def map_core_names(text):
    """The verify lane names of one map cell. THE ONE GRAMMAR of a core_lane cell (lane fault-arms, 2026-12-09; lane
    w598, 2026-12-21): FULL verify test names, as python_capi/mojolearn_capi/models/verify_index.rows lists them,
    separated by `,` or `;`; a name may carry the word ESTIMATOR or FUNCTION before it; `-` names none; a piece that
    is still prose after the prefix word (it has a space) names no lane and is dropped: an old lane left with none is
    NO-LANE. There is no brace list (`x.{a,b}`), no `.suffix` shorthand (`x.a, .b`) and no wildcard (`x.*`): such a
    piece is no test (lane w598 found 586 of them in 147 rows: verify refused the clean run's whole selection on the
    first). tools/sabotage_patches_apply_check.py (LANENAME) fails on any name of a cell or an arm that is no test."""
    out = []
    for piece in text.replace(";", ",").split(","):
        name = piece.strip()
        for word in ("ESTIMATOR ", "FUNCTION "):
            if name.startswith(word):
                name = name[len(word):].strip()
        if name and name != "-" and " " not in name:
            out.append(name)
    return out


def lane_map_rows(text):
    """[(line number, old lane, [verify lanes])] of the map's text: the rows of status EXISTING or NEW, every name of
    their core_lane cell (`map_core_names`). The one reader of the map: `lane_map` and the LANENAME check use it."""
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        cols = line.split("\t")
        if len(cols) < 5 or cols[0] == "old_file" or cols[4] not in ("EXISTING", "NEW"):
            continue
        rows.append((n, cols[1], map_core_names(cols[3])))
    return rows


def lane_map(path=LANE_MAP):
    """{old lane: [verify lanes]} from the map (a row's core_lane may name several: `map_core_names`)."""
    out = {}
    if not Path(path).is_file():
        return out
    for _n, old, core in lane_map_rows(Path(path).read_text()):
        if core:
            out.setdefault(old, []).extend(core)
    return out


def core_lanes_of(old, mapping):
    """The verify lanes an arm's lanes column names: `core:<lane>` as written, an old lane through the map."""
    return sorted({c for o in old for c in ([o[len(CORE_PREFIX):]] if o.startswith(CORE_PREFIX)
                                             else mapping.get(o, []))})


def arm_rows(text):
    """[(line number, arm, patch, side, [lanes column words])] of the arm table's text (comment and short lines
    skipped). The one reader of the arm table's rows: `lane_arms` and the LANENAME check use it."""
    rows = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 5:
            continue
        arm, patch, _bindings, side, lanes = cols[:5]
        rows.append((n, arm, patch, side, [x for x in lanes.split(",") if x]))
    return rows


def lane_arms(table, column, text_filter="", mapping=None):
    """([(arm, patch, verify lanes)], [(arm, patch)] without a verify lane) of the arm table's rows on `column`."""
    mapping = lane_map() if mapping is None else mapping
    work, no_lane = [], []
    for _n, arm, patch, side, lanes in arm_rows(Path(table).read_text()):
        if text_filter and text_filter not in arm and text_filter not in patch:
            continue
        if column not in side.split("+"):
            continue
        core = core_lanes_of(lanes, mapping)
        (work if core else no_lane).append((arm, patch, core) if core else (arm, patch))
    return work, no_lane


# THE ONE DEFINITION OF ARMED (audit w644a, 2026-12-23; docs/plans/FAULT_COVERAGE_MAP_2026-12-21.md "Coverage on
# 2026-12-23" and docs/plans/fault_coverage_remaining_2026-12-23.tsv count with it). A verify test is ARMED when a fault
# arm this runner runs must move it: every test an arm of coverage_sabotage.tsv names (`arm_rows`, `core_lanes_of`: its
# digest must move or be refused). Every verify arm is a row of that one table (lane w1084c). A `.checks` row is a
# native-check arm (it fails a check program, not a verify test) and arms no verify test.
def armed_tests(table_text, mapping):
    """THE ONE DEFINITION OF ARMED (the note above): the set of verify tests a fault arm must move, from the arm
    table's text and the old-lane map."""
    armed = set()
    for _n, _arm, _patch, _side, lanes in arm_rows(table_text):
        armed.update(core_lanes_of(lanes, mapping))
    return armed


def named_arms(names, column, table=ARM_TABLE, mapping=None):
    """[(arm, patch, verify lanes)] of the arm table's rows NAMES on `column`, in the order of NAMES; a name with no row,
    no verify lane or another side is refused in words (an arm left out would be a fault nobody looked for)."""
    have = {row[0]: row for row in lane_arms(table, column, mapping=mapping)[0]}
    lost = [n for n in names if n not in have]
    if lost or not names:
        raise Fail(f"no {column} arm with a verify lane of this name in {Path(table).name}: {', '.join(lost) or '(none named)'}")
    return [have[n] for n in names]


def document_cells(doc):
    """{lane: (outcome, digest, answer)} of a verify evidence document, or None when the run wrote none."""
    if not Path(doc).is_file():
        return None
    cells = json.loads(Path(doc).read_text()).get("cells") or []
    return {c.get("lane"): (str(c.get("outcome", "")).upper(), c.get("digest"), str(c.get("answer", "")).upper())
            for c in cells}


def kept_lanes(lanes, got, clean):
    """The lanes of LANES the fault did not move: GOT's digest is CLEAN's, and GOT is neither refused nor judged WRONG
    where CLEAN was not. (lane w654b) A refusal or a WRONG answer the clean build already gave is nothing the patch did:
    such a lane is caught only by a moved digest (an arm on lane w654's first halving lanes, whose attribute read is
    refused on every build, read CAUGHT before)."""
    none = ("", None)
    return [lane for lane in lanes
            if (got.get(lane, none)[0] != "REFUSED" or clean.get(lane, none)[0] == "REFUSED")
            and (got.get(lane, none)[2:3] != ("WRONG",) or clean.get(lane, none)[2:3] == ("WRONG",))
            and got.get(lane, none)[1] == clean.get(lane, none)[1]]


#: THE ONE VERDICT of every fault arm, a row or a verify-lane arm: what the check it aims at did under the fault.
#: FAIL (the driver exited nonzero; every named verify lane moved or was refused) is CAUGHT, PASS NOT-SEEN, BROKEN (no
#: build, a signal, a verify that wrote no document) BROKEN-ARM.
VERDICT = {"FAIL": "CAUGHT", "PASS": "NOT-SEEN", "BROKEN": "BROKEN-ARM"}


def mem_gib():
    """The memory available to new work, GiB (MemAvailable on Linux, the machine's memory on macOS; 0 unknown)."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        pass
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    except (ValueError, OSError):
        return 0.0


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
        self.clean = {}  # driver (and the defines its row builds it with) -> (status, why), built and run once on this worker's clean tree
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
        exe.unlink(missing_ok=True)   # (the clean build's program has this name too: never run for the patched one's)
        rc = self.sh(f"mojo build -j {jobs} {self.flags} {define} -I {shlex.quote(root)} -I . "
                     f"-o {shlex.quote(str(exe))} {src_driver}", log, env)
        if rc or not (exe.is_file() and exe.stat().st_size):   # (a shell runs an empty file and answers 0)
            return "BROKEN", f"did not build (exit {rc}{'' if rc else ', no program written'})"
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
        exe.unlink(missing_ok=True)   # (as in the form above)
        rc = self.sh(f"mojo build -j {jobs} {_target_words(self.flags)} -Xlinker -L{q(str(lib))} -Xlinker -l{name} "
                     f"{dtags} -Xlinker -rpath -Xlinker {q(str(lib))} -Xlinker -rpath -Xlinker {q(str(runtime))} "
                     f"-I {q(str(inc))} -o {q(str(exe))} {q(str(inc / 'native' / driver[len('tests/native/'):]))}",
                     log, env)
        if rc or not (exe.is_file() and exe.stat().st_size):
            return "BROKEN", f"did not build (exit {rc}{'' if rc else ', no program written'})"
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
        built = ""   # the defines a row of code behind a define builds its driver with, clean and patched (_BUILT_WITH)
        if not _DEFINE_ARM.fullmatch(patch):
            patch, _, built = patch.partition(" ")
        kept = f"{driver} {built}".strip()   # (one clean build a driver and its defines)
        if kept not in self.clean:
            self.clean[kept] = self.driver(driver, log, f"clean {built}".strip(), define=built)
        status, why = self.clean[kept]
        if status != "PASS":
            return f"CLEAN-{status}", why
        if _DEFINE_ARM.fullmatch(patch):
            # a define arm: the clean tree, the driver built whole-core with the define (nothing to apply or reverse)
            sab, sab_why = self.driver(driver, log, f"sabotaged by {patch}", define=patch)
            return VERDICT[sab], sab_why
        if self.apply(patch, log):
            return "NOAPPLY", "the patch does not apply to HEAD"
        scratch = self.dir / f"lib-{n}"
        try:
            lib = None
            whole = bool(built) or self.whole(driver)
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
            sab, sab_why = self.driver(driver, log, f"sabotaged by {patch}", lib, staged=not whole, define=built)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
            self.reverse(patch, log)
        return VERDICT[sab], sab_why

    def apply(self, patch, log):
        """Apply `patch` to this worker's tree; nonzero when it does not apply. A patch's paths are import-root-relative:
        applied with --directory=src (2026-12-09, the move under src/)."""
        p = shlex.quote("src/" + patch)
        return self.sh(f"git apply --directory=src --check {p} && git apply --directory=src {p}", log)

    def reverse(self, patch, log):
        """Take `patch` back out; a tree that is not clean afterwards stops the run (every later row would be wrong)."""
        p = shlex.quote("src/" + patch)
        if self.sh(f"git apply --directory=src -R {p} && git diff --quiet", log):
            raise Fail(f"worker {self.k}: {patch} did not reverse to the clean tree; see {log}")

    def lane_digests(self, lanes, log, tag):
        """{lane: (outcome, digest)} of the verify over `lanes` on this tree's C library of the column (built here by
        tools/ops/capi_build.sh into build/capi), or None when the build or the verify did not run."""
        if self.sh(f"bash tools/ops/capi_build.sh --target {self.target} --mode identical", log):
            return None
        name = re.sub(r"^lib|\.(so|dylib)$", "", self.front)
        doc = self.dir / f"{tag}.json"
        self.sh(f"env PYTHONPATH=python_capi MOJOLEARN_LIB_DIR=build/capi MOJOLEARN_LIB_NAME={name} "
                f"python3 -m mojolearn_capi verify --lanes {shlex.quote(','.join(lanes))} "
                f"--json-out {shlex.quote(str(doc))}", log)
        return document_cells(doc)

    def arm(self, arm, patch, lanes, clean):
        """One verify-lane arm's verdict against the clean digests `clean`: every lane MOVED (digest differs), REFUSED
        or judged WRONG (its answer against the lane's stated values: core/verify_profiles.mojo, a lane whose answer is
        WRONG fails even when its digest matches) is the check failing (CAUGHT); NOAPPLY when the patch does not
        apply. (lane w654b: a WRONG answer under an unmoved digest was read as NOT-SEEN before.)"""
        log = self.dir / f"{arm}.log"
        if self.apply(patch, log):
            return "NOAPPLY", "the patch does not apply to HEAD"
        try:
            got = self.lane_digests(lanes, log, arm)
        finally:
            self.reverse(patch, log)
        if got is None:
            return VERDICT["BROKEN"], "the patched library or its verify did not run"
        kept = kept_lanes(lanes, got, clean)
        return VERDICT["PASS" if kept else "FAIL"], (f"kept the clean digest: {','.join(kept)}" if kept
                                                      else "every lane moved")


def _pool(workers, unit):
    """Run `unit(k)` for k in range(workers) on a thread pool and re-raise the first error."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in [pool.submit(unit, k) for k in range(workers)]:
            f.result()


def run_rows(rows, column, jobs, out, head, verdicts, lib_dir=None, whole_core=False):
    """The `.checks` rows [(driver, patch, n)], one worker per core: each verdict into `verdicts`."""
    rows.sort(key=lambda r: r[0])   # one driver's rows together, so a worker reuses its clean build
    work = queue.Queue()
    for r in rows:
        work.put(r)
    workers = max(1, min(jobs or host_cores(), len(rows)))
    print(f"faults: {len(rows)} {column} check row(s) at {head[:10]}, {workers} worker(s), out={out}", flush=True)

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
                print(f"FAULT {v} {d} {p} ({why}; {w.dir}/row-{n}.log)", flush=True)
        finally:
            w.remove()

    _pool(workers, run_worker)


def run_arms(arms, column, jobs, build_gib, out, head, verdicts):
    """The verify-lane arms [(arm, patch, lanes)]: one clean build first (its digests are the comparison; references are
    not needed), then one worker per `build_gib` of available memory, capped by the cores. False when the clean build
    or its verify did not run (every arm is then unproven)."""
    arms.sort(key=lambda r: r[1])
    workers = max(1, min(jobs or max(1, min(host_cores(), int(mem_gib() // max(build_gib, 1.0)))), len(arms)))
    print(f"faults: {len(arms)} {column} verify-lane arm(s) at {head[:10]}, {workers} worker(s) "
          f"({build_gib:g} GiB a build), out={out}", flush=True)
    all_lanes = sorted({lane for _a, _p, lanes in arms for lane in lanes})
    clean_w = Worker("clean", out, head, column)
    try:
        clean_w.prepare()
        clean = clean_w.lane_digests(all_lanes, clean_w.dir / "clean.log", "clean")
    finally:
        clean_w.remove()
    if clean is None:
        print(f"faults: the clean build or its verify did not run; see {clean_w.dir}/clean.log", flush=True)
        return False
    work = queue.Queue()
    for r in arms:
        work.put(r)

    def run_worker(k):
        w = Worker(k, out / "arms", head, column)
        try:
            w.prepare()
            while True:  # driver-loop: over the queue's arms
                try:
                    arm, patch, lanes = work.get_nowait()
                except queue.Empty:
                    return
                v, why = w.arm(arm, patch, lanes, clean)
                verdicts[(arm, patch)] = v
                print(f"FAULT {v} {','.join(lanes)} {patch} ({arm}: {why}; {w.dir}/{arm}.log)", flush=True)
        finally:
            w.remove()

    _pool(workers, run_worker)
    return True


def judge_library(arms, column, clean_dir, faulted_dir, out):
    """One library built with the patches of every arm of ARMS [(arm, patch, lanes)] at once (FAULTED_DIR) held to the
    clean one (CLEAN_DIR): verify runs the arms' lanes on both, the two processes side by side (each spreads its lanes over
    the cores itself), and every lane must have moved (`kept_lanes`). It shows that the faulted sources reached the
    library and that verify sees them; it does not prove an arm alone, since a lane may move by another arm's patch (the
    default run builds one library an arm). Exit code: 0 every arm CAUGHT, 1 otherwise."""
    name = re.sub(r"^lib|\.(so|dylib)$", "", library_names(column)[1])
    lanes = ",".join(sorted({lane for _a, _p, names in arms for lane in names}))

    def cells(side):
        tag, lib = side
        doc, log = Path(out) / f"{tag}.json", Path(out) / f"{tag}.log"
        env = dict(os.environ, PYTHONPATH=str(ROOT / "python_capi"), MOJOLEARN_LIB_DIR=str(Path(lib).resolve()),
                   MOJOLEARN_LIB_NAME=name)
        with open(log, "w") as fh:
            subprocess.run([sys.executable, "-m", "mojolearn_capi", "verify", "--lanes", lanes, "--json-out", str(doc)],
                           cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        return document_cells(doc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        clean, got = pool.map(cells, (("clean", clean_dir), ("faulted", faulted_dir)))
    caught = 0
    for arm, patch, names in arms:
        if clean is None or got is None:
            verdict, why = VERDICT["BROKEN"], f"the {'clean' if clean is None else 'faulted'} library's verify wrote no document"
        else:
            kept = kept_lanes(names, got, clean)
            verdict = VERDICT["PASS" if kept else "FAIL"]
            why = f"kept the clean digest: {','.join(kept)}" if kept else "every lane moved"
        caught += verdict == "CAUGHT"
        print(f"FAULT {verdict} {','.join(names)} {patch} ({arm}: {why}; {out}/faulted.log)", flush=True)
    print(f"RESULT: {'PASS' if caught == len(arms) else 'FAIL'} ({caught} of {len(arms)} caught in one library)", flush=True)
    return 0 if caught == len(arms) else 1


def run(listings, column, rows_filter, jobs, out, lib_dir=None, whole_core=False, build_gib=48.0):
    """Every row and verify-lane arm of `listings` on `column` (a `.tsv` is the verify-lane arm table)."""
    rows, arms, no_lane = [], [], []
    for listing in listings:
        if Path(listing).suffix == ".tsv":
            got, none = lane_arms(listing, column, rows_filter)
            arms += got
            no_lane += none
            continue
        rows += [(d, p, n) for d, p, n, cols in native_rows(listing)
                 if column in cols and (not rows_filter or rows_filter in d or rows_filter in p)]
    if not rows and not arms and not no_lane:
        raise Fail(f"no {column} row or arm selected")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if arms:
        # lane w598 (2026-12-21): verify refuses a whole selection that holds one unknown test, so the clean run would
        # write no document and prove no arm; the static check (its LANENAME part) is asked once, before any build.
        # Unknown names are refused here, never dropped: an arm whose test does not exist cannot fail.
        sys.path.insert(0, str(ROOT / "tools"))
        import sabotage_patches_apply_check as sabpatch
        problems, _counts = sabpatch.lane_name_problems(ROOT, head)
        if problems:
            raise Fail(f"{len(problems)} verify test name(s) of the arms are no verify test at {head[:12]} (first: "
                       f"{problems[0]}); run tools/sabotage_patches_apply_check.py and fix the tables")
    for arm, patch in no_lane:
        print(f"FAULT NO-LANE {arm} {patch}", flush=True)
    verdicts = {}
    clean_ran = True
    if rows:
        run_rows(rows, column, jobs, out, head, verdicts, lib_dir, whole_core)
    if arms:
        clean_ran = run_arms(arms, column, jobs, build_gib, out, head, verdicts)
    total = len(rows) + len(arms)
    caught = sum(1 for v in verdicts.values() if v == "CAUGHT")
    ok = clean_ran and caught == total and not no_lane
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({caught} of {total} caught, {len(no_lane)} without a verify lane)",
          flush=True)
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checks", action="append", default=[], metavar="FILE",
                    help="a .checks listing or the verify-lane arm table (.tsv) (repeatable; default every "
                         "tools/identity_lanes/*.checks but %s, and %s)" % (APPLE_ONLY, ARM_TABLE.name))
    ap.add_argument("--column", choices=("cpu", "gpu"), default="cpu", help="the rows of this column (default cpu)")
    ap.add_argument("--rows", default="", help="only rows whose driver or patch (arms: name or patch) contains this")
    ap.add_argument("--jobs", type=int, default=0,
                    help="workers (default: the cores this process may use; verify-lane arms: memory / --build-gib)")
    ap.add_argument("--out", default="", help="default ~/mojolearn-evidence/faults/<stamp>")
    ap.add_argument("--lib-dir", default="", help="the column's built split library (default MOJOLEARN_LIB_DIR, else "
                                                  "build/capi): the units a driver opens (THE UNIT FRONT)")
    ap.add_argument("--whole-core", action="store_true",
                    help="every driver against src/, run alone (the old form, kept until the front form is measured)")
    ap.add_argument("--build-gib", type=float, default=float(os.environ.get("CORE_BUILD_GIB", "48")),
                    help="a whole C library build's memory, GiB: the verify-lane arms' worker count (default 48)")
    ap.add_argument("--arms", default="", metavar="NAMES",
                    help="a comma list of verify-lane arms by name, for one library that holds them all: with "
                         "--print-patches or --faulted-lib-dir")
    ap.add_argument("--print-patches", action="store_true",
                    help="print the patches of --arms, repository-relative, one a line, and run nothing")
    ap.add_argument("--faulted-lib-dir", default="", metavar="DIR",
                    help="the library built with every patch of --arms: run the arms' verify lanes on it and on the clean "
                         "library in --lib-dir, and require every lane to move (tools/runpod_cpu_leg.sh --sabotage-build)")
    a = ap.parse_args(argv)
    if bool(a.arms) != (a.print_patches != bool(a.faulted_lib_dir)):
        ap.error("--arms goes with one of --print-patches and --faulted-lib-dir, and they with it")
    if a.arms:
        try:
            arms = named_arms([x for x in a.arms.split(",") if x], a.column)
            if a.print_patches:
                print("\n".join(dict.fromkeys("src/" + patch for _arm, patch, _lanes in arms)))
                return 0
            if not a.lib_dir or not a.out:
                ap.error("--faulted-lib-dir needs --lib-dir (the clean library) and --out")
            Path(a.out).mkdir(parents=True, exist_ok=True)
            return judge_library(arms, a.column, a.lib_dir, a.faulted_lib_dir, a.out)
        except Fail as e:
            print(f"native_fault_runner: {e}", file=sys.stderr)
            return 2
    listings = [Path(x) for x in a.checks] or (sorted(p for p in LISTINGS.glob("*.checks") if p.name != APPLE_ONLY)
                                               + [ARM_TABLE])
    out = Path(a.out or Path.home() / "mojolearn-evidence" / "faults" / time.strftime("%Y%m%dT%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    try:
        return run(listings, a.column, a.rows, a.jobs, out, a.lib_dir or None, a.whole_core, a.build_gib)
    except Fail as e:
        print(f"native_fault_runner: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
