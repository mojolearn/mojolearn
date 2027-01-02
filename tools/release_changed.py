#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHICH VERIFY LANES CAN HAVE CHANGED (lane changed-only, 2026-12-10; AGENTS.md part 4 "A release rebuilds and
re-records only the families that changed", "Every check runs once per content", "Verification runs only on what
changed, and only for `identical`").

The release records, on each device column, only the verify units whose answer can have changed since a recorded
column; every other unit's recorded cells are taken as they are, and the cross-vendor admission still runs over every
lane of every column (the union of the taken cells and the new ones). This module is THE ONE FUNCTION that decides it
(`decide`), and the small steps around it:

    python3 tools/release_changed.py plan --lib-dir D --name N --out OUT --units "a b" [--prior P]... [--allow-owed]
        tools/ops/core_verify_column.sh calls it before its units run: binds the keys the build wrote beside the
        library to the bytes under test, decides every unit against the priors, writes OUT/reuse-plan.json,
        OUT/library-form, OUT/unit-keys.json (only when bound) and the taken units' OUT/units/<unit>/ (marked `reused`).
    python3 tools/release_changed.py changed --lib-dir D --name N [--column C] [--prior P]... [--json FILE]
        the same decision, written nowhere but FILE and stdout: for the build of a commit (its library and keys) and
        the last recorded release (the tree's docs/tests/latest/release/core-verify/<column>.record.json.gz, and
        the column records kept on this machine), the units CHANGED and the lanes they hold.
    python3 tools/release_changed.py pack OUT DEST         a column's run as one record file (what a later run reuses)
    python3 tools/release_changed.py store OUT --column C  pack it into this machine's record store
    python3 tools/release_changed.py priors --column C     the record files a run of column C may reuse from
    python3 tools/release_changed.py probe-plan OUT        THE VERSION PROBE (below): writes OUT/probe/word, prints the
                                                           units of a column run to probe (none without bound keys)
    python3 tools/release_changed.py probe-fact OUT        the fact of the probe's runs: OUT/version-probe.json
    python3 tools/release_changed.py opened OUT --lib-dir D   WHAT THE LANES OPENED (below): each run unit's traces read
                                                           into OUT/units/<unit>/opened.json, and deleted

A PRIOR is a recorded column: a core_verify_column.sh OUT directory or a record file (`pack`). A unit is UNCHANGED
against a prior only when every check below holds; anything unknown, missing or unreadable is CHANGED, and a unit
CHANGED against every prior is run. THE INVARIANTS (cicd-eval-AUDIT.md section 6), each named where enforced:

  1. KEYS FROM THE BUILD. A unit is reused only through keys written by the build that produced its bytes
     (tools/ops/capi_build.sh -> tools/ops/capi_split.py keys, format v2, beside the library). A build of chosen units
     writes no keys: nothing in its directory is reused.
  2. RAW-BYTE KEYS. The key (capi_split.py verify_keys: the unit's source closure, the front's, its references, its
     lane table, the units its lanes reach, flags, toolchain pin, post-compile build steps and environment, C compiler;
     a Mojo file by its code since lane w984: tools/ops/core_reach.py BY THEIR CODE)
     is equal, OR THE BUILT BYTES ARE (2026-12-16: a `fast`-only edit of two files the `identical` units import moved
     every identical key and re-ran 451 of 946 evidence rows, job cpc1-0020, although the libraries compiled to the same
     code): a unit whose key moved is still taken when the front, its own library and the library of every unit its
     lanes reach are all the prior's bytes (invariant 3's comparison, and the front's too). The bytes are what runs:
     the flags, the build steps and environment and the compiler are in the libraries' bytes, the C compiler's output
     is libMojolearnMath (compared), the toolchain's runtime is the keys' "runtime" (compared). The unit's references,
     its lane table, its part of the index and the fixtures are DATA read at run time (lane w591, 2026-12-21), in no
     library's bytes: their digest, the keys' "verify_part", must be the prior's on every path, and is that of the
     data the run reads, not of those the build saw (`data_now`; audit w1114a). Nothing else narrows the key.
  3. BYTES BOUND AT VERIFY TIME. Every file the keys name (the library, libMojolearnMath, each unit library of a split
     build) must hash to the keys' sha256 in the directory under test, else no unit of it is reused. And THE SAME
     BYTES as the prior: a split unit's own library and the libraries of every unit its lanes reach (by a class its
     table names, the keys' "reaches", and through a seam, their "seam_reach": tools/ops/check_tiers.py), and
     libMojolearnMath, byte-equal to the prior's; a single library byte-equal as a whole (one compile holds every
     family, so a unit's machine code is not separable from the others': any byte moved re-runs every unit). The
     split FRONT (the hubs and the verify runner every lane passes through) is held by its key, which is in every
     unit's key, not by its bytes (the front's version literal may move its bytes alone: KEY_VERSION_MODULE; until
     lane w591 the front also compiled the verify index with every unit's references). (A unit whose
     key moved is held by the front's bytes instead: invariant 2.) SAME BYTES is the raw sha256 equal, or the
     BUILT-BYTES DIGEST equal (`_same_bytes`; tools/ops/built_bytes.py: the bytes with the linker's build id and the
     build's own paths read as fixed words, since two builds of one code in two job worktrees never have one raw
     sha256; the keys' `code_sha256` per unit and `front_code_sha256`, which tools/ops/capi_wheel.py pack writes again
     from the SHIPPED bytes). A digest that is absent, "-" or of another reading equals nothing.
  4. ONLY A PASSED RECORD, WHOLE. A reused unit's record exited 0 (5, lanes OWED, only under --allow-owed), its
     document is the core's evidence format with that exit, of this version and mode, holding exactly the lanes the
     current table gives the unit; it is taken whole (every cell). The cross-vendor admission over taken and new
     cells together is tools/ops/core_verify_admit.py over the merged column (tools/ops/core_verify_merge.py), never
     skipped.
  5. MODE-SEPARATED. The prior's target and mode equal the library's: keys are per target and mode, so a `fast`-only
     change moves no `identical` key and a `fast` record never stands for an `identical` one.
  6. SAME HARNESS, SAME FORM. The prior's library-form line (split / single, the library name and the harness digest:
     the verify runner python_capi/mojolearn_capi (its generated modules by what the verify command runs of them:
     `harness_bytes`), the merge, the column script and this module) equals the run's.
  7. RECORD ALL. No prior (core_verify_column.sh without --reuse-unchanged; tools/release_capi.py --record-all,
     tools/release_core_columns.py record --record-all) runs every unit.
  8. THE SAME DEVICE, AND THE LIBRARIES BESIDE (audit w984a, 2026-12-28). On a GPU column a unit is taken only from a
     record of the same GPU model and driver (tools/ops/gpu_probe.sh; the driver compiles what the lanes load, so its
     bits can move with it; an unknown word equals nothing). And a GPU library opens the CPU column's library beside it
     for its device='cpu' lanes (core/column_forward.mojo), a fast one its identical library too: no key of the column
     names them, so an edit that moved only the CPU library took every GPU record. Their bytes are compared (`beside`).

WHAT THE LANES OPENED (audit w984a, 2026-12-28). The seam reach of invariant 3 is every library a unit's lanes COULD
reach: the front calls every classless unit, so on 2026-12-28 all but three units were reached by every other one and an
edit of any of them ran the whole column again. Each unit runs in one process, and the loader says which built
libraries that process opened (tools/ops/core_verify_column.sh: glibc's LD_DEBUG=files, macOS's DYLD_PRINT_LIBRARIES),
so the run records them with their bytes (`note_opened`, units/<unit>/opened.json, kept in the record). Against a prior
with that record the libraries compared are the ones opened, in place of the reach.
  WHY NO STALE PASS CAN BE TAKEN. The program is the same (the front by its key or its bytes, the harness by invariant
6), on the same data (`verify_part`), the same runtime, helpers, GPU and driver. Every lane runs as it did up to the
first library it opens, which is therefore the same file with the same bytes, and so on to the next, to the end. A
library it would open only because another changed is one it cannot reach: the one that changed is among those opened. A
library that was looked for and absent must still be absent.
  WHAT IS NO RECORD, and leaves the unit to the whole reach: no trace (a Mac whose loader printed nothing), a trace that
does not name the front, a library of ours opened from another directory than the one under test, one with no known
bytes, a run whose keys were not bound.

A LIBRARY HELD BY ITS KEY FOR A UNIT (lane w1435, 2027-01-01). Two generated modules hold one entry for every function of
the library (core/function_schema_table.mojo, core/function_schema_rows.mojo); the front compiles them, and so does the
evidence unit (it compiles the verify runner). A function added to any family therefore moved the front's key, which is
in every unit's, and the evidence unit's bytes, which many processes open: every test ran again for it. The keys now
hold, per unit, the front AS THAT UNIT'S TESTS READ IT: the two modules' code and the entries of the names those tests
can ask for (tools/ops/front_names.py: the proof that the table is read by name, checked on the staged tree by the build
that writes the keys, and every doubt that keeps the whole modules), and "held": for each other unit that compiles the
two modules, that unit's product key read the same way. Where a comparison of this module finds another unit's library
of other bytes, it is taken for the same when the build's and the prior's "held" word of it for the unit under decision
are equal (`held_same`). Never the unit's own library (a family whose own library changed is recorded whole), never a
library the keys do not say so of, never the libraries beside a GPU column's. WHY NO STALE PASS CAN BE TAKEN: the word
holds the whole closure of that library, its flags, toolchain and build steps, and of the two modules everything a test
of this unit can read of them; what it leaves out is the entries of functions no such test can ask for.
THE CONDITION, EXACTLY (audit w1444). The library is the evidence unit's: it holds a copy of the verify runner. Its bytes
can change an answer of another unit's test when they differ in any code or data that test can run or read, so the word
moves with each of: a module of its closure (core/verify_run.mojo, the runner, is one; an edit of it moves the front's
part of the word too), the code of the two modules, an entry of a name the unit's tests can ask for, the schema's words its
code chooses, the flags, the target and mode, the build environment, the C compiler, the toolchain pin, the build steps.
Its bytes may differ while the word is equal in these alone: an entry no test of the unit can ask for; the words that
capi_split.py proves out of every key (the seal's, the whole schema's); a comment's line numbers. Equality is carried
from record to record: a unit taken on the word keeps the record of the bytes its process opened first, and each step
compares two words of two builds, so the first and the last are equal by every word between them.

THE TESTS OF A CHANGED UNIT (lane w1114, 2026-12-29). A unit was the smallest thing taken, so one test that runs in the
linear library made every test of its unit run again when that library changed. A unit CHANGED against every prior is now
decided test by test (`_tests_against`), against the prior that keeps the most; the ones kept are CARRIED, the others are
run (`run` in the plan) and tools/ops/verify_parts.py joins the two into the unit's one record. A test is carried only when
every check of the invariants that is not the unit's own holds (the harness and form, the target and mode, the library, the
device, the runtime and the helpers, a prior run of the unit that passed), when the unit's OWN library is the prior's bytes
(AGENTS.md: "A family with any changed binding is rebuilt and recorded whole"), and, for the test itself:
  its data      the digest of everything of the verify's data its verdict depends on is the prior's (the keys' "tests",
                tools/ops/verify_data.py `test_parts`: its row, fixtures and references, those of the tests on its fit, of
                the one it is compared with, of those it runs by name and of those it shares a scratch entry with, and what
                every test reads), READ FROM THE DATA UNDER TEST when the run is planned (`data_now`), never from the keys
                file, which a build wrote before a test was edited. Its place in the table is no part of it
  the front     (it runs and judges every test) the same key of what the unit runs ("run_key"), or the same bytes; or, for
                a test with a record of what it opened, the same "front_key": every other library it reads is then one of
                those opened, compared below
  the libraries those the PROCESS that answered it opened are the same bytes (WHAT THE LANES OPENED: a changed unit runs as
                a few processes, by the units its tests' rows name, so a test's record is of the few it ran beside); with
                no such record, the unit's own library and every one its lanes could reach, as for a unit
  its cell      MATCHED or not on the column (OWED only under --allow-owed), its answer not WRONG
  the version   across a version, a fact of the prior's own content that holds this test `free` (THE VERSION PROBE). A fact
                of the CPU column is bound to the prior by its source key; that the build's own source key is another one
                says that some test's data or code moved, and this test's did not, by the checks above
Which tests are not independent of each other, and why the others are: verify_data.py THE DATA PER TEST. The cross-vendor
admission runs over all of them, fresh and carried, as before.

THE VERSION (audit changed-only, 2026-12-10, D1). The version's one literal is core/package_version.mojo, compiled
into the C root (the split FRONT) only; every other reader asks core/package_version_read.mojo at run time, so a split
unit's key and bytes do not move with a release, and the front is keyed without the literal when its proof holds
(tools/ops/capi_split.py KEY_VERSION_MODULE). A lane's ANSWER can still move with the version where its digest covers
bytes that embed it (a saved program, a recipe record, a runtime report, a capture); the import graph cannot say which
(the lanes run in the front's hubs and reach family code through plans, entry tables and seams), so a RUN says it:

THE VERSION PROBE (lane reuse-probe, 2026-12-11). On the CPU column (tools/ops/core_verify_column.sh --version-probe,
which the release build job passes) each unit that ran is run ONCE MORE on the same bytes with only the version word
replaced (`probe_word`: every number moved and `+versionprobe` added, through the C root's INTERNAL entry mojolearn_core_version_probe:
tools/ops/core_verify_probe.py says why a run-time word and not a probe build), side by side as the column's units
run. `probe-fact` compares each lane's digest with the column's own run: equal is `free`, moved is `bearing`, anything
else (no digest on a side, a refused or failed probe, a probe document that does not carry the probe word) `unknown`.
The fact, per unit with its key and its source key (capi_split.py `source_key`), is OUT/version-probe.json; `pack`
stores it in the column's record, so it is kept with the release's records (THE RELEASE RECORD, tools/ops/verdict_table.py, commits
core-verify/cpu.record.json.gz) and read from there. A unit taken from a prior carries the prior's fact for the same
key (OUT/units/<unit>/version-fact.json, written by `plan`): content that was probed is never probed again.
THE DECIDER reads the fact (`_version_fact`): across a version a unit is taken only when both keys keyed the front
without the version and a fact holds EVERY lane the unit's table holds now `free`, the fact bound to the unit's bytes:
  - on the column it was taken on: the fact's unit key equals the prior's (and, by invariant 2, the build's);
  - on another column (the GPU columns read the CPU column's facts: `fact_sources`): only in `identical`, by the unit's
    SOURCE key (its sources, the front's less the version, its references, its table, the units it reaches, the
    toolchain pin and build steps; not the target, mode, flags, build environment or C compiler), equal in the fact,
    the prior and the build. Why that is sound: in `identical` every
    lane's digest on a GPU column equals the CPU column's (the cross-vendor admission, every release); a CPU digest that
    does not move with the version, on the same sources, leaves a GPU digest that did move no way to have agreed with
    it at the prior's version. In `fast` nothing is compared across vendors, so nothing transfers.
    The argument from the code (audit reuse-probe, 2026-12-11): the version reaches a lane only as a WORD, the process
    slot core/package_version_read.mojo `package_version()` answers (the C root's literal is read by the handshake's
    publication and mojolearn_core_version only, which no lane calls), and that word is the same on every device; a
    lane's digest covers it only through bytes the lane writes (a saved program, a record, a report). The GPU prior
    reused at the new version is admitted against the CPU column's digest at the new version: if it agreed with the CPU
    digest at its own version and the CPU digest did not move, a GPU digest that moves with the word would have to
    have equalled a word-free CPU digest, which the bytes cannot; if it did not agree, the new admission fails loudly
    (a mismatch, never a silent take). A lane with no CPU digest (NOT_ON_COLUMN on the CPU column) is `unknown` in the
    fact, so its unit is never taken across a version. The probe word moves every number of the version (`probe_word`),
    so a lane that reads only part of it is not called free.
    `fast` columns read no fact at all, their own included (`_version_fact`).
A lane with no fact, an `unknown` or `bearing` lane, a fact of other bytes or of other lanes than the table holds now:
CHANGED on a version bump. A SINGLE library carries the version in its one compile: across a release its bytes move
and every unit is CHANGED whatever the fact says (the release builds the split form: capi_release_build_job.sh).

Also bound and compared (audit changed-only): the library's name (a record of another column's library is refused by
name), and the runtime libraries the shipped keys name beside the library (tools/ops/capi_wheel.py pack: the Mojo
runtime and codecs every lane loads).

PARALLEL PLAN: the cost is hashing the libraries (a split build's units are tens of files of up to hundreds of MB):
every file is hashed on a thread pool sized from the cores (hashlib releases the GIL on large reads); the per-unit
decisions are independent and mapped over the same pool; the prior records are read side by side. Nothing else is
worth a pool (a few JSON documents).
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import built_bytes  # noqa: E402  (the digest of a built library's bytes: `same`)
import verify_inherited  # noqa: E402  (lane w1473: the tests a GPU column may leave out)
import verify_parts  # noqa: E402  (a unit run as a few processes, and its fresh and carried tests joined)
KEYS_FORMAT = "mojolearn.verify-unit-keys.v2"            # tools/ops/capi_split.py KEYS_FORMAT
RECORD_FORMAT = "mojolearn.core-verify-column-record.v1"
EVIDENCE_FORMAT = "mojolearn.core-verify-evidence.v1"
PLAN_FORMAT = "mojolearn.verify-reuse-plan.v1"
#: THE VERSION PROBE (module note): the fact's format, the probe word's suffix, and the column whose facts every column
#: reads (the CPU column is the one the probe runs on)
FACT_FORMAT = "mojolearn.verify-version-probe.v1"
PROBE_SUFFIX = "+versionprobe"
FACTS_COLUMN = "cpu"
FREE, BEARING, UNKNOWN = "free", "bearing", "unknown"
#: the last recorded release's column records, in the tree (THE RELEASE RECORD of tools/ops/verdict_table.py writes them; the release
#: tag's commit holds them, so a box's worktree of a later commit reads them without a download)
TREE_RECORDS = "docs/tests/latest/release/core-verify"
#: this machine's own column records (a box keeps its columns across jobs; the laptop its Apple column)
STORE = Path(os.environ.get("MOJOLEARN_COLUMN_RECORDS", str(Path.home() / "mojolearn-column-records")))
#: the verify harness a verdict is reused under (invariant 6)
HARNESS_FILES = ("tools/ops/core_verify_merge.py", "tools/ops/core_verify_column.sh", "tools/ops/patched_tree.sh",
                 "tools/release_changed.py", "tools/ops/verify_parts.py", "tools/ops/verify_inherited.py")
HARNESS_TREES = ("python_capi/mojolearn_capi",)
HELPER_PREFIX = "libMojolearnMath."


def workers():
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


#: lane w1113: THE GENERATED MODULES OF THE RUNNER, READ BY WHAT THE VERIFY COMMAND RUNS OF THEM. `python -m mojolearn_capi
#: verify` calls one function of the library through `_generated_functions.py` and makes no estimator; every verdict is the
#: library's. Those modules are written again by an edit of any family's schema, so by their bytes no unit of any column was
#: ever taken after one. Of the estimators nothing is read; of the constants all but the whole schema's word (the library it
#: must equal is the one under test, or the package does not load); of the functions the module's head (its imports, less the
#: table of every docstring's lines: `_DOC_TABLE`), each
#: function of the verify (`_F_verification_`: its words and its def) and the verify's own section after the functions. The
#: other functions' blocks, the table that lists them all and the frozen distributions are not run. A form this reading
#: does not know (no verify function or section found, a file that is not the generator's) is read whole.
#: WHAT THE IMPORT RUNS (audit w1113a). The command imports both modules whole, so their module-level statements run before
#: it. What an edit of a schema changes there is names and values (a class, a method's words); what a statement DOES is
#: the generator's: `_started` holds each kind of module-level statement once (every import as written, the callee of a
#: call, what is assigned to of another object, a class's bases), so a generator that writes a new kind of statement moves
#: the digest. A value that the library does not take stops the start of every unit alike and gives no verdict
_GENERATED = b"# GENERATED by tools/ops/gen_adapters.py --lang python"
_SCHEMA_LINE = re.compile(rb"^SCHEMA_HASH = \d+$", re.M)
#: a function's block: its two words, then its def to the next function's words (the last one's to the verify's section)
_FUNCTION_BLOCK = re.compile(rb"^_F_(\w+) = _Function\(", re.M)
_VERIFY_SECTION = re.compile(rb"^from \._runtime import _verify_columns\b", re.M)
_FUNCTIONS_LISTED = re.compile(rb"^FUNCTIONS = \{", re.M)
#: every distinct line of the module's docstrings, a row each (tools/ops/adapter_templates/python_template.py): any family's
#: doc edit moves it, and no verdict reads a docstring
_DOC_TABLE = re.compile(rb"^_DOC_LINES = \(\n(?:    [^\n]*\n)*\)\n", re.M)
#: a module-level statement's first line: not indented, no closing bracket, no comment, no text alone on its line
_STATEMENT = re.compile(rb"^[^\s#)\]}\"'][^\n]*", re.M)
_STATEMENT_KINDS = (
    re.compile(rb"((?:from|import)\b.*)"),                      # an import as written (never `importers_onnx__read = ..`)
    re.compile(rb"(@[\w.]+\()"),                                # a decorator that is called (a function's doc rows), its callee
    re.compile(rb"(@.*)"),                                      # any other decorator, as written
    re.compile(rb"(class) \w+(\([^)]*\))?:"),
    re.compile(rb"(def) \w+\("),
    re.compile(rb"\w+((?:\.\w+)*) = (?:\w+((?:\.\w+)*) = )?(?:([\w.]+\())?"),   # what of another object is set, what is called
    re.compile(rb"([\w.]+\()"),                                 # a call for its effect
)


def _started(raw):
    """Each kind of module-level statement of the generated module RAW, once (WHAT THE IMPORT RUNS, above); a line of no
    known kind as written."""
    kinds = set()
    for line in _STATEMENT.findall(raw):
        found = next(filter(None, (kind.match(line) for kind in _STATEMENT_KINDS)), None)
        kinds.add(b"\t".join(g or b"" for g in found.groups()) if found else line)
    return b"\n".join(sorted(kinds))


def harness_bytes(path):
    """The bytes of the harness file PATH that decide a verify run (above)."""
    raw = Path(path).read_bytes()
    if Path(path).parent.name != "mojolearn_capi" or _GENERATED not in raw[:600]:
        return raw
    name = Path(path).name
    if name == "_generated_estimators.py":
        return b"the estimators' classes: none is made by the verify command\n" + _started(raw)
    if name == "_generated_constants.py":
        return _SCHEMA_LINE.sub(b"SCHEMA_HASH", raw)
    if name == "_generated_functions.py":
        blocks = list(_FUNCTION_BLOCK.finditer(raw))
        section, listed = _VERIFY_SECTION.search(raw), _FUNCTIONS_LISTED.search(raw)
        if (section is None or listed is None or not any(m.group(1) == b"verification_lanes" for m in blocks)
                or not blocks[-1].start() < section.start() < listed.start()):
            return raw
        ends = [m.start() for m in blocks[1:]] + [section.start()]
        head = _DOC_TABLE.sub(b"", raw[:blocks[0].start()])
        verifys = [raw[m.start():end] for m, end in zip(blocks, ends) if m.group(1).startswith(b"verification_")]
        return b"".join([head] + verifys + [raw[section.start():listed.start()], _started(raw)])
    return raw


def harness_digest(root=ROOT):
    """sha256 over the verify harness (HARNESS_TREES' .py files, HARNESS_FILES): path and bytes, in path order; a generated
    module by what the verify command runs of it (`harness_bytes`)."""
    root = Path(root)
    files = sorted(p for t in HARNESS_TREES for p in (root / t).rglob("*.py"))
    files += [root / f for f in HARNESS_FILES]
    h = hashlib.sha256()
    for p in sorted(set(files)):
        h.update(p.relative_to(root).as_posix().encode() + b"\0"
                 + (hashlib.sha256(harness_bytes(p)).digest() if p.is_file() else b"-"))
    return h.hexdigest()


def form_line(lib_dir, name, root=ROOT):
    """The library-form line (invariant 6): `split|single lib-name harness=<digest>`; split when units.json is beside
    the library (tools/ops/capi_split.py writes it)."""
    form = "split" if (Path(lib_dir) / "units.json").is_file() else "single"
    return "%s %s harness=%s" % (form, name, harness_digest(root))


# ---------------------------------------------------------------------------------------- the current tree's lanes
def index_lanes(src=SRC):
    """{unit: [lane name]} from the verify index (lane w591: python_capi/mojolearn_capi/models/verify_index.rows beside
    SRC's tree, tools/ops/verify_data.py `unit_lanes`; was the generated core/verify_table.mojo). {} when the index
    cannot be read: every unit's lanes are then unknown, and only counts are reported."""
    import verify_data as VD  # tools/ops
    try:
        return VD.unit_lanes(Path(src).parent / "python_capi" / "mojolearn_capi" / "models")
    except VD.DataError:
        return {}


# ---------------------------------------------------------------------------------------- the bytes under test
def bind(lib_dir, name, workers_n=None):
    """INVARIANT 1 + 3: the keys the build wrote beside lib<name> (lib<name>.unit-keys.json), bound to the bytes in
    LIB_DIR. Returns {"keys": doc or None, "bound": bool, "why": str, "bytes": {file: sha256}}. Bound only when the keys
    are format v2 of this library and every file they name (the library, libMojolearnMath, each unit library of a
    split build) hashes to its recorded sha256; the files are hashed side by side."""
    lib_dir = Path(lib_dir)
    ext = "dylib" if sys.platform == "darwin" else "so"
    lib_file = "lib%s.%s" % (name, ext)
    path = lib_dir / ("lib%s.unit-keys.json" % name)
    out = {"keys": None, "bound": False, "why": "", "bytes": {}}
    if not path.is_file() or path.stat().st_size == 0:
        out["why"] = "no %s (a library built before its build wrote keys, or a build of chosen units)" % path.name
        return out
    try:
        keys = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        out["why"] = "%s is unreadable: %s" % (path.name, e)
        return out
    out["keys"] = keys
    if not isinstance(keys, dict) or keys.get("schema") != KEYS_FORMAT:
        out["why"] = "%s is not %s (it binds no unit to its bytes)" % (path.name, KEYS_FORMAT)
        return out
    if keys.get("library") != lib_file:
        out["why"] = "%s describes %s, not %s" % (path.name, keys.get("library"), lib_file)
        return out
    form = "split" if (lib_dir / "units.json").is_file() else "single"
    if keys.get("form") != form:
        out["why"] = "the keys describe a %s library, %s holds a %s one" % (keys.get("form"), lib_dir, form)
        return out
    want = dict(keys.get("libraries") or {})
    if lib_file not in want:
        out["why"] = "the keys name no sha256 of %s" % lib_file
        return out
    for unit, row in sorted((keys.get("units") or {}).items()):
        if isinstance(row, dict) and row.get("file"):
            want[row["file"]] = row.get("library_sha256", "-")
    # audit changed-only (2026-12-10): the RUNTIME the lanes load (the Mojo runtime and codec libraries the wheel ships
    # beside the front: tools/ops/capi_wheel.py pack names them in the shipped keys' "runtime") is bound like the
    # libraries: a runtime of other bytes in the directory under test binds nothing
    runtime = keys.get("runtime")
    if runtime is not None and not isinstance(runtime, dict):
        out["why"] = "the keys' runtime is not a table of files"
        return out
    want.update(runtime or {})
    bad = sorted(f for f, s in want.items() if not s or s == "-")
    if bad:
        out["why"] = "the build recorded no bytes for %s" % ", ".join(bad[:4])
        return out

    def one(item):
        f, _s = item
        p = lib_dir / f
        return f, (sha256_file(p) if p.is_file() else None)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(want), workers_n or workers()))) as pool:
        got = dict(pool.map(one, sorted(want.items())))
    wrong = sorted(f for f, s in want.items() if got.get(f) != s)
    if wrong:
        out["why"] = "%s in %s %s not the bytes the keys were written for" % (
            ", ".join(wrong[:4]), lib_dir, "is" if len(wrong) == 1 else "are")
        return out
    out["bound"], out["bytes"] = True, got
    return out


def data_now(keys, models=None):
    """THE VERIFY'S DATA UNDER TEST (audit w1114a), written into the build's KEYS: each unit's "tests" (the key per test:
    tools/ops/capi_split.py `test_words`) from the data files in MODELS (default: this checkout's), the ones the run reads.
    The keys file is of the BUILD, and the data are read at run time: a test, a fixture or a reference edited after the
    build left the keys as they were, so `verify_part` said "the prior's" of data that were not. A unit whose part is not
    the one its build wrote loses its whole-unit words ("key", "source_key") and holds the part of the data now: it is never
    taken whole on them, and its tests are decided by their own data."""
    import capi_split  # tools/ops
    import verify_data as VD
    models = Path(models or VD.MODELS)
    refs = VD.references_of(models)
    try:
        index = VD.index(models)
    except VD.DataError:
        index = None   # (no test has a word, so none is carried)
    words = capi_split.test_words(capi_split.load_map(), index, refs)
    for unit, row in (keys.get("units") or {}).items():
        if isinstance(row, dict):
            row["tests"] = words.get(unit, {})
            part = VD.unit_part(index, unit, models, refs).hexdigest()
            if row.get("verify_part") != part:
                row.update(verify_part=part, key="", source_key="")
    return keys


# ---------------------------------------------------------------------------- the device, the libraries beside, the opened
#: a Mojolearn library's name as a loader's trace writes it, with the directory before it when it gives one
_TRACED = re.compile(r"(/[^\s\[\];<>]*/)?(libmojolearn_(?:core|unit)[A-Za-z0-9_]*\.(?:so|dylib))")
#: `changed` compares two columns' records without a device at hand: the device is taken as the record's
ANY_DEVICE = "*"
ABSENT = {"absent": True}


def beside_suffixes(name):
    """The suffixes of the libraries a column's library (NAME: mojolearn_core<suffix>) opens beside itself (invariant 8):
    none for the CPU column's; the CPU column's (no suffix) for a GPU column's, and its identical one for a fast one."""
    own = name[len("mojolearn_core"):]
    if not own:
        return []
    return [""] + ([own[:-len("_fast")] + "_identical"] if own.endswith("_fast") else [])


def library_stem(file):
    """`mojolearn_core<suffix>` of a front's file name; "" when there is none."""
    m = re.fullmatch(r"lib(mojolearn_core[A-Za-z0-9_]*)\.(?:so|dylib)", str(file or ""))
    return m.group(1) if m else ""


def key_files(keys):
    """{library file: {"sha256", "code_sha256"}} of the front and every unit a keys document names."""
    keys = keys if isinstance(keys, dict) else {}
    front = keys.get("library")
    out = {}
    if front and front != "-":
        out[front] = {"sha256": (keys.get("libraries") or {}).get(front) or "-",
                      "code_sha256": keys.get("front_code_sha256") or "-"}
    for row in (keys.get("units") or {}).values():
        if isinstance(row, dict) and row.get("file"):
            out[row["file"]] = {"sha256": row.get("library_sha256") or "-", "code_sha256": row.get("code_sha256") or "-"}
    return out


def beside_files(lib_dir, name, workers_n=None):
    """{file: {"sha256", "code_sha256"}} of the libraries in LIB_DIR that NAME's lanes can open beside the column's own
    (`beside_suffixes`). The sha256 is the file's now; the code digest is the one its own keys record, while they name
    these bytes ("-" otherwise: only equal bytes are then the same)."""
    lib_dir, out = Path(lib_dir), {}
    for suffix in beside_suffixes(name) if lib_dir.is_dir() else []:
        pattern = re.compile(r"libmojolearn_(?:core|unit_[a-z0-9]+)%s\.(?:so|dylib)" % re.escape(suffix))
        files = sorted(p for p in lib_dir.iterdir() if pattern.fullmatch(p.name))
        try:
            known = key_files(json.loads((lib_dir / ("libmojolearn_core%s.unit-keys.json" % suffix)).read_text()))
        except (OSError, ValueError):
            known = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(files) or 1, workers_n or workers()))) as pool:
            for p, sha in zip(files, pool.map(sha256_file, files)):
                row = known.get(p.name) or {}
                out[p.name] = {"sha256": sha, "code_sha256": row.get("code_sha256") or "-" if row.get("sha256") == sha
                               else "-"}
    return out


def device_word(name):
    """"<GPU model>|<driver>" of this machine for a GPU column's library (tools/ops/gpu_probe.sh), "" for the CPU's."""
    if not beside_suffixes(name):
        return ""
    try:
        p = subprocess.run(["bash", str(ROOT / "tools" / "ops" / "gpu_probe.sh")], capture_output=True, text=True,
                           timeout=120)
        return p.stdout.strip() or "unknown|unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown|unknown"


def known_device(word):
    """A device word that names both the model and the driver."""
    parts = str(word or "").split("|")
    return len(parts) == 2 and all(p.strip() and p.strip() != "unknown" for p in parts)


def traced_libraries(texts, front, lib_dir):
    """The names of our libraries in one process's loader traces (TEXTS), sorted; None when they are no record of it
    (module note): the front is not named, or one of ours was opened from another directory than LIB_DIR."""
    here, names = os.path.realpath(lib_dir), set()
    for text in texts:
        for folder, file in set(_TRACED.findall(text)):
            if folder and os.path.realpath(folder) != here:
                return None
            names.add(file)
    return sorted(names) if front in names else None


def note_opened(out, lib_dir, workers_n=None):
    """WHAT THE LANES OPENED (module note): for each process of the column run OUT, its traces
    (units/<unit>/parts/<k>/trace.*, tools/ops/core_verify_column.sh; units/<unit>/trace.* for a unit run in one) read into
    opened.json beside them, {file: its bytes' digests, or ABSENT}, and deleted. Read side by side. Returns the units with a
    process recorded."""
    out, lib_dir = Path(out), Path(lib_dir)

    def read(path):
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return {}
    keys = read(out / "unit-keys.json")   # (there only when they are bound to the bytes that ran)
    digests = dict(key_files(keys), **read(out / "beside.json"))

    def one(d):
        traces = sorted(d.glob("trace.*"))
        texts = [t.read_text(errors="replace") for t in traces]
        for t in traces:
            t.unlink()
        names = traced_libraries(texts, keys.get("library"), lib_dir) if texts and keys else None
        if names is None:
            return None
        files = {}
        for f in names:
            row = digests.get(f) or (None if (lib_dir / f).exists() else ABSENT)
            if row is None:
                return None   # a library of ours whose bytes no key says
            files[f] = row
        (d / "opened.json").write_text(json.dumps(files, indent=1, sort_keys=True) + "\n")
        return d.name if d.parent.name == "units" else d.parent.parent.name
    dirs = sorted(p for pattern in ("*", "*/parts/*") for p in (out / "units").glob(pattern) if p.is_dir())
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(dirs) or 1, workers_n or workers()))) as pool:
        return sorted({u for u in pool.map(one, dirs) if u})


# ---------------------------------------------------------------------------------------- the priors
def label(path):
    """PATH with the home directory written as ~ (a prior's label lands in committed evidence: no user name)."""
    text, home = str(path), os.path.expanduser("~")
    return "~" + text[len(home):] if home and home != "~" and text.startswith(home) else text


def load_record(path):
    """A prior: a core_verify_column.sh OUT directory or a record file (`pack`). Returns {"label", "library_form",
    "keys", "units": {unit: {"rc", "doc", "log"}}, "version_probe": its fact or None} or None when it cannot be read
    (a prior that cannot be read takes no part: its units are CHANGED against it)."""
    p = Path(path)
    try:
        if p.is_dir():
            keys = None
            if (p / "unit-keys.json").is_file():   # core_verify_column.sh copies the keys only when they were bound
                keys = json.loads((p / "unit-keys.json").read_text())
            # THE VERSION PROBE's fact of this run (`probe-fact`), when the run probed
            fact = json.loads((p / "version-probe.json").read_text()) if (p / "version-probe.json").is_file() else None
            units = {}
            for d in sorted((p / "units").iterdir()) if (p / "units").is_dir() else []:
                rc = (d / "rc").read_text().strip() if (d / "rc").is_file() else ""
                doc = json.loads((d / "core-verify.json").read_text()) if (d / "core-verify.json").is_file() else None
                log = (d / "core-verify.log").read_text(errors="replace") if (d / "core-verify.log").is_file() else ""
                units[d.name] = {"rc": int(rc) if re.fullmatch(r"-?\d+", rc) else None, "doc": doc, "log": log}
                if (d / "opened.json").is_file():   # WHAT THE LANES OPENED (`note_opened`)
                    units[d.name]["opened"] = json.loads((d / "opened.json").read_text())
                if (d / "parts.json").is_file():   # which process answered each test, and what it opened (verify_parts.py)
                    units[d.name]["parts"] = json.loads((d / "parts.json").read_text())
            form = (p / "library-form").read_text().strip() if (p / "library-form").is_file() else ""
            # (invariant 8: the device the run was on, and the libraries that lay beside the column's)
            device = (p / "device").read_text().strip() if (p / "device").is_file() else ""
            beside = json.loads((p / "beside.json").read_text()) if (p / "beside.json").is_file() else None
            return {"label": label(p), "library_form": form, "keys": keys, "units": units, "version_probe": fact,
                    "device": device, "beside": beside}
        doc = json.loads(gzip.decompress(p.read_bytes()) if p.name.endswith(".gz") else p.read_bytes())
    except (OSError, ValueError, EOFError) as e:
        print("release_changed: prior %s cannot be read (%s): it takes no part" % (p, e), file=sys.stderr)
        return None
    if not isinstance(doc, dict) or doc.get("format") != RECORD_FORMAT:
        print("release_changed: prior %s is not %s: it takes no part" % (p, RECORD_FORMAT), file=sys.stderr)
        return None
    rows = doc["keys"].get("units") if isinstance(doc.get("keys"), dict) else None
    for u, rec in (doc.get("units") or {}).items():   # (A RECORD FILE SAYS EACH TEST'S NAME ONCE, below)
        if isinstance(rec, dict):
            _unpacked_unit(rec, rows.get(u) if isinstance(rows, dict) else None)
    return {"label": label(p), "library_form": doc.get("library_form") or "", "keys": doc.get("keys"),
            "units": doc.get("units") or {}, "version_probe": doc.get("version_probe"),
            "device": doc.get("device") or "", "beside": doc.get("beside")}


def tree_record(column, root=ROOT):
    """The last recorded release's record of COLUMN in the tree, or None."""
    p = Path(root) / TREE_RECORDS / ("%s.record.json.gz" % column)
    return p if p.is_file() else None


def prior_records(column, store=STORE, root=ROOT):
    """The records a run of COLUMN may reuse from: this machine's store (newest first), then the tree's last recorded
    release. Order only decides which prior a unit is taken from when several qualify (each one checked whole)."""
    found = sorted((Path(store) / column).glob("*.record.json.gz"), key=lambda p: p.stat().st_mtime, reverse=True) \
        if (Path(store) / column).is_dir() else []
    t = tree_record(column, root)
    return found + ([t] if t else [])


# ---------------------------------------------------------------------------------------- THE DECISION
def _fact_row(doc, unit):
    """The unit's row of a version-probe fact, or None when DOC is no fact of FACT_FORMAT or holds no such row."""
    if not isinstance(doc, dict) or doc.get("format") != FACT_FORMAT:
        return None
    if not doc.get("probe_word") or doc.get("probe_word") == doc.get("base_version"):
        return None   # a probe that changed no word proves nothing
    row = (doc.get("units") or {}).get(unit)
    return row if isinstance(row, dict) and isinstance(row.get("lanes"), dict) else None


def _fact_of_this_column(doc, nk):
    return (doc.get("library"), doc.get("target"), doc.get("mode")) == (nk.get("library"), nk.get("target"), nk.get("mode"))


def _fact_unbound(doc, row, unit, nk, pu):
    """Why the fact DOC's ROW of UNIT is not one of the PRIOR's content (its unit keys PU), "" when it is: on the build's
    column by the unit's key, on another one by its source key and in `identical` only (module note THE DECIDER)."""
    if _fact_of_this_column(doc, nk):
        return "" if row.get("key") and row.get("key") == pu.get("key") else (
            "a fact of other bytes of unit %s on this column" % unit)
    if not (nk.get("mode") == "identical" and doc.get("mode") == "identical"):
        return "a fact of another column, not transferable outside identical"
    return "" if row.get("source_key") and row.get("source_key") == pu.get("source_key") else (
        "a fact of another column over other sources of unit %s" % unit)


def _version_free_tests(unit, nk, pk, pu, prior, facts):
    """The tests of UNIT that a fact of the PRIOR's content holds `free` (THE TESTS OF A CHANGED UNIT, the version)."""
    if nk.get("mode") != "identical" or pk.get("mode") != "identical":
        return set()
    said = {FREE: set(), BEARING: set()}
    for doc in [prior.get("version_probe")] + list(facts or []):
        row = _fact_row(doc, unit)
        if row is not None and not _fact_unbound(doc, row, unit, nk, pu):
            for lane, v in row["lanes"].items():
                said.setdefault(v, set()).add(lane)
    return said[FREE] - said[BEARING]


def _version_fact(unit, nk, nu, pk, pu, prior, facts, lanes_now):
    """THE VERSION PROBE's fact, read (module note): '' when a fact holds every lane of UNIT's table now `free` for
    these bytes, else why not. Candidates: the prior's own fact, then FACTS (the CPU column's records' facts:
    `fact_sources`). Same column: the fact's library, target and mode are the build's and its unit key the prior's.
    Another column: `identical` on both sides, and the unit's SOURCE key equal in the fact, the prior and the build."""
    if lanes_now is None:
        return "the current index does not say which lanes unit %s holds" % unit
    # `identical` only, on every path (audit reuse-probe, 2026-12-11): a `fast` column is never taken across a version
    # on this fact, its own or another column's (was: only the other-column path checked the mode)
    if nk.get("mode") != "identical" or pk.get("mode") != "identical":
        return "the version-probe fact is read for identical columns only (this column: %s)" % nk.get("mode")
    want = sorted(lanes_now)
    why = []
    for doc in [prior.get("version_probe")] + list(facts or []):
        row = _fact_row(doc, unit)
        if row is None:
            continue
        other = _fact_unbound(doc, row, unit, nk, pu)
        if not other and not _fact_of_this_column(doc, nk) and row.get("source_key") != nu.get("source_key"):
            other = "a fact of another column over other sources of unit %s" % unit
        if other:
            why.append(other)
            continue
        lanes = row["lanes"]
        if sorted(lanes) != want:
            why.append("a fact of other lanes than unit %s's table holds now (%d, now %d)" % (unit, len(lanes), len(want)))
            continue
        moved = sorted(lane for lane, v in lanes.items() if v != FREE)
        if moved:
            why.append("the probe found %d lane%s of unit %s not version-free (%s)" % (
                len(moved), "" if len(moved) == 1 else "s", unit, ", ".join(
                    "%s %s" % (lane, lanes[lane]) for lane in moved[:3])))
            continue
        return ""
    return "; ".join(why) or "no version-probe fact of unit %s" % unit


def _same_bytes(raw_a, raw_b, code_a, code_b):
    """Two recorded libraries that are the same bytes: their raw sha256 equal, or their built-bytes digests equal
    (tools/ops/built_bytes.py: the bytes with the build id and the build's own paths read as fixed words; both present
    and of one reading). An absent or "-" record equals nothing."""
    if raw_a and raw_a != "-" and raw_a == raw_b:
        return True
    return built_bytes.same(code_a, code_b)


def same_unit_bytes(nk, pk, unit):
    """Whether unit UNIT's own library is the same bytes in the keys NK (the bytes under test) and PK (the prior's)."""
    a, b = (nk.get("units") or {}).get(unit) or {}, (pk.get("units") or {}).get(unit) or {}
    return _same_bytes(a.get("library_sha256"), b.get("library_sha256"), a.get("code_sha256"), b.get("code_sha256"))


def same_front_bytes(nk, pk):
    """Whether the front library is the same bytes in NK and PK (the same library name on both sides)."""
    lib = nk.get("library")
    if not lib or lib == "-" or lib != pk.get("library"):
        return False
    return _same_bytes((nk.get("libraries") or {}).get(lib), (pk.get("libraries") or {}).get(lib),
                       nk.get("front_code_sha256"), pk.get("front_code_sha256"))


def held_same(nk, pk, unit, other):
    """A LIBRARY HELD BY ITS KEY FOR A UNIT (lane w1435; module note): whether the library of unit OTHER is, for the tests
    of UNIT, the one the prior ran, though its bytes are not: both builds keyed OTHER's library as UNIT's tests read it
    (tools/ops/capi_split.py `verify_keys` "held": OTHER's closure with the function directory by the names UNIT can ask
    for, over UNIT's own column and front) and the two keys are equal. False for a unit neither build keyed so."""
    now = ((nk.get("units") or {}).get(unit) or {}).get("held")
    was = ((pk.get("units") or {}).get(unit) or {}).get("held")
    word = now.get(other) if isinstance(now, dict) and other else None
    return bool(word) and isinstance(was, dict) and word == was.get(other)


def _unit_of_file(nk):
    """{library file: its unit} of the keys NK."""
    return {row.get("file"): u for u, row in (nk.get("units") or {}).items() if isinstance(row, dict) and row.get("file")}


def opened_record(rec, front):
    """A prior unit record's WHAT THE LANES OPENED, {file: digests}; None when it is no record (module note)."""
    files = rec.get("opened") if isinstance(rec, dict) else None
    if not isinstance(files, dict) or not front or front not in files:
        return None
    return files if all(isinstance(row, dict) for row in files.values()) else None


def _same_file(was, is_):
    """Whether a library is the bytes it was: WAS its recorded digests (or ABSENT), IS_ its digests now (None: absent)."""
    if was == ABSENT or is_ is None:
        return was == ABSENT and is_ is None
    return _same_bytes(was.get("sha256"), is_.get("sha256"), was.get("code_sha256"), is_.get("code_sha256"))


def _device_against(now, prior):
    """Invariant 8's first half: why the device of PRIOR's run is not NOW's; "" when it is (or none was asked for)."""
    here, there = now.get("device"), prior.get("device")
    if here == ANY_DEVICE:
        return ""
    if not known_device(here):
        return "this machine's GPU model and driver are not known (%s)" % (here or "none")
    if here != there:
        return "the prior ran on another GPU or driver (%s, now %s)" % (there or "not recorded", here)
    return ""


def _column_against(now, prior):
    """[why nothing of PRIOR may be taken] by the checks that are no unit's own: its keys, its harness and form, its target and
    mode, its library, its device, the version's presence (invariants 1, 5, 6, 8); [] when they hold."""
    nk, pk = now["keys"], prior.get("keys")
    # invariant 1 and 3 (the run's own binding is checked once in decide; here the prior's)
    if not isinstance(pk, dict) or pk.get("schema") != KEYS_FORMAT:
        return ["the prior holds no keys bound by its build (%s)" % KEYS_FORMAT]
    # invariant 6
    if prior.get("library_form") != now["form"]:
        return ["the prior ran another library form or harness (%r, now %r)" % (prior.get("library_form"), now["form"])]
    # invariant 5
    if (pk.get("target"), pk.get("mode")) != (nk.get("target"), nk.get("mode")):
        return ["the prior is of %s %s, not %s %s" % (pk.get("target"), pk.get("mode"), nk.get("target"), nk.get("mode"))]
    # audit changed-only (2026-12-10): THE COLUMN IS THE LIBRARY. A prior of another library (another vendor's or
    # target's column offered as a prior) is refused here by name, not left to a byte lookup that happens to miss
    if not pk.get("library") or pk.get("library") in ("-",) or pk.get("library") != nk.get("library"):
        return ["the prior is a record of %s, not %s" % (pk.get("library"), nk.get("library"))]
    if beside_suffixes(library_stem(nk.get("library"))):   # invariant 8
        other = _device_against(now, prior)
        if other:
            return [other]
    if nk.get("version") in (None, "-"):
        return ["the build's keys name no version"]
    return []


def _helpers_against(nk, pk):
    """[why] the libraries every test loads beside the split ones are not the prior's bytes."""
    why = []
    # audit changed-only: THE RUNTIME the lanes load (bound in `bind`): the prior's runtime libraries' bytes
    if (nk.get("runtime") or {}) != (pk.get("runtime") or {}):
        why.append("the runtime libraries beside the library are not the prior's bytes")
    helpers = sorted(f for f in (nk.get("libraries") or {}) if f.startswith(HELPER_PREFIX))
    helpers += sorted(f for f in (pk.get("libraries") or {}) if f.startswith(HELPER_PREFIX) and f not in helpers)
    for f in helpers:
        if (nk.get("libraries") or {}).get(f) != (pk.get("libraries") or {}).get(f):
            why.append("%s is not the prior's bytes" % f)
    return why


def _beside_against(now, prior):
    """[why] the libraries that lay beside a GPU column's are not known to be the prior's bytes (invariant 8)."""
    was, is_ = prior.get("beside"), now.get("beside") or {}
    if not isinstance(was, dict):
        return ["the prior does not record the libraries beside the column's (the CPU library its device='cpu' lanes open)"]
    moved = [f for f in sorted(set(was) | set(is_)) if f not in was or not _same_file(was[f], is_.get(f))]
    return ["%d libraries beside the column's are not the prior's bytes (%s)" % (len(moved), ", ".join(moved[:3]))
            ] if moved else []


def _record_against(rec, nk, pk, allow_owed):
    """[why] the prior's record REC of a unit is no passed run of its keys' version and mode (invariant 4)."""
    why = []
    rc, doc = rec.get("rc"), rec.get("doc")
    if not (rc == 0 or (rc == 5 and allow_owed)):
        why.append("its prior run did not pass (exit %s%s)" % (rc, "" if allow_owed else "; 5 only with --allow-owed"))
    if not isinstance(doc, dict) or doc.get("format") != EVIDENCE_FORMAT:
        return why + ["its prior document is not %s" % EVIDENCE_FORMAT]
    if doc.get("exit") != rc:
        why.append("its prior document says exit %s, its run %s" % (doc.get("exit"), rc))
    prov = doc.get("provenance") or {}
    # the prior's document is of the version its own keys name (equal to now's unless the unit is version-free)
    if prov.get("version") != pk.get("version") or prov.get("numeric_mode") != nk.get("mode"):
        why.append("its prior document is of %s %s (its keys: %s %s)" % (prov.get("version"), prov.get("numeric_mode"),
                                                                       pk.get("version"), pk.get("mode")))
    if (doc.get("selection") or {}).get("tamper"):
        why.append("its prior document is a tampered run")
    return why


def _reach(nu, pu, unit):
    """The other units whose code UNIT's tests can run: the build's reach and the prior's, by class and through a seam."""
    reached = set()
    for row in (nu.get("seam_reach"), nu.get("reaches"), pu.get("seam_reach"), pu.get("reaches")):
        reached |= set(row or [])
    return sorted(reached - {unit})


def reach_misses(units, now, priors):
    """THE REACH, HELD TO WHAT RAN (lane w1435; lane w1427's guard, which lane w1434 read as sound by itself): {unit: the
    units whose library a recorded process of its tests OPENED and the build's reach of it does not hold}. The reach is
    what stands for the opened libraries where no record says them; a record that shows a library outside it says the
    reach misses an edge, whatever column the record is of, and nothing of that unit is then taken by the reach
    (`_unit_against`, `_tests_against`: REACH_OK). It can only take reuse away. A unit the build's keys no longer hold
    is no miss."""
    rows = (now.get("keys") or {}).get("units") or {}
    out = {}
    for unit in units:
        nu = rows.get(unit)
        if not isinstance(nu, dict) or not isinstance(nu.get("seam_reach"), list):
            continue
        reach = {unit, *nu["seam_reach"], *(nu.get("reaches") or ())}
        opened = {v for prior in priors for of_test in tests_opened(unit, prior).values() for v in of_test or ()}
        missed = sorted(v for v in opened - reach if v in rows)
        if missed:
            out[unit] = missed
    return out


def _unit_against(unit, now, prior, lanes_now, allow_owed, facts=(), reach_ok=True):
    """[why CHANGED] of UNIT against one PRIOR; [] when the prior's record of it may be taken. REACH_OK: no recorded run
    of the unit opened a library outside the build's reach of it (`reach_misses`)."""
    nk, pk = now["keys"], prior.get("keys")
    why = _column_against(now, prior)
    if why:
        return why
    nu, pu = (nk.get("units") or {}).get(unit), (pk.get("units") or {}).get(unit)
    # THE VERSION (audit changed-only, D1). The version is compiled into the C root only (core/package_version.mojo):
    # a split unit's bytes and key do not move with it, and the front is keyed without it (tools/ops/capi_split.py
    # KEY_VERSION_MODULE, "front_less_version"). A unit's answer can still move with the version where a lane's digest
    # covers bytes that embed it (a saved program, a recipe record, a runtime report): such a unit is CHANGED across a
    # version. Across a version a unit is taken only when BOTH keys keyed the front without the version and THE VERSION
    # PROBE's fact holds every lane of it version-free on these bytes (`_version_fact`; lane reuse-probe: was a
    # `version_free` mark in the keys that nothing produced). A single library carries the version in its one compile:
    # its bytes move and the bytes check below makes every unit CHANGED.
    if pk.get("version") != nk.get("version"):
        if not (isinstance(nu, dict) and isinstance(pu, dict) and nu.get("front_less_version") is True
                and pu.get("front_less_version") is True):
            return ["the prior is of version %s, now %s, and the front of one of them was keyed with the version"
                    % (pk.get("version"), nk.get("version"))]
        not_free = _version_fact(unit, nk, nu, pk, pu, prior, facts, lanes_now)
        if not_free:
            return ["the prior is of version %s, now %s, and unit %s is not known to be version-free: %s" % (
                pk.get("version"), nk.get("version"), unit, not_free)]
    # invariant 2
    if not isinstance(nu, dict) or not nu.get("key"):
        return ["the build wrote no key for unit %s" % unit]
    if not isinstance(pu, dict) or not pu.get("key"):
        return ["the prior recorded no key for unit %s" % unit]
    # THE BUILT BYTES DECIDE WHEN THE KEY MOVED (2026-12-16; module note): a moved key is a reason only when the
    # libraries the unit's lanes run in are not all the prior's bytes (decided below, where the libraries are compared)
    key_moved = nu["key"] != pu["key"]
    moved_words = ("its key moved (a byte of its sources, the front's, its table, references, reached units, flags, "
                   "toolchain or build steps changed)")
    # lane w591 (2026-12-21): THE VERIFY'S OWN DATA. The unit's table, its slice of the index, its references and the
    # fixtures are read at run time and compiled into no library, so no bytes compare below can hold them (they were in
    # the front's bytes): their digest (the keys' "verify_part", tools/ops/capi_split.py verify_keys) must be the
    # prior's, whatever the bytes say. Keys without it are older than the data files: nothing is taken on them
    if not nu.get("verify_part") or nu.get("verify_part") != pu.get("verify_part"):
        why.append("its verify data (its table, its references, its part of the index or the fixtures) is not the "
                   "prior's" if pu.get("verify_part") else "the prior's keys record no verify data digest (older "
                   "than lane w591's data tables)")
    # invariant 3: THE SAME BYTES
    why += _helpers_against(nk, pk)
    # WHAT THE LANES OPENED (module note): those libraries when the prior's run said them, else every one they can reach
    rec = (prior.get("units") or {}).get(unit)
    opened = opened_record(rec, nk.get("library"))
    same_all = True
    if opened is not None:
        have, of_file = dict(key_files(nk), **(now.get("beside") or {})), _unit_of_file(nk)
        for f in sorted(opened):
            # (the front is held by its key, or by its bytes when the key moved: below; a unit's library that compiles
            # the function directory by its key as this unit reads it: `held_same`)
            if f != nk.get("library") and not _same_file(opened[f], have.get(f)) and not (
                    of_file.get(f) != unit and held_same(nk, pk, unit, of_file.get(f))):
                same_all = False
                why.append("%s, which its lanes opened, is not the prior's bytes" % f)
    elif beside_suffixes(library_stem(nk.get("library"))):
        # invariant 8: with no such record, every library that lay beside the column's
        why += _beside_against(now, prior)
    if nk.get("form") == "split":
        # AUDIT w80a-tools (2026-12-14): and THE SEAM REACH ("seam_reach"): the units whose code the lanes run through a
        # seam (a stack unit: linalg, nnrt, nnseq, nnkern, nntrain, prep, nbr; a function-only unit the front calls).
        # The keys' "reaches" are the class reach only, and a caller's library compiles the callee's split form, never
        # its code: a stack-only edit moved neither the caller's key nor its bytes, so the caller's stale record was
        # taken. THE REACH IS THE BUILD'S (2026-12-16): it is read from the keys the build wrote (tools/ops/capi_split.py
        # verify_keys, from the tree it staged), never from the checkout this tool runs in, which need not be the built
        # commit. Keys without it say nothing of what the lanes run, so nothing is taken on them
        if not isinstance(nu.get("seam_reach"), list):
            why.append("the build's keys record no seam reach for unit %s (written by a tools/ops/capi_split.py older than "
                       "the record): build the library again" % unit)
            return why
        if opened is None and not reach_ok:
            same_all = False
            why.append("a recorded run of unit %s opened a library its key's reach does not hold: nothing of it is taken "
                       "by the reach" % unit)
        for u in [unit] + _reach(nu, pu, unit) if opened is None else []:
            if not same_unit_bytes(nk, pk, u) and not (u != unit and held_same(nk, pk, unit, u)):
                same_all = False
                why.append("the library of unit %s is not the prior's bytes" % u if u != unit
                           else "its library is not the prior's bytes")
        if key_moved:
            if not same_all:
                why.append(moved_words)
            elif not same_front_bytes(nk, pk):
                # with a moved key the front is held by its bytes too (with an equal key it is held by the key:
                # invariant 3 says why its bytes may move then)
                why.append(moved_words + " and the front is not the prior's bytes")
    else:
        if key_moved:
            why.append(moved_words)
        lib = nk.get("library")
        if (nk.get("libraries") or {}).get(lib) != (pk.get("libraries") or {}).get(lib):
            why.append("the single library is not the prior's bytes (one compile holds every family)")
    # invariant 4
    if not isinstance(rec, dict):
        why.append("the prior holds no record of unit %s" % unit)
        return why
    why += _record_against(rec, nk, pk, allow_owed)
    doc = rec.get("doc")
    if not isinstance(doc, dict) or doc.get("format") != EVIDENCE_FORMAT:
        return why
    cells = doc.get("cells") or []
    if lanes_now is None:
        why.append("the current index does not say which lanes unit %s holds" % unit)
    elif sorted(str(c.get("lane")) for c in cells if isinstance(c, dict)) != sorted(lanes_now):
        why.append("its prior cells are not the lanes its table holds now (%d cells, %d lanes)" % (
            len(cells), len(lanes_now)))
    return why


def _parts_of(rec, prior, front):
    """The processes that answered the tests of a prior unit record: [(its tests, None for all, what it opened {file: its
    digests or ABSENT}, None when it is no record)]. A process's files are named in the record (verify_parts.part_row); their
    digests are the ones the prior's keys and `beside` hold for them."""
    rows = rec.get("parts")
    if not isinstance(rows, list):   # (a unit that ran as one process and was never joined)
        return [(None, opened_record(rec, front))]
    known = dict(key_files(prior.get("keys")), **(prior.get("beside") or {}))
    out = []
    for row in rows:
        names = row.get("opened") if isinstance(row, dict) else None
        opened = None
        if isinstance(names, list) and front in names and all(f in known for f in names):
            opened = dict({f: known[f] for f in names}, **dict.fromkeys(row.get("absent") or [], ABSENT))
        out.append((list(row.get("tests") or []) if isinstance(row, dict) else [], opened))
    return out


def tests_opened(unit, prior):
    """{test: the units whose library the process that answered it opened, sorted, None when it has no record} of UNIT in the
    record PRIOR of the CPU column ({} when it holds none): what a test's run REACHED, as far as a run said it
    (tools/ops/untangle_demo.py counts the tests an edit runs again by it)."""
    keys = prior.get("keys") if isinstance(prior.get("keys"), dict) else {}
    rec = (prior.get("units") or {}).get(unit)
    if not isinstance(rec, dict):
        return {}
    unit_of = {row.get("file"): u for u, row in (keys.get("units") or {}).items() if isinstance(row, dict)}
    front, out = keys.get("library"), {}
    cells = [c.get("lane") for c in (rec.get("doc") or {}).get("cells") or [] if isinstance(c, dict)]
    for tests, opened in _parts_of(rec, prior, front):
        files = [f for f, row in (opened or {}).items() if f != front and row != ABSENT]
        units = sorted(unit_of[f] for f in files) if opened is not None and all(f in unit_of for f in files) else None
        out.update(dict.fromkeys(cells if tests is None else tests, units))
    return out


def test_word(row, test):
    """(the test's data digest, the other units its rows name as one word) of a unit's keys ROW; ("", "") when they say none."""
    words = row.get("tests") if isinstance(row, dict) else None
    part, _space, names = str((words or {}).get(test) or "").partition(" ")
    return part, names


def _tests_against(unit, now, prior, lanes_now, allow_owed, facts=(), reach_ok=True):
    """The tests of the changed UNIT whose verdict in PRIOR stands (module note THE TESTS OF A CHANGED UNIT), in the index's
    order; [] when none does or anything the decision needs is not known. REACH_OK: `reach_misses` (a test with no record
    of what it opened is then not taken)."""
    nk, pk = now["keys"], prior.get("keys")
    # (the tests left are asked for by `--lanes`, a comma list)
    if lanes_now is None or any("," in t for t in lanes_now) or _column_against(now, prior) or _helpers_against(nk, pk):
        return []
    nu, pu = (nk.get("units") or {}).get(unit), (pk.get("units") or {}).get(unit)
    rec = (prior.get("units") or {}).get(unit)
    if not (isinstance(nu, dict) and isinstance(pu, dict) and isinstance(rec, dict)) or _record_against(rec, nk, pk, allow_owed):
        return []
    front, split = nk.get("library"), nk.get("form") == "split"
    if not isinstance(nu.get("seam_reach"), list) and split:
        return []
    free = None   # (None: the same version, every test)
    if pk.get("version") != nk.get("version"):
        if nu.get("front_less_version") is not True or pu.get("front_less_version") is not True:
            return []
        free = _version_free_tests(unit, nk, pk, pu, prior, facts)
    try:
        cells = verify_parts.by_test(rec["doc"].get("cells") or [], "the prior's unit")
    except verify_parts.JoinError:
        return []

    def equal(field):
        return bool(nu.get(field)) and nu.get(field) == pu.get(field)
    have, of_file = dict(key_files(nk), **(now.get("beside") or {})), _unit_of_file(nk)

    def same_library(f, was):
        """A library a process opened: the bytes it was, or another unit's held by its key for this one (`held_same`)."""
        return _same_file(was, have.get(f)) or (of_file.get(f) != unit and held_same(nk, pk, unit, of_file.get(f)))
    if split:
        if not same_unit_bytes(nk, pk, unit):   # (a family whose own library changed is recorded whole)
            return []
        front_same = equal("run_key") or same_front_bytes(nk, pk)
        # with no record of what a test opened: the unit's own library, every one it could reach, and those beside
        whole = reach_ok and front_same and all(same_unit_bytes(nk, pk, u) or held_same(nk, pk, unit, u)
                                                for u in _reach(nu, pu, unit)) and not (
            beside_suffixes(library_stem(front)) and _beside_against(now, prior))
    else:   # (one library holds every unit: its bytes are all of them)
        front_same = whole = (nk.get("libraries") or {}).get(front) == (pk.get("libraries") or {}).get(front) and equal("run_key")
    held, moved = set(), set()   # (a test two processes are said to have answered stands only when both do)
    for tests, opened in _parts_of(rec, prior, front):
        if opened is None or not split:
            same = whole
        else:
            same = (front_same or equal("front_key")) and all(
                same_library(f, opened[f]) for f in opened if f != front)
        (held if same else moved).update(cells if tests is None else tests)
    held -= moved
    passed = ("MATCHED", "NOT_ON_COLUMN") + (("OWED",) if allow_owed else ())
    out = []
    for t in lanes_now:
        part = test_word(nu, t)[0]
        cell = cells.get(t) or {}
        if (part and part == test_word(pu, t)[0] and t in held and (free is None or t in free)
                and cell.get("outcome") in passed and cell.get("answer") in verify_parts.ANSWERS
                and cell.get("answer") != "WRONG"):
            out.append(t)
    return out


def decide(units, now, priors, allow_owed=False, lanes=None, workers_n=None, facts=()):
    """THE DECISION. UNITS: the verify units the column runs. NOW: {"keys", "bound", "why", "form"} (`bind` plus the
    run's form line). PRIORS: loaded records (`load_record`), in preference order. LANES: {unit: [lane]} of the
    current index (`index_lanes`). FACTS: version-probe facts beside the priors' own (`load_facts`: the CPU column's
    records), read only across a version. Returns the plan: {"format", "changed": [unit], "unchanged": [unit],
    "units": {unit: {"changed", "why", "from", "lanes", "run", "carried"}}}. A unit is UNCHANGED only when some prior passes
    every check of `_unit_against`; with no prior, or keys not bound, every unit is CHANGED (invariants 1, 3, 7). A CHANGED
    unit's tests are decided one by one against the prior that keeps the most of them ("from"; `_tests_against`): "carried"
    {test: its data digest} keep their verdicts and "run" are the others; a unit all of whose tests are kept (one of its
    tests was removed, or one's place moved) is UNCHANGED too, with its "carried". The lane counts are of tests run and
    not."""
    lanes = lanes if lanes is not None else {}
    plan = {"format": PLAN_FORMAT, "form": now.get("form"), "bound": bool(now.get("bound")),
            "bound_why": now.get("why") or "", "priors": [p["label"] for p in priors], "units": {}}
    # THE REACH, HELD TO WHAT RAN (`reach_misses`): a unit a record shows outside its reach is taken by no reach
    missed = reach_misses(units, now, priors) if now.get("bound") and priors else {}
    plan["reach_misses"] = missed

    def one(unit):
        row = {"changed": True, "why": [], "from": None, "lanes": list(lanes.get(unit) or [])}
        if not now.get("bound"):
            row["why"] = ["the bytes under test are not bound to keys from their build: %s" % (now.get("why") or "?")]
        elif not priors:
            row["why"] = ["no prior record (record all)"]
        else:
            for p in priors:
                why = _unit_against(unit, now, p, lanes.get(unit), allow_owed, facts, unit not in missed)
                if not why:
                    row["changed"], row["from"], row["why"] = False, p["label"], []
                    row["key"] = now["keys"]["units"][unit]["key"]
                    break
                row["why"].append("%s: %s" % (p["label"], "; ".join(why)))
        row["run"] = list(row["lanes"]) if row["changed"] else []
        if row["changed"] and now.get("bound"):   # (which of them run in one process: verify_parts.partition)
            nu = ((now.get("keys") or {}).get("units") or {}).get(unit)
            row["names"] = {t: names for t, names in ((t, test_word(nu, t)[1]) for t in row["lanes"]) if names}
        if row["changed"] and now.get("bound") and priors:
            kept, best = [], None
            for p in priors:
                tests = _tests_against(unit, now, p, lanes.get(unit), allow_owed, facts, unit not in missed)
                if len(tests) > len(kept):   # (the first of equals)
                    kept, best = tests, p
            if kept:
                nu = now["keys"]["units"][unit]
                row["from"], row["carried"] = best["label"], {t: test_word(nu, t)[0] for t in kept}
                row["run"] = [t for t in row["lanes"] if t not in row["carried"]]
                if not row["run"]:
                    row["changed"], row["key"] = False, nu.get("key", "")
        return unit, row
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(units) or 1, workers_n or workers()))) as pool:
        plan["units"] = dict(pool.map(one, list(units)))
    plan["changed"] = [u for u in units if plan["units"][u]["changed"]]
    plan["unchanged"] = [u for u in units if not plan["units"][u]["changed"]]
    plan["lanes_changed"] = sum(len(row["run"]) for row in plan["units"].values())
    plan["lanes_unchanged"] = sum(len(row["lanes"]) - len(row["run"]) for row in plan["units"].values())
    return plan


def load_priors(paths, workers_n=None):
    paths = [Path(p) for p in paths]
    if not paths:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(paths), workers_n or workers()))) as pool:
        loaded = list(pool.map(load_record, paths))
    return [r for r in loaded if r is not None]


def fact_sources(column=FACTS_COLUMN, store=STORE, root=ROOT):
    """The records whose version-probe facts every column reads (module note): the CPU column's on this machine and the
    last recorded release's in the tree (`prior_records`)."""
    return prior_records(column, store, root)


def load_fact(path):
    """The version-probe fact of a record file or a run's OUT directory, or None (a record without one, unreadable)."""
    p = Path(path)
    try:
        if p.is_dir():
            f = p / "version-probe.json"
            return json.loads(f.read_text()) if f.is_file() else None
        doc = json.loads(gzip.decompress(p.read_bytes()) if p.name.endswith(".gz") else p.read_bytes())
    except (OSError, ValueError, EOFError):
        return None
    return doc.get("version_probe") if isinstance(doc, dict) else None


def load_facts(paths, workers_n=None):
    """The facts of PATHS, read side by side (each a whole record file); those without one are left out."""
    paths = [Path(p) for p in paths]
    if not paths:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(paths), workers_n or workers()))) as pool:
        return [f for f in pool.map(load_fact, paths) if isinstance(f, dict)]


def carry_facts(plan, priors, now, out):
    """THE VERSION PROBE, never twice on one content: each UNCHANGED unit's row of the fact of the prior it was taken
    from, when that row is of the same unit key (the same bytes: invariant 2 and 3 held for the take), as
    OUT/units/<unit>/version-fact.json; `probe-plan` then probes only the units without one. Returns the count."""
    by_label = {p["label"]: p for p in priors}
    n = 0
    for unit in plan["unchanged"]:
        prior = by_label.get(plan["units"][unit]["from"]) or {}
        row = _fact_row(prior.get("version_probe"), unit)
        key = ((now.get("keys") or {}).get("units") or {}).get(unit, {}).get("key")
        if row is None or not key or row.get("key") != key:
            continue
        carried = dict(row, carried_from=plan["units"][unit]["from"])
        (Path(out) / "units" / unit / "version-fact.json").write_text(json.dumps(carried, indent=1, sort_keys=True) + "\n")
        n += 1
    return n


def probe_word(version):
    """The probe's version word for a library of VERSION (never VERSION itself). EVERY numeric part is moved, not only
    a suffix added (audit reuse-probe, 2026-12-11): a lane that reads only part of the version (major.minor, a number
    compare, a fixed-width cut) would not move under `<version>+versionprobe` and be called free, then move at the next
    real bump; here each number is raised by one (0.9.1 -> 1.10.2) and the suffix added, so the word differs from the
    version in every component, in length and in its local part. A version with no number keeps the suffix form."""
    moved = re.sub(r"\d+", lambda m: str(int(m.group(0)) + 1), str(version))
    if moved == str(version):
        moved = "probe-" + moved
    return "%s%s" % (moved, PROBE_SUFFIX)


def _run_doc(d):
    """A unit directory's (rc, document) or (None, None)."""
    try:
        rc = int((d / "rc").read_text().strip())
        doc = json.loads((d / "core-verify.json").read_text())
    except (OSError, ValueError):
        return None, None
    return rc, (doc if isinstance(doc, dict) else None)


def probe_plan(out):
    """The units of a column run (OUT) to probe: every unit that passed (0, or 5 with lanes OWED) with a document and no
    carried fact; none when the run's keys were not bound (a fact of unbound bytes binds nothing). Writes
    OUT/probe/word. Returns (word or None, [unit], why)."""
    out = Path(out)
    keys_path = out / "unit-keys.json"
    if not keys_path.is_file():
        return None, [], "the run's keys were not bound to its bytes: no fact could be bound, nothing is probed"
    try:
        version = json.loads(keys_path.read_text()).get("version")
    except (OSError, ValueError):
        version = None
    if not version or version == "-":
        return None, [], "the run's keys name no version"
    word = probe_word(version)
    (out / "probe").mkdir(parents=True, exist_ok=True)
    (out / "probe" / "word").write_text(word + "\n")
    units = []
    for d in sorted((out / "units").iterdir()) if (out / "units").is_dir() else []:
        rc, doc = _run_doc(d)
        if rc in (0, 5) and doc is not None and not (d / "version-fact.json").is_file():
            units.append(d.name)
    return word, units, ""


def compare_lanes(run_doc, probe_doc, word):
    """{lane: free | bearing | unknown} of one unit: the run's digest against the probe's, lane by lane. Every lane is
    `unknown` when the probe's document does not carry the probe word in its provenance (the word did not reach the
    lanes: the probe proves nothing)."""
    def digests(doc):
        return {str(c.get("lane")): str(c.get("digest") or "") for c in (doc or {}).get("cells") or []
                if isinstance(c, dict)}
    run, probe = digests(run_doc), digests(probe_doc)
    reached = isinstance(probe_doc, dict) and (probe_doc.get("provenance") or {}).get("version") == word
    out = {}
    for lane, d in run.items():
        p = probe.get(lane, "")
        if not reached or not d or not p or d == "-" or p == "-":
            out[lane] = UNKNOWN
        else:
            out[lane] = FREE if d == p else BEARING
    return out


def probe_fact(out, workers_n=None):
    """THE FACT (module note): OUT/version-probe.json from the carried rows (units/<unit>/version-fact.json) and the
    probe's runs (probe/units/<unit>/), each unit with the run's key and source key. A unit neither carried nor probed
    has no row (CHANGED on a version bump). Units are compared side by side. Returns the document, or None without
    bound keys."""
    out = Path(out)
    try:
        keys = json.loads((out / "unit-keys.json").read_text())
        word = (out / "probe" / "word").read_text().strip() if (out / "probe" / "word").is_file() else ""
    except (OSError, ValueError):
        return None
    if not isinstance(keys, dict) or keys.get("schema") != KEYS_FORMAT:
        return None
    key_units = keys.get("units") or {}

    def one(d):
        unit = d.name
        ku = key_units.get(unit) or {}
        carried = d / "version-fact.json"
        if carried.is_file():
            try:
                row = json.loads(carried.read_text())
            except (OSError, ValueError):
                row = None
            if isinstance(row, dict) and row.get("key") == ku.get("key"):
                return unit, row
            return unit, None
        rc, doc = _run_doc(d)
        prc, pdoc = _run_doc(out / "probe" / "units" / unit)
        if rc not in (0, 5) or doc is None or not word:
            return unit, None
        lanes = compare_lanes(doc, pdoc if prc is not None else None, word)
        return unit, {"key": ku.get("key"), "source_key": ku.get("source_key"), "lanes": lanes, "probe_rc": prc}
    dirs = sorted(p for p in (out / "units").iterdir() if p.is_dir()) if (out / "units").is_dir() else []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(dirs) or 1, workers_n or workers()))) as pool:
        rows = {u: r for u, r in pool.map(one, dirs) if r is not None and r.get("key")}
    doc = {"format": FACT_FORMAT, "base_version": keys.get("version"), "probe_word": word or None,
           "library": keys.get("library"), "target": keys.get("target"), "mode": keys.get("mode"), "units": rows}
    (out / "version-probe.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


def materialize(plan, priors, out):
    """Each UNCHANGED unit's prior record as OUT/units/<unit>/ (core-verify.json, core-verify.log, rc, seconds 0, and
    `reused` naming the prior and the key): tools/ops/core_verify_merge.py merges it with the units that ran. And for each
    CHANGED unit what of it is left to run and what is carried (tools/ops/verify_parts.py joins them after the run):
    units/<unit>/parts/<k>/tests, the tests of one process, one a line (no such file: the whole unit in one), and
    units/<unit>/carried.json."""
    by_label = {p["label"]: p for p in priors}

    def write(d, name, doc):
        (d / name).write_text(json.dumps(doc, indent=1, sort_keys=name != "core-verify.json") + "\n")
    for unit in plan["unchanged"]:
        row = plan["units"][unit]
        prior = by_label[row["from"]]
        rec = prior["units"][unit]
        d = Path(out) / "units" / unit
        d.mkdir(parents=True, exist_ok=True)
        doc, rc, opened, parts = rec["doc"], rec["rc"], rec.get("opened"), rec.get("parts")
        if row.get("carried"):   # (decided test by test: the tests the table holds now, in its order)
            kept = _carried(unit, row, prior)
            cells = verify_parts.by_test(kept["cells"], unit)
            doc = verify_parts.whole_document(rec["doc"], [cells[t] for t in row["lanes"]], unit)
            rc, opened, parts = doc["exit"], kept["opened"], kept["parts"]
        write(d, "core-verify.json", doc)
        (d / "core-verify.log").write_text(rec.get("log") or "")
        (d / "rc").write_text("%d\n" % rc)
        (d / "seconds").write_text("0\n")
        if isinstance(opened, dict):   # (what it opened when it ran, for the run after this one)
            write(d, "opened.json", opened)
        if isinstance(parts, list):
            write(d, "parts.json", parts)
        (d / "reused").write_text("%s key %s\n" % (row["from"], row.get("key", "")))
    for unit in plan["changed"]:
        row = plan["units"][unit]
        d = Path(out) / "units" / unit
        parts = verify_parts.partition(row.get("run") or [], row.get("names") or {})
        # (lane w1473: a unit that leaves a test out is asked for by the names of the others)
        whole = (not row.get("carried") and unit not in (plan.get("inherited") or {})
                 and (len(parts) < 2 or any("," in t for t in row["lanes"])))
        for k, tests in enumerate([[]] if whole else parts):
            (d / "parts" / str(k)).mkdir(parents=True, exist_ok=True)
            if tests:
                (d / "parts" / str(k) / "tests").write_text("\n".join(tests) + "\n")
        if row.get("carried"):
            write(d, "carried.json", _carried(unit, row, by_label[row["from"]]))


def _carried(unit, row, prior):
    """What the plan's ROW of UNIT keeps of PRIOR, as tools/ops/verify_parts.py joins it: the prior's document without its
    cells, the kept tests' cells, their data digests, the processes that answered them, and what those opened, None when
    one has no record."""
    rec, kept = prior["units"][unit], row["carried"]
    parts, opened = [], {}
    for tests, of_it in _parts_of(rec, prior, (prior.get("keys") or {}).get("library")):
        mine = [t for t in (row["lanes"] if tests is None else tests) if t in kept]
        if mine:
            parts.append(verify_parts.part_row(mine, of_it, row["from"]))
            opened = None if opened is None or of_it is None else dict(opened, **of_it)
    return {"from": row["from"], "doc": {k: v for k, v in rec["doc"].items() if k != "cells"},
            "cells": [c for c in rec["doc"].get("cells") or [] if c.get("lane") in kept], "tests": kept, "parts": parts,
            "opened": opened}


# ---------------------------------------------------------------------------------------- records
# A RECORD FILE SAYS EACH TEST'S NAME ONCE (audit w1114a). A record is one of the release's committed files (at most 2 MiB
# each: tools/ops/verdict_table.py FILE_CAP). The last release's holds 3,730 tests in 261 kB, 70 bytes a test after gzip;
# the lane added a key per test (20 random digits, 11 bytes), the test's name in the keys, in the processes' lists and, for a
# unit run in part, in the document's "tests" (about 10 bytes each, too far apart for gzip to find). At 16,737 tests that is
# 1.2 MB of the old words and up to 0.9 MB more, at the cap. So a packed unit's cells give the names and their order, and the
# three others are lists in that order: 1.2 MB + 0.2 MB. `load_record` gives the full form back; a unit whose words do not
# fit the form (a name twice, a list that is not the cells') is packed as it is.
def _packed_unit(rec, row):
    """(REC, its keys ROW) of one unit in the packed form (note above)."""
    names = [c.get("lane") for c in rec["doc"].get("cells") or [] if isinstance(c, dict)]
    words = row.get("tests") if isinstance(row, dict) else None
    if (not all(isinstance(n, str) for n in names) or len(set(names)) != len(names) or not isinstance(words, dict)
            or set(words) != set(names)):
        return rec, row
    rec, row = dict(rec), dict(row, tests=[words[n] for n in names])
    said = rec["doc"].get("tests")
    if isinstance(said, dict) and isinstance(said.get("ran"), dict):
        ran, carried = said.get("ran") or {}, said.get("carried") or {}
        kept = carried.get("tests") or {}
        if dict(ran, **kept) == {n: words[n].partition(" ")[0] for n in names} and not set(ran) & set(kept):
            rec["doc"] = dict(rec["doc"], tests={"from": carried.get("from"), "ran": "".join("01"[n in ran] for n in names)})
    parts = rec.get("parts")
    if isinstance(parts, list) and all(isinstance(p, dict) and isinstance(p.get("tests"), list) for p in parts):
        of = {t: k for k, p in enumerate(parts) for t in p["tests"]}
        if set(of) == set(names) and sum(len(p["tests"]) for p in parts) == len(names):
            rec["parts"] = {"rows": [dict(p, tests=None) for p in parts], "of": [of[n] for n in names]}
    return rec, row


def _unpacked_unit(rec, row):
    """`_packed_unit` undone, in place; a part already in the full form is left alone."""
    doc = rec.get("doc") if isinstance(rec.get("doc"), dict) else {}
    names = [c.get("lane") for c in doc.get("cells") or [] if isinstance(c, dict)]
    if isinstance(row, dict) and isinstance(row.get("tests"), list):
        # (a list of another length is no words: no test of it is carried)
        row["tests"] = dict(zip(names, row["tests"])) if len(row["tests"]) == len(names) else {}
    said, words = doc.get("tests"), row.get("tests") if isinstance(row, dict) else None
    if isinstance(said, dict) and isinstance(said.get("ran"), str):
        digest = {n: str((words or {}).get(n) or "").partition(" ")[0] for n in names}
        ran = {n for n, bit in zip(names, said["ran"]) if bit == "1"}
        doc["tests"] = {"ran": {n: digest[n] for n in names if n in ran}}
        if said.get("from") is not None:
            doc["tests"]["carried"] = {"from": said["from"], "tests": {n: digest[n] for n in names if n not in ran}}
    parts = rec.get("parts")
    if isinstance(parts, dict):
        of, rows = parts.get("of") or [], parts.get("rows") or []
        rec["parts"] = [dict(p, tests=[n for n, k in zip(names, of) if k == at]) for at, p in enumerate(rows)]


def pack(out_dir, dest):
    """A column's run (core_verify_column.sh OUT) as one record file: its library-form line, its keys (present only when
    they were bound to the bytes that ran), and every PASSED unit's exit, document and log (a failed unit's record is
    never reused: invariant 4)."""
    rec = load_record(out_dir)
    if rec is None:
        raise SystemExit("release_changed: %s is not a column run" % out_dir)
    units = {u: r for u, r in rec["units"].items() if r.get("rc") in (0, 5) and isinstance(r.get("doc"), dict)}
    keys = rec["keys"]
    if isinstance(keys, dict) and isinstance(keys.get("units"), dict):   # (a name once: note above)
        rows = dict(keys["units"])
        for u in units:
            if u in rows:
                units[u], rows[u] = _packed_unit(units[u], rows[u])
        # (a unit without a passed record has nothing to carry: its tests' words are not kept)
        rows = {u: row if u in units or not isinstance(row, dict) else {k: v for k, v in row.items() if k != "tests"}
                for u, row in rows.items()}
        keys = dict(keys, units=rows)
    doc = {"format": RECORD_FORMAT, "library_form": rec["library_form"], "keys": keys, "units": units,
           "device": rec.get("device") or "", "beside": rec.get("beside")}
    # THE VERSION PROBE's fact travels with the record (module note): kept with the release's records, read from there
    if isinstance(rec.get("version_probe"), dict):
        doc["version_probe"] = rec["version_probe"]
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(doc, sort_keys=True).encode(), mtime=0))
    tmp.replace(dest)
    return dest


def store(out_dir, column, store_dir=STORE):
    """Pack a column's run into this machine's store as <column>/<library sha16>-<unix time>.record.json.gz; nothing
    when the run had no bound keys (it could never be reused)."""
    rec = load_record(out_dir)
    keys = (rec or {}).get("keys")
    if not isinstance(keys, dict) or keys.get("schema") != KEYS_FORMAT:
        return None
    sha = (keys.get("libraries") or {}).get(keys.get("library")) or "nolibrary"
    return pack(out_dir, Path(store_dir) / column / ("%s-%d.record.json.gz" % (sha[:16], int(time.time()))))


# ---------------------------------------------------------------------------------------- command line
def _now(args, device=None):
    """The library under test (`bind`), its form line and (invariant 8) the libraries beside it and DEVICE (default:
    this machine's)."""
    b = bind(args.lib_dir, args.name)
    if b["bound"]:
        data_now(b["keys"], args.models_dir)
    b["form"] = form_line(args.lib_dir, args.name)
    b["beside"] = beside_files(args.lib_dir, args.name)
    b["device"] = device_word(args.name) if device is None else device
    return b


def _priors(args):
    paths = list(args.prior or [])
    if getattr(args, "column", None) and not paths and not getattr(args, "record_all", False):
        paths = prior_records(args.column)
    return load_priors(paths)


def _facts(args, priors):
    """The version-probe facts beside the priors' own: --facts, else the --facts-column's records (default the CPU
    column's: `fact_sources`); none when there is no prior (nothing could be taken)."""
    if not priors:
        return []
    paths = list(getattr(args, "facts", None) or [])
    if not paths and getattr(args, "facts_column", ""):
        paths = fact_sources(args.facts_column)
    return load_facts(paths)


def cmd_plan(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    units = [u for u in re.split(r"[\s,]+", args.units or "") if u]
    now = _now(args)
    priors = _priors(args)
    lanes = index_lanes()
    # lane w1473 (tools/ops/verify_inherited.py): what this column leaves out, only when asked: its units' tests are the others
    skipped = {u: t for u, t in (verify_inherited.left_out(lanes, args.name) if args.inherit else {}).items() if u in units}
    (out / verify_inherited.NOTE).unlink(missing_ok=True)
    if skipped:
        (out / verify_inherited.NOTE).write_text(json.dumps(skipped, indent=1, sort_keys=True) + "\n")
        lanes = verify_inherited.without(lanes, skipped)
    plan = decide(units, now, priors, allow_owed=args.allow_owed, lanes=lanes, facts=_facts(args, priors))
    plan["inherited"] = skipped
    (out / "library-form").write_text(now["form"] + "\n")
    (out / "device").write_text(now["device"] + "\n")
    (out / "beside.json").write_text(json.dumps(now["beside"], indent=1, sort_keys=True) + "\n")
    (out / "unit-keys.json").unlink(missing_ok=True)
    if now["bound"]:
        # invariant 1: a run's keys are kept only when they describe its bytes, so only such a run is reused later; with
        # the words of the data it reads (`data_now`)
        (out / "unit-keys.json").write_text(json.dumps(now["keys"], indent=1, sort_keys=True) + "\n")
    # every unit's directory, not only UNITS': the record packs what is there under THIS run's keys (audit w1114a: a second
    # run into one OUT with other units left the first run's verdicts, of other bytes, to be packed with the new keys)
    shutil.rmtree(out / "units", ignore_errors=True)
    materialize(plan, priors, out)
    carried = carry_facts(plan, priors, now, out) if now["bound"] else 0
    (out / "reuse-plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    print("reuse keys: %s" % ("bound to the bytes under test" if now["bound"] else "NOT bound: " + now["why"]))
    print("version-probe facts carried from the priors: %d units" % carried)
    for u, units_opened in sorted(plan["reach_misses"].items()):
        print("REACH MISSES %s: a recorded run of it opened %s, which its key's reach does not hold (a key that misses an "
              "edge: tools/ops/check_tiers.py unit_reach)" % (u, ", ".join(units_opened)))
    for u in plan["changed"]:
        row = plan["units"][u]
        print("CHANGED %s (%d of %d lanes run): %s" % (u, len(row["run"]), len(row["lanes"]), "; ".join(row["why"])[:400]))
    print("reuse: %d of %d units taken whole, %d run, %d of them in part; %d lanes carried, %d run; priors %d" % (
        len(plan["unchanged"]), len(units), len(plan["changed"]),
        sum(1 for u in plan["changed"] if plan["units"][u].get("carried")), plan["lanes_unchanged"], plan["lanes_changed"],
        len(priors)))
    return 0


def cmd_changed(args):
    lanes = index_lanes()
    units = [u for u in re.split(r"[\s,]+", args.units or "") if u] or [u for u, ls in lanes.items() if ls]
    now = _now(args, device=ANY_DEVICE)   # (a comparison of two builds; the run itself asks its own device)
    priors = _priors(args)
    plan = decide(units, now, priors, allow_owed=args.allow_owed, lanes=lanes, facts=_facts(args, priors))
    if args.json:
        Path(args.json).write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    for u in plan["changed"]:
        print("CHANGED %s %d lanes" % (u, len(plan["units"][u]["run"])))
    print("changed: %d units (%d lanes); unchanged: %d units (%d lanes)" % (
        len(plan["changed"]), plan["lanes_changed"], len(plan["unchanged"]), plan["lanes_unchanged"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "changed"):
        p = sub.add_parser(name)
        p.add_argument("--lib-dir", required=True)
        p.add_argument("--name", required=True, help="the library's name without lib and extension")
        p.add_argument("--prior", action="append", default=[], help="a column run (OUT) or record file; repeatable")
        p.add_argument("--units", default="", help="the units (space or comma list); `changed`: default every unit")
        p.add_argument("--allow-owed", action="store_true", help="a prior unit that exited 5 (lanes OWED) may be taken")
        p.add_argument("--models-dir", default="", help="the verify's data files the run reads (default: this checkout's)")
        p.add_argument("--facts", action="append", default=[],
                       help="a record file or run OUT whose version-probe fact is read beside the priors'; repeatable")
        p.add_argument("--facts-column", default=FACTS_COLUMN,
                       help="with no --facts: this column's records (store, then the tree's) give the facts; '' none")
        if name == "plan":
            p.add_argument("--out", required=True)
            p.add_argument("--inherit", action="store_true",
                           help="leave out the tests whose bits follow from others' (tools/ops/verify_inherited.py; a GPU column alone)")
        else:
            p.add_argument("--column", default="", help="with no --prior: this machine's store and the tree's record")
            p.add_argument("--record-all", action="store_true", help="no prior: every unit CHANGED")
            p.add_argument("--json", default="")
    p = sub.add_parser("pack")
    p.add_argument("out")
    p.add_argument("dest")
    p = sub.add_parser("store")
    p.add_argument("out")
    p.add_argument("--column", required=True)
    p = sub.add_parser("priors")
    p.add_argument("--column", required=True)
    p = sub.add_parser("probe-plan", help="THE VERSION PROBE: write OUT/probe/word, print the units to probe")
    p.add_argument("out")
    p = sub.add_parser("probe-fact", help="THE VERSION PROBE: OUT/version-probe.json from the probe's runs")
    p.add_argument("out")
    p = sub.add_parser("opened", help="WHAT THE LANES OPENED: OUT/units/<unit>/opened.json from the units' traces")
    p.add_argument("out")
    p.add_argument("--lib-dir", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "opened":
        print("opened: %d units say which built libraries their lanes opened" % len(note_opened(args.out, args.lib_dir)))
        return 0
    if args.cmd == "probe-plan":
        word, units, why = probe_plan(args.out)
        if word is None:
            print("release_changed: no version probe: %s" % why, file=sys.stderr)
        print(" ".join(units))
        return 0
    if args.cmd == "probe-fact":
        doc = probe_fact(args.out)
        if doc is None:
            print("version probe: no fact (the run's keys were not bound)")
            return 0
        counts = {FREE: 0, BEARING: 0, UNKNOWN: 0}
        for row in doc["units"].values():
            for v in row["lanes"].values():
                counts[v] = counts.get(v, 0) + 1
        print("version probe: %d units with a fact (%d carried); lanes free %d, version-bearing %d, unknown %d" % (
            len(doc["units"]), sum(1 for r in doc["units"].values() if r.get("carried_from")), counts[FREE],
            counts[BEARING], counts[UNKNOWN]))
        return 0
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "changed":
        return cmd_changed(args)
    if args.cmd == "pack":
        print(pack(args.out, args.dest))
        return 0
    if args.cmd == "store":
        dest = store(args.out, args.column)
        print(dest if dest else "release_changed: %s had no bound keys: not stored" % args.out)
        return 0
    for p in prior_records(args.column):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
