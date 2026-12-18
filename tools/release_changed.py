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
        the last recorded release (the tree's bench/results/release_evidence/core-verify/<column>.record.json.gz, and
        the column records kept on this machine), the units CHANGED and the lanes they hold.
    python3 tools/release_changed.py pack OUT DEST         a column's run as one record file (what a later run reuses)
    python3 tools/release_changed.py store OUT --column C  pack it into this machine's record store
    python3 tools/release_changed.py priors --column C     the record files a run of column C may reuse from (this
                                                           machine's, R2's of this version, the tree's; the count line
                                                           `priors N (box M, R2 K, tree T)` on stderr)
    python3 tools/release_changed.py r2-map --version V --column C [--column C2] [--library-sha C=SHA]
                                                           ON THE MAC: CORE_RECORDS_R2=<map> for a box job (THE RECORDS
                                                           IN R2, below `prior_records`): the GETs of the newest records
                                                           of V per column and a PUT for the job's own
    python3 tools/release_changed.py probe-plan OUT        THE VERSION PROBE (below): writes OUT/probe/word, prints the
                                                           units of a column run to probe (none without bound keys)
    python3 tools/release_changed.py probe-fact OUT        the fact of the probe's runs: OUT/version-probe.json

A PRIOR is a recorded column: a core_verify_column.sh OUT directory or a record file (`pack`). A unit is UNCHANGED
against a prior only when every check below holds; anything unknown, missing or unreadable is CHANGED, and a unit
CHANGED against every prior is run. THE SEVEN INVARIANTS (cicd-eval-AUDIT.md section 6), each named where enforced:

  1. KEYS FROM THE BUILD. A unit is reused only through keys written by the build that produced its bytes
     (tools/ops/capi_build.sh -> tools/ops/capi_split.py keys, format v2, beside the library). A build of chosen units
     writes no keys: nothing in its directory is reused.
  2. RAW-BYTE KEYS. The key (capi_split.py verify_keys: the unit's source closure, the front's, its references, its
     lane table, the units its lanes reach, flags, toolchain pin, post-compile build steps and environment, C compiler)
     is equal, OR THE BUILT BYTES ARE (2026-12-16: a `fast`-only edit of two files the `identical` units import moved
     every identical key and re-ran 451 of 946 evidence rows, job cpc1-0020, although the libraries compiled to the same
     code): a unit whose key moved is still taken when the front, its own library and the library of every unit its
     lanes reach are all the prior's bytes (invariant 3's comparison, and the front's too). The bytes are what runs:
     the references and the lane table are compiled into the front, the flags, the build steps and environment and the
     compiler are in the libraries' bytes, the C compiler's output is libMojolearnMath (compared), the toolchain's
     runtime is the keys' "runtime" (compared). Nothing else narrows the key.
  3. BYTES BOUND AT VERIFY TIME. Every file the keys name (the library, libMojolearnMath, each unit library of a split
     build) must hash to the keys' sha256 in the directory under test, else no unit of it is reused. And THE SAME
     BYTES as the prior: a split unit's own library and the libraries of every unit its lanes reach (by a class its
     table names, the keys' "reaches", and through a seam, their "seam_reach": tools/ops/check_tiers.py), and
     libMojolearnMath, byte-equal to the prior's; a single library byte-equal as a whole (one compile holds every
     family, so a unit's machine code is not separable from the others': any byte moved re-runs every unit). The
     split FRONT (the hubs and the verify runner every lane passes through) is held by its key, which is in every
     unit's key, not by its bytes: the front also compiles the verify index with every unit's recorded references,
     so recording one unit's references moves the front's bytes without moving any other unit's code. (A unit whose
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
     the verify runner python_capi/mojolearn_capi, the merge, the column script and this module) equals the run's.
  7. RECORD ALL. No prior (core_verify_column.sh without --reuse-unchanged; tools/release_capi.py --record-all,
     tools/record_identity_column.sh --record-all) runs every unit.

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
stores it in the column's record, so it is kept with the release's records (tools/release_evidence_set.py commits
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
decisions are independent and mapped over the same pool; the prior records are read side by side; the R2 records are
fetched side by side (one thread a record, at most the cores) and the Mac lists the columns' prefixes side by side.
Nothing else is worth a pool (a few JSON documents).
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import built_bytes  # noqa: E402  (the digest of a built library's bytes: `same`)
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
#: the last recorded release's column records, in the tree (tools/release_evidence_set.py writes them; the release
#: tag's commit holds them, so a box's worktree of a later commit reads them without a download)
TREE_RECORDS = "bench/results/release_evidence/core-verify"
#: this machine's own column records (a box keeps its columns across jobs; the laptop its Apple column)
STORE = Path(os.environ.get("MOJOLEARN_COLUMN_RECORDS", str(Path.home() / "mojolearn-column-records")))
#: the verify harness a verdict is reused under (invariant 6)
HARNESS_FILES = ("tools/ops/core_verify_merge.py", "tools/ops/core_verify_column.sh", "tools/release_changed.py")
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


def harness_digest(root=ROOT):
    """sha256 over the verify harness (HARNESS_TREES' .py files, HARNESS_FILES): path and bytes, in path order."""
    root = Path(root)
    files = sorted(p for t in HARNESS_TREES for p in (root / t).rglob("*.py"))
    files += [root / f for f in HARNESS_FILES]
    h = hashlib.sha256()
    for p in sorted(set(files)):
        h.update(p.relative_to(root).as_posix().encode() + b"\0"
                 + (hashlib.sha256(p.read_bytes()).digest() if p.is_file() else b"-"))
    return h.hexdigest()


def form_line(lib_dir, name, root=ROOT):
    """The library-form line (invariant 6): `split|single lib-name harness=<digest>`; split when units.json is beside
    the library (tools/ops/capi_split.py writes it)."""
    form = "split" if (Path(lib_dir) / "units.json").is_file() else "single"
    return "%s %s harness=%s" % (form, name, harness_digest(root))


# ---------------------------------------------------------------------------------------- the current tree's lanes
def index_lanes(src=SRC):
    """{unit: [lane name]} from the generated verify index (core/verify_table.mojo: VERIFY_LANE_NAMES, one a line;
    VERIFY_LANE_PLACES, 7 digits a lane: its table (2) and its number there (5); VERIFY_TABLE_UNITS, the tables in
    order). {} when the index cannot be read: every unit's lanes are then unknown, and only counts are reported."""
    try:
        text = (Path(src) / "core" / "verify_table.mojo").read_text()
        names = re.search(r'^comptime VERIFY_LANE_NAMES: StaticString = "(.*)"$', text, re.M).group(1).split("\\n")
        places = re.search(r'^comptime VERIFY_LANE_PLACES: StaticString = "(.*)"$', text, re.M).group(1)
        units = re.search(r'^comptime VERIFY_TABLE_UNITS: StaticString = "(.*)"$', text, re.M).group(1).split("\\n")
    except (OSError, AttributeError):
        return {}
    if len(places) != 7 * len(names):
        return {}
    out = {u: [] for u in units}
    for i, lane in enumerate(names):
        t = int(places[7 * i:7 * i + 2])
        if t >= len(units):
            return {}
        out[units[t]].append(lane)
    return out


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
            form = (p / "library-form").read_text().strip() if (p / "library-form").is_file() else ""
            return {"label": label(p), "library_form": form, "keys": keys, "units": units, "version_probe": fact}
        doc = json.loads(gzip.decompress(p.read_bytes()) if p.name.endswith(".gz") else p.read_bytes())
    except (OSError, ValueError, EOFError) as e:
        print("release_changed: prior %s cannot be read (%s): it takes no part" % (p, e), file=sys.stderr)
        return None
    if not isinstance(doc, dict) or doc.get("format") != RECORD_FORMAT:
        print("release_changed: prior %s is not %s: it takes no part" % (p, RECORD_FORMAT), file=sys.stderr)
        return None
    return {"label": label(p), "library_form": doc.get("library_form") or "", "keys": doc.get("keys"),
            "units": doc.get("units") or {}, "version_probe": doc.get("version_probe")}


def tree_record(column, root=ROOT):
    """The last recorded release's record of COLUMN in the tree, or None."""
    p = Path(root) / TREE_RECORDS / ("%s.record.json.gz" % column)
    return p if p.is_file() else None


def prior_records(column, store=STORE, root=ROOT, environ=None, getter=None):
    """The records a run of COLUMN may reuse from: this machine's store (newest first), then the records of this
    version that earlier boxes put in R2 (`r2_priors`: only when the job was handed a CORE_RECORDS_R2 map; newest
    first), then the tree's last recorded release. Order only decides which prior a unit is taken from when several
    qualify (each one checked whole by `decide`: an R2 record is a prior like any other, never more)."""
    found = sorted((Path(store) / column).glob("*.record.json.gz"), key=lambda p: p.stat().st_mtime, reverse=True) \
        if (Path(store) / column).is_dir() else []
    fetched = r2_priors(column, store, environ, getter, local=found)
    t = tree_record(column, root)
    return found + fetched + ([t] if t else [])


def prior_counts(paths, store=STORE, root=ROOT):
    """(box, r2, tree) counts of prior PATHS: a file under the store's r2/ cache came from R2, the tree's record from
    the tree, every other one (a record or a run directory) from this machine. For the log line `priors N (box M,
    R2 K, tree T)`."""
    box = r2 = tree = 0
    tree_dir = (Path(root) / TREE_RECORDS).resolve()
    for p in paths:
        p = Path(p).resolve()
        if p.parent.name == R2_CACHE and p.parent.parent.parent == Path(store).resolve():
            r2 += 1
        elif p.parent == tree_dir:
            tree += 1
        else:
            box += 1
    return box, r2, tree


def priors_line(paths, store=STORE, root=ROOT):
    """`priors N (box M, R2 K, tree T)` of prior PATHS (`prior_counts`)."""
    paths = list(paths)
    box, r2, tree = prior_counts(paths, store, root)
    return "priors %d (box %d, R2 %d, tree %d)" % (len(paths), box, r2, tree)


# ---------------------------------------------------------------------------------------- THE RECORDS IN R2
# (lane w504, 2026-12-18; 0.9.1: every GPU gate found "0 priors" because its box was new, and reran all 3,730 lanes)
# A column's record (`pack`) leaves the box twice: whole in the job's persisted results (persist-keep.txt), and under a
# stable R2 prefix by version and column, R2_ROOT/<version>/<column>/<utc>-<random>-<library sha16>.record.json.gz, so
# the next box of the SAME version finds it. The credentials never reach a box: the Mac lists the prefix and mints
# presigned GET URLs of the newest records and one presigned PUT URL per column (`r2_map`), handed to the job as ONE
# environment value, CORE_RECORDS_R2 (each URL percent-encoded, so the value is plain characters a box job line carries
# unquoted: tools/nvidia_central.sh env_kv_ok, the AMD steward's command line):
#     v:<version>,get:<column>:<bytes>:<url>,...,put:<column>:<url>,...
# On the box `prior_records` fetches the GETs of its column into <store>/<column>/r2/ (side by side) and `store` PUTs
# the run's record. A fetched record is taken into the decision only when it is whole (its listed size, a gzip that
# decompresses, the record format), of the map's version, of this column's target and mode, with keys of KEYS_FORMAT;
# anything else is REFUSED with a sentence and takes no part (the column then runs what no other prior covers: with no
# prior at all, every unit). A record of another version is refused here even though `decide` can take a unit across
# a version on the version probe's fact: across a version the tree's record is the prior, as before. Nothing here
# changes `decide`: an R2 record is a prior like a record of this box.
R2_VAR = "CORE_RECORDS_R2"
R2_ROOT = "column-records/v1"
R2_CACHE = "r2"                 # <store>/<column>/r2/: the records fetched from R2 (a cache; never pruned)
R2_NEWEST = 4                   # the newest records of a column a map hands a job
R2_EXPIRES = 2 * 24 * 3600      # the URLs' lifetime (a gate may queue; the SigV4 limit is 7 days)
#: the column word -> (target, mode) of its library (tools/release_core_columns.py COLUMNS: the same words and targets;
#: tools/tests/test_release_changed.py holds the two equal)
COLUMN_TARGETS = {"cpu": ("host", "identical"), "metal": ("metal", "identical"), "cuda": ("sm_89", "identical"),
                  "ptx": ("sm_80", "identical"), "hip": ("gfx942", "identical")}
_R2_VERSION_RE = re.compile(r"^[0-9A-Za-z.+-]+$")
_R2_ENV_SAFE_RE = re.compile(r"^[A-Za-z0-9_.,:/@+=%-]*$")   # tools/nvidia_central.sh env_kv_ok's value class


def _enc(url):
    """A URL as plain characters (percent-encoded whole; `~` too, which a box job line does not carry)."""
    import urllib.parse
    return urllib.parse.quote(url, safe="").replace("~", "%7E")


def r2_prefix(version, column):
    return "%s/%s/%s/" % (R2_ROOT, version, column)


def r2_map(version, columns, library_sha=None, newest=R2_NEWEST, put=True, signer=None, lister=None, now=None):
    """ON THE MAC (its R2 credentials; tools/box_persist.py Signer): the CORE_RECORDS_R2 value for a job of VERSION that
    runs COLUMNS: presigned GETs of the NEWEST records under each column's prefix (newest first, with each object's
    listed size) and, with PUT, one presigned PUT per column for the record the job will write (named by the time, a
    random word and LIBRARY_SHA[column] when known). The prefixes are listed side by side (one thread a column: I/O).
    Raises ValueError for a version or column the map cannot carry; a listing that fails raises OSError (the caller
    then hands no map: the job runs with its box's priors only)."""
    import concurrent.futures as cf
    import datetime
    import secrets
    if not _R2_VERSION_RE.match(str(version or "")):
        raise ValueError("the version %r cannot name an R2 prefix" % version)
    columns = list(columns)
    for c in columns:
        if c not in COLUMN_TARGETS:
            raise ValueError("unknown column %r (one of %s)" % (c, ", ".join(COLUMN_TARGETS)))
    if signer is None or lister is None:
        sys.path.insert(0, str(ROOT / "tools"))
        import box_persist as BP
        signer = signer or BP.Signer()
        lister = lister or (lambda prefix: BP.list_prefix(signer, prefix))
    now = now or datetime.datetime.now(datetime.timezone.utc)
    with cf.ThreadPoolExecutor(max_workers=max(1, len(columns))) as pool:
        listed = dict(zip(columns, pool.map(lambda c: lister(r2_prefix(version, c)), columns)))
    out = ["v:%s" % version]
    for c in columns:
        objs = [o for o in listed[c] if str(o[0]).endswith(".record.json.gz") and str(o[0]).startswith(
            r2_prefix(version, c))]
        for key, _when, size in sorted(objs, key=lambda o: (o[1], o[0]), reverse=True)[:max(0, int(newest))]:
            out.append("get:%s:%d:%s" % (c, int(size), _enc(signer.url("GET", key, R2_EXPIRES))))
    if put:
        for c in columns:
            sha = str((library_sha or {}).get(c) or "unbuilt")[:16]
            name = "%s-%s-%s.record.json.gz" % (now.strftime("%Y%m%dT%H%M%SZ"), secrets.token_hex(3), sha)
            out.append("put:%s:%s" % (c, _enc(signer.url("PUT", r2_prefix(version, c) + name, R2_EXPIRES))))
    value = ",".join(out)
    if not _R2_ENV_SAFE_RE.match(value):
        raise ValueError("the map holds characters a box job line cannot carry")
    return value


def parse_r2_map(value):
    """{"version", "get": {column: [(bytes, url, object name)]}, "put": {column: url}} of a CORE_RECORDS_R2 value, and
    [problem] for each entry that could not be read (an unreadable entry takes no part; the others still do)."""
    import urllib.parse
    got = {"version": None, "get": {}, "put": {}}
    problems = []
    for entry in [e for e in str(value or "").split(",") if e]:
        parts = entry.split(":")
        if parts[0] == "v" and len(parts) == 2 and _R2_VERSION_RE.match(parts[1]):
            got["version"] = parts[1]
        elif parts[0] == "get" and len(parts) == 4 and parts[1] in COLUMN_TARGETS and parts[2].isdigit():
            url = urllib.parse.unquote(parts[3])
            name = urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[-1])
            got["get"].setdefault(parts[1], []).append((int(parts[2]), url, name))
        elif parts[0] == "put" and len(parts) == 3 and parts[1] in COLUMN_TARGETS:
            got["put"][parts[1]] = urllib.parse.unquote(parts[2])
        else:
            problems.append("an entry of %s that is not v:, get: or put: (%s...)" % (R2_VAR, entry[:24]))
    if got["version"] is None and (got["get"] or got["put"]):
        problems.append("%s names no version (v:<version>): none of its records is used" % R2_VAR)
        got["get"], got["put"] = {}, {}
    return got, problems


def r2_record_problem(data, size, column, version):
    """'' when DATA (the fetched bytes of an R2 record listed at SIZE bytes) is a whole record of COLUMN at VERSION,
    else the sentence that refuses it."""
    if size is not None and len(data) != size:
        return "it is truncated or damaged: %d bytes fetched, %d listed" % (len(data), size)
    try:
        doc = json.loads(gzip.decompress(data))
    except (OSError, EOFError, ValueError) as e:
        return "it is not a readable gzip of a JSON record (%s)" % (str(e)[:120] or type(e).__name__)
    if not isinstance(doc, dict) or doc.get("format") != RECORD_FORMAT:
        return "it is not %s" % RECORD_FORMAT
    keys = doc.get("keys")
    if not isinstance(keys, dict) or keys.get("schema") != KEYS_FORMAT:
        return "it holds no keys bound by its build (%s)" % KEYS_FORMAT
    if str(keys.get("version")) != str(version):
        return "it is a record of version %s, not %s (the map's)" % (keys.get("version"), version)
    want = COLUMN_TARGETS.get(column)
    if want is None or (keys.get("target"), keys.get("mode")) != want:
        return "it is a record of %s %s, not the %s column's %s %s" % (
            keys.get("target"), keys.get("mode"), column, *(want or ("?", "?")))
    if not isinstance(doc.get("units"), dict):
        return "it holds no units"
    return ""


def _http_get(url):
    sys.path.insert(0, str(ROOT / "tools"))
    import box_persist as BP
    code, body = BP.http_get(url, None, 300)
    if code != 200 or not isinstance(body, bytes):
        raise OSError("http %s" % code)
    return body


def r2_priors(column, store=STORE, environ=None, getter=None, local=()):
    """The records of COLUMN that the job's CORE_RECORDS_R2 map hands it, fetched into <store>/<column>/r2/ side by side
    (each checked by `r2_record_problem`; a refused one is deleted, said on stderr and takes no part; one already
    fetched and whole is not fetched again; one byte-equal to a record of LOCAL, this machine's own, is left out: it
    is already a prior). Newest first, as the map lists them. [] without a map."""
    import concurrent.futures as cf
    environ = os.environ if environ is None else environ
    value = environ.get(R2_VAR, "")
    if not value:
        return []
    got, problems = parse_r2_map(value)
    for p in problems:
        print("release_changed: %s" % p, file=sys.stderr)
    entries = got["get"].get(column) or []
    if not entries:
        return []
    cache = Path(store) / column / R2_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    getter = getter or _http_get
    have = set()
    for p in local:
        try:
            have.add(hashlib.sha256(Path(p).read_bytes()).hexdigest())
        except OSError:
            pass

    def one(entry):
        size, url, name = entry
        if not re.fullmatch(r"[A-Za-z0-9._-]+\.record\.json\.gz", name or ""):
            return None, "the R2 object %r is not a record file name" % name
        dest = cache / name
        data = None
        if dest.is_file() and dest.stat().st_size == size:
            data = dest.read_bytes()
        else:
            try:
                data = getter(url)
            except OSError as e:
                return None, "the R2 record %s could not be fetched (%s): it takes no part" % (name, e)
        why = r2_record_problem(data, size, column, got["version"])
        if why:
            dest.unlink(missing_ok=True)
            return None, "the R2 record %s is refused: %s; it takes no part" % (name, why)
        if not dest.is_file() or dest.read_bytes() != data:
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
        if hashlib.sha256(data).hexdigest() in have:
            return None, ""   # this machine's own record, already a prior
        return dest, ""
    with cf.ThreadPoolExecutor(max_workers=max(1, min(len(entries), workers()))) as pool:
        results = list(pool.map(one, entries))
    for _p, why in results:
        if why:
            print("release_changed: %s" % why, file=sys.stderr)
    return [p for p, _why in results if p is not None]


def _http_put(url, path):
    sys.path.insert(0, str(ROOT / "tools"))
    import box_persist as BP
    return BP.http_put(url, str(path), 600)


def r2_put(record, column, environ=None, putter=None):
    """PUT RECORD (a `pack` file of COLUMN) to the job map's PUT URL of COLUMN. Returns the line to print; never raises:
    a record that is not put only is not reused by a later box (the job's persisted results still hold it)."""
    environ = os.environ if environ is None else environ
    value = environ.get(R2_VAR, "")
    if not value or record is None:
        return ""
    got, _problems = parse_r2_map(value)
    url = got["put"].get(column)
    if not url:
        return ""
    try:
        data = Path(record).read_bytes()
    except OSError as e:
        return "the %s record was not put in R2: %s" % (column, e)
    why = r2_record_problem(data, None, column, got["version"])
    if why:
        return "the %s record was not put in R2: %s" % (column, why)
    code = (putter or _http_put)(url, record)
    if code not in (200, 201, 204):
        return "the %s record was not put in R2 (http %s): a later box of %s does not reuse from it" % (
            column, code, got["version"])
    return "the %s record put in R2 under %s (%d bytes)" % (column, r2_prefix(got["version"], column), len(data))


# ---------------------------------------------------------------------------------------- THE DECISION
def _fact_row(doc, unit):
    """The unit's row of a version-probe fact, or None when DOC is no fact of FACT_FORMAT or holds no such row."""
    if not isinstance(doc, dict) or doc.get("format") != FACT_FORMAT:
        return None
    if not doc.get("probe_word") or doc.get("probe_word") == doc.get("base_version"):
        return None   # a probe that changed no word proves nothing
    row = (doc.get("units") or {}).get(unit)
    return row if isinstance(row, dict) and isinstance(row.get("lanes"), dict) else None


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
        same_column = ((doc.get("library"), doc.get("target"), doc.get("mode"))
                       == (nk.get("library"), nk.get("target"), nk.get("mode")))
        if same_column:
            if not row.get("key") or row.get("key") != pu.get("key"):
                why.append("a fact of other bytes of unit %s on this column" % unit)
                continue
        else:
            sk = row.get("source_key")
            if not (nk.get("mode") == "identical" and doc.get("mode") == "identical"):
                why.append("a fact of another column, not transferable outside identical")
                continue
            if not sk or sk != nu.get("source_key") or sk != pu.get("source_key"):
                why.append("a fact of another column over other sources of unit %s" % unit)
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


def _unit_against(unit, now, prior, lanes_now, allow_owed, facts=()):
    """[why CHANGED] of UNIT against one PRIOR; [] when the prior's record of it may be taken."""
    nk, pk = now["keys"], prior.get("keys")
    why = []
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
    nu, pu = (nk.get("units") or {}).get(unit), (pk.get("units") or {}).get(unit)
    # THE VERSION (audit changed-only, D1). The version is compiled into the C root only (core/package_version.mojo):
    # a split unit's bytes and key do not move with it, and the front is keyed without it (tools/ops/capi_split.py
    # KEY_VERSION_MODULE, "front_less_version"). A unit's answer can still move with the version where a lane's digest
    # covers bytes that embed it (a saved program, a recipe record, a runtime report): such a unit is CHANGED across a
    # version. Across a version a unit is taken only when BOTH keys keyed the front without the version and THE VERSION
    # PROBE's fact holds every lane of it version-free on these bytes (`_version_fact`; lane reuse-probe: was a
    # `version_free` mark in the keys that nothing produced). A single library carries the version in its one compile:
    # its bytes move and the bytes check below makes every unit CHANGED.
    if nk.get("version") in (None, "-"):
        return ["the build's keys name no version"]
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
    # audit changed-only: THE RUNTIME the lanes load (bound in `bind`): the prior's runtime libraries' bytes
    if (nk.get("runtime") or {}) != (pk.get("runtime") or {}):
        why.append("the runtime libraries beside the library are not the prior's bytes")
    # invariant 3: THE SAME BYTES
    helpers = sorted(f for f in (nk.get("libraries") or {}) if f.startswith(HELPER_PREFIX))
    helpers += sorted(f for f in (pk.get("libraries") or {}) if f.startswith(HELPER_PREFIX) and f not in helpers)
    for f in helpers:
        if (nk.get("libraries") or {}).get(f) != (pk.get("libraries") or {}).get(f):
            why.append("%s is not the prior's bytes" % f)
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
        reached = set(nu["seam_reach"]) | set(nu.get("reaches") or [])
        for row in (pu.get("seam_reach"), pu.get("reaches")):
            reached |= set(row or [])
        same_all = True
        for u in [unit] + sorted(reached - {unit}):
            if not same_unit_bytes(nk, pk, u):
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
    rec = (prior.get("units") or {}).get(unit)
    if not isinstance(rec, dict):
        why.append("the prior holds no record of unit %s" % unit)
        return why
    rc, doc = rec.get("rc"), rec.get("doc")
    if not (rc == 0 or (rc == 5 and allow_owed)):
        why.append("its prior run did not pass (exit %s%s)" % (rc, "" if allow_owed else "; 5 only with --allow-owed"))
    if not isinstance(doc, dict) or doc.get("format") != EVIDENCE_FORMAT:
        why.append("its prior document is not %s" % EVIDENCE_FORMAT)
        return why
    if doc.get("exit") != rc:
        why.append("its prior document says exit %s, its run %s" % (doc.get("exit"), rc))
    prov = doc.get("provenance") or {}
    # the prior's document is of the version its own keys name (equal to now's unless the unit is version-free above)
    if prov.get("version") != pk.get("version") or prov.get("numeric_mode") != nk.get("mode"):
        why.append("its prior document is of %s %s (its keys: %s %s)" % (prov.get("version"), prov.get("numeric_mode"),
                                                                       pk.get("version"), pk.get("mode")))
    if (doc.get("selection") or {}).get("tamper"):
        why.append("its prior document is a tampered run")
    cells = doc.get("cells") or []
    if lanes_now is None:
        why.append("the current index does not say which lanes unit %s holds" % unit)
    elif sorted(str(c.get("lane")) for c in cells if isinstance(c, dict)) != sorted(lanes_now):
        why.append("its prior cells are not the lanes its table holds now (%d cells, %d lanes)" % (
            len(cells), len(lanes_now)))
    return why


def decide(units, now, priors, allow_owed=False, lanes=None, workers_n=None, facts=()):
    """THE DECISION. UNITS: the verify units the column runs. NOW: {"keys", "bound", "why", "form"} (`bind` plus the
    run's form line). PRIORS: loaded records (`load_record`), in preference order. LANES: {unit: [lane]} of the
    current index (`index_lanes`). FACTS: version-probe facts beside the priors' own (`load_facts`: the CPU column's
    records), read only across a version. Returns the plan: {"format", "changed": [unit], "unchanged": [unit],
    "units": {unit: {"changed", "why", "from", "lanes"}}}. A unit is UNCHANGED only when some prior passes every
    check of `_unit_against`; with no prior, or keys not bound, every unit is CHANGED (invariants 1, 3, 7)."""
    lanes = lanes if lanes is not None else {}
    plan = {"format": PLAN_FORMAT, "form": now.get("form"), "bound": bool(now.get("bound")),
            "bound_why": now.get("why") or "", "priors": [p["label"] for p in priors], "units": {}}

    def one(unit):
        row = {"changed": True, "why": [], "from": None, "lanes": list(lanes.get(unit) or [])}
        if not now.get("bound"):
            row["why"] = ["the bytes under test are not bound to keys from their build: %s" % (now.get("why") or "?")]
        elif not priors:
            row["why"] = ["no prior record (record all)"]
        else:
            for p in priors:
                why = _unit_against(unit, now, p, lanes.get(unit), allow_owed, facts)
                if not why:
                    row["changed"], row["from"], row["why"] = False, p["label"], []
                    row["key"] = now["keys"]["units"][unit]["key"]
                    break
                row["why"].append("%s: %s" % (p["label"], "; ".join(why)))
        return unit, row
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(units) or 1, workers_n or workers()))) as pool:
        plan["units"] = dict(pool.map(one, list(units)))
    plan["changed"] = [u for u in units if plan["units"][u]["changed"]]
    plan["unchanged"] = [u for u in units if not plan["units"][u]["changed"]]
    plan["lanes_changed"] = sum(len(plan["units"][u]["lanes"]) for u in plan["changed"])
    plan["lanes_unchanged"] = sum(len(plan["units"][u]["lanes"]) for u in plan["unchanged"])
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
    `reused` naming the prior and the key): tools/ops/core_verify_merge.py merges it with the units that ran."""
    by_label = {p["label"]: p for p in priors}
    for unit in plan["unchanged"]:
        row = plan["units"][unit]
        rec = by_label[row["from"]]["units"][unit]
        d = Path(out) / "units" / unit
        d.mkdir(parents=True, exist_ok=True)
        (d / "core-verify.json").write_text(json.dumps(rec["doc"], indent=1) + "\n")
        (d / "core-verify.log").write_text(rec.get("log") or "")
        (d / "rc").write_text("%d\n" % rec["rc"])
        (d / "seconds").write_text("0\n")
        (d / "reused").write_text("%s key %s\n" % (row["from"], row.get("key", "")))


# ---------------------------------------------------------------------------------------- records
def pack(out_dir, dest):
    """A column's run (core_verify_column.sh OUT) as one record file: its library-form line, its keys (present only when
    they were bound to the bytes that ran), and every PASSED unit's exit, document and log (a failed unit's record is
    never reused: invariant 4)."""
    rec = load_record(out_dir)
    if rec is None:
        raise SystemExit("release_changed: %s is not a column run" % out_dir)
    units = {u: r for u, r in rec["units"].items() if r.get("rc") in (0, 5) and isinstance(r.get("doc"), dict)}
    doc = {"format": RECORD_FORMAT, "library_form": rec["library_form"], "keys": rec["keys"], "units": units}
    # THE VERSION PROBE's fact travels with the record (module note): kept with the release's records, read from there
    if isinstance(rec.get("version_probe"), dict):
        doc["version_probe"] = rec["version_probe"]
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(doc, sort_keys=True).encode(), mtime=0))
    tmp.replace(dest)
    return dest


def store(out_dir, column, store_dir=STORE, environ=None, putter=None):
    """Pack a column's run into this machine's store as <column>/<library sha16>-<unix time>.record.json.gz; nothing
    when the run had no bound keys (it could never be reused). With the job's CORE_RECORDS_R2 map, the record is also
    PUT under the version's R2 prefix of the column (THE RECORDS IN R2), so the next box of the version reuses from it;
    the line saying so goes to stderr."""
    rec = load_record(out_dir)
    keys = (rec or {}).get("keys")
    if not isinstance(keys, dict) or keys.get("schema") != KEYS_FORMAT:
        return None
    sha = (keys.get("libraries") or {}).get(keys.get("library")) or "nolibrary"
    dest = pack(out_dir, Path(store_dir) / column / ("%s-%d.record.json.gz" % (sha[:16], int(time.time()))))
    said = r2_put(dest, column, environ, putter)
    if said:
        print("release_changed: %s" % said, file=sys.stderr)
    return dest


# ---------------------------------------------------------------------------------------- command line
def _now(args):
    b = bind(args.lib_dir, args.name)
    b["form"] = form_line(args.lib_dir, args.name)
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
    plan = decide(units, now, priors, allow_owed=args.allow_owed, lanes=index_lanes(), facts=_facts(args, priors))
    (out / "library-form").write_text(now["form"] + "\n")
    (out / "unit-keys.json").unlink(missing_ok=True)
    if now["bound"]:
        # invariant 1: a run's keys are copied only when they describe its bytes, so only such a run is reused later
        shutil.copyfile(Path(args.lib_dir) / ("lib%s.unit-keys.json" % args.name), out / "unit-keys.json")
    for u in units:
        shutil.rmtree(out / "units" / u, ignore_errors=True)
    materialize(plan, priors, out)
    carried = carry_facts(plan, priors, now, out) if now["bound"] else 0
    (out / "reuse-plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    print("reuse keys: %s" % ("bound to the bytes under test" if now["bound"] else "NOT bound: " + now["why"]))
    print("version-probe facts carried from the priors: %d units" % carried)
    for u in plan["changed"]:
        print("CHANGED %s (%d lanes): %s" % (u, len(plan["units"][u]["lanes"]), "; ".join(plan["units"][u]["why"])[:400]))
    # (lane w504) where the priors came from: this machine, R2 (a record an earlier box of this version put there) or the
    # tree's last recorded release; a prior that could not be read takes no part and is not counted
    readable = [p for p in (args.prior or []) if any(r["label"] == label(Path(p)) for r in priors)]
    print("reuse: %d of %d units taken (%d lanes), %d run (%d lanes); %s" % (
        len(plan["unchanged"]), len(units), plan["lanes_unchanged"], len(plan["changed"]), plan["lanes_changed"],
        priors_line(readable)))
    return 0


def cmd_changed(args):
    lanes = index_lanes()
    units = [u for u in re.split(r"[\s,]+", args.units or "") if u] or [u for u, ls in lanes.items() if ls]
    now = _now(args)
    priors = _priors(args)
    plan = decide(units, now, priors, allow_owed=args.allow_owed, lanes=lanes, facts=_facts(args, priors))
    if args.json:
        Path(args.json).write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    for u in plan["changed"]:
        print("CHANGED %s %d lanes" % (u, len(plan["units"][u]["lanes"])))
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
        p.add_argument("--facts", action="append", default=[],
                       help="a record file or run OUT whose version-probe fact is read beside the priors'; repeatable")
        p.add_argument("--facts-column", default=FACTS_COLUMN,
                       help="with no --facts: this column's records (store, then the tree's) give the facts; '' none")
        if name == "plan":
            p.add_argument("--out", required=True)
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
    p = sub.add_parser("r2-map", help="ON THE MAC: print CORE_RECORDS_R2=<map> for a job of --version over --column")
    p.add_argument("--version", required=True)
    p.add_argument("--column", action="append", default=[], required=True)
    p.add_argument("--library-sha", action="append", default=[], metavar="COLUMN=SHA256")
    p.add_argument("--newest", type=int, default=R2_NEWEST)
    p.add_argument("--no-put", action="store_true", help="hand GETs only (a job whose record must not be kept)")
    p = sub.add_parser("probe-plan", help="THE VERSION PROBE: write OUT/probe/word, print the units to probe")
    p.add_argument("out")
    p = sub.add_parser("probe-fact", help="THE VERSION PROBE: OUT/version-probe.json from the probe's runs")
    p.add_argument("out")
    args = ap.parse_args(argv)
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
    if args.cmd == "r2-map":
        shas = dict(s.split("=", 1) for s in args.library_sha if "=" in s)
        try:
            value = r2_map(args.version, args.column, shas, newest=args.newest, put=not args.no_put)
        except (OSError, ValueError, SystemExit) as e:
            # no map: the job runs with its box's priors and the tree's, as before (never an error that blocks a job)
            print("release_changed: no %s map (%s)" % (R2_VAR, e), file=sys.stderr)
            return 1
        print("%s=%s" % (R2_VAR, value))
        return 0
    found = prior_records(args.column)
    for p in found:
        print(p)
    print("release_changed: %s column %s" % (args.column, priors_line(found)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
