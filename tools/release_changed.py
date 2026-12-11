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
    python3 tools/release_changed.py priors --column C     the record files a run of column C may reuse from

A PRIOR is a recorded column: a core_verify_column.sh OUT directory or a record file (`pack`). A unit is UNCHANGED
against a prior only when every check below holds; anything unknown, missing or unreadable is CHANGED, and a unit
CHANGED against every prior is run. THE SEVEN INVARIANTS (cicd-eval-AUDIT.md section 6), each named where enforced:

  1. KEYS FROM THE BUILD. A unit is reused only through keys written by the build that produced its bytes
     (tools/ops/capi_build.sh -> tools/ops/capi_split.py keys, format v2, beside the library). A build of chosen units
     writes no keys: nothing in its directory is reused.
  2. RAW-BYTE KEYS. The key (capi_split.py verify_keys: the unit's source closure, the front's, its references, its
     lane table, the units its lanes reach, flags, toolchain pin, post-compile build steps and environment, C compiler)
     must be equal; nothing here narrows it.
  3. BYTES BOUND AT VERIFY TIME. Every file the keys name (the library, libMojolearnMath, each unit library of a split
     build) must hash to the keys' sha256 in the directory under test, else no unit of it is reused. And THE SAME
     BYTES as the prior: a split unit's own library and the libraries of every unit its lanes reach, and
     libMojolearnMath, byte-equal to the prior's; a single library byte-equal as a whole (one compile holds every
     family, so a unit's machine code is not separable from the others': any byte moved re-runs every unit). The
     split FRONT (the hubs and the verify runner every lane passes through) is held by its key, which is in every
     unit's key, not by its bytes: the front also compiles the verify index with every unit's recorded references,
     so recording one unit's references moves the front's bytes without moving any other unit's code.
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
(tools/ops/capi_split.py KEY_VERSION_MODULE). Across versions a unit is taken only when both keys keyed the front so
and the build's keys mark the unit `version_free` (no lane of it digests bytes that embed the version: a saved program,
a recipe record, a runtime report, a capture). THAT FACT HAS NO PRODUCER YET (OWED, cicd/changed-only AUDIT: a
generated per-lane fact; the import graph cannot prove it, because the lanes run in the front's hubs and reach family
code through plans, entry tables and seams), so today every unit is CHANGED across a release, as before; reuse takes
effect between runs of one version (a column recorded in advance, a refreeze after the references are recorded). A
SINGLE library carries the version in its one compile: across a release its bytes move and every unit is CHANGED.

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
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
KEYS_FORMAT = "mojolearn.verify-unit-keys.v2"            # tools/ops/capi_split.py KEYS_FORMAT
RECORD_FORMAT = "mojolearn.core-verify-column-record.v1"
EVIDENCE_FORMAT = "mojolearn.core-verify-evidence.v1"
PLAN_FORMAT = "mojolearn.verify-reuse-plan.v1"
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
    "keys", "units": {unit: {"rc", "doc", "log"}}} or None when it cannot be read (a prior that cannot be read
    takes no part: its units are CHANGED against it)."""
    p = Path(path)
    try:
        if p.is_dir():
            keys = None
            if (p / "unit-keys.json").is_file():   # core_verify_column.sh copies the keys only when they were bound
                keys = json.loads((p / "unit-keys.json").read_text())
            units = {}
            for d in sorted((p / "units").iterdir()) if (p / "units").is_dir() else []:
                rc = (d / "rc").read_text().strip() if (d / "rc").is_file() else ""
                doc = json.loads((d / "core-verify.json").read_text()) if (d / "core-verify.json").is_file() else None
                log = (d / "core-verify.log").read_text(errors="replace") if (d / "core-verify.log").is_file() else ""
                units[d.name] = {"rc": int(rc) if re.fullmatch(r"-?\d+", rc) else None, "doc": doc, "log": log}
            form = (p / "library-form").read_text().strip() if (p / "library-form").is_file() else ""
            return {"label": label(p), "library_form": form, "keys": keys, "units": units}
        doc = json.loads(gzip.decompress(p.read_bytes()) if p.name.endswith(".gz") else p.read_bytes())
    except (OSError, ValueError, EOFError) as e:
        print("release_changed: prior %s cannot be read (%s): it takes no part" % (p, e), file=sys.stderr)
        return None
    if not isinstance(doc, dict) or doc.get("format") != RECORD_FORMAT:
        print("release_changed: prior %s is not %s: it takes no part" % (p, RECORD_FORMAT), file=sys.stderr)
        return None
    return {"label": label(p), "library_form": doc.get("library_form") or "", "keys": doc.get("keys"),
            "units": doc.get("units") or {}}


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
def _unit_against(unit, now, prior, lanes_now, allow_owed):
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
    # version. Across a version a unit is taken only when BOTH keys keyed the front without the version and the
    # build's keys say the unit is `version_free` (the generated fact; absent: CHANGED). A single library carries the
    # version in its one compile: its bytes move and the bytes check below makes every unit CHANGED.
    if nk.get("version") in (None, "-"):
        return ["the build's keys name no version"]
    if pk.get("version") != nk.get("version"):
        free = (isinstance(nu, dict) and isinstance(pu, dict) and nu.get("version_free") is True
                and nu.get("front_less_version") is True and pu.get("front_less_version") is True)
        if not free:
            return ["the prior is of version %s, now %s, and unit %s is not known to be version-free (a lane of it may "
                    "digest bytes that embed the version)" % (pk.get("version"), nk.get("version"), unit)]
    # invariant 2
    if not isinstance(nu, dict) or not nu.get("key"):
        return ["the build wrote no key for unit %s" % unit]
    if not isinstance(pu, dict) or not pu.get("key"):
        return ["the prior recorded no key for unit %s" % unit]
    if nu["key"] != pu["key"]:
        why.append("its key moved (a byte of its sources, the front's, its table, references, reached units, flags, "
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
        for u in [unit] + sorted(set(nu.get("reaches") or []) | set(pu.get("reaches") or [])):
            a = ((nk.get("units") or {}).get(u) or {}).get("library_sha256")
            b = ((pk.get("units") or {}).get(u) or {}).get("library_sha256")
            if not a or a == "-" or a != b:
                why.append("the library of unit %s is not the prior's bytes" % u if u != unit
                           else "its library is not the prior's bytes")
    else:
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


def decide(units, now, priors, allow_owed=False, lanes=None, workers_n=None):
    """THE DECISION. UNITS: the verify units the column runs. NOW: {"keys", "bound", "why", "form"} (`bind` plus the
    run's form line). PRIORS: loaded records (`load_record`), in preference order. LANES: {unit: [lane]} of the
    current index (`index_lanes`). Returns the plan: {"format", "changed": [unit], "unchanged": [unit],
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
                why = _unit_against(unit, now, p, lanes.get(unit), allow_owed)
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
def _now(args):
    b = bind(args.lib_dir, args.name)
    b["form"] = form_line(args.lib_dir, args.name)
    return b


def _priors(args):
    paths = list(args.prior or [])
    if getattr(args, "column", None) and not paths and not getattr(args, "record_all", False):
        paths = prior_records(args.column)
    return load_priors(paths)


def cmd_plan(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    units = [u for u in re.split(r"[\s,]+", args.units or "") if u]
    now = _now(args)
    priors = _priors(args)
    plan = decide(units, now, priors, allow_owed=args.allow_owed, lanes=index_lanes())
    (out / "library-form").write_text(now["form"] + "\n")
    (out / "unit-keys.json").unlink(missing_ok=True)
    if now["bound"]:
        # invariant 1: a run's keys are copied only when they describe its bytes, so only such a run is reused later
        shutil.copyfile(Path(args.lib_dir) / ("lib%s.unit-keys.json" % args.name), out / "unit-keys.json")
    for u in units:
        shutil.rmtree(out / "units" / u, ignore_errors=True)
    materialize(plan, priors, out)
    (out / "reuse-plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    print("reuse keys: %s" % ("bound to the bytes under test" if now["bound"] else "NOT bound: " + now["why"]))
    for u in plan["changed"]:
        print("CHANGED %s (%d lanes): %s" % (u, len(plan["units"][u]["lanes"]), "; ".join(plan["units"][u]["why"])[:400]))
    print("reuse: %d of %d units taken (%d lanes), %d run (%d lanes); priors %d" % (
        len(plan["unchanged"]), len(units), plan["lanes_unchanged"], len(plan["changed"]), plan["lanes_changed"],
        len(priors)))
    return 0


def cmd_changed(args):
    lanes = index_lanes()
    units = [u for u in re.split(r"[\s,]+", args.units or "") if u] or [u for u, ls in lanes.items() if ls]
    now = _now(args)
    plan = decide(units, now, _priors(args), allow_owed=args.allow_owed, lanes=lanes)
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
    args = ap.parse_args(argv)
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
