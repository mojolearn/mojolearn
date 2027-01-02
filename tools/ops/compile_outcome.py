#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHETHER A COMPILE SUCCEEDED, AND WHAT IT WAS WHEN IT DID NOT (lane w1462, 2027-01-02).

Why: in the compile check of 2027-01-02 units meta and nnimport were ended by the laptop's memory watcher (exit 143, no
library). The round's summary counted "error:" lines in each log, found none, and both were read as compiled.

THE RULE. A compile succeeded only when the compiler's exit status is 0 AND the file it was to write exists, is not empty
and is newer than the compile's start. NEWER IS SHOWN WITHOUT A CLOCK: the caller removes what was there before the compile
(`clear_artifact`, which raises when it cannot), so a file there afterwards is this compile's. (File times were compared
with time.time() first: a clock set back during an hour's compile, or a file system with a server's clock or whole-second
times, would have failed a good compile.) Nothing else is success: not a log without error text, not a library that was
there before, not a later unit having run. Every other outcome has one of these names (KINDS):
  errors         the compiler ended by itself, not 0, with error lines in its log
  terminated     ended by a signal: a negative status, or 128 and more
  out-of-memory  ended by our memory watcher (tools/compile_slot.sh: GUARD_RC and its COMPILE_GUARD line), or the system
                 or the compiler says that memory ran out
  timeout        ended by a time limit (timeout(1): 124)
  no-artifact    exit 0 and no file (an older one was removed), or an empty one
  refused        it compiled, and an audit the build runs on each library refused the library (tools/ops/capi_split.py)
  unknown        anything else: no status was recorded, the compile has not finished, not 0 without an error line

THE RECORDS. tools/ops/capi_split.py build calls this module and writes, for every unit it is to compile,
<out>/logs/<unit>.outcome.json: first as `unknown` ("has not finished") before any compile starts, so a build that is
itself killed leaves no unit looking compiled, then the outcome when the unit ends. units.json names the units that did
not compile under "failed" (the key is there only when there are some: a build that passed writes the file it wrote
before), and peaks.tsv has the kind in its sixth column. tools/ops/compile_round_summary.py reads them.

IN NO LIBRARY'S KEY, as tools/ops/compile_sched.py: nothing here changes what is compiled. capi_split.py is in every
key, so what can live here does. Serial by nature: each call is one file's stat and one log's text. Stdlib only."""
from __future__ import annotations

import json
import os
import re
import stat
import time
from pathlib import Path

COMPILED = "compiled"
#: the kinds of a compile that was ended and did not end by itself
ENDED = ("terminated", "out-of-memory", "timeout")
KINDS = (COMPILED, "errors") + ENDED + ("no-artifact", "refused", "unknown")
#: tools/compile_slot.sh GUARD_STATUS: the memory watcher ended the compile
GUARD_RC = 97
#: what is recorded for a compile that exited 0 and wrote no library: never 0
NO_ARTIFACT_RC = 98
#: what is recorded when the build's own worker stopped before it knew how the compile ended
UNFINISHED_RC = 99

ERROR_RE = re.compile(r"(?:^|[\s:])error:|constraint failed", re.I)
_MEMORY_RE = re.compile(r"LLVM ERROR: out of memory|std::bad_alloc|: Cannot allocate memory|^OUT OF MEMORY: ", re.M)
_GUARD_RE = re.compile(r"^COMPILE_GUARD ended (.*)$", re.M)
_FIELD_RE = re.compile(r"(\w+)=(\S+)")
RECORD_SUFFIX = ".outcome.json"


def number(text, default=-1.0):
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def artifact_state(path):
    """("ok" | "absent" | "empty", its bytes) of the file a compile was to write."""
    try:
        st = os.stat(path)
    except OSError:
        return "absent", -1
    if not stat.S_ISREG(st.st_mode):
        return "absent", -1
    if st.st_size == 0:
        return "empty", 0
    return "ok", st.st_size


def clear_artifact(path):
    """Remove what an earlier compile left where this one writes, so nothing old can be taken for its result. Raises
    OSError when it cannot be removed: the compile is then not started."""
    Path(path).unlink(missing_ok=True)


def guard_line(text):
    """The fields of the memory watcher's line in a log ({} without one); the last one is this compile's."""
    found = _GUARD_RE.findall(text)
    return dict(_FIELD_RE.findall(found[-1])) if found else {}


def first_error(text):
    return next((line.strip()[:300] for line in text.splitlines() if ERROR_RE.search(line)), "")


def status_kind(rc, text=""):
    """(kind, why) of a compile whose exit status `rc` is not 0."""
    guard = guard_line(text)
    if guard or rc == GUARD_RC:
        return "out-of-memory", "ended by the memory watcher (%s)" % (
            ", ".join("%s %s" % (k, guard[k]) for k in ("reason", "limit", "seen") if k in guard) or "no line of it found")
    if rc is None:
        return "unknown", "no exit status was recorded"
    if rc == 124:
        return "timeout", "ended by a time limit (exit 124)"
    if _MEMORY_RE.search(text):
        return "out-of-memory", "its log says that memory ran out (exit %d)" % rc
    if rc < 0 or rc >= 128:
        return "terminated", "ended by signal %d (exit %d)" % (-rc if rc < 0 else rc - 128, rc)
    if first_error(text):
        return "errors", "exit %d" % rc
    return "unknown", "exit %d and no error line in its log" % rc


def judge(rc, artifact, text=""):
    """THE RULE for one compile, whose caller called `clear_artifact(artifact)` before it: {"kind", "rc" (0 only when it
    compiled), "exit" (the command's own status), "why", "first_error", "bytes", "seen_gib" (what the watcher saw the
    compile hold, a lower bound of its peak; else -1)}."""
    state, size = artifact_state(artifact)
    guard = guard_line(text)
    if rc == 0 and not guard:
        if state == "ok":
            kind, why, recorded = COMPILED, "", 0
        else:
            kind, recorded = "no-artifact", NO_ARTIFACT_RC
            why = "exit 0 and its file is %s: %s" % ("empty" if state == "empty" else "not there", artifact)
    else:
        kind, why = status_kind(rc, text)
        recorded = rc or GUARD_RC
    return {"kind": kind, "rc": recorded, "exit": rc, "why": why, "bytes": size,
            "first_error": "" if kind == COMPILED else first_error(text),
            "seen_gib": number(guard.get("tree_gib"))}


def worker_failed(exc):
    """The outcome of a unit whose worker in the build stopped with an error of its own."""
    return {"kind": "unknown", "rc": UNFINISHED_RC, "exit": None, "bytes": -1, "first_error": "", "seen_gib": -1.0,
            "why": "the build's own worker stopped: %s: %s" % (type(exc).__name__, exc)}


# ---------------------------------------------------------------- the records of a build's directory

def record_path(out_dir, unit):
    return Path(out_dir) / "logs" / (unit + RECORD_SUFFIX)


def _write(path, doc):
    tmp = path.with_name(".%s.%d.part" % (path.name, os.getpid()))
    tmp.write_text(json.dumps(doc, sort_keys=True) + "\n")
    os.replace(tmp, path)


def read_record(path):
    """A record file's document, or None when it is not one."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("unit") and doc.get("kind") in KINDS else None


def begin(out_dir, front, units, whole, reused=None):
    """Before the first compile: every one of `units` is recorded as not finished; `reused` ({library: its file}), the
    libraries taken by key from an earlier build, as compiled there. A `whole` build drops the records of its `front`
    that name other units."""
    logs = Path(out_dir) / "logs"
    reused = reused or {}
    now = time.time()
    if whole:
        for path in logs.glob("*" + RECORD_SUFFIX):
            doc = read_record(path)
            if (doc is None or doc.get("front") == front) and path.name[:-len(RECORD_SUFFIX)] not in units:
                path.unlink(missing_ok=True)
    for unit in units:
        _write(record_path(out_dir, unit), {
            "unit": unit, "front": front, "kind": "unknown", "rc": UNFINISHED_RC, "exit": None, "at": now,
            "why": "its compile has not finished (or the build was stopped before it did)", "first_error": "", "bytes": -1,
            "seconds": 0, "peak_gib": -1.0, "file": "", "reused": False})
    for unit, file in reused.items():
        _state, size = artifact_state(Path(out_dir) / file)
        _write(record_path(out_dir, unit), {
            "unit": unit, "front": front, "kind": COMPILED, "rc": 0, "exit": 0, "at": now, "why": "", "first_error": "",
            "bytes": size, "seconds": 0, "peak_gib": -1.0, "file": file, "reused": True})


def settle(out_dir, front, unit, outcome, artifact, rc, seconds, peak):
    """One unit's end, after every step of the build on its library: its record, written ("at": when) and returned. `rc`
    not 0 on a compile that succeeded: an audit refused the library."""
    doc = dict(outcome, unit=unit, front=front, rc=rc, seconds=int(seconds), peak_gib=float(peak), at=time.time(),
               file=Path(artifact).name, reused=False)
    if outcome["kind"] == COMPILED and rc != 0:
        doc.update(kind="refused", why="it compiled and an audit refused the library (its REFUSING line)")
    if doc["kind"] == COMPILED:
        # (the steps after the compile write into the library: its size is what they left)
        doc["bytes"] = artifact_state(artifact)[1]
    record_path(out_dir, unit).parent.mkdir(parents=True, exist_ok=True)
    _write(record_path(out_dir, unit), doc)
    return doc


# ---------------------------------------------------------------- units.json "failed"

def failed_text(old, front, built, whole, outcomes):
    """units.json's `"failed"` entry with its comma, "" when no unit of it failed: {front: {unit: {kind, rc, why,
    first_error, seconds, peak_gib}}}. `old`: the entry before this build; the units this one built (`built`), or all
    of its front when it is `whole`, are replaced by `outcomes` ({unit: its record})."""
    failed = {f: dict(units) for f, units in (old or {}).items() if isinstance(units, dict)}
    mine = {} if whole else {u: row for u, row in failed.get(front, {}).items() if u not in built}
    mine.update({u: {k: o.get(k) for k in ("kind", "rc", "why", "first_error", "seconds", "peak_gib")}
                 for u, o in outcomes.items() if o["kind"] != COMPILED})
    failed[front] = mine
    failed = {f: units for f, units in failed.items() if units}
    return '"failed": %s, ' % json.dumps(failed, sort_keys=True) if failed else ""


def still_failed(old, rows, fronts):
    """`old` (units.json's "failed") without the libraries `rows` and `fronts` now record as passed, in the form of
    `failed_text` (tools/ops/unit_store.py write_units, which rewrites the file between builds)."""
    passed = {(r.get("front"), r.get("unit")) for r in rows}
    passed |= {(f, "front") for f, record in fronts.items() if isinstance(record, dict) and record.get("sha256")}
    left = {f: {u: row for u, row in units.items() if (f, u) not in passed}
            for f, units in (old or {}).items() if isinstance(units, dict)}
    left = {f: units for f, units in left.items() if units}
    return '"failed": %s, ' % json.dumps(left, sort_keys=True) if left else ""


# ---------------------------------------------------------------- peaks.tsv

PEAKS_COLUMNS = ("unit", "seconds", "peak_gib", "est_gib", "rc", "kind")
#: the column tools/ops/compile_sched.py fold_failed_peaks adds
FAILED_PEAK = "failed_peak_gib"


def peaks_text(rows, old_header="", kept=()):
    """A build's peaks.tsv: `rows` [(unit, seconds, peak GiB, estimate, rc, kind)], and the `kept` rows of the table
    before it, whose header line was `old_header` (tables written before the kind column are read by their own). A kept row
    without a kind is never called compiled: a planned reservation (compile_sched.write_planned_peaks) has rc 0 too; `-`."""
    names = old_header.split("\t")
    lines, folded = [], False
    for line in kept:
        row = dict(zip(names, line.split("\t")))
        cols = [row.get(c, "") for c in PEAKS_COLUMNS[:5]]
        cols.append(row.get("kind") or ("-" if cols[4] == "0" else "unknown"))
        if row.get(FAILED_PEAK):
            cols.append(row[FAILED_PEAK])
            folded = True
        lines.append("\t".join(cols))
    lines += ["%s\t%d\t%.2f\t%.1f\t%d\t%s" % tuple(row) for row in rows]
    return "\n".join(["\t".join(PEAKS_COLUMNS + ((FAILED_PEAK,) if folded else ()))] + lines) + "\n"


# ---------------------------------------------------------------- the build's last lines

def said(name, doc):
    return name if doc["kind"] in (COMPILED, "errors", "terminated") else "%s (%s)" % (name, doc["kind"])


def counts_text(outcomes, reused=0):
    """The build's line of counts: built / reused / errors / terminated / other, the units of the last three by name.
    `terminated` holds every kind of ENDED."""
    groups = {"errors": [], "terminated": [], "other": []}
    built = 0
    for name in sorted(outcomes):
        kind = outcomes[name]["kind"]
        if kind == COMPILED:
            built += 1
        else:
            groups["errors" if kind == "errors" else "terminated" if kind in ENDED else "other"].append(
                said(name, outcomes[name]))
    line = "COMPILES built=%d reused=%d errors=%d terminated=%d other=%d of %d" % (
        built, reused, len(groups["errors"]), len(groups["terminated"]), len(groups["other"]), len(outcomes) + reused)
    named = ["%s: %s" % (word, ", ".join(names)) for word, names in groups.items() if names]
    return line + (" (NOT COMPILED, %s)" % "; ".join(named) if named else "")
