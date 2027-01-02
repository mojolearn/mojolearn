#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""WHAT A COMPILE ROUND DID, UNIT BY UNIT, FROM ITS RECORDS (lane w1462, 2027-01-02; the orchestrator runs it).

    compile_round_summary.py <directory> [--units a,b,c] [--since EPOCH] [--out FILE]

<directory> is one of
  a build's out directory   (tools/ops/capi_split.py build --out-dir): logs/<unit>.outcome.json, each checked against the
                            library on disk now; units.json rows for the libraries no record names (fetched or kept:
                            their bytes must be the row's sha256); units.json's "failed": a directory can hold two
                            columns, whose records have one name a unit, so a unit that one column did not compile is
                            not compiled whatever the other column's later record says; of a build older than the
                            records, peaks.tsv's status, the unit's log and the units.json row
  its logs directory        the same
  a directory of build logs one capi_split.py output a file (*.log): the `capi_split: <unit> rc=..` lines. A log that
                            holds none is a unit whose compile has no record: unknown, never compiled

It prints one line a unit (unit, kind, exit status, seconds, peak GiB, the first error line or why), then the counts,
then every unit that did not compile, by name. The kinds and THE RULE are tools/ops/compile_outcome.py's: `compiled` is
exit status 0 and a new library, never a log without error text.

  --units   the units the round was to compile: one with no record is `unknown`
  --since   a record written before this time (epoch seconds) is of an earlier round: the unit is `unknown`
  --out     write the same text to FILE as well

Exit status: 0 only when there is at least one unit and every unit is `compiled`; 1 when any is not; 2 when the directory
holds nothing to read.

PARALLEL: one task a file (a log, or a unit's record with its library), on os.cpu_count() worker processes. Stdlib only."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compile_outcome as CO  # noqa: E402
import compile_sched  # noqa: E402  (the unit line's form: one reader)

_KIND_RE = re.compile(r"\bkind=([a-z-]+)")


def row(unit, kind, rc=None, seconds=-1, peak=-1.0, text="", front=""):
    return {"unit": unit, "kind": kind, "rc": rc, "seconds": seconds, "peak_gib": peak, "text": text, "front": front}


# ---------------------------------------------------------------- one file (each runs in a worker process)

def read_outcome(job):
    """The row of one <unit>.outcome.json: what it records, and for `compiled` the library as it is on disk now."""
    path, out_dir, since = job
    doc = CO.read_record(path)
    if doc is None:
        return row(Path(path).name[:-len(CO.RECORD_SUFFIX)], "unknown", text="its record cannot be read: %s" % path)
    got = row(doc["unit"], doc["kind"], doc.get("exit"), doc.get("seconds", -1), CO.number(doc.get("peak_gib")),
              doc.get("first_error") or doc.get("why") or "", doc.get("front") or "")
    if since and CO.number(doc.get("at")) < since:
        return dict(got, kind="unknown", text="its record is of an earlier round")
    if doc["kind"] == CO.COMPILED:
        state, size = CO.artifact_state(Path(out_dir) / (doc.get("file") or "?"))
        if doc.get("rc") != 0:
            return dict(got, kind="unknown", text="its record says compiled with status %s" % doc.get("rc"))
        if state != "ok":
            return dict(got, kind="no-artifact", text="it compiled and its library is %s now: %s" % (
                "not there" if state == "absent" else state, doc.get("file")))
        if size != doc.get("bytes"):
            return dict(got, kind="unknown", text="%s is not the file its compile left (%d bytes, recorded %s)" % (
                doc["file"], size, doc.get("bytes")))
        if doc.get("reused"):
            got["text"] = "taken by key from an earlier build"
    return got


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_kept(job):
    """The row of a library units.json records as passed and no outcome record names."""
    unit, path, sha = job
    state, _size = CO.artifact_state(path)
    if state != "ok":
        return row(unit, "no-artifact", text="units.json names a library that is %s: %s" % (
            "not there" if state == "absent" else state, path))
    if _sha(path) != sha:
        return row(unit, "unknown", text="%s is not the library units.json recorded" % path)
    return row(unit, CO.COMPILED, text="a library units.json records, not compiled by the last build here")


def read_old(job):
    """The row of a unit of a build older than the records, which did not pass: peaks.tsv's status and its log."""
    unit, rc, seconds, peak, log = job
    try:
        text = Path(log).read_text(errors="replace")
    except OSError:
        text = ""
    if rc == 0:
        return row(unit, "unknown", rc, seconds, peak, "status 0 and no library recorded for it")
    kind, why = CO.status_kind(rc, text)
    return row(unit, kind, rc, seconds, peak, CO.first_error(text) or why)


def read_log(path):
    """The rows of one capi_split.py build's output: its unit lines, and every unit its order line names without one."""
    try:
        text = Path(path).read_text(errors="replace")
    except OSError as exc:
        return [row(Path(path).stem, "unknown", text="its log cannot be read: %s" % exc)]
    rows, wanted, failed, unit = {}, [], {}, None
    for line in text.splitlines():
        got = compile_sched._UNIT_LINE.match(line)
        if got:
            name, rc = got.group(1), int(got.group(2))
            fields = dict(compile_sched._FIELD.findall(got.group(6)))
            kind = _KIND_RE.search(got.group(6))
            if rc == 0:
                # (a line is printed with `bytes` only when the library is there)
                kind = CO.COMPILED if CO.number(fields.get("bytes")) > 0 else "no-artifact"
                why = "" if kind == CO.COMPILED else "exit 0 and the build found no library"
            else:
                kind, why = (kind.group(1), "") if kind and kind.group(1) in CO.KINDS[1:] else CO.status_kind(rc, "")
            rows[name] = row(name, kind, rc, int(got.group(3)), CO.number(got.group(4)), why)
            continue
        got = compile_sched._ORDER_LINE.match(line)
        if got:
            wanted = got.group(2).split()
            continue
        got = re.match(r"^capi_split: (\S+) did not compile: ", line)
        if got:
            unit = got.group(1)
        elif unit and line.startswith("capi_split:   "):
            failed.setdefault(unit, []).append(line[len("capi_split:   "):].strip())
        else:
            unit = None
    for name, lines in failed.items():
        if name not in rows or rows[name]["kind"] == CO.COMPILED:
            continue
        error = next((words for words in lines if CO.ERROR_RE.search(words)), "")
        rows[name]["text"] = error or rows[name]["text"] or lines[0]
        if error and rows[name]["kind"] == "unknown":
            rows[name]["kind"] = "errors"   # (a build before the kinds: its own lines name the error)
    for name in wanted or ([] if rows else [Path(path).stem]):
        if name not in rows:
            rows[name] = row(name, "unknown", text="no status line in %s: its compile has no record" % Path(path).name)
    return list(rows.values())


# ---------------------------------------------------------------- a directory

def spread(fn, jobs):
    """fn over jobs, one task each, on the machine's cores."""
    jobs = list(jobs)
    workers = min(len(jobs), os.cpu_count() or 1)
    if workers <= 1:
        return [fn(job) for job in jobs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, jobs))


def _units_json(out_dir):
    """([(unit, file, sha256)] of the libraries units.json records, [the row of each unit of its "failed"])."""
    try:
        doc = json.loads((out_dir / "units.json").read_text())
    except (OSError, ValueError):
        return [], []
    failed = [row(unit, r["kind"] if r.get("kind") in CO.KINDS[1:] else "unknown", r.get("rc"), r.get("seconds", -1),
                  CO.number(r.get("peak_gib")), "%s: %s" % (front, r.get("first_error") or r.get("why") or ""), front)
              for front, units in (doc.get("failed") or {}).items() for unit, r in units.items()]
    found = [(r.get("unit"), r.get("file"), r.get("sha256")) for r in doc.get("units", []) if isinstance(r, dict)]
    found += [("front", name, rec["sha256"]) for name, rec in doc.get("fronts", {}).items()
              if isinstance(rec, dict) and rec.get("sha256")]
    return [(unit, file, sha) for unit, file, sha in found if unit and file and sha], failed


def _peaks(out_dir):
    """[(unit, rc, seconds, peak)] of peaks.tsv."""
    try:
        lines = (out_dir / "peaks.tsv").read_text().splitlines()[1:]
    except OSError:
        return []
    found = []
    for line in lines:
        cols = line.split("\t")
        try:
            found.append((cols[0], int(cols[4]), int(float(cols[1])), CO.number(cols[2])))
        except (IndexError, ValueError):
            continue
    return found


def of_build(out_dir, since=0.0):
    """The rows of a build's out directory (module note)."""
    records = sorted((out_dir / "logs").glob("*" + CO.RECORD_SUFFIX))
    rows = {r["unit"]: r for r in spread(read_outcome, [(str(p), str(out_dir), since) for p in records])}
    if since:
        return rows   # (what no record of this round names, this round did not compile)
    recorded = set(rows)
    passed, failed = _units_json(out_dir)
    kept = [(unit, str(out_dir / file), sha) for unit, file, sha in passed if unit not in rows]
    for got in spread(read_kept, kept):
        # (a directory can hold two columns: one of a unit's libraries that is not good decides its row)
        if got["unit"] not in rows or rows[got["unit"]]["kind"] == CO.COMPILED:
            rows[got["unit"]] = got
    old = {unit: (unit, rc, seconds, peak, str(out_dir / "logs" / (unit + ".log")))
           for unit, rc, seconds, peak in _peaks(out_dir)}
    for unit in list(rows):
        if unit in old and rows[unit]["rc"] is None and rows[unit]["kind"] == CO.COMPILED and old[unit][1] == 0:
            rows[unit].update(rc=0, seconds=old[unit][2], peak_gib=old[unit][3])
    # a unit peaks.tsv alone names, or one whose last compile failed beside a row of units.json (a unit with a record of
    # its own is what its record says)
    left = [job for unit, job in sorted(old.items())
            if unit not in rows or (unit not in recorded and job[1] != 0 and rows[unit]["rc"] is None)]
    rows.update({r["unit"]: r for r in spread(read_old, left)})
    # a unit another column of this directory did not compile (module note)
    for got in failed:
        now = rows.get(got["unit"])
        if now is None or (now["kind"] == CO.COMPILED and now["front"] != got["front"]):
            rows[got["unit"]] = got
    return rows


def of_logs(directory):
    rows = {}
    for found in spread(read_log, [str(p) for p in sorted(directory.glob("*.log"))]):
        for got in found:
            # (a unit in two logs: one that did not compile is never covered by one that did)
            if got["unit"] not in rows or rows[got["unit"]]["kind"] == CO.COMPILED:
                rows[got["unit"]] = got
    return rows


def collect(directory, units=(), since=0.0):
    """{unit: its row} of DIRECTORY; `units`: those the round was to compile."""
    directory = Path(directory)
    if any(directory.glob("*" + CO.RECORD_SUFFIX)):
        rows = of_build(directory.parent, since)
    elif (directory / "logs").is_dir() or (directory / "units.json").is_file():
        rows = of_build(directory, since)
    else:
        rows = of_logs(directory)
    for unit in units:
        if unit not in rows:
            rows[unit] = row(unit, "unknown", text="no record of its compile in %s" % directory)
    return {u: r for u, r in rows.items() if not units or u in set(units)}


def report(rows):
    """(the lines, whether every unit compiled)."""
    lines = []
    for unit in sorted(rows, key=lambda u: (rows[u]["kind"] == CO.COMPILED, u)):
        r = rows[unit]
        lines.append("%-22s %-13s rc=%-4s %6s peak=%s GiB%s" % (
            unit, r["kind"], "?" if r["rc"] is None else r["rc"], "%ds" % r["seconds"] if r["seconds"] >= 0 else "?",
            "%.1f" % r["peak_gib"] if r["peak_gib"] >= 0 else "?", "  " + r["text"][:240] if r["text"] else ""))
    counts = {kind: sorted(u for u, r in rows.items() if r["kind"] == kind) for kind in CO.KINDS}
    lines.append("COMPILE ROUND %d units: %s" % (len(rows), " ".join("%s=%d" % (k, len(v)) for k, v in counts.items())))
    bad = ["%s: %s" % (k, ", ".join(v)) for k, v in counts.items() if v and k != CO.COMPILED]
    good = bool(rows) and not bad
    lines.append("COMPILE ROUND RESULT: %s" % ("every unit compiled" if good else "NOT COMPILED, " + "; ".join(bad)
                                               if bad else "no unit"))
    return lines, good


def main(argv=None):
    p = argparse.ArgumentParser(description="what a compile round did, unit by unit, from its records")
    p.add_argument("directory")
    p.add_argument("--units", default="", help="the units the round was to compile, separated by commas or blanks")
    p.add_argument("--since", type=float, default=0.0, help="records written before this epoch second do not count")
    p.add_argument("--out", default="", help="write the same text here as well")
    args = p.parse_args(argv)
    if not Path(args.directory).is_dir():
        print("compile_round_summary: no directory %s" % args.directory, file=sys.stderr)
        return 2
    rows = collect(args.directory, args.units.replace(",", " ").split(), args.since)
    if not rows:
        print("compile_round_summary: %s holds no record and no log of a compile" % args.directory, file=sys.stderr)
        return 2
    lines, good = report(rows)
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if args.out:
        Path(args.out).write_text(text)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
