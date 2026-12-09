#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CORE VERIFY OF ONE COLUMN, RUN IN PARTS, MERGED (lane verify-parts, 2026-12-09; Andrew: "untangle verify ...
to make it run faster and more reliably so we can do it in parts").

tools/ops/core_verify_column.sh runs the core verify one UNIT at a time (`verify --units <unit>`, a process each,
side by side): each unit leaves OUT/units/<unit>/ with its evidence document core-verify.json (the core's, format
mojolearn.core-verify-evidence.v1), its printed report core-verify.log, its exit code `rc`, its wall `seconds`, and
`reused` when its verdict was taken from an earlier run with the same key (--reuse-unchanged). This tool writes the
column's ONE document from them, OUT/core-verify.json, in the same format, so every reader of a column's document
(gen_verify_table.py --record, verify --compare, core_verify_admit.py, verify_fixture_cost.py, the poison step) reads
it as before:

  provenance, contract   the first unit document's (one library: every unit's are the same)
  selection              {"units": the units run, "lanes": [], ...}: the parts, not a lane list
  cells                  every unit's cells, unit by unit in the index's table order (each lane is in one unit)
  counts                 the sum of the units' counts
  verdict, exit          THE CORE'S RULE over the summed counts (core/verify_documents.mojo `verdict_of`, copied
                         here word for word: a DIFFERS or UNSTABLE lane is MISMATCH 1; a REFUSED lane CANNOT RUN 4;
                         an OWED lane NO REFERENCE 5; else VERIFIED 0), and a unit that crashed, timed out or wrote
                         no document is CANNOT RUN (4) unless a mismatch is already there: a failed part never passes
  units                  per unit: its exit, seconds, status (ran / reused / crashed / timed out / no document)

It also writes OUT/core-verify.log: each unit's report lines (a header line per unit), then the merged counts and
the VERDICT line, as the core prints them. Exit: the merged exit code. Nothing is judged here that the core did not
judge per lane: the cells, digests, references and outcomes are the core's, unchanged.

    python3 tools/ops/core_verify_merge.py OUT UNIT [UNIT ...]

Serial by nature: a few dozen small JSON files read once and two files written (well under a second).
"""
import json
import sys
from pathlib import Path

EVIDENCE_FORMAT = "mojolearn.core-verify-evidence.v1"
COUNT_KEYS = ("matched", "differs", "owed", "refused", "not_on_column", "unstable")
EXIT_VERIFIED, EXIT_MISMATCH, EXIT_CANNOT_RUN, EXIT_NO_REFERENCE = 0, 1, 4, 5
#: `timeout`'s exit when it stopped the unit (GNU coreutils), and with --kill-after's KILL
TIMED_OUT = (124, 137)


def verdict_of(c):
    """core/verify_documents.mojo `verdict_of`, word for word (module note)."""
    if c["differs"] + c["unstable"] > 0:
        return "MISMATCH", EXIT_MISMATCH
    if c["refused"] > 0:
        return "CANNOT RUN", EXIT_CANNOT_RUN
    if c["owed"] > 0:
        return "NO REFERENCE", EXIT_NO_REFERENCE
    return "VERIFIED", EXIT_VERIFIED


def read_int(path, default=None):
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return default


def merge(out, units):
    out = Path(out)
    counts = {k: 0 for k in COUNT_KEYS}
    cells, lines, info = [], [], {}
    first = None
    failed = []
    for u in units:
        d = out / "units" / u
        rc = read_int(d / "rc")
        seconds = read_int(d / "seconds", 0)
        status = "reused" if (d / "reused").is_file() else "ran"
        doc = None
        try:
            doc = json.loads((d / "core-verify.json").read_text())
            if not isinstance(doc, dict) or doc.get("format") != EVIDENCE_FORMAT:
                doc = None
        except (OSError, ValueError):
            doc = None
        if doc is None:
            status = ("timed out" if rc in TIMED_OUT else "crashed" if rc is not None and rc not in (0, 1, 4, 5)
                      else "no document")
            failed.append(u)
        else:
            first = first or doc
            cells += doc.get("cells") or []
            for k in COUNT_KEYS:
                counts[k] += int((doc.get("counts") or {}).get(k, 0))
        info[u] = {"exit": rc, "seconds": seconds, "status": status}
        lines.append("== unit %s: %s, exit %s, %d s" % (u, status, "-" if rc is None else rc, seconds))
        try:
            text = (d / "core-verify.log").read_text(errors="replace").splitlines()
        except OSError:
            text = []
        lines += text if doc is not None else text[-20:]
    verdict, code = verdict_of(counts)
    if failed and code != EXIT_MISMATCH:
        verdict, code = "CANNOT RUN", EXIT_CANNOT_RUN
    merged = {
        "format": EVIDENCE_FORMAT,
        "provenance": (first or {}).get("provenance") or {},
        "contract": (first or {}).get("contract") or "",
        "selection": dict((first or {}).get("selection") or {}, units=list(units), lanes=[]),
        "cells": cells,
        "counts": counts,
        "verdict": verdict,
        "exit": code,
        "units": info,
    }
    (out / "core-verify.json").write_text(json.dumps(merged, indent=1) + "\n")
    lines.append("units %d: %s" % (len(units), ", ".join("%s %s" % (u, info[u]["status"]) for u in units
                                                          if info[u]["status"] not in ("ran", "reused")) or "all ran"))
    lines.append("lanes %d: matched %d, differs %d, owed %d, refused %d, not on this column %d, unstable %d" % (
        len(cells), counts["matched"], counts["differs"], counts["owed"], counts["refused"], counts["not_on_column"],
        counts["unstable"]))
    if failed:
        lines.append("FAILED UNITS (crashed, timed out or no document; the others finished): " + ", ".join(failed))
    lines.append("VERDICT: " + verdict)
    (out / "core-verify.log").write_text("\n".join(lines) + "\n")
    return code


def main(argv):
    if len(argv) < 2:
        print("usage: core_verify_merge.py OUT UNIT [UNIT ...]", file=sys.stderr)
        return 2
    return merge(argv[0], argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
