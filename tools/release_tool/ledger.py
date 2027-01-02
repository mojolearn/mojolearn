# SPDX-License-Identifier: Apache-2.0
"""THE LEDGER over the core verify records (tools/release_tool/; the command is tools/release_capi.py): a row per
column's evidence document and one for the admission, what admit, publish and record require.

Moved here from tools/release_core_columns.py (lane w506, 2026-12-19). That file is also the GPU box's column job, and
so one of the files every column's carry key hashes (base.py COLUMN_RUNNER): while the ledger lived in it, a change to
how publication reads its records moved every GPU column's key and ran every column again. The ledger is read on the
Mac, after the columns ran; it is no input of a column. tools/release_core_columns.py still answers for these names
(its `ledger` command and its module attributes: read from here when asked), so every caller reads as before.
"""

from pathlib import Path

import release_changed as RC   # tools/ is on sys.path (every caller of this package puts it there)
import verify_inherited   # tools/ops, which release_changed puts on sys.path (lane w1473)
from release_core_columns import (ADMIT_FORMAT, ADMIT_TOOL, COLUMNS, EVIDENCE_FORMAT, RT, held_lanes, read_json,
                                  sha256)
from release_core_columns import word as _door_word


def word(column):
    """The admit word of COLUMN (an admit word or a release.py name): a CPU column of tools/ops/release_targets.py
    CPU_COLUMNS is its own word (cpu-arm64-macos is run by the release step cpu-runners, never by a door of
    tools/release_core_columns.py, whose COLUMNS hold the reference column and one per vendor: audit w525a, so that
    file, in every column's carry key, did not change for it); every other word as release_core_columns.word says."""
    return column if RT.is_cpu_column(column) else _door_word(column)


def vendor_word(w):
    """The vendor word an evidence document of column W says: `cpu` on every CPU column (the host library)."""
    return "cpu" if RT.is_cpu_column(w) else COLUMNS[w][3]

#: the next action of a row by its status, in the old ledger's words (its old readers, tools/release_report.py and
#: tools/release_requirements.py, are deleted; tools/release_capi.py and THE RELEASE RECORD of tools/ops/verdict_table.py read the rows)
ACTIONS = {"passed": "none", "failed": "repair", "missing-execution": "run",
           "blocked-provenance": "complete-provenance"}


def row(status, reasons=(), evidence=(), **extra):
    """One requirement row in the old ledger's shape (status / required / stage / reasons, action and evidence paths;
    the old ledger's readers, release_requirements.gate_rows and tools/release_report.py, are deleted)."""
    return dict(extra, status=status, required=True, stage="pre", action=ACTIONS[status], reasons=list(reasons),
                evidence=[dict(path=str(e)) for e in evidence])


def evidence_row(column, path, version):
    """The ledger row of one column's evidence document."""
    w = word(column)
    path = Path(path) if path else None
    if path is None or not path.is_file():
        return row("missing-execution", ["no core verify evidence of the %s column (%s)" % (w, path)], column=w)
    doc = read_json(path)
    if not isinstance(doc, dict) or doc.get("format") != EVIDENCE_FORMAT:
        return row("blocked-provenance", ["%s is not the core verify's evidence document (%s)" % (path, EVIDENCE_FORMAT)],
                   [path], column=w)
    prov = doc.get("provenance") or {}
    sel = doc.get("selection") or {}
    bad = []
    if str(prov.get("version")) != str(version):
        bad.append("version %s, not %s" % (prov.get("version"), version))
    if prov.get("numeric_mode") != "identical":
        bad.append("a %r library (identical only)" % prov.get("numeric_mode"))
    # (lane w525) every CPU column of tools/ops/release_targets.py CPU_COLUMNS (cpu, cpu-arm64-macos) is of the host
    # library, vendor `cpu` (vendor_word)
    if (prov.get("device_code") == 1) != RT.is_cpu_column(w):
        bad.append("device_code %r is not the %s column's" % (prov.get("device_code"), w))
    if prov.get("vendor") != vendor_word(w):
        bad.append("vendor %r, not %r" % (prov.get("vendor"), vendor_word(w)))
    if sel.get("tamper"):
        bad.append("a tampered run")
    if sel.get("quick") or sel.get("lanes") or sel.get("profile"):
        bad.append("a partial run (quick %s, lanes %s, profile %r): a column runs every lane" % (
            sel.get("quick"), len(sel.get("lanes") or []), sel.get("profile")))
    # lane changed-only (2026-12-10): a column merged from units (core_verify_column.sh, some taken from prior records)
    # holds every lane of this tree's index exactly once, or it is a partial column (a run of chosen --units). A document
    # without "units" is one verify process over every lane (no --units, no --lanes, not quick: checked above)
    if isinstance(doc.get("units"), dict):
        want = sorted(lane for lanes in RC.index_lanes().values() for lane in lanes)
        have = sorted(str(c.get("lane")) for c in doc.get("cells") or [] if isinstance(c, dict))
        # (lane w1473: the tests a column left out by name count towards the index only while the switch is on: tools/ops/verify_inherited.py;
        # whether each may be left out is the admission's to say)
        left = verify_inherited.named(doc) if verify_inherited.allowed() else []
        if not want or sorted(have + left) != want:
            bad.append("a partial column: %d cells, the index holds %d lanes" % (len(have), len(want)))
    if bad:
        return row("blocked-provenance", ["%s: %s" % (path, "; ".join(bad))], [path], column=w)
    sha = sha256(path)
    if doc.get("exit") == 5:
        # NO REFERENCE (core/verify_documents.mojo EXIT_NO_REFERENCE): every lane that ran matched or has no recorded
        # reference yet (OWED); nothing differed, was unstable or was refused. Not a failure: the references are
        # recorded from the CPU column's document (gen_verify_table.py --record), committed and refrozen, and the
        # columns of the refrozen source then verify against them
        owed = held_lanes(doc)
        return row("missing-execution", ["%s column: %d lane(s) OWED, no recorded reference yet (%s): record them "
                                         "from the CPU column (python3 tools/ops/gen_verify_table.py --record "
                                         "<cpu core-verify.json>), commit, refreeze" % (
                                             w, len(owed), ", ".join(owed[:8]))], [path], column=w, sha256=sha)
    if doc.get("exit") != 0:
        counts = doc.get("counts") or {}
        return row("failed", ["%s column: verdict %s (exit %s; %s)%s" % (
            w, doc.get("verdict"), doc.get("exit"), ", ".join("%s %s" % kv for kv in sorted(counts.items()) if kv[1]),
            ("; lanes " + ", ".join(held_lanes(doc)[:8])) if held_lanes(doc) else "")], [path], column=w, sha256=sha)
    return row("passed", [], [path], column=w, sha256=sha, schema_hash=prov.get("schema_hash"),
               lanes=len(doc.get("cells") or []),
               # (lane w1473: how many tests did not run there and are named as inherited; the word is there only where a column left one out)
               **({"inherited": len(verify_inherited.named(doc))} if verify_inherited.named(doc) else {}))


def admission_row(admit_path, reports, version):
    """The ledger row of the admission over REPORTS ({admit word: path}): admit_path ADMITTED for this version, every
    required column in it, and each column's document still the bytes the admission read."""
    admit_path = Path(admit_path) if admit_path else None
    if admit_path is None or not admit_path.is_file():
        return row("missing-execution", ["no admission (%s): run %s over every column" % (admit_path, ADMIT_TOOL)])
    doc = read_json(admit_path)
    if not isinstance(doc, dict) or doc.get("format") != ADMIT_FORMAT:
        return row("blocked-provenance", ["%s is not an admission document (%s)" % (admit_path, ADMIT_FORMAT)],
                   [admit_path])
    bad = []
    if str(doc.get("version")) != str(version):
        bad.append("version %s, not %s" % (doc.get("version"), version))
    have = doc.get("columns") or {}
    for w, path in sorted(reports.items()):
        got = have.get(w)
        if not got:
            bad.append("the %s column is not in it" % w)
        elif not Path(path).is_file() or got.get("sha256") != sha256(path):
            bad.append("the %s column's document %s is not the bytes it admitted" % (w, path))
    if bad:
        return row("blocked-provenance", ["%s: %s" % (admit_path, "; ".join(bad))], [admit_path])
    if doc.get("verdict") != "ADMITTED" or doc.get("exit") != 0:
        lanes = [d.get("lane") for d in doc.get("disagree") or []] + [r.get("lane") for r in doc.get("refused") or []]
        return row("failed", ["%s: %s (%d disagree, %d refused%s)" % (
            admit_path, doc.get("verdict"), len(doc.get("disagree") or []), len(doc.get("refused") or []),
            ("; " + ", ".join(str(x) for x in lanes[:8])) if lanes else "")], [admit_path])
    return row("passed", [], [admit_path], sha256=sha256(admit_path), lanes=doc.get("lanes"))


def ledger(version, reports, admit_path, required=tuple(RT.release_columns())):
    """{row name: row}: core-verify/<column> for every REQUIRED column (REPORTS: {column: path}, admit words or
    release.py names) and core-verify/admit. The release's requirements over the new records."""
    by_word = {word(c): p for c, p in reports.items()}
    rows = {"core-verify/" + w: evidence_row(w, by_word.get(w), version) for w in (word(c) for c in required)}
    rows["core-verify/admit"] = admission_row(admit_path, {w: by_word[w] for w in (word(c) for c in required)
                                                           if by_word.get(w)}, version)
    return rows


def ready(rows):
    """(ok, reasons): every required row passed."""
    reasons = ["%s: %s" % (name, "; ".join(r["reasons"]) or r["status"]) for name, r in sorted(rows.items())
               if r.get("required") and r.get("status") != "passed"]
    return not reasons, reasons
