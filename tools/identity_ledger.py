#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE IDENTITY LEDGER AND THE TRAINING COLUMNS the wheel ships, written at identity-admit (lane verify-ships,
2026-12-02; Andrew: "does our verify save one and only one version of references and the logs from the identity run
inside of mojolearn?").

    python3 tools/identity_ledger.py write --tree TREE [--admission DIR] [--facts FACTS.json]
    python3 tools/identity_ledger.py check --tree TREE

`write` reads TREE's admitted table (bindings/mojolearn/verify_reference/table.json) and writes, into TREE:

  bindings/mojolearn/verify_reference/ledger.json
      one compact row per record of the table (column, class, commit, file, sha256, the lanes whose cells it backs,
      admitted_by run | content-key | kept), the table's sha256, the admission receipt digests (the files of
      --admission, bench/results/reference_admissions/<date>-<tag>/: README.md, admission-summary.json,
      agreement-summary.json, reference-report.json), the input wheel digests of the repack (FACTS `repack`; the
      repack's output digests are in its own receipt, which names this ledger's digest: the ledger cannot carry the
      digest of the wheel it is inside) and where the full records and the identity-run logs are. `verify` refuses
      the shipped table unless this ledger names every record a cell points at with the same sha256
      (bindings/mojolearn/_verify_ledger.py, the one reader; this tool loads it by path).
  verification/training_columns/{apple,nvidia,amd}.json (outside the record trees: no record index reads them)
      the training GPU columns of THIS release (host_surface.TRAINING_GPU_COLUMNS names them; the wheel ships them
      under mojolearn/identity_columns/training_columns/), composed from the admitted table: per GPU class every cell
      whose train reference is a 16-hex digest that class recorded, on every fixture. `python -m mojolearn identity`
      takes its default lane and fixture scope from them; the values it compares against are the table's. One
      version only: the October 0.8.x copy (2026-10-14_0844-pypi) is deleted.

FACTS (written by tools/release_identity_wheels.py admit_records): {"release", "source_commit", "admitted_by":
{record sha256: "run" | "content-key"}, "repack": {platform: {"input_sha256"}}, "where"}. Without it the release is
the tree's _version.py, the source commit the tree's HEAD and every record "kept".

Prints `LEDGER-NEXT <path>,<path>,...` (the paths written, relative to TREE). `check` exits 1 when the tree's ledger
does not cover its table. Pure standard library; nothing is built, installed or run. Serial by nature: one pass over
one table (well under a second); there are no independent units worth a worker.
Tests: tools/test_identity_ledger.py.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
TABLE = Path("bindings/mojolearn/verify_reference/table.json")
LEDGER = Path("bindings/mojolearn/verify_reference/ledger.json")
COLUMNS_DIR = Path("verification/training_columns")
GPU_CLASSES = ("apple", "nvidia", "amd")
OPTIONAL = ("infer", "model", "batch", "stepfull", "batchgrad", "batchscale", "ragged", "rlpair")
ADMISSION_FILES = ("README.md", "admission-summary.json", "agreement-summary.json", "reference-report.json")
HEX16 = re.compile(r"[0-9a-f]{16}")


def reader(tree):
    """bindings/mojolearn/_verify_ledger.py of TREE (else of this checkout), loaded by path: no package import."""
    for base in (Path(tree), ROOT):
        path = base / "bindings" / "mojolearn" / "_verify_ledger.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("_identity_ledger_reader", str(path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("identity_ledger: no bindings/mojolearn/_verify_ledger.py")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def tree_version(tree):
    text = (Path(tree) / "bindings" / "mojolearn" / "_version.py").read_text()
    m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", text)
    return m.group(1) if m else None


def tree_head(tree):
    p = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip() or None


def training_columns(table, source_commit, release):
    """{class: column document} of the training GPU columns, composed from TABLE (see the module doc)."""
    fixtures = sorted(table["fixtures"])
    out = {}
    for cls in GPU_CLASSES:
        cells, used = {}, set()
        for key, cell in table["cells"].items():
            ent = cell.get("train")
            if (not isinstance(ent, dict) or ent.get("conflict") or cls not in (ent.get("cols") or {})
                    or not HEX16.fullmatch(str(ent.get("ref", "")))):
                continue
            row = dict(hashes=[ent["ref"]], verdict="STABLE")
            for part in OPTIONAL:
                e = cell.get(part)
                if isinstance(e, dict) and cls in (e.get("cols") or {}) and isinstance(e.get("ref"), str):
                    row[part] = [e["ref"]]
                    row[part + "_verdict"] = "N/A" if e["ref"].startswith("n/a") else "STABLE"
            cells[key] = row
            for e in cell.values():
                if isinstance(e, dict) and cls in (e.get("cols") or {}):
                    ref = e["cols"][cls]
                    used.add(ref if isinstance(ref, int) else ref[0])
        by_lane = {}
        for key in cells:
            lane, fixture = key.split("/", 1)
            by_lane.setdefault(lane, set()).add(fixture)
        whole = {lane for lane, fx in by_lane.items() if set(fixtures) <= fx}
        cells = {k: v for k, v in sorted(cells.items()) if k.split("/", 1)[0] in whole}
        records = table["records"]
        out[cls] = dict(
            format="mojolearn.training-column.v1", vendor=cls, mode="identical", repeats=1, complete=True,
            partial_column=False, commit=source_commit, commit_source="identity-admit", release=release,
            fixtures=table["fixtures"], heldout=table["heldout"], lane_revisions=table.get("lane_revisions", {}),
            batch_revisions=table.get("batch_revisions", {}),
            composed_from=[dict(file="%s/%s" % (records[i]["dir"], records[i]["file"]), sha256=records[i]["sha256"])
                           for i in sorted(used) if records[i].get("class") == cls],
            note=("composed at identity-admit from the admitted reference table (tools/identity_ledger.py): the lane "
                  "and fixture scope `python -m mojolearn identity` runs by default; its comparison is against the "
                  "table, never these values"),
            cells=cells)
    return out


def write(tree, admission=None, facts=None):
    """Write the ledger and the training columns into TREE; the relative paths written."""
    tree = Path(tree)
    facts = dict(facts or {})
    table_bytes = (tree / TABLE).read_bytes()
    table = json.loads(table_bytes)
    R = reader(tree)
    release = facts.get("release") or tree_version(tree)
    source = facts.get("source_commit") or tree_head(tree)
    columns = training_columns(table, source, release)
    written = []
    col_rows = {}
    (tree / COLUMNS_DIR).mkdir(parents=True, exist_ok=True)
    for cls, doc in columns.items():
        rel = COLUMNS_DIR / (cls + ".json")
        data = (json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n").encode()
        (tree / rel).write_bytes(data)
        written.append(str(rel))
        col_rows[cls] = dict(file=str(rel), sha256=sha256(data), lanes=len({k.split("/", 1)[0] for k in doc["cells"]}))
    adm = {}
    if admission:
        base = tree / admission if not Path(admission).is_absolute() else Path(admission)
        for name in ADMISSION_FILES:
            path = base / name
            if path.is_file():
                try:
                    rel = str(path.resolve().relative_to(tree.resolve()))
                except ValueError:
                    rel = str(path)
                adm[rel] = sha256(path.read_bytes())
        if "admission-summary.json" not in {Path(k).name for k in adm}:
            raise SystemExit("identity_ledger: %s holds no admission-summary.json (the admission receipt)" % base)
    doc = dict(format=R.FORMAT, release=release, source_commit=source, table_sha256=sha256(table_bytes),
               admission=dict(files=adm), repack=facts.get("repack") or {}, training_columns=col_rows,
               where=facts.get("where") or (
                   "full records: verification/records/identity/<file> at the admission commit (branch ref/%s); "
                   "identity-run logs: verification/latest/<column>/ on the same branch and the run's R2 evidence "
                   "(tools/box_persist.py fetch)" % (str(source or "")[:12])),
               records=R.ledger_records(table, facts.get("admitted_by") or {}))
    (tree / LEDGER).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    written.append(str(LEDGER))
    errors = R.check(str(tree / TABLE), table, doc)
    if errors:
        raise SystemExit("identity_ledger: the written ledger does not cover the table: " + "; ".join(errors))
    return written


def check(tree):
    tree = Path(tree)
    R = reader(tree)
    table = json.loads((tree / TABLE).read_bytes())
    try:
        return R.check(str(tree / TABLE), table, R.load(str(tree / LEDGER)))
    except R.LedgerError as exc:
        return [str(exc)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--tree", default=str(ROOT))
    w.add_argument("--admission", default=None, help="the admission receipt dir (bench/results/reference_admissions/..)")
    w.add_argument("--facts", default=None, help="the release's facts JSON (tools/release_identity_wheels.py)")
    c = sub.add_parser("check")
    c.add_argument("--tree", default=str(ROOT))
    a = ap.parse_args(argv)
    if a.cmd == "check":
        errors = check(a.tree)
        for e in errors:
            print("LEDGER-REFUSED " + e)
        print("LEDGER-CHECK %s" % ("ok" if not errors else "%d problem(s)" % len(errors)))
        return 1 if errors else 0
    facts = json.loads(Path(a.facts).read_text()) if a.facts else None
    paths = write(a.tree, a.admission, facts)
    print("LEDGER-NEXT " + ",".join(paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
