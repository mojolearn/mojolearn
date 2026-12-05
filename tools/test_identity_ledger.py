# SPDX-License-Identifier: Apache-2.0
"""tools/identity_ledger.py and bindings/mojolearn/_verify_ledger.py (lane verify-ships, 2026-12-02): the ledger the
release writes beside the admitted table, and the refusal `verify` applies before it compares anything. Temporary
trees only; nothing imports the package (the reader is loaded by path, as verify's own helpers do)."""
import importlib.util
import json
import pathlib
import shutil
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import identity_ledger as I  # noqa: E402

spec = importlib.util.spec_from_file_location("_verify_ledger_t", str(ROOT / "bindings" / "mojolearn" / "_verify_ledger.py"))
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)

FIXTURES = {"base": "f1", "denormal": "f2"}


def record(i, cls, sha):
    return {"dir": "retained/%d" % i, "file": "%s.identical.json" % cls, "sha256": sha, "vendor": cls + "-box",
            "commit": "c" * 40, "class": cls}


def table():
    recs = [record(0, "apple", "1" * 64), record(1, "nvidia", "2" * 64), record(2, "amd", "3" * 64),
            record(3, "cpu", "4" * 64), record(4, "apple", "5" * 64)]
    cols = {"apple": 0, "nvidia": 1, "amd": 2, "cpu": 3}
    cells = {}
    for fx in FIXTURES:
        cells["lane-a/" + fx] = {"train": {"cols": dict(cols), "ref": "ab" * 8},
                                 "infer": {"cols": dict(cols), "ref": "n/a:no-infer"}}
    cells["lane-b/base"] = {"train": {"cols": {"apple": [0, "cd" * 8]}, "ref": "ef" * 8}}   # one fixture only
    return {"format": "mojolearn.verify-reference.v1", "records": recs, "cells": cells, "fixtures": FIXTURES,
            "heldout": FIXTURES, "lane_revisions": {}, "batch_revisions": {}}


def tree(tmp_path, doc=None):
    t = tmp_path / "tree"
    (t / "bindings" / "mojolearn" / "verify_reference").mkdir(parents=True)
    shutil.copy2(ROOT / "bindings" / "mojolearn" / "_verify_ledger.py", t / "bindings" / "mojolearn")
    (t / "bindings" / "mojolearn" / "_version.py").write_text("__version__ = '9.9.9'\n")
    (t / I.TABLE).write_text(json.dumps(doc or table()))
    adm = t / "bench" / "results" / "reference_admissions" / "x"
    adm.mkdir(parents=True)
    (adm / "admission-summary.json").write_text("{}")
    (adm / "README.md").write_text("# receipt\n")
    return t, adm


def test_the_ledger_names_every_record_and_the_admission(tmp_path):
    t, adm = tree(tmp_path)
    facts = dict(release="9.9.9", source_commit="d" * 40, admitted_by={"1" * 64: "run", "2" * 64: "content-key"},
                 repack={"linux": {"input_sha256": "e" * 64}})
    paths = I.write(t, adm, facts)
    assert str(I.LEDGER) in paths and len(paths) == 4
    doc = json.loads((t / I.LEDGER).read_text())
    by_file = {r["file"]: r for r in doc["records"]}
    assert by_file["retained/0/apple.identical.json"]["admitted_by"] == "run"
    assert by_file["retained/1/nvidia.identical.json"]["admitted_by"] == "content-key"
    assert by_file["retained/3/cpu.identical.json"]["admitted_by"] == "kept"
    assert by_file["retained/0/apple.identical.json"]["lanes"] == ["lane-a", "lane-b"]
    assert by_file["retained/4/apple.identical.json"]["lanes"] == []
    assert set(doc["admission"]["files"]) == {"bench/results/reference_admissions/x/README.md",
                                              "bench/results/reference_admissions/x/admission-summary.json"}
    assert doc["source_commit"] == "d" * 40 and doc["repack"]["linux"]["input_sha256"] == "e" * 64
    assert I.check(t) == []


def test_the_training_columns_are_this_releases_whole_lanes(tmp_path):
    t, adm = tree(tmp_path)
    I.write(t, adm, dict(source_commit="d" * 40))
    apple = json.loads((t / I.COLUMNS_DIR / "apple.json").read_text())
    assert set(apple["cells"]) == {"lane-a/base", "lane-a/denormal"}   # lane-b lacks a fixture: not in the scope
    assert apple["commit"] == "d" * 40 and apple["cells"]["lane-a/base"]["hashes"] == ["ab" * 8]
    assert apple["cells"]["lane-a/base"]["infer_verdict"] == "N/A"
    ledger = json.loads((t / I.LEDGER).read_text())
    assert set(ledger["training_columns"]) == {"apple", "nvidia", "amd"}


def test_verify_refuses_a_record_whose_sha256_the_ledger_does_not_name(tmp_path):
    t, adm = tree(tmp_path)
    I.write(t, adm, dict(source_commit="d" * 40))
    doc = table()
    doc["records"][1]["sha256"] = "9" * 64            # the table now points at other bytes than the ledger names
    raw = json.dumps(doc)
    (t / I.TABLE).write_text(raw)
    ledger = json.loads((t / I.LEDGER).read_text())
    ledger["table_sha256"] = I.sha256(raw.encode())    # even with the table digest forged, the record is refused
    (t / I.LEDGER).write_text(json.dumps(ledger))
    with pytest.raises(L.LedgerError, match="differs from the ledger"):
        L.require(str(t / I.TABLE), doc, str(t / I.LEDGER))


def test_verify_refuses_another_table_a_missing_record_and_no_ledger(tmp_path):
    t, adm = tree(tmp_path)
    I.write(t, adm, dict(source_commit="d" * 40))
    doc = table()
    (t / I.TABLE).write_text(json.dumps(doc, indent=1))   # same content, other bytes: not the admitted table
    with pytest.raises(L.LedgerError, match="not the one the ledger was written for"):
        L.require(str(t / I.TABLE), doc, str(t / I.LEDGER))
    ledger = json.loads((t / I.LEDGER).read_text())
    ledger["records"] = [r for r in ledger["records"] if r["file"] != "retained/2/amd.identical.json"]
    assert any("is not in the ledger" in e for e in L.check(str(t / I.TABLE), doc, ledger))
    with pytest.raises(L.LedgerError, match="no identity ledger"):
        L.require(str(t / I.TABLE), doc, str(tmp_path / "absent.json"))


def test_the_shipped_tree_ledger_covers_the_shipped_table():
    assert I.check(ROOT) == []


def test_the_report_names_records_and_receipts(tmp_path):
    t, adm = tree(tmp_path)
    I.write(t, adm, dict(release="9.9.9", source_commit="d" * 40))
    text = L.format_report(L.load(str(t / I.LEDGER)))
    assert "release 9.9.9" in text and "admission receipt" in text and "retained/2/amd.identical.json" in text
