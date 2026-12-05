# SPDX-License-Identifier: Apache-2.0
"""tools/verify_reference_audit.py (lane verify-ships, 2026-12-02): a wheel ships each verify reference once, none a
placeholder, none older than the release's admission. Temporary wheels only."""
import hashlib
import json
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import verify_reference_audit as A  # noqa: E402

COMMIT = "c" * 40
VERSION = "9.9.9"
CARD_TEXT = "# profile: x\n# commit: %s\n0\tstage\tf32\t1\t%s\n" % (COMMIT, "a" * 16)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def module(data):
    return ('"""Generated."""\nimport json as _json\nDATA = _json.loads(%r)\n' % json.dumps(data)).encode()


def members(**over):
    table = json.dumps({"records": [{"dir": "d", "file": "r.json", "sha256": "1" * 64}],
                        "cells": {"x/base": {"train": {"cols": {"cpu": 0}, "ref": "b" * 16}}}}).encode()
    cols = {c: json.dumps({"commit": COMMIT, "cells": {}}).encode() for c in A.GPU_CLASSES}
    ledger = dict(format="mojolearn.identity-ledger.v1", release=VERSION, source_commit=COMMIT, table_sha256=sha(table),
                  records=[dict(file="d/r.json", sha256="1" * 64, admitted_by="run")],
                  training_columns={c: dict(sha256=sha(b)) for c, b in cols.items()})
    files = {A.TABLE: table, A.LEDGER: json.dumps(ledger).encode(), A.CARD: CARD_TEXT.encode(),
             A.COMMIT: (COMMIT + "\n").encode(),
             A.EXTENDED + "verify-graph.json": json.dumps(dict(admitted=True, commit=COMMIT)).encode(),
             A.LIGHT: module({"witnesses": {"metal": {"version": VERSION}, "cuda": {"version": VERSION}}}),
             A.API: module({"witness": {"version": VERSION + "+abc"}}),
             "mojolearn-%s.dist-info/METADATA" % VERSION: ("Name: mojolearn\nVersion: %s\n" % VERSION).encode()}
    for c, b in cols.items():
        files[A.COLUMNS_DIR + "training_columns/%s.json" % c] = b
    files.update(over)
    return {k: v for k, v in files.items() if v is not None}


def wheel(tmp_path, files, extra=()):
    path = tmp_path / "mojolearn-9.9.9-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        for n, d in files.items():
            z.writestr(n, d)
        for n, d in extra:
            z.writestr(n, d)
    return path


def test_a_current_wheel_passes(tmp_path):
    assert A.audit(wheel(tmp_path, members())) == []
    assert A.main([str(wheel(tmp_path, members())), "--commit", COMMIT]) == 0


def test_a_placeholder_card_is_refused(tmp_path):
    placeholder = (ROOT / "bindings" / "mojolearn" / "reference_cards" / "kmeans.identical.fp32.v1.card").read_bytes()
    problems = A.audit(wheel(tmp_path, members(**{A.CARD: placeholder})))
    assert any("is the placeholder" in p for p in problems), problems
    problems = A.audit(wheel(tmp_path, members(**{A.CARD + ".PLACEHOLDER": b"# FILL-IN\n"})))
    assert any(".PLACEHOLDER is a placeholder" in p for p in problems) and any("not exactly" in p for p in problems)


def test_an_unadmitted_extended_reference_is_refused(tmp_path):
    problems = A.audit(wheel(tmp_path, members(**{A.EXTENDED + "verify-graph.json": b'{"admitted": false}'})))
    assert any("admitted: false" in p for p in problems), problems


def test_references_older_than_the_admission_are_refused(tmp_path):
    old = "0" * 40
    stale = members(**{A.CARD: CARD_TEXT.replace(COMMIT, old).encode(),
                       A.LIGHT: module({"witnesses": {"metal": {"version": "0.8.63"}}})})
    problems = A.audit(wheel(tmp_path, stale))
    assert any("produced at" in p for p in problems) and any("captured from release 0.8.63" in p for p in problems)
    problems = A.audit(wheel(tmp_path, members()), commit=old)
    assert any("commit witness" in p for p in problems) and any("ledger was written for" in p for p in problems)


def test_a_reference_shipped_twice_or_two_column_records_are_refused(tmp_path):
    files = members(**{A.COLUMNS_DIR + "2026-10-14_0844-pypi/apple.json": json.dumps({"commit": COMMIT}).encode()})
    problems = A.audit(wheel(tmp_path, files, extra=[(A.LEDGER, files[A.LEDGER])]))
    assert any("ships 2 times" in p for p in problems) and any("record directories" in p for p in problems)


def test_a_table_the_ledger_does_not_cover_is_refused(tmp_path):
    files = members()
    files[A.TABLE] = files[A.TABLE].replace(b"1" * 64, b"2" * 64)
    problems = A.audit(wheel(tmp_path, files))
    assert any(p.startswith("ledger:") for p in problems), problems


def test_a_wheel_without_the_table_ships_no_reference(tmp_path):
    assert A.audit(wheel(tmp_path, {"mojolearn/cuda/x.so": b"x"})) == []
