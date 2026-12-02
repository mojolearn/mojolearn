# SPDX-License-Identifier: Apache-2.0
"""The admission's reuse-check admits a taken record's rows by their content key (lane admit-content-key, 2026-12-02:
the 0.9.0 release took Apple and CPU records of the same content from the advance store and its reuse-check refused
them for a lane closure that had moved since the commit they were made at). tools/release_content_key.py
admit_by_content and tools/identity_columns.py reuse-check --content-keys. Fakes only: no box, no lane, no wheel of
the product."""
import argparse
import json
import sys
import types

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import identity_columns as IC  # noqa: E402
import release_content_key as K  # noqa: E402
from test_release_content_key import FAM, HEAD, LANES, key, wheel  # noqa: E402

OLD = "6" * 40     # the commit the taken record was made at
NEW = "8" * 40     # the admitted commit


def record(path, lanes, commit=OLD):
    cells = {"%s/base" % l: dict(verdict="STABLE", hashes=["%02x" % i]) for i, l in enumerate(lanes)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(commit=commit, cells=cells), sort_keys=True))
    return path


def setup(tmp_path, stored_kw=None, release_kw=None):
    """A store entry of cpu records keyed STORED_KW, taken under taken/cpu/, the release's wheel built with
    RELEASE_KW, the content-key file, and the retained copy of the record (what the admission passes)."""
    src = tmp_path / "rec"
    rec = record(src / "w0" / "cpu.lanes-1.identical.json", LANES)
    stored = key(tmp_path, "made.whl", **(stored_kw or {}))
    entry = K.deposit(tmp_path / "store", "cpu", stored, src, LANES)
    taken = tmp_path / "identity-wheels" / "taken" / "cpu"
    taken.mkdir(parents=True)
    import shutil
    shutil.copytree(entry, taken / entry.name)
    w = wheel(tmp_path / "release.whl", version="0.9.0", commit="b" * 40, **(release_kw or {}))
    doc = K.write_reuse_keys(tmp_path / "reuse-content-keys.json", HEAD, taken.parent, {"cpu": [[w]]})
    retained = tmp_path / "retained" / "abc" / rec.name
    retained.parent.mkdir(parents=True)
    retained.write_bytes(rec.read_bytes())
    return doc, retained, taken / entry.name


def admit(doc, retained, cls="cpu", lanes=LANES):
    return K.admit_by_content(doc, [dict(path=str(retained), cls=cls, lanes=list(lanes))], ROOT, FAM)


def test_a_covered_lane_is_admitted(tmp_path):
    doc, retained, _ = setup(tmp_path)
    admitted, via, notes = admit(doc, retained)
    assert admitted == {str(retained): sorted(LANES)} and len(via[str(retained)]) == 12 and not notes


def test_an_uncovered_lane_is_refused(tmp_path):
    # the release's linear unit changed: only the trees lane still stands
    doc, retained, _ = setup(tmp_path, release_kw=dict(linear=b"LIN2"))
    admitted, _via, _ = admit(doc, retained)
    assert admitted == {str(retained): ["tree-a"]}
    # another device class: its key is another column, nothing admitted
    assert admit(doc, retained, cls="apple")[0] == {}


def test_no_key_refuses(tmp_path):
    doc, retained, entry = setup(tmp_path)
    assert admit(tmp_path / "missing.json", retained)[0] == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    assert admit(bad, retained)[0] == {}
    bad.write_text(json.dumps(dict(schema="other")))
    assert admit(bad, retained)[0] == {}
    # the entry's stored key tampered (one member's bytes): its lanes are refused
    m = json.loads((entry / K.MANIFEST).read_text())
    m["key"]["members"]["mojolearn/.libs/libMojolearnMath.so"] = "0" * 64
    m["key"]["digest"] = K.digest(dict(column="cpu", members=m["key"]["members"], harness=m["key"]["harness"]))
    m["key"]["buckets"]["shared"] = "0" * 64
    (entry / K.MANIFEST).write_text(json.dumps(m))
    assert admit(doc, retained)[0] == {}
    # an entry without a key: no taken record holds the bytes
    m.pop("key")
    (entry / K.MANIFEST).write_text(json.dumps(m))
    admitted, _via, notes = admit(doc, retained)
    assert admitted == {} and "no taken record holds these bytes" in notes[0]


def test_other_bytes_or_unlisted_lanes_are_refused(tmp_path):
    doc, retained, _ = setup(tmp_path)
    retained.write_text(retained.read_text() + " ")         # not the taken record's bytes
    assert admit(doc, retained)[0] == {}
    doc2, retained2, entry = setup(tmp_path / "b")
    m = json.loads((entry / K.MANIFEST).read_text())
    m["lanes"] = ["tree-a"]                                    # the entry stands only for the lanes it lists
    (entry / K.MANIFEST).write_text(json.dumps(m))
    assert admit(doc2, retained2)[0] == {str(retained2): ["tree-a"]}


def test_the_reuse_check_admits_by_content_key_and_still_refuses_the_rest(tmp_path, monkeypatch, capsys):
    doc, retained, _ = setup(tmp_path, release_kw=dict(linear=b"LIN2"))
    newer = record(tmp_path / "new" / "cpu.lanes-2.identical.json", ["lin-a"], commit=NEW)
    times = {OLD: 1, NEW: 2}
    monkeypatch.setattr(IC, "harness", lambda: None)
    monkeypatch.setattr(IC, "vref", lambda: types.SimpleNamespace(record_device_class=lambda j, p: ("cpu", "")))
    monkeypatch.setattr(IC, "_commit_time", lambda c, cache: times.get(c))
    real = K.admit_by_content
    monkeypatch.setattr(K, "admit_by_content", lambda d, recs, root: real(d, recs, root, FAM))
    # every lane's closure moved since OLD (the 0.9.0 case)
    fake = types.SimpleNamespace(LaneMapFailed=RuntimeError, changed_paths=lambda c: ["x"],
                                 select_cached=lambda paths, ref, backend, stop_when: dict(lanes=sorted(LANES)))
    monkeypatch.setitem(sys.modules, "lane_select", fake)
    args = argparse.Namespace(commit=NEW, files=[str(retained), str(newer)], content_keys="")
    assert IC.cmd_reuse_check(args) == 1                       # today: refused
    assert "REUSE-REFUSED cpu@666666666666: closure changed for 3 lane(s)" in capsys.readouterr().out
    args.content_keys = str(doc)
    assert IC.cmd_reuse_check(args) == 1                       # lin-a superseded, tree-a by key; both, unknown not
    out = capsys.readouterr().out
    assert "REUSE-CONTENT-KEY cpu@666666666666: 1 lanes admitted by content key" in out
    assert "closure changed for 2 lane(s), e.g. ['both', 'unknown']" in out
    # the release's wheels equal the record's: every older row admitted
    doc_eq, retained_eq, _ = setup(tmp_path / "eq")
    args = argparse.Namespace(commit=NEW, files=[str(retained_eq), str(newer)], content_keys=str(doc_eq))
    assert IC.cmd_reuse_check(args) == 0
    out = capsys.readouterr().out
    assert "REUSE-CONTENT-KEY cpu@666666666666: 3 lanes admitted by content key" in out and "ok=yes" in out
