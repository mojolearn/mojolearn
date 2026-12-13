# SPDX-License-Identifier: Apache-2.0
"""Synthetic evidence only. No compiled core, device jobs or new references."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
import evidence_status as es
import evidence_record as er
import byte_lm_evidence as lm


def example():
    rows = [dict(step=i, **{k: lm.digest(f"{k}/{i}".encode()) for k in lm.FIELDS})
            for i in range(1, 129)]
    for i in (64, 128):
        rows[i-1]["checkpoint"] = "f" * 64
    runs = {}
    for d, peer in zip(lm.COLUMNS, ("metal", "gfx942", "metal", "sm_89")):
        box = dict(evidence_key="a", keys={"lmbyte": "a"*64, "nnrt": "b"*64},
                   commit="c"*40, device=d, gpu=["test"], host="example", mode="identical", dirty=False,
                   diagnostic=False, status="ok", library=dict(sha256=lm.digest(d.encode()),
                   column=dict(device=int(d == "cpu"), vendor=lm.VENDOR[d], mode=1)))
        runs[d] = dict(continuous=dict(box, rows=rows),
                       resume=dict(box, peer=peer, received="f"*64, rows=rows[64:]))
    return json.loads(json.dumps(dict(evidence_key="a", runs=runs, steps=128, checkpoint_step=64, parameters=34944)))


@pytest.mark.parametrize("bad", ["missing", "diagnostic", "gradient", "steps", "peer", "dirty", "device",
                                 "checkpoint", "stale", "absent", "empty"])
def test_bad_evidence_never_passes(bad):
    doc = example()
    lm.validate(doc)
    box = doc["runs"]["metal"]["resume"]
    if bad == "missing":
        del doc["runs"]["cpu"]
    elif bad == "gradient":
        box["rows"][0]["gradient"] = "0"*64
    elif bad == "steps":
        box["rows"].pop()
    elif bad == "peer":
        box["peer"] = "metal"
    elif bad == "checkpoint":
        box["received"] = "0"*64
    elif bad == "device":
        box["library"]["column"]["vendor"] = 0
    elif bad == "stale":
        box["keys"]["nnrt"] = "1"*64
    elif bad == "absent":
        del box["rows"][2]["v"]
    elif bad == "empty":
        box["rows"][2]["loss"] = ""
    else:
        box[bad] = True
    with pytest.raises(ValueError):
        lm.validate(doc)


def test_release_receipt(tmp_path, monkeypatch):
    doc = example()
    monkeypatch.setattr(lm, "RECORD", tmp_path)
    monkeypatch.setattr(er, "input_key", lambda name: "a")
    args = SimpleNamespace(records=tmp_path, candidate=None, manifest="c"*64, receipt=tmp_path/"receipt.json")
    assert es.gate(args) == 1
    for d, name in lm.COLUMNS.items():
        keys = doc["runs"][d]["continuous"]["keys"]
        native = dict(schema=lm.release_changed.KEYS_FORMAT, mode="identical", target=d, form="split",
                      libraries={}, units={k: {"key": v, "library_sha256": "9"*64} for k, v in keys.items()})
        body = {"format": lm.release_changed.RECORD_FORMAT, "keys": native}
        (tmp_path/(name+".record.json.gz")).write_bytes(gzip.compress(json.dumps(body).encode()))
        for box in doc["runs"][d].values():
            box["keys"] = lm.unit_keys(native)
        native["units"]["nnrt"]["library_sha256"] = "1"*64
        assert lm.unit_keys(native) != box["keys"]
    (tmp_path/"record.json").write_text(json.dumps(doc))
    assert es.gate(args) == 0
    args.candidate, args.records, args.receipt = args.receipt, None, None
    assert es.gate(args) == 0
    args.manifest = "0"*64
    assert es.gate(args) == 1
    args.manifest = "c"*64
    monkeypatch.setattr(er, "input_key", lambda name: "different")
    assert es.gate(args) == 1


def test_record_states(tmp_path, monkeypatch):
    test = {"record": str(tmp_path)}
    monkeypatch.setattr(er, "input_key", lambda name: "a")
    def state():
        return es.status("byte-lm", test)[0]
    assert state() == "missing"
    doc = example()
    path = tmp_path / "record.json"
    path.write_text(json.dumps(doc))
    assert state() == "current"
    doc["evidence_key"] = "old"
    path.write_text(json.dumps(doc))
    assert state() == "stale"
    doc["evidence_key"] = "a"
    del doc["runs"]["metal"]
    path.write_text(json.dumps(doc))
    assert state() == "incomplete"
    path.write_text("{")
    assert state() == "failed"


def test_key_scope(tmp_path, monkeypatch):
    # Each commit depends on the previous one.
    monkeypatch.setattr(er, "ROOT", tmp_path)
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], capture_output=True, check=True)
    git("init")
    def change(name):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("input")
        git("add", name)
        git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-m", "fixture")
        return er.input_key("byte-lm")
    first = change("src/training/a.mojo")
    assert first == change("docs/example.md") == change("r/foo.R") == change("src/gbdt/train.mojo")
    assert first != change("src/gemm/b.mojo")


def test_reuse_and_failed_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "input_key", lambda name: "a")
    doc = example()
    (tmp_path/"record.json").write_text(json.dumps(doc))
    cpu = doc["runs"]["cpu"]["continuous"]
    assert lm.prior_run(tmp_path, "cpu", "continuous", cpu) == cpu
    assert lm.prior_run(tmp_path, "cpu", "continuous", dict(cpu, keys={})) is None
    assert lm.prior_run(tmp_path, "cpu", "continuous", dict(cpu, evidence_key="b")) is None
    peer = doc["runs"]["metal"]["continuous"]
    assert lm.prior_run(tmp_path, "cpu", "resume", cpu, peer)
    peer["rows"][63]["checkpoint"] = "1"*64
    assert not lm.prior_run(tmp_path, "cpu", "resume", cpu, peer)
    with pytest.raises(ValueError):
        lm.compare(SimpleNamespace(files=[], write=tmp_path))
    assert es.check_byte(tmp_path/"record.json")[0] == "failed"
    assert not lm.prior_run(tmp_path, "cpu", "continuous", cpu)


def test_multi_gpu_requires_real_coverage(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "input_key", lambda name: "a")
    folder = tmp_path/"gfx942"
    folder.mkdir()
    doc = dict(device="gfx942", evidence_key="a", status="PASS", dirty=False, units={"devices": {"rc": 0}},
               cases=1, failed=0, devices=2, processes=2)
    (folder/"record.json").write_text(json.dumps(doc))
    (folder/"cases.jsonl").write_text('{"verdict":"SKIPPED"}\n')
    assert es.check_multi(tmp_path)[0] == "incomplete"
    (folder/"cases.jsonl").write_text('{"verdict":"MATCH"}\n')
    assert es.check_multi(tmp_path)[0] == "current"
    monkeypatch.setattr(er, "input_key", lambda name: "b")
    assert es.check_multi(tmp_path)[0] == "stale"


@pytest.mark.parametrize("name", ["xlang", "custom-models"])
def test_special_comparisons_require_current_coverage(tmp_path, monkeypatch, name):
    import xlang_identity
    monkeypatch.setattr(er, "input_key", lambda n: "recipe")
    langs = xlang_identity.LANGS if name == "xlang" else ["python"]
    columns = []
    for d in lm.COLUMNS:
        folder = tmp_path / d
        folder.mkdir()
        box = dict(dirty=False, mode="identical", device=d, evidence_key="recipe", library={"sha256": "a"*64})
        (folder/"box.json").write_text(json.dumps(box))
        columns.extend(dict(device=d, label=d+lang, language=lang, library_sha256="a"*64) for lang in langs)
    table = dict(problems=[], stamp=dict(identical=True), columns=columns,
                 rows=[dict(cells={c["label"]: dict(state="ok") for c in columns})])
    (tmp_path/"record.json").write_text(json.dumps(dict(problems=0, claims=[dict(verdict="MATCH")])))
    (tmp_path/"table.json").write_text(json.dumps(table))
    assert es.check_table(name, tmp_path)[0] == "current"
    table["columns"] = [c for c in columns if c["device"] != "metal"]
    (tmp_path/"table.json").write_text(json.dumps(table))
    assert es.check_table(name, tmp_path)[0] == "incomplete"


def test_controller_refuses_failed_comparison_before_upload(tmp_path, monkeypatch):
    import release_capi as rc
    monkeypatch.setattr(rc, "git", lambda *args: "f"*40)
    monkeypatch.setattr(rc, "run", lambda *args, **kw: 1)
    obj = SimpleNamespace(rel=tmp_path, commit="f"*40, state={"manifest_sha256": "c"*64})
    with pytest.raises(rc.Owed, match="byte-LM"):
        rc.Release.byte_lm_receipt(obj)
