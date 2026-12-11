# SPDX-License-Identifier: Apache-2.0
"""tools/ops/evidence_record.py, the evidence tests' shared stamp and record: the stamp carries every field the index
(verification/EVIDENCE.md) promises, a missing library is a recorded load error and never an exception, a GPU probe's
models, count and driver reach the stamp; writing a record twice leaves exactly one copy (the README kept, the first
run's files gone), and a directory that holds no record is never wiped. The front door's table names tools that exist.
No library, no GPU: everything is written here. (The modules are loaded by path.)"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


er = _load("evidence_record_under_test", ROOT / "tools/ops/evidence_record.py")
sys.path.insert(0, str(ROOT / "tools/ops"))
ev = _load("evidence_under_test", ROOT / "tools/ops/evidence.py")

STAMP_FIELDS = ("tool", "argv", "started", "date", "commit", "dirty", "device", "mode", "host", "os", "cpu", "gpu",
                "gpu_count", "driver", "cores", "library", "library_version", "interface_version")


def test_stamp_has_every_field_and_survives_a_missing_library(tmp_path):
    s = er.stamp("tools/ops/x.py run", "cpu", "identical", tmp_path / "libmissing.so", tmp_path)
    for f in STAMP_FIELDS:
        assert f in s, f
    assert s["device"] == "cpu" and s["mode"] == "identical"
    assert s["gpu"] == [] and s["gpu_count"] == 0  # the CPU column shows no GPU
    assert s["library"]["sha256"] is None and "load_error" in s["library"]
    assert s["library_version"] is None and s["interface_version"] is None
    assert isinstance(s["commit"], str) and len(s["commit"]) >= 40
    assert s["dirty"] in (True, False)
    json.dumps(s)  # a record is JSON


def test_stamp_takes_the_gpu_probe(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "gpu_probe", lambda device: dict(models=["L40S", "L40S"], count=2, driver="570.1"))
    s = er.stamp("t", "sm_89", "identical", tmp_path / "libmissing.so", tmp_path)
    assert s["gpu"] == ["L40S", "L40S"] and s["gpu_count"] == 2 and s["driver"] == "570.1"
    assert s["device"] == "sm_89"


def test_library_sha256_of_a_present_file(tmp_path):
    lib = tmp_path / "libfake.so"
    lib.write_bytes(b"not a library")
    info = er.library_info(lib, tmp_path)
    assert info["sha256"] == er.sha256_file(lib) and len(info["sha256"]) == 64
    assert "load_error" in info  # it is not a library: recorded, never raised


def test_write_record_twice_leaves_exactly_one_copy(tmp_path):
    d = tmp_path / "latest" / "cpu"
    d.mkdir(parents=True)
    (d / er.README).write_text("kept\n")
    er.write_record(d, dict(run=1), [dict(case="a"), dict(case="b")])
    (d / "units").mkdir()
    (d / "units" / "first.json").write_text("{}")
    er.write_record(d, dict(run=2), [dict(case="c")])
    assert sorted(p.name for p in d.iterdir()) == sorted([er.README, er.RECORD_JSON, er.CASES_JSONL])
    assert (d / er.README).read_text() == "kept\n"
    assert json.loads((d / er.RECORD_JSON).read_text()) == dict(run=2)
    lines = (d / er.CASES_JSONL).read_text().splitlines()
    assert [json.loads(x) for x in lines] == [dict(case="c")]


def test_replace_one_copy_leaves_a_directory_without_a_record(tmp_path):
    d = tmp_path / "unrelated"
    d.mkdir()
    (d / "notes.txt").write_text("mine")
    er.replace_one_copy(d, er.RECORD_JSON)
    assert (d / "notes.txt").read_text() == "mine"


def test_workers_cap(monkeypatch):
    monkeypatch.setenv("MOJOLEARN_TEST_WORKERS", "1")
    assert er.workers(8)[0] == 1
    monkeypatch.delenv("MOJOLEARN_TEST_WORKERS")
    n, cores = er.workers(3)
    assert 1 <= n <= min(3, cores)


def test_front_door_table_names_existing_tools():
    assert set(ev.TESTS) == {"xlang", "custom-models", "multi-gpu", "tree-import", "dlpack"}
    for name, t in ev.TESTS.items():
        assert (ROOT / t["tool"]).is_file(), name
        assert t["record"].startswith("verification/records/"), name
    assert [n for n, t in ev.TESTS.items() if t["all_gpus"]] == ["multi-gpu"]
    index = (ROOT / "verification/EVIDENCE.md").read_text()
    for name in ev.TESTS:
        assert "`%s`" % name in index, name
