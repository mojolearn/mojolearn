# SPDX-License-Identifier: Apache-2.0
"""tools/ops/xlang_identity.py `compare` can fail: two runs whose rows differ in one output's hash give rc 1 and the
marked cell; equal runs give rc 0; an expected cell that is missing without a recorded skip gives rc 1, a recorded skip
does not. No library, no runner: the rows are written here. (The module is loaded by path.)"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("xlang_identity_under_test", ROOT / "tools/ops/xlang_identity.py")
xi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xi)

H1 = "a" * 64
H2 = "a" * 63 + "b"  # one hex digit off: one byte's hash differs


def write_run(d, device, langs, hashes, host="hostA", status=None):
    d.mkdir(parents=True)
    with open(d / "rows.jsonl", "w") as f:
        for lang in langs:
            for (case, output), h in hashes.items():
                st = (status or {}).get((lang, case, output), "ok")
                f.write(json.dumps(dict(case=case, output=output, language=lang, device=device, mode="identical",
                                        dtype="F32", shape=[4], nbytes=16, sha256=h if st == "ok" else None,
                                        status=st, host=host)) + "\n")
    (d / "box.json").write_text(json.dumps(dict(host=host, device=device, mode="identical", langs=langs)))
    return d


def cases_file(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(dict(arrays={}, cases=[
        dict(id="ridge", estimator="Ridge", params=[], fit=dict(method="fit", X="X"),
             outputs=[dict(name="predict", method="predict", X="X", dtype="F32", shape=[4]),
                      dict(name="coef_", attribute="coef_", dtype="F32", shape=[4])])])))
    return path


def test_equal_runs_compare_clean(tmp_path):
    same = {("ridge", "predict"): H1, ("ridge", "coef_"): H1}
    a = write_run(tmp_path / "cpu", "cpu", ["c", "python"], same)
    b = write_run(tmp_path / "metal", "metal", ["c", "python"], same)
    rc, problems = xi.compare([a, b], tmp_path / "record", cases_file(tmp_path))
    assert rc == 0, problems
    table = json.loads((tmp_path / "record/table.json").read_text())
    assert [c["label"] for c in table["columns"]] == ["c/cpu", "python/cpu", "c/metal", "python/metal"]
    assert all(t["hashes"] == 1 and not t["differs"] for t in table["rows"])
    assert "**(differs)**" not in (tmp_path / "record/table.md").read_text()
    assert (tmp_path / "record/hostA-cpu/rows.jsonl").is_file()
    assert (tmp_path / "record/hostA-metal/box.json").is_file()


def test_one_differing_hash_fails_and_is_marked(tmp_path):
    a = write_run(tmp_path / "cpu", "cpu", ["c", "python"], {("ridge", "predict"): H1, ("ridge", "coef_"): H1})
    b = write_run(tmp_path / "metal", "metal", ["c"], {("ridge", "predict"): H2, ("ridge", "coef_"): H1})
    rc, problems = xi.compare([a, b], tmp_path / "record", cases_file(tmp_path))
    assert rc == 1
    assert any("ridge.predict" in p and "c/metal" in p for p in problems)
    table = json.loads((tmp_path / "record/table.json").read_text())
    row = next(t for t in table["rows"] if t["output"] == "predict")
    assert row["hashes"] == 2 and row["differs"] == ["c/metal"]
    assert row["cells"]["c/metal"]["state"] == "differs"
    md = (tmp_path / "record/table.md").read_text()
    assert "`%s` **(differs)**" % H2[:12] in md


def test_missing_cell_fails_and_recorded_skip_does_not(tmp_path):
    hashes = {("ridge", "predict"): H1, ("ridge", "coef_"): H1}
    a = write_run(tmp_path / "cpu", "cpu", ["c", "julia"], hashes,
                  status={("julia", "ridge", "predict"): "skipped: julia is not on PATH",
                          ("julia", "ridge", "coef_"): "skipped: julia is not on PATH"})
    rc, problems = xi.compare([a], tmp_path / "rec1", cases_file(tmp_path))
    assert rc == 0, problems
    # a run that asked for a language but wrote no row for one expected output
    b = write_run(tmp_path / "cpu2", "cpu", ["c"], {("ridge", "predict"): H1}, host="hostB")
    rc, problems = xi.compare([b], tmp_path / "rec2", cases_file(tmp_path))
    assert rc == 1
    assert any("ridge.coef_" in p and "missing" in p for p in problems)


def test_failed_cell_fails(tmp_path):
    a = write_run(tmp_path / "cpu", "cpu", ["c"], {("ridge", "predict"): H1, ("ridge", "coef_"): H1},
                  status={("c", "ridge", "coef_"): "failed: AttributeError: coef_"})
    rc, problems = xi.compare([a], tmp_path / "record", cases_file(tmp_path))
    assert rc == 1
    assert any("FAIL" in line for line in (tmp_path / "record/table.md").read_text().splitlines())
