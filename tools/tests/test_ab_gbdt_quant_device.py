"""Tool tests for THE L40S A/B OF -D MOJOLEARN_GBDT_QUANT_DEVICE (lane w100-gbdt-ab; audit w100a-gbdt-ab):
tools/ops/ab_gbdt_quant_device.py's schedule, its proof of the bytes each arm ran and its verdict. No library is
loaded and nothing is timed: rows are written by hand, libraries are temp files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

import ab_gbdt_quant_device as ab  # noqa: E402


def _row(run, ms, holder_sha, lib_dir, *, status="ok", model="m1", pred="p1", host="pod/gpu0", foreign=()):
    return {"run": run, "arm": run.rstrip("0123456789"), "dataset": "taxi", "case": "gb_cv", "status": status,
            "dataset_kind": "board", "estimator": "GradientBoosting", "shape": "taxi-9x16",
            "fit_ms": ms, "predict_ms": 10.0, "quality": {"logloss": 0.25}, "model_sha256": model,
            "pred_hash": pred, "host_id": host,
            "holders": {"trees": {"file": lib_dir + "/libmojolearn_unit_trees_sm_89_identical.so",
                                  "sha256": holder_sha}},
            "library": {"path": lib_dir + "/libmojolearn_core_sm_89_identical.so"},
            "mapped_foreign": list(foreign)}


def _cells(b1, a, b2):
    return ab.judge({("taxi", "gb_cv"): {"B1": b1, "A": a, "B2": b2}})


def test_arm_a_with_arm_b_bytes_is_same_library_and_holds():
    # the define changed nothing that ran: arm A's trees unit has B's bytes. Before the audit this cell was timed and
    # could promote the default on a noise table
    cells = _cells(_row("B1", 100.0, "bbb", "/w/B"), _row("A", 80.0, "bbb", "/w/A"), _row("B2", 101.0, "bbb", "/w/B"))
    assert cells[0]["verdict"] == "SAME-LIBRARY"
    assert "ratio" not in cells[0]
    verdict = ab.overall(cells)
    assert verdict["same_library"] == ["taxi/gb_cv"]
    assert verdict["decision"].startswith("HOLD")


def test_arm_a_loaded_from_arm_b_directory_is_same_library():
    cells = _cells(_row("B1", 100.0, "bbb", "/w/B"), _row("A", 80.0, "aaa", "/w/B"), _row("B2", 101.0, "bbb", "/w/B"))
    assert cells[0]["verdict"] == "SAME-LIBRARY"
    assert "arm B's directory" in cells[0]["library_proof"]


def test_a_foreign_mapping_is_same_library():
    cells = _cells(_row("B1", 100.0, "bbb", "/w/B"),
                   _row("A", 80.0, "aaa", "/w/A", foreign=["/w/B/libmojolearn_unit_trees_sm_89_identical.so"]),
                   _row("B2", 101.0, "bbb", "/w/B"))
    assert cells[0]["verdict"] == "SAME-LIBRARY"


def test_proven_faster_same_bits_promotes():
    cells = _cells(_row("B1", 100.0, "bbb", "/w/B"), _row("A", 80.0, "aaa", "/w/A"), _row("B2", 101.0, "bbb", "/w/B"))
    assert cells[0]["library_proof"] == "ok"
    assert cells[0]["verdict"] == "FASTER"
    verdict = ab.overall(cells)
    assert verdict["decision"].startswith("PROMOTE")
    assert verdict["same_library"] == []


def test_missing_coverage_holds():
    # a case refused on both arms is coverage missing: before the audit it was dropped and the decision stood on the
    # cases that ran
    ok = _cells(_row("B1", 100.0, "bbb", "/w/B"), _row("A", 80.0, "aaa", "/w/A"), _row("B2", 101.0, "bbb", "/w/B"))
    refused = ab.judge({("taxi", "gb_cat_cv"): {
        "B1": _row("B1", None, "bbb", "/w/B", status="REFUSED"), "A": _row("A", None, "aaa", "/w/A", status="REFUSED"),
        "B2": _row("B2", None, "bbb", "/w/B", status="REFUSED")}})
    assert refused[0]["verdict"] == "INCOMPLETE"
    verdict = ab.overall(ok + refused)
    assert verdict["decision"].startswith("HOLD")
    assert "taxi/gb_cat_cv" in verdict["incomplete"]


def test_two_hosts_never_make_a_verdict():
    cells = _cells(_row("B1", 100.0, "bbb", "/w/B"), _row("A", 80.0, "aaa", "/w/A", host="pod2/gpu0"),
                   _row("B2", 101.0, "bbb", "/w/B"))
    verdict = ab.overall(cells)
    assert verdict["cases"] == 0 and verdict["decision"].startswith("HOLD")


def test_summary_exits_3_on_same_library(tmp_path):
    rows = tmp_path / "rows"
    rows.mkdir()
    for run, sha, d in (("B1", "bbb", "/w/B"), ("A", "bbb", "/w/A"), ("B2", "bbb", "/w/B")):
        (rows / ("rows-taxi-%s.jsonl" % run)).write_text(json.dumps(_row(run, 100.0, sha, d)) + "\n")
    out = tmp_path / "out"
    assert ab.main(["summary", "--rows", str(rows), "--out", str(out)]) == 3
    assert "SAME-LIBRARY" in (out / "SUMMARY.md").read_text()


def test_lean_schedule_covers_every_estimator_form_and_dataset():
    lean = [(ds, c) for ds, cases in ab.LEAN.items() for c in cases]
    assert set(ab.LEAN) == set(ab.DATASETS)
    for ds, c in lean:
        assert c in ab.DATASETS[ds][2], (ds, c)
    estimators = {ab.CASES[c][0] for _ds, c in lean}
    assert estimators == {"GradientBoosting", "GradientBoostingClassifier", "GradientBoostingRegressor"}
    # every form (operation x resident scope), and the categorical fit and fold path
    assert {ab.CASES[c][1:] for _ds, c in lean} == {v[1:] for v in ab.CASES.values()}
    assert {ab.CASES[c][1] for ds, c in lean if ds == "taxicat"} >= {"fit", "cv"}
    assert len(lean) < sum(len(v[2]) for v in ab.DATASETS.values())


def test_ordered_rmse_is_not_a_case():
    # the define does not reach OrderedRMSE's fit (driver note): the case timed the same code on both arms
    assert all(kind != "OrderedRMSE" for kind, _op, _scope in ab.CASES.values())


def test_holder_files_name_the_split_libraries(tmp_path, monkeypatch):
    front = tmp_path / "libmojolearn_core_sm_89_identical.so"
    unit = tmp_path / "libmojolearn_unit_trees_sm_89_identical.so"
    front.write_bytes(b"front")
    unit.write_bytes(b"trees")
    monkeypatch.setenv("GBDT_AB_HOLDERS", "trees front")
    got = ab.holder_files({"path": str(front), "library": "mojolearn_core_sm_89_identical"})
    assert got["trees"]["file"] == str(unit) and got["trees"]["sha256"]
    assert got["front"]["file"] == str(front)
    monkeypatch.setenv("GBDT_AB_HOLDERS", "meta")
    assert ab.holder_files({"path": str(front), "library": "mojolearn_core_sm_89_identical"})["meta"]["sha256"] is None


def test_check_mapped_names_foreign_libraries(tmp_path):
    mine = tmp_path / "A"
    other = tmp_path / "B"
    mine.mkdir()
    other.mkdir()
    mapped = {str(mine / "libmojolearn_core_x.so"): "1", str(other / "libmojolearn_unit_trees_x.so"): "2"}
    assert ab.check_mapped(mapped, mine.resolve()) == [str(other / "libmojolearn_unit_trees_x.so")]
    assert ab.check_mapped(None, mine.resolve())
