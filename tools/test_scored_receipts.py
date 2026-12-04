"""CPU-only proof that scored receipts carry the output and model hashes and keep no bytes (AGENTS.md "What a run
keeps", Andrew, 2026-12-04), without refitting. Replaces the byte-retention tests of the 2026-11-20 rule."""
import io
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_board_evidence as E
import bench_board_state as S


class PublicState:
    __module__ = "mojolearn.testing"

    def __init__(self):
        self.reads = 0

    def state_dict(self):
        self.reads += 1
        return {"weights": np.array([0.0, -0.0, np.nan], np.float32),
                "optimizer": {"step": 1, "scale": np.float32(0.5), "momentum": [None, True]}}


def capture(tmp_path, model=None, family="neural"):
    directory = tmp_path / "evidence/runs/r1"
    workers = directory / "workers"
    workers.mkdir(parents=True)
    E.write(directory / "recipe.json", {})
    outputs = {"pred": np.array([[0.0, -0.0], [1.0, 2.0]], dtype=np.float32)}
    # a stale switch from an older harness changes nothing: no bytes are kept
    with patch.dict(os.environ, {"MOJOLEARN_MEASUREMENT_RETAIN_BYTES": "1", E.RECEIPTS: str(workers)}):
        receipt = S.scored_receipt(outputs, model=model)
    cell = dict(arm="ours", mode="identical", status="ok", state_receipts=[receipt])
    rec = dict(family=family, lane="fixture", dataset="fixture", cells=[cell])
    return directory, rec, outputs


@pytest.mark.parametrize("family", ["trees", "classical", "classical2", "neural", "algos"])
def test_each_family_records_the_output_hash_and_keeps_no_bytes(tmp_path, family):
    directory, rec, outputs = capture(tmp_path, family=family)
    refs, missing = E.scored_state_refs(rec)
    assert not missing
    output = refs[("fit", "ours")][0]["output"]
    assert output == dict(status="hash-only", canonical_sha256=S.canonical_hash(outputs))
    assert refs[("fit", "ours")][0]["model"]["status"] == "unavailable"
    assert not (directory / "scored").exists()
    assert "retained_output" not in rec["cells"][0]["state_receipts"][0]


def test_model_receipt_is_a_hash_read_once(tmp_path):
    model = PublicState()
    directory, rec, _ = capture(tmp_path, model=model)
    refs, missing = E.scored_state_refs(rec)
    assert not missing
    snapshot = refs[("fit", "ours")][0]["model"]
    assert snapshot["status"] == "ok" and len(snapshot["sha256"]) == 64
    assert "retained" not in snapshot
    assert model.reads == 1
    assert not list(tmp_path.rglob("*.npz"))


def test_no_receipt_is_explicit_and_stored_cells_are_not_recaptured(tmp_path):
    _, rec, _ = capture(tmp_path)
    rec["cells"][0]["state_receipts"] = []
    assert E.scored_state_refs(rec)[1][("fit", "ours")] == ["scored output receipt missing"]
    rec["cells"][0]["stored"] = True
    assert E.scored_state_refs(rec) == ({}, {})


def test_unavailable_output_is_a_failure_and_fast_never_claims_identity(tmp_path):
    directory, rec, _ = capture(tmp_path)
    cell = rec["cells"][0]
    cell.update(mode="fast", times_ms=[1.25], median_ms=1.25)
    cell["state_receipts"][0]["output_status"] = "unavailable"
    E.seal(dict(out=str(tmp_path), measurement_inventory={}, measurement_source={"status": "commit"}),
           directory, dict(source={}, dataset={"identity": "input-sha"}, hardware={}), rec)
    assert rec["evidence_failure"].startswith("incomplete scored receipts")
    assert cell["times_ms"] == [1.25]
    assert any("scored output unavailable" in item for item in cell["measurement"]["missing"])
    assert cell["measurement"]["scored_state"]["cross_vendor_promise"] is False
    assert cell["measurement"]["evidence_scope"] == E.RESULTS
    assert not list(tmp_path.rglob("*.tar.gz"))


def tree_inference(tmp_path, monkeypatch):
    import bench_board_infer as I
    from contextlib import redirect_stdout
    spec = importlib.util.spec_from_file_location("forest_scored_receipts",
        Path(__file__).resolve().parents[1] / "bench/speed/forest_speed_arm.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    directory, rec, _ = capture(tmp_path, family="trees")
    data = SimpleNamespace(X_train=np.arange(12, dtype=np.float32).reshape(6, 2),
        X_test=np.zeros((3, 2), np.float32), _ours_Xtest=np.zeros((3, 2), np.float32),
        cat_idx=None, task="binary")
    calls = []
    def predict(x):
        calls.append(len(x))
        return np.full(len(x), len(calls), np.float32)
    monkeypatch.setattr(driver, "infer_spec", lambda *args, **kwargs: (predict, lambda raw: raw, "fixture"))
    monkeypatch.setattr(driver, "infer_metrics", lambda *args: [])
    monkeypatch.setattr(driver.spec, "per_arm_budget_s", lambda: 100)
    # Exactly one timer start/end for each existing call. The receipt is after
    # the clock; it cannot add a timed call, prediction, or model export.
    ticks = iter(range(12))
    monkeypatch.setattr(driver.time, "perf_counter", lambda: next(ticks))
    text = io.StringIO()
    with patch.dict(os.environ, {E.RECEIPTS: str(directory / "workers")}), redirect_stdout(text):
        driver.run_inference("rf", [SimpleNamespace(name="ours")], {"ours": object()},
                             data, 2, 5, float("inf"))
    assert calls == [3, 3, 3, 5, 5, 5]
    log = tmp_path / "inference.log"
    log.write_text(text.getvalue())
    bb = SimpleNamespace(base_cell=lambda ctx, race, arm, mode: dict(arm=arm, mode=mode),
                         _status=lambda ms, refused, rounds: "ok" if len(ms) == rounds and not refused else "partial",
                         strip_our_cpu_cells=lambda cells: cells, add_ratios=lambda cells: cells)
    rec["infer_cells"] = I.tree_cells(bb, {"rounds": 2},
        dict(arms=["ours"], our_arms={"ours": "identical"}), str(log), rec["cells"])
    return directory, rec


def test_tree_inference_hashes_every_scored_round_and_separates_fit_batches(tmp_path, monkeypatch):
    directory, rec = tree_inference(tmp_path, monkeypatch)
    refs, missing = E.scored_state_refs(rec)
    assert not missing
    assert set(refs) == {("fit", "ours"), ("infer", "ours", "test"), ("infer", "ours", "large")}
    for batch, values, rows in (("test", [2, 3], 3), ("large", [5, 6], 5)):
        records = refs[("infer", "ours", batch)]
        assert [r["round"] for r in records] == [1, 2]
        for row, expected in zip(records, values):
            assert row["output"]["canonical_sha256"] == S.canonical_hash({"prediction": np.full(rows, expected, np.float32)})
            assert row["input"]["shape"] == [rows, 2]
    assert not list(tmp_path.rglob("*.npz"))


@pytest.mark.parametrize("failure", ["wrong-batch", "fit-in-infer", "missing-round", "missing-all"])
def test_tree_inference_bad_evidence_does_not_hide_or_replace_other_cells(tmp_path, monkeypatch, failure):
    directory, rec = tree_inference(tmp_path, monkeypatch)
    bad = next(c for c in rec["infer_cells"] if c["batch"] == "test")
    receipt = bad["state_receipts"][0]
    if failure == "wrong-batch":
        receipt["batch"] = "large"
    elif failure == "fit-in-infer":
        bad["state_receipts"] = rec["cells"][0]["state_receipts"]
    elif failure == "missing-all":
        bad["state_receipts"] = []
    else:
        bad["state_receipts"].pop()
    refs, missing = E.scored_state_refs(rec)
    assert set(missing) == {("infer", "ours", "test")}
    assert refs[("fit", "ours")][0]["output"]
    assert len(refs[("infer", "ours", "large")]) == 2
