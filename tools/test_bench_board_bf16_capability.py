"""CPU-only BF16 capability, retention and import-time alias checks."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bench_board_bf16_test", HERE / "bench_board.py")
bb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bb)


def race():
    return dict(family="neural", lane="gemm-bf16", our_arms={"ours-fast": "fast"},
                arms=["ours-fast"], opponents=[], shape="full")


def test_plan_defers_optional_bf16_but_keeps_int8_unsupported():
    r = race()
    assert bb.unsupported_our_arms(r) == {}
    assert "ours-fast" in bb.unsupported_our_arms(dict(r, lane="gemm-int8"))
    plans = bb.plan_races("apple", ["fast"], ["neural"], ["gemm-bf16"])
    assert plans and plans[0]["capability_checks_pending"]


@pytest.mark.parametrize("enabled,wired,mode,expected", [
    (True, True, "fast", True), (False, True, "fast", False),
    (True, False, "fast", False), (True, True, "identical", False),
])
def test_capability_requires_the_library_flag_and_public_entry_points(monkeypatch, enabled, wired, mode, expected):
    # (2026-12-08, lane old-python-tools) a fixture of the shipped adapter's surface: numeric_mode(),
    # linalg.profile()'s has_bf16 (lane w641: was linalg_fast.has_bf16()) and the public entry points; nothing of the
    # old package is faked or read
    package = types.ModuleType("mojolearn_capi")
    package.__version__ = "fixture"
    package.column = lambda: {"device": "gpu", "vendor": "metal", "numeric_mode": mode,
                              "library": "mojolearn_core_metal_" + mode}
    package.numeric_mode = lambda: mode
    package.linalg = types.SimpleNamespace(to_bf16=lambda a: a, from_bf16=lambda a: a,
                                           matmul_bf16=(lambda a, b: a) if wired else None,
                                           profile=lambda: types.SimpleNamespace(has_bf16=1 if enabled else 0))
    monkeypatch.setattr(bb.NEURAL, "_ours_module", lambda: package)
    result = bb.NEURAL.fast_bf16_capability()
    assert result["supported"] is expected
    assert result["gpu_work_submitted"] is False
    assert result["library"] == "mojolearn_core_metal_" + mode


def test_actual_probe_retained_and_unsupported_survives_review(tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text("import json, os\nassert os.environ['MOJOLEARN_NUMERIC_MODE']=='fast'\n"
                      "print(json.dumps(dict(schema='mojolearn.fast-bf16-capability.v1', supported=False, reason='candidate disabled')))\n")
    ctx = dict(out=str(tmp_path), python=sys.executable, neural_driver=str(driver))
    r = race()
    unsupported = bb.unsupported_our_arms(r, ctx)
    probe = r["capability_probes"]["fast_bf16"]
    assert probe["exit_code"] == 0 and probe["status"] == "complete"
    assert Path(probe["log"]).is_file() and Path(probe["receipt"]).is_file()
    rec = dict(status="unsupported", unsupported_arms=unsupported,
               capability_probes=r["capability_probes"],
               cells=[dict(arm="ours-fast", status=unsupported["ours-fast"], median_ms=None)])
    assert bb.smoke_verdict(race(), rec, "apple") == []
    assert bb.smoke_verdict(race(), dict(rec, capability_probes={}), "apple")


def test_crashed_probe_is_failure_not_expected_unsupported(tmp_path):
    driver = tmp_path / "driver.py"
    driver.write_text("print('fixture import failure')\nraise SystemExit(3)\n")
    ctx = dict(out=str(tmp_path), python=sys.executable, neural_driver=str(driver))
    with pytest.raises(RuntimeError, match="capability probe failed"):
        bb.unsupported_our_arms(race(), ctx)
    receipt = json.loads(next(tmp_path.rglob("probe.json")).read_text())
    assert receipt["exit_code"] == 3 and receipt["status"] == "failed"
    assert "supported" not in receipt


def test_disabled_candidate_starts_no_own_or_opponent_worker(monkeypatch, tmp_path):
    r = bb.plan_races("apple", ["fast"], ["neural"], ["gemm-bf16"])[0]
    driver = tmp_path / "driver.py"
    driver.write_text("import json\nprint(json.dumps(dict(schema='mojolearn.fast-bf16-capability.v1', supported=False, reason='candidate disabled')))\n")
    def forbidden(*args, **kwargs):
        pytest.fail("unsupported BF16 started a worker or opponent lookup")
    monkeypatch.setattr(bb, "stored_opponents", forbidden)
    monkeypatch.setattr(bb, "_run_race", forbidden)
    monkeypatch.setattr(bb, "store_opponents", lambda *args: 0)
    monkeypatch.setattr(bb, "base_cell", lambda ctx, race, arm, mode: dict(arm=arm, mode=mode, library="mojolearn"))
    rec = bb.run_race(dict(out=str(tmp_path), python=sys.executable, neural_driver=str(driver),
                           with_opponents=True, vendor="apple"), r)
    assert rec["status"] == "unsupported"
    assert rec["capability_probes"]["fast_bf16"]["supported"] is False
    assert all(c["library"] == "mojolearn" and "median_ms" not in c for c in rec["cells"])


# (2026-12-08, lane old-python-tools: test_generic_aliases_preserve_identical_and_select_native_fast, which executed
# the old package's bindings/mojolearn/linalg.py against faked doors, is deleted: its subject was the old package.)


def test_portable_full_selector_uses_declared_board_shape_without_allocating(monkeypatch, tmp_path):
    path = HERE.parent / "experiments/apple_fast_bf16_20261015/local_benchmark.py"
    spec = importlib.util.spec_from_file_location("bf16_portable_fixture", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    calls = []
    monkeypatch.setattr(runner, "prepare", lambda root, shapes, preset: calls.append((root, shapes, preset)))
    monkeypatch.setattr(sys, "argv", [str(path), "prepare", "--preset", "full", "--output", str(tmp_path / "full")])
    assert runner.main() == 0
    assert calls == [(tmp_path / "full", [bb.NEURAL.GEMM_SHAPES["full"]], "full")]
    assert not (tmp_path / "full").exists()
