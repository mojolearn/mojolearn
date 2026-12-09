"""Tooling test for .github/workflows/fast-trial.yml and tools/ops/fast_trial.py (the CPU coverage smoke).

(lane old-python-core r3, 2026-12-08: the per-estimator `fast` trial's tests (workflow shape of `fast_trial.py run`,
units, masks, the old package's selected_families switch, the family summary) are deleted with the trial: it ran the
old package's test_fast_selector.py over its door families.)
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ft = _load("fast_trial", ROOT / "tools/ops/fast_trial.py")


def _steps_text(job) -> str:
    return "\n".join(s.get("run", "") for s in job["steps"])


def test_workflow_shape():
    wf = yaml.safe_load((ROOT / ".github/workflows/fast-trial.yml").read_text())
    on = wf.get("on", wf.get(True))
    assert set(on) == {"workflow_dispatch"}  # manual only (light-checks.yml refuses push/schedule)
    inputs = on["workflow_dispatch"]["inputs"]
    assert {"ref", "wheel_url", "wheel_name", "wheel_sha256"} <= set(inputs)  # verify-smoke.yml's wheel inputs
    assert inputs["shards"]["default"] == "1"
    assert set(wf["jobs"]) == {"plan", "trial", "summary"}
    trial = wf["jobs"]["trial"]
    assert trial["strategy"]["fail-fast"] is False and "needs.plan.outputs.shards" in trial["strategy"]["matrix"]["shard"]
    run = _steps_text(trial)
    # the one fetch path and the smoke's install step, never a second copy
    assert "tooling/tools/ops/fetch_built_wheel.sh" in run and "curl" not in run
    install = next(s for s in trial["steps"] if "wheel_verify_smoke.sh" in s.get("run", ""))
    assert install["env"]["STEPS"] == "install"
    # the old package's trial (`fast_trial.py run`) is gone
    assert "fast_trial.py run" not in run
    upload = trial["steps"][-1]
    assert upload["if"] == "always()" and "trial-out" in upload["with"]["path"]
    summary = wf["jobs"]["summary"]
    assert summary["if"] == "always()" and summary["needs"] == "trial"
    srun = _steps_text(summary)
    assert "fast_trial.py summary" not in srun and "SUMMARY.md" in srun
    assert summary["steps"][-1]["if"] == "always()" and summary["steps"][-1]["with"]["path"] == "report/"


def test_verify_smoke_uses_the_shared_fetch():
    wf = yaml.safe_load((ROOT / ".github/workflows/verify-smoke.yml").read_text())
    run = _steps_text(wf["jobs"]["smoke"])
    assert "tooling/tools/ops/fetch_built_wheel.sh" in run and "curl" not in run
    script = (ROOT / "tools/ops/fetch_built_wheel.sh").read_text()
    assert "sha256sum -c" in script and "^[0-9a-f]{40}$" in script


# ---- the CPU coverage mode (lane fx-coverage-smokes, 2026-11-20) ---------------------------------------------------

def test_workflow_coverage_mode():
    wf = yaml.safe_load((ROOT / ".github/workflows/fast-trial.yml").read_text())
    on = wf.get("on", wf.get(True))
    assert on["workflow_dispatch"]["inputs"]["mode"]["default"] == "coverage"
    assert "mode must be coverage" in _steps_text(wf["jobs"]["plan"])
    run = _steps_text(wf["jobs"]["trial"])
    # the same install, the same runner, every core, the same shards
    assert 'fast_trial.py coverage --python "$VENV/bin/python"' in run
    cov = run[run.index("fast_trial.py coverage"):]
    assert '--workers "$(nproc)"' in cov and '--shard "$SHARD" --shards "$SHARDS"' in cov
    # GitHub's bash is `-eo pipefail`: every rc is captured with ||, so the log tail always prints
    # no bare `rc=$?` on a line of its own (under `bash -e` it never runs after a failure); `cmd || rc=$?` is the form.
    # The old substring test `"rc=$?\n" not in run` also rejected `|| rc=$?` at a line end (cpc2-0007, 2026-11-20).
    assert all(line.strip() != "rc=$?" for line in run.splitlines()) and "|| rc=$?" in run
    srun = _steps_text(wf["jobs"]["summary"])
    assert "fast_trial.py coverage-summary" in srun and "coverage_ledger.json" in srun
    assert "cpu-coverage" in wf["jobs"]["summary"]["steps"][-1]["with"]["name"]


def test_coverage_split_and_dispatch_argv():
    probe, other = ft.coverage_split(["PCA", "cross_val_score", "Ridge", "PCA", "linalg"])
    assert probe == ["PCA", "Ridge"] and other == ["cross_val_score", "linalg"]
    d = _load("verify_smoke_dispatch", ROOT / "tools/ops/verify_smoke_dispatch.py")
    trial = d.fast_trial_argv("b", "c" * 40, "w.whl", "u", "s", "t", "0xfffffff")
    assert not any(x.startswith("mode=") for x in trial)  # a --ref whose workflow predates `mode` still takes it
    cov = d.fast_trial_argv("b", "c" * 40, "w.whl", "u", "s", "t", "0xfffffff", shards=4, mode="coverage")
    assert "mode=coverage" in cov and "shards=4" in cov


FAKE_PACKAGE = """
import os, time
__all__ = ["Good", "Refuser", "Crasher", "NeedsThing", "Sleeper", "CONST", "helper"]
CONST = 3
_runtime = None  # the shipped adapter's marker (tools/ops/fast_trial.py ADAPTER_IMPORT refuses a package without it)
def helper():
    return 1
def column():
    return {"device": "cpu", "vendor": "cpu", "numeric_mode": "identical", "library": "libmojolearn_core"}
class Good:
    def __init__(self, numeric_mode=None, n_estimators=100):
        assert numeric_mode == "identical" and n_estimators == 4
    def fit(self, X, y):
        assert len(X) == len(y)
        return self
    def predict(self, X):
        return X[:, 0]
    def transform(self, X):
        return X[:, :2]
    def inverse_transform(self, X):
        assert X.shape[1] == 2
        return X
    def save(self, path):
        open(path, "w").write("m")
    @classmethod
    def load(cls, path):
        assert open(path).read() == "m"
        return cls(numeric_mode="identical", n_estimators=4)
class Refuser:
    def fit(self, X):
        raise RuntimeError("Refuser has no CPU route")
class Crasher:
    def fit(self, X, y=None):
        return self
    def boom(self, X):
        os.abort()
    def later(self):
        return 1
    def predict(self, X):
        raise ValueError("predict has no host binding")
class NeedsThing:
    def __init__(self, thing):
        pass
class Sleeper:
    def fit(self, X):
        return self
    def wait(self):
        time.sleep(120)
"""


def test_coverage_child_end_to_end(tmp_path):
    """The real child against a fake installed `mojolearn`: ran, refused, not covered, a crash the parent restarts
    past (the methods after it still run), a timeout, and a capitalised name that is not a class."""
    import pytest
    pytest.importorskip("numpy")
    pkg = tmp_path / "site" / "mojolearn"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(FAKE_PACKAGE)
    wrapper = tmp_path / "bindings"
    # the child runs `python -I`, which ignores PYTHONPATH: the wrapper drops -I so the fake package is the install
    wrapper.write_text(f'#!/bin/sh\n[ "$1" = -I ] && shift\nPYTHONPATH={tmp_path / "site"} exec {sys.executable} "$@"\n')
    wrapper.chmod(0o755)
    out = tmp_path / "out"
    assert ft.main(["coverage", "--python", str(wrapper), "--out", str(out), "--workers", "3",
                    "--unit-timeout", "15"]) == 0
    ledger, md = tmp_path / "coverage_ledger.json", tmp_path / "SUMMARY.md"
    assert ft.main(["coverage-summary", "--out", str(out), "--ledger", str(ledger), "--md", str(md)]) == 0
    rows = json.loads(ledger.read_text())["rows"]
    assert rows["Good"]["word"] == "ran", rows["Good"]
    assert {k: v["status"] for k, v in rows["Good"]["steps"].items()} == {
        "construct": "ran", "fit": "ran", "predict": "ran", "transform": "ran", "inverse_transform": "ran",
        "save": "ran", "load": "ran"}
    assert rows["Refuser"]["word"] == "refused" and "no CPU route" in rows["Refuser"]["steps"]["fit"]["why"]
    crash = rows["Crasher"]
    assert crash["word"] == "crashed" and crash["runs"] == 2
    assert crash["steps"]["boom"]["status"] == "crashed"
    assert crash["steps"]["later"]["status"] == "ran"  # the method after the crash still ran
    assert crash["steps"]["predict"]["status"] == "refused"
    assert rows["NeedsThing"]["word"] == "not_covered" and "thing" in rows["NeedsThing"]["steps"]["construct"]["why"]
    assert rows["Sleeper"]["steps"]["wait"] == dict(status="crashed", why="timed out", seconds=None)
    assert rows["CONST"]["kind"] == "int"
    text = md.read_text()
    assert "Crasher.boom: **crashed**" in text and "Refuser.fit: **refused**: RuntimeError" in text
    assert "Public names listed but not probed: 1 functions/submodules" in text and "CONST" in text
    assert "| **total** | **5** |" in text


def test_coverage_class_word():
    w = ft.coverage_class_word
    assert w(dict(steps={})) == "crashed"
    assert w(dict(steps={"construct": dict(status="ran"), "fit": dict(status="ran"), "predict": dict(status="refused")})) == "partial"
    assert w(dict(steps={"construct": dict(status="ran"), "fit": dict(status="refused")})) == "refused"
    assert w(dict(steps={"construct": dict(status="not_covered")})) == "not_covered"
    assert w(dict(steps={"construct": dict(status="ran"), "p": dict(status="not_covered")})) == "ran"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
