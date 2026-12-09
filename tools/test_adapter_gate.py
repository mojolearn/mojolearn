# SPDX-License-Identifier: Apache-2.0
"""The installed-wheel adapter smoke (tools/adapter_gate.py): commands per vendor, the PASSED-only judge, the run's
scratch venv and env overrides, and MOJOLEARN_RELEASE_ADAPTERS=0. Pure Python: every launch is faked.

(lane verify-in-core round 3, sub-lane T3, 2026-12-08: the old release gate's adapter stage and verdict, its box job's
argv, and tools/release.py's old graph (run_gate, gate_ok, gate-apple's adapter smoke, publish-macos) are gone with
that gate; gate-apple is the core verify's Apple column.)"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_gate as AG  # noqa: E402

PHASES_OK = {p: {"exit": 0} for p in ("install-torch",) + AG.PHASES}


def receipt(status, phases=None, problems=()):
    return {"status": status, "phases": PHASES_OK if phases is None else phases, "problems": list(problems),
            "frameworks": {"torch": "ran"} if status == "PASSED" else {}}


def fake_launch(status, calls, phases=None, venv_rc=0):
    """A launch that records argv and, for the smoke command, writes a receipt of STATUS to its --out."""
    def launch(argv, log):
        calls.append(list(argv))
        if any(str(a).endswith("adapter_wheel_smoke.py") for a in argv):
            out = Path(argv[argv.index("--out") + 1])
            if status is not None:
                (out / AG.RECEIPT).write_text(json.dumps(receipt(status, phases)))
            return 1 if status == "FAILED" else 0
        return venv_rc
    return launch


# ------------------------------------------------------------------ commands
@pytest.mark.parametrize("vendor,device", [("nvidia", "cuda:0"), ("amd", "cuda:0"), ("apple", "mps"), ("cpu", "cpu")])
def test_smoke_command_per_vendor(tmp_path, vendor, device):
    cmd = AG.smoke_command(vendor, tmp_path / "venv", tmp_path / "out", runner_python="/py")
    assert cmd[0] == "/py" and cmd[1].endswith("tools/adapter_wheel_smoke.py")
    assert cmd[cmd.index("--python") + 1] == str(tmp_path / "venv" / "bin" / "python")
    assert cmd[cmd.index("--device") + 1] == device
    # torch (run_torch) and the front-ends (lane adapter-smoke-1), each installed from its extra and required; the MAX
    # converter is optional (never installed or required: its phase runs where MAX imports, else SKIPPED by name)
    assert cmd[cmd.index("--install") + 1] == "torch,anndata,medimage"
    assert cmd[cmd.index("--require") + 1] == "torch,anndata,mudata,medimage"
    assert cmd[cmd.index("--out") + 1] == str(tmp_path / "out")
    assert cmd[cmd.index("--install-seconds") + 1] == "2400" and cmd[cmd.index("--seconds") + 1] == "900"
    # torch installs from the ROCm index on AMD and the CPU index on the CPU route (it came from the removed
    # registration's adapters.json before)
    assert ("--torch-index" in cmd) == (vendor in ("amd", "cpu"))
    if vendor in ("amd", "cpu"):
        assert {"amd": "rocm", "cpu": "/whl/cpu"}[vendor] in cmd[cmd.index("--torch-index") + 1]


def test_smoke_command_refuses_an_unknown_vendor(tmp_path):
    with pytest.raises(ValueError):
        AG.smoke_command("intel", tmp_path, tmp_path)


def test_venv_commands_make_a_fresh_venv_with_the_given_wheels(tmp_path):
    make, install = AG.venv_commands("/base/python3", tmp_path / "v", ["/w/core.whl", "/w/amd.whl"])
    assert make == ["/base/python3", "-m", "venv", "--clear", str(tmp_path / "v")]
    assert install[0] == str(tmp_path / "v" / "bin" / "python") and install[1:4] == ["-m", "pip", "install"]
    assert "/w/core.whl" in install and "/w/amd.whl" in install and "numpy" in install


# ------------------------------------------------------------------ judge
def test_judge_passes_only_passed_with_every_phase(tmp_path):
    assert AG.judge(receipt("PASSED"))[1]
    status, ok, why = AG.judge(receipt("NO_FRAMEWORK", phases={}))
    assert status == "NO_FRAMEWORK" and not ok and "requires every adapter phase" in why
    status, ok, why = AG.judge(receipt("FAILED", problems=["torch adapter check failed (exit 1)"]))
    assert not ok and "torch adapter check failed" in why
    partial = dict(PHASES_OK)
    partial.pop("run-torch")
    status, ok, why = AG.judge(receipt("PASSED", phases=partial))
    assert not ok and "run-torch" in why
    assert AG.judge(tmp_path / "missing.json")[:2] == ("NO_RECEIPT", False)


def test_the_gate_phases_are_whole_model_only():
    # Andrew, 2026-10-24: no per-operation phase (the per-op surfaces were removed); 2026-11-30: no torch-training
    # phase (torch.ops.mojolearn.train was removed), the run_torch phase is named run-torch, and no max-training
    # phase (the MAX operations were removed)
    assert AG.PHASES == ("run-torch",)
    old = dict(PHASES_OK, torch={"exit": 0})
    old.pop("run-torch")
    status, ok, why = AG.judge(receipt("PASSED", phases=old))
    assert not ok and "run-torch" in why


def test_a_receipt_from_before_the_retirement_stays_readable():
    legacy = {p: {"exit": 0} for p in ("install-torch", "install-max") + AG.LEGACY_PHASES}
    assert AG.receipt_phases(receipt("PASSED", phases=legacy)) == AG.LEGACY_PHASES
    assert AG.judge(receipt("PASSED", phases=legacy))[1]
    legacy["torch-training"] = {"exit": 1}
    status, ok, why = AG.judge(receipt("PASSED", phases=legacy))
    assert not ok and "torch-training" in why
    max_era = {p: {"exit": 0} for p in ("install-torch", "install-max") + AG.MAX_ERA_PHASES}
    assert AG.receipt_phases(receipt("PASSED", phases=max_era)) == AG.MAX_ERA_PHASES
    max_era["max-training"] = {"exit": 1}
    assert not AG.judge(receipt("PASSED", phases=max_era))[1]


def test_enabled_follows_the_release_switch():
    assert AG.enabled({}) and AG.enabled({"MOJOLEARN_RELEASE_ADAPTERS": "1"})
    assert not AG.enabled({"MOJOLEARN_RELEASE_ADAPTERS": "0"})


@pytest.mark.parametrize("status,ok", [("PASSED", True), ("NO_FRAMEWORK", False), ("FAILED", False), (None, False)])
def test_run_records_the_judged_receipt(tmp_path, status, ok):
    calls = []
    rec = AG.run("nvidia", "/base/python3", tmp_path / "a", ["/w/core.whl"], launch=fake_launch(status, calls))
    assert rec["ok"] is ok and rec["status"] == (status or "NO_RECEIPT")
    assert [c[1:3] for c in calls[:2]] == [["-m", "venv"], ["-m", "pip"]] and "--device" in calls[2]


def test_run_keeps_no_venv_in_the_evidence_folder(tmp_path):
    calls = []
    rec = AG.run("nvidia", "/base/python3", tmp_path / "a", ["/w/core.whl"], launch=fake_launch("PASSED", calls))
    venv = Path(rec["python"]).parents[1]
    assert tmp_path not in venv.parents and not venv.parent.exists()  # a temp dir, removed on return
    assert not (tmp_path / "a" / "venv").exists()


def test_run_stops_when_the_venv_does_not_install(tmp_path):
    calls = []
    rec = AG.run("amd", "/base/python3", tmp_path / "a", ["x.whl"], launch=fake_launch("PASSED", calls, venv_rc=1))
    assert rec["status"] == "VENV_FAILED" and not rec["ok"] and len(calls) == 1


def test_the_cpu_column_runs_the_smoke_like_every_vendor():
    # the CPU-only install refused the shipped framework adapters by design until they were removed (2026-11-30):
    # the CPU route now runs run_torch on CPU tensors and the front-ends, judged like any vendor
    assert not hasattr(AG, "cpu_refusal") and AG.DEVICE["cpu"] == "cpu"


def _torch_venv(tmp_path):
    venv = tmp_path / "venv"
    lib = venv / "lib" / "python3.12" / "site-packages" / "torch" / "lib"
    lib.mkdir(parents=True)
    return venv, lib


def test_framework_env_puts_torch_lib_first_on_amd_only_and_never_changes_its_base(tmp_path):
    venv, lib = _torch_venv(tmp_path)
    base = {"LD_LIBRARY_PATH": "/job/lib", "KEEP": "1"}
    amd = AG.framework_env("amd", venv, base)
    parts = amd["LD_LIBRARY_PATH"].split(":")
    assert parts[0] == str(lib) and parts[-1].startswith("/opt/rocm") and len(parts) == 2
    assert amd["KEEP"] == "1" and base == {"LD_LIBRARY_PATH": "/job/lib", "KEEP": "1"}
    assert AG.framework_env("nvidia", venv, base) == base


def test_env_overrides_round_trip_and_name_only_what_changed():
    base = {"A": "1", "B": "2", "SECRET": "s"}
    env = dict(base, A="9", C="3")
    env.pop("B")
    over = AG.env_overrides(env, base)
    assert over == {"A": "9", "C": "3", "B": None} and "SECRET" not in over
    assert AG.apply_overrides(over, base) == env


def test_run_records_the_smoke_python_and_its_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("LD_LIBRARY_PATH", "/job/lib")
    calls = []
    env = dict(__import__("os").environ, LD_LIBRARY_PATH="/torch/lib:/opt/rocm/lib")
    rec = AG.run("amd", "/base/python3", tmp_path / "a", ["/w/core.whl"], env=env, launch=fake_launch("PASSED", calls))
    # the venv is a scratch venv under a temp dir, never inside the evidence folder (d43f402957)
    py = Path(rec["python"])
    assert rec["python"] == AG.venv_python(py.parents[1])
    assert py.parents[2].name.startswith("adapter-venv-") and tmp_path not in py.parents
    keep = AG.scratch_venv()
    try:
        assert AG.run("amd", "/base/python3", tmp_path / "k", ["/w/core.whl"], env=env, venv=keep,
                      launch=fake_launch("PASSED", []))["python"] == AG.venv_python(keep)
    finally:
        AG.drop_venv(keep)
    assert rec["env_overrides"] == {"LD_LIBRARY_PATH": "/torch/lib:/opt/rocm/lib"}
    assert AG.run("amd", "/base/python3", tmp_path / "b", ["/w/core.whl"],
                  launch=fake_launch("PASSED", []))["env_overrides"] == {}
