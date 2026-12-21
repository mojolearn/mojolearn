"""tools/release_core_columns.py record: ONE COLUMN BY HAND through the release's column door (lane w520-c1, 2026-12-20:
C8 of docs/plans/NO_DUPLICATES_2026-12-20_lanes_tools.md; tools/record_identity_column.sh is folded in). No library,
no verify: the column tool and the recorder are a fake `run`."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import release_core_columns as RCC  # noqa: E402
from release_tool import column_by_hand as CC  # noqa: E402  (the by-hand door: audit w520-c1a moved it out of the carry key)


class Done:
    def __init__(self, rc, stdout=""):
        self.returncode, self.stdout = rc, stdout


def fake(calls, column_rc=0, record_rc=0):
    def run(cmd, **kw):
        calls.append((cmd, kw))
        if cmd[0] == "bash" and cmd[1].endswith("core_verify_column.sh"):
            return Done(column_rc)
        if cmd[0] == "bash":
            return Done(0, "c" * 40 + "\n")   # tree_commit
        if "stdout" in kw and kw["stdout"] not in (None, subprocess.PIPE):
            kw["stdout"].write("recorded 3 lanes\n")
        return Done(record_rc)
    return run


X86 = ("Linux", "x86_64")
ARM_MAC = ("Darwin", "arm64")


def test_labels_name_the_columns():
    assert [CC.label_column(x) for x in ("cpu-linux", "apple-m2", "metal", "nvidia-ptx", "nvidia-l40s", "amd-mi300x",
                                         "cpu-arm64-macos-laptop")] \
        == ["cpu", "metal", "metal", "cuda", "cuda", "hip", "cpu-arm64-macos"]   # every NVIDIA label is cuda
    assert CC.label_column("anything", "gfx942") == "hip" and CC.label_column("x", "host") == "cpu"
    with pytest.raises(ValueError):
        CC.label_column("intel")


def test_only_the_x86_linux_cpu_column_records_references(tmp_path, monkeypatch, capsys):
    # (audit w525a) AGENTS.md "Two CPU architectures at the release": the Arm run records no references. A cpu label (or
    # TARGET=host) on an Arm Mac is refused in words before anything runs; there the label is cpu-arm64-macos, which
    # runs against the recorded references and never calls the recorder
    monkeypatch.setattr(CC.CR, "priors", lambda column: [])
    monkeypatch.setattr(CC.CR, "store", lambda col, column, rc: None)
    for argv, env in ((["cpu-laptop", str(tmp_path)], {}), (["anything", str(tmp_path)], {"TARGET": "host"})):
        calls = []
        with pytest.raises(SystemExit) as e:
            CC.record(argv, environ=env, run=fake(calls), machine=ARM_MAC)
        assert e.value.code == 2 and calls == []
        err = capsys.readouterr().err
        assert "REFUSED" in err and "x86-64 Linux" in err and "cpu-arm64-macos" in err and "--record-gpu-only" in err
    calls = []
    assert CC.record(["cpu-arm64-macos-laptop", str(tmp_path)], environ={"PYTHON": "/py", "MODELS_DIR": "/pkg/models"},
                     run=fake(calls), machine=ARM_MAC) == 0
    assert len(calls) == 1 and "--allow-owed" not in calls[0][0] and calls[0][0][3] == "host"
    assert calls[0][0][calls[0][0].index("--models-dir") + 1] == "/pkg/models"
    assert not any("gen_verify_table.py" in " ".join(map(str, c[0])) for c in calls)
    # and the Arm word on an x86 machine is refused too (it would leave Arm unverified)
    with pytest.raises(SystemExit):
        CC.record(["cpu-arm64-macos", str(tmp_path)], environ={}, run=fake([]), machine=X86)
    assert "the cpu-arm64-macos column is the CPU library on Arm macOS" in capsys.readouterr().err


def test_the_cpu_column_records_and_a_gpu_column_only_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(CC.CR, "priors", lambda column: [tmp_path / ("prior-" + column)])
    stored = []
    monkeypatch.setattr(CC.CR, "store", lambda col, column, rc: stored.append((column, rc)))
    calls = []
    env = {"PYTHON": "/py", "LIB_DIR": "/lib"}
    assert CC.record(["cpu-box", str(tmp_path)], environ=env, run=fake(calls), machine=X86) == 0
    column_cmd = calls[0][0]
    assert column_cmd[:6] == ["bash", str(ROOT / RCC.COLUMN_TOOL), "--target", "host", "--mode", "identical"]
    assert "--allow-owed" in column_cmd and "--reuse-unchanged" in column_cmd and "/lib" in column_cmd
    record_cmd, kw = calls[-1]
    assert record_cmd[:2] == ["/py", str(ROOT / "tools" / "ops" / "gen_verify_table.py")]
    assert "--record" in record_cmd and kw["env"]["MOJOLEARN_COMMIT"] == "c" * 40
    assert stored == [("cpu", 0)]
    assert "record rc=0 record.log" in (tmp_path / "cpu-box" / "SUMMARY.txt").read_text()
    assert capsys.readouterr().out.strip().endswith("rc=0 admissible=yes")
    calls.clear()
    assert CC.record(["--record-all", "nvidia-l40s", str(tmp_path)], environ=env, run=fake(calls, column_rc=1)) == 1
    assert len(calls) == 1 and "--reuse-unchanged" not in calls[0][0] and "--allow-owed" not in calls[0][0]
    assert calls[0][0][3] == "sm_80"  # lane w521: NVIDIA's one column runs the sm_80 PTX library


def test_a_new_version_needs_its_explained_lanes(tmp_path):
    with pytest.raises(SystemExit):
        CC.record(["cpu", str(tmp_path)], environ={"NEW_VERSION": "1"}, run=fake([]))
    assert not (ROOT / "tools" / "record_identity_column.sh").exists()


def test_the_by_hand_door_is_outside_every_columns_carry_key():
    # (audit w520-c1a) release_core_columns.py is in base.py COLUMN_RUNNER (every byte in every column's carry key):
    # the by-hand door lives in tools/release_tool/, which no carry key hashes, and the command still reaches it
    text = (ROOT / "tools" / "release_core_columns.py").read_text()
    assert "def record(" not in text and "from release_tool.column_by_hand import record" in text
    base = (ROOT / "tools" / "release_tool" / "base.py").read_text()
    runner = base[base.index("COLUMN_RUNNER = ("):].split(")", 1)[0]
    assert "release_core_columns.py" in runner and "release_tool" not in runner
