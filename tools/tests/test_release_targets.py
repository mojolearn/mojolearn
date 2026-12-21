# SPDX-License-Identifier: Apache-2.0
"""THE RELEASE'S GPU TARGETS (tools/ops/release_targets.py; lane w521, 2026-12-20): the one list, and the rule it holds
for every tool: ONE VERIFICATION PER VENDOR, HOWEVER MANY DEVICES IT SUPPORTS (AGENTS.md; Andrew: "WE ONLY VERIFY NVIDIA
ONCE NO MATTER HOW MANY DEVICES WE SUPPORT and same for AMD"). A row added to the list adds a library and a member of
its vendor's archive; it adds no verify column, no gate library and no fast check.

Pure data and pure functions: no library, no box. The planted faults: a row added (the columns must not move), a row
twice, a device code of another vendor, a vendor with no verify target, a verify or gate target that is no row.
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RT = _load("release_targets_tested", ROOT / "tools/ops/release_targets.py")


def test_the_list_is_consistent_and_every_reader_sees_the_same_columns():
    assert RT.problems() == []
    assert RT.targets("linux") == ("sm_75", "sm_80", "sm_89", "gfx942") and RT.targets("macos") == ("metal",)
    assert RT.vendors() == ("metal", "cuda", "hip") and RT.vendors("linux") == ("cuda", "hip")
    assert RT.vendor_targets("linux", "cuda") == ("sm_75", "sm_80", "sm_89")
    # the release's columns: the CPU columns (x86-64 Linux, Apple Arm: lane w525) and ONE per vendor (release_columns);
    # the doors of tools/release_core_columns.py know the reference CPU column and one per vendor (verify_columns: audit
    # w525a, so that file, in every column's carry key, did not change for the Arm column)
    assert list(RT.release_columns()) == ["cpu", "cpu-arm64-macos", "metal", "cuda", "hip"]
    assert list(RT.verify_columns()) == ["cpu", "metal", "cuda", "hip"]
    assert RT.release_columns()["cpu-arm64-macos"] == RT.release_columns()["cpu"] == ("host", "mojolearn_core")
    assert RT.runner_columns() == ("cpu-arm64-macos",) and RT.REFERENCE_COLUMN == "cpu"
    assert [RT.column_platform(w) for w in RT.release_columns()] == ["linux", "macos", "macos", "linux", "linux"]
    assert RT.is_cpu_column("cpu-arm64-macos") and RT.is_cpu_column("cpu") and not RT.is_cpu_column("metal")
    assert [RT.column_machine(w) for w in RT.release_columns()] == ["x86-64 Linux", "Arm macOS", "", "", ""]
    assert "x86-64 Linux" in RT.table() and "Arm macOS" in RT.table()
    assert RT.verify_library("cuda") == "mojolearn_core_sm_80_identical"       # the PTX library most NVIDIA cards run
    # the tools that hold the columns read them from here (one list, no second copy to drift)
    import sys
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "ops")]
    import column_records
    import core_verify_admit
    import release_core_columns
    import verdict_table
    words = tuple(RT.release_columns())
    assert core_verify_admit.COLUMNS == words == verdict_table.DEVICE_COLUMNS
    # the doors of release_core_columns.py and the record store know the reference CPU column and one per vendor
    assert tuple(release_core_columns.COLUMNS) == tuple(RT.verify_columns())
    assert column_records.COLUMN_TARGETS == {w: (t, "identical") for w, (t, _l) in RT.verify_columns().items()}
    assert {w: row[2] for w, row in release_core_columns.COLUMNS.items()} == {
        w: lib for w, (_t, lib) in RT.verify_columns().items()}
    assert set(verdict_table._DEVICE_TABLE_OF) == set(words) - set(RT.CPU_COLUMNS)
    # (lane w525) every CPU column's evidence document is of vendor `cpu`, the host library's (the ledger's word)
    sys.path.insert(0, str(ROOT / "tools"))
    from release_tool import ledger
    assert {w: ledger.vendor_word(w) for w in RT.CPU_COLUMNS} == {w: "cpu" for w in RT.CPU_COLUMNS}
    assert ledger.word("cpu-arm64-macos") == "cpu-arm64-macos" and ledger.word("nvidia") == "cuda"


def test_planted_a_wrong_cpu_column_is_named():
    """(lane w525) the CPU columns' rows: a word that does not name its CPU, a reference column off the CPU box, a
    word that is a vendor's, and a machine that is neither the box nor GitHub are each named."""
    good = dict(RT.CPU_COLUMNS)
    assert RT.problems(cpu_columns=good) == []
    bad = dict(good, **{"cpu-arm64-linux": {"platform": "macos", "arch": "arm64", "runs": "github"}})
    assert any("cpu-arm64-linux: its word must be cpu-arm64-macos" in p for p in RT.problems(cpu_columns=bad))
    bad = dict(good, cpu={"platform": "linux", "arch": "x86_64", "runs": "github"})
    assert any("no reference column 'cpu'" in p for p in RT.problems(cpu_columns=bad))
    bad = dict(good, metal={"platform": "macos", "arch": "arm64", "runs": "github"})
    assert any("CPU column metal is also a vendor's word" in p for p in RT.problems(cpu_columns=bad))
    bad = dict(good, **{"cpu-aarch64-linux": {"platform": "linux", "arch": "aarch64", "runs": "laptop"}})
    assert any("runs 'laptop'" in p for p in RT.problems(cpu_columns=bad))


def test_planted_a_new_architecture_adds_no_verification_no_gate_library_and_no_fast_check(monkeypatch):
    """THE RULE AS A TEST THAT CAN FAIL: with rows for more NVIDIA and AMD architectures in the list, the verify
    columns, each gate machine's libraries and the fast checks' targets are exactly what they were."""
    before = (dict(RT.verify_columns()), RT.gate_libraries("cuda"), RT.gate_libraries("hip"), RT.fast_gate_targets("linux"))
    more = RT.TARGETS + (
        {"target": "sm_90", "platform": "linux", "vendor": "cuda", "modes": ("identical",), "code": "cubin"},
        {"target": "sm_120", "platform": "linux", "vendor": "cuda", "modes": ("identical", "fast"), "code": "ptx"},
        {"target": "gfx90a", "platform": "linux", "vendor": "hip", "modes": ("identical", "fast"), "code": "hip"},
        {"target": "gfx950", "platform": "linux", "vendor": "hip", "modes": ("identical", "fast"), "code": "hip"})
    monkeypatch.setattr(RT, "TARGETS", more)
    monkeypatch.setattr(RT, "_BY_TARGET", {row["target"]: row for row in more})
    assert RT.problems() == []
    assert RT.targets("linux") == ("sm_75", "sm_80", "sm_89", "gfx942", "sm_90", "sm_120", "gfx90a", "gfx950")
    assert len(RT.release_libraries("linux")) == 7 + 1 + 2 + 2 + 2
    after = (dict(RT.verify_columns()), RT.gate_libraries("cuda"), RT.gate_libraries("hip"), RT.fast_gate_targets("linux"))
    assert after == before
    assert RT.device_code("sm_90") == "cubin" and RT.device_code("sm_120") == "ptx" and RT.device_code("gfx90a") == "hip"


def test_planted_a_wrong_row_is_named():
    row = dict(RT.TARGETS[1])
    assert "sm_75 is listed twice" in RT.problems(RT.TARGETS + (row,))
    bad = RT.TARGETS + (dict(row, target="sm_61", code="hip"),)
    assert "sm_61: device code 'hip' is not a form of vendor 'cuda'" in RT.problems(bad)
    assert "gfx61: a cuda target is named sm_..." in RT.problems(RT.TARGETS + (dict(row, target="gfx61"),))
    assert "sm_61: modes ('fast',) (identical, or identical and fast)" in RT.problems(
        RT.TARGETS + (dict(row, target="sm_61", modes=("fast",)),))
    assert "vendor hip has no verify target (VERIFY)" in RT.problems(verify={"metal": "metal", "cuda": "sm_80"})
    assert "VERIFY names sm_90 for cuda, which is no cuda target of the list" in RT.problems(
        verify=dict(RT.VERIFY, cuda="sm_90"))
    assert "GATE cuda fast names sm_89, which is not built in fast" in RT.problems(
        gate=dict(RT.GATE, cuda={"device": "sm_89", "fast": "sm_89"}))
    assert "GATE hip device names sm_80, which is no hip target of the list" in RT.problems(
        gate=dict(RT.GATE, hip={"device": "sm_80", "fast": "gfx942"}))


def test_the_command_answers_the_shell_scripts(capsys):
    for argv, want in ((["list", "--platform", "linux", "--host"], "host,sm_75,sm_80,sm_89,gfx942"),
                       (["list", "--platform", "macos"], "metal"), (["modes", "sm_89"], "identical"),
                       (["modes", "host"], "identical"), (["code", "sm_75"], "ptx"), (["code", "sm_89"], "cubin"),
                       (["verify", "cuda"], "mojolearn_core_sm_80_identical"), (["verify-target", "hip"], "gfx942"),
                       (["fast-gate"], "sm_80,gfx942")):
        assert RT.main(argv) == 0
        assert capsys.readouterr().out.strip() == want
    assert RT.main(["table"]) == 0 and "the vendor's ONE verified library" in capsys.readouterr().out
    for argv in (["modes", "sm_61"], ["code", "host"], ["verify", "intel"], ["nothing"], []):
        assert RT.main(argv) == 2
        capsys.readouterr()
