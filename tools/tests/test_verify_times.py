# SPDX-License-Identifier: Apache-2.0
"""lane w644 (Andrew, 2026-12-23: "time verify runs and fix fixtures where verify runs take too long"): the verify
times (tools/ops/verify_times.py) read every test's wall time from a verify report, write the times file beside a
column's results, print the total, the twenty slowest and every OVER BUDGET test, and hold ONE budget, read from the
core's constant. No build, no network, no box: committed files and files written under tmp_path.

    python3 -m pytest -q tools/tests/test_verify_times.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
sys.path[:0] = [str(ROOT / "tools"), str(OPS)]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


VT = _load("verify_times")


def _doc(cells):
    return {"format": "mojolearn.core-verify-evidence.v1", "cells": cells, "exit": 0}


def _cell(lane, ns, outcome="MATCHED", kind=0):
    return {"lane": lane, "kind": kind, "outcome": outcome, "digest": "0" * 64, "expected": "0" * 64, "text": "",
            "answer": "CORRECT", "answer_text": "", "ns": ns}


def _log_line(lane, ms, outcome="matched", kind=0):
    return ("capi_smoke: verify lane %s kind %d outcome %s digest %s expected %s ms %.3f answer correct"
            % (lane, kind, outcome, "0" * 64, "0" * 64, ms))


# ---------------------------------------------------------------- the one budget
def test_the_budget_is_the_cores_constant_and_ten_seconds():
    text = (ROOT / VT.BUDGET_SOURCE).read_text()
    lines = re.findall(r"^comptime VERIFY_TEST_BUDGET_NS = (\d+)\s*$", text, re.M)
    assert lines == [str(VT.BUDGET_NS)]          # exactly one line, the one the tools read
    assert VT.BUDGET_NS == 10_000_000_000 and VT.BUDGET_SECONDS == 10.0   # AGENTS.md: 10 seconds a test


def test_no_tool_keeps_a_second_copy_of_the_budget():
    cost = _load("verify_fixture_cost")
    assert cost.SLOW_MS == VT.BUDGET_NS / 1e6     # verify_fixture_cost --slow's default is the same budget
    assert VT.budget_ns is VT._VFC.budget_ns and VT.BUDGET_NS == cost.BUDGET_NS   # (audit w644a) one reader
    column = (OPS / "core_verify_column.sh").read_text()
    assert re.search(r"^slow=\"\"", column, re.M), "core_verify_column.sh sets its own budget (a second copy)"
    assert not re.search(r"^slow=\d", column, re.M)
    for path in (OPS / "verify_fixture_cost.py", OPS / "verdict_table.py", OPS / "verify_times.py"):
        assert "SLOW_MS = 2000" not in path.read_text(), path
    # (audit w644a) the callers of the column tool pass no number of their own: the smoke, the by-hand door, the CPU
    # column's and the verify smoke's workflows (they held 2000 and 4500)
    smoke = (OPS / "wheel_verify_smoke.sh").read_text()
    assert "SLOW_MS:-" not in smoke and '${SLOW_MS:+--slow "$SLOW_MS"}' in smoke
    assert '"2000"' not in (ROOT / "tools" / "release_tool" / "column_by_hand.py").read_text()
    for wf in ("verify-smoke.yml", "cpu-column.yml"):
        text = (ROOT / ".github" / "workflows" / wf).read_text()
        assert "SLOW_MS:" not in text and '--slow "$SLOW_MS"' not in text, wf


def test_the_times_writer_is_in_no_key():
    """(audit w644a) Writing a times file moves no key: tools/ops/verify_times.py is not in the column runner (every
    column's carry key, tools/release_tool/base.py COLUMN_RUNNER), not in the harness digest of the unit records
    (tools/release_changed.py HARNESS_FILES / HARNESS_TREES) and not in a gate's runner lists; the column script does
    not run it, and no column runner imports it (tools/ops/verdict_table.py, in FAST_RUNNER, imports it only inside its
    repository write and its release record step, which no gate's checks run)."""
    base = (ROOT / "tools" / "release_tool" / "base.py").read_text()
    for name in ("COLUMN_RUNNER", "SMOKE_RUNNER", "MAC_SMOKE_RUNNER", "FAST_RUNNER"):
        block = base[base.index(name + " = ("):].split(")", 1)[0]
        assert "verify_times" not in block, name
    changed = (ROOT / "tools" / "release_changed.py").read_text()
    harness = changed[changed.index("HARNESS_FILES = ("):].split("\n", 2)[:2]
    assert not any("verify_times" in ln for ln in harness)
    step = (OPS / "core_verify_column.sh").read_text().split("\nslow_lanes=-\n", 1)[1].split("\nfi\n", 1)[0]
    assert "verify_fixture_cost.py" in step and "verify_times" not in step
    for keyed in ("verify_fixture_cost.py", "core_verify_merge.py", "core_verify_catalog.py", "core_verify_probe.py",
                  "verify_data.py"):
        assert not re.search(r"^\s*(import|from)\s+verify_times\b", (OPS / keyed).read_text(), re.M), keyed


def test_the_budget_line_is_required(tmp_path):
    (tmp_path / VT.BUDGET_SOURCE).parent.mkdir(parents=True)
    (tmp_path / VT.BUDGET_SOURCE).write_text("comptime OTHER = 1\n")
    try:
        VT.budget_ns(tmp_path)
    except ValueError as e:
        assert "VERIFY_TEST_BUDGET_NS" in str(e)
    else:
        raise AssertionError("a missing budget line was accepted")


# ---------------------------------------------------------------- reading a report
def test_the_document_and_the_log_give_the_same_rows(tmp_path):
    units = {"KMeans": "cluster", "metrics.r2_score": "metricsfn"}
    doc = tmp_path / "core-verify.json"
    doc.write_text(json.dumps(_doc([_cell("KMeans", 1_500_000_000), _cell("metrics.r2_score", 250_000, kind=1)])))
    gz = tmp_path / "cpu.json.gz"
    gz.write_bytes(gzip.compress(doc.read_bytes()))
    log = tmp_path / "smoke.log"
    log.write_text("\n".join(["noise", _log_line("KMeans", 1500.0), _log_line("metrics.r2_score", 0.25, kind=1),
                              "capi_smoke: verify 2 lanes: 2 matched, 0 differ, 0 owed, 0 refused"]) + "\n")
    want = [("KMeans", "cluster", 1.5, "matched"), ("metrics.r2_score", "metricsfn", 0.00025, "matched")]
    for path in (doc, gz, log):
        got = VT.ordered(VT.read_report(path, units))
        assert [(t, u, round(s, 9), v) for t, u, s, v in got] == want, path


def test_a_cell_without_a_time_is_left_out_and_an_unknown_unit_is_a_dash():
    rows = VT.rows_from_document(_doc([_cell("A", 3), {"lane": "B", "outcome": "MATCHED"}]), {})
    assert rows == [("A", "-", 3e-9, "matched")]


# ---------------------------------------------------------------- the times file
def test_the_times_file_is_slowest_first_and_reads_back(tmp_path):
    rows = [("b", "u", 0.5, "matched"), ("a", "u", 0.5, "owed"), ("c", "v", 12.0, "matched")]
    path = tmp_path / "x" / "verify-times.tsv"
    VT.write_table(rows, path)
    text = path.read_text()
    assert text.splitlines()[0] == "test\tunit\tseconds\tverdict"
    assert [ln.split("\t")[0] for ln in text.splitlines()[1:]] == ["c", "a", "b"]   # slowest first, ties by name
    assert VT.read_table(text) == VT.ordered(rows)
    assert not list(path.parent.glob("*.new"))
    VT.write_table(rows[:1], path)                                                  # overwritten whole
    assert len(path.read_text().splitlines()) == 2


def test_the_report_prints_the_total_the_slowest_and_every_test_over_budget():
    rows = [("t%02d" % k, "u", float(k), "matched") for k in range(25)]          # t11 .. t24 over 10 s
    lines = VT.report_lines(rows, label="cpu")
    assert lines[0].startswith("verify times (cpu): 25 tests, 300.000 s in all")
    assert lines[0].endswith("budget 10 s a test, 14 over budget")
    assert lines[1] == "the 20 slowest:"
    assert lines[2].split()[2] == "t24" and len([ln for ln in lines if ln.startswith("  ")]) == 20
    over = [ln for ln in lines if ln.startswith("OVER BUDGET ")]
    assert len(over) == 14 and over[0].startswith("OVER BUDGET t24 24.000 s")
    assert not any("t10 " in ln for ln in over)                                     # exactly the budget is not over


def test_the_command_is_fail_soft_and_writes_the_table(tmp_path, capsys):
    doc = tmp_path / "core-verify.json"
    doc.write_text(json.dumps(_doc([_cell("Slow", 11_000_000_000), _cell("Fast", 1_000)])))
    out = tmp_path / "times.tsv"
    assert VT.main([str(doc), "--out", str(out), "--label", "cpu"]) == 0          # over budget is never a failure
    printed = capsys.readouterr().out
    assert "1 over budget" in printed and "OVER BUDGET Slow 11.000 s" in printed
    assert out.read_text().splitlines()[1].startswith("Slow\t")


# ---------------------------------------------------------------- the committed files
def test_committed_over_budget_finds_a_planted_slow_test(tmp_path):
    latest = tmp_path / "docs" / "tests" / "latest"
    VT.write_table([("ok", "u", 1.0, "matched")], latest / "verify-times.tsv")
    VT.write_table([("slow", "u", 10.5, "matched")], latest / "release" / "core-verify" / "metal.times.tsv")
    assert [(w, r[0]) for w, r in VT.committed_over_budget(tmp_path)] == [
        ("docs/tests/latest/release/core-verify/metal.times.tsv", "slow")]


def test_the_guard_judges_the_cpu_and_laptop_columns_and_notes_the_gpu_boxes(tmp_path, capsys):
    """(audit w644a; AGENTS.md "The budget is the slowest device, which is the Apple laptop") a cell's time is wall time
    only; on a box GPU column it holds the device and lock waits, so those columns' over-budget tests are notes."""
    core = tmp_path / "docs" / "tests" / "latest" / "release" / "core-verify"
    for column in ("cpu", "cpu-arm64-macos", "metal", "cuda", "hip"):
        VT.write_table([(column + "-slow", "u", 12.0, "matched")], core / (column + ".times.tsv"))
    assert VT.column_of(tmp_path / "docs" / "tests" / "latest" / "verify-times.tsv") == "cpu"
    assert [VT.column_of(core / (c + ".times.tsv")) for c in ("cpu-arm64-macos", "cuda")] == ["cpu-arm64-macos", "cuda"]
    judged = sorted(r[0] for _, r in VT.committed_over_budget(tmp_path))
    noted = sorted(r[0] for _, r in VT.committed_over_budget(tmp_path, notes=True))
    assert judged == ["cpu-arm64-macos-slow", "cpu-slow", "metal-slow"]
    assert noted == ["cuda-slow", "hip-slow"]
    assert VT.main(["--committed", "--repo", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert out.count("NOTE (a GPU box column's wall time") == 2 and "3 committed tests over" in out
    for column in ("cpu", "cpu-arm64-macos", "metal"):
        VT.write_table([("ok", "u", 1.0, "matched")], core / (column + ".times.tsv"))
    assert VT.main(["--committed", "--repo", str(tmp_path)]) == 0      # only the GPU boxes' notes: not a failure


def test_no_committed_times_file_holds_a_test_over_the_budget():
    """THE GUARD (AGENTS.md "Verify runs are timed, and a slow fixture is fixed"): a test over the budget in a committed
    times file is a fixture to make smaller the same round; this case fails until it is."""
    bad = VT.committed_over_budget(ROOT)
    assert not bad, "\n".join("%s: %s" % (w, VT.over_line(r)) for w, r in bad)


# ---------------------------------------------------------------- the writers
def test_the_cpu_write_puts_the_verify_rows_times_beside_verdicts(tmp_path, capsys):
    vt = _load("verdict_table")
    dest = tmp_path / "latest"
    (dest / "logs" / "verify").mkdir(parents=True)
    (dest / "logs" / "verify" / "smoke.log").write_text(_log_line("KMeans", 2.0) + "\n" + _log_line("PCA", 12000.0)
                                                         + "\n")
    rows = {("verify-smoke", "cpu"): {"kind": "verify-smoke", "name": "cpu", "log": "logs/verify/smoke.log"},
            ("native", "x"): {"kind": "native", "name": "x", "log": "logs/native/x.txt"}}
    words = vt.write_verify_times(dest, rows)
    assert words == "verify-times.tsv: 2 tests timed, 1 over the 10 s budget"
    table = VT.read_table((dest / "verify-times.tsv").read_text())
    assert [r[0] for r in table] == ["PCA", "KMeans"]
    assert "OVER BUDGET PCA 12.000 s" in capsys.readouterr().out
    assert "## Verify times" in vt.times_section(dest)
    assert vt.write_verify_times(tmp_path / "empty", {}) == ""


def test_a_one_unit_answer_gives_the_whole_runs_lines(tmp_path, capsys):
    # audit w984a: tools/ops/capi_smoke.sh MOJOLEARN_VERIFY_EACH; the answer's "report" is the evidence document
    good, bad = tmp_path / "a.json", tmp_path / "b.json"
    good.write_text(json.dumps({"lines": [], "exit": 0, "report": _doc([_cell("KMeans", 2_000_000)])}))
    bad.write_text("{")
    assert VT.lane_lines(good.read_text()) == [_log_line("KMeans", 2.0)]
    assert VT.main(["--lane-lines", str(good)]) == 0
    assert VT.rows_from_log(capsys.readouterr().out, {}) == [("KMeans", "-", 0.002, "matched")]
    assert VT.main(["--lane-lines", str(good), str(bad)]) == 1 and "b.json was not read" in capsys.readouterr().out


def test_the_release_record_derives_each_columns_times_file(tmp_path):
    vt = _load("verdict_table")
    doc = tmp_path / "metal" / "core-verify.json"
    doc.parent.mkdir()
    doc.write_text(json.dumps(_doc([_cell("KMeans", 2_000_000), _cell("PCA", 3_000_000)])))

    class Ctx:
        columns = {"metal": str(doc)}
    kind, text = vt.resolve(Ctx(), "core-verify/metal.times.tsv", "times:metal")
    assert kind == "text"
    assert [r[0] for r in VT.read_table(text)] == ["PCA", "KMeans"]
    kind, _ = vt.resolve(type("C", (), {"columns": {}})(), "core-verify/cuda.times.tsv", "times:cuda")
    assert kind == "missing"
    assert ("core-verify/{column}.times.tsv", "verify-{column}", "optional", "times:{column}") in vt.ITEMS
