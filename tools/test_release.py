# SPDX-License-Identifier: Apache-2.0
"""The release over the CORE RECORDS (sub-lane R3, 2026-12-08), without running a release: the ledger of
tools/release_core_columns.py over each column's core verify evidence document, the CPU column's must-pass rule of
the release build (tools/ops/capi_wheel.py verify_passed, which tools/ops/capi_release_build_job.sh runs) and
tools/release_capi.py build-linux reading that column back. The core verify's exit codes are those of
core/verify_documents.mojo: 0 verified, 1 mismatch, 2 usage, 3 refused, 4 cannot run, 5 no reference (lanes OWED).

Until 2026-12-08 this file tested the old step graph of tools/release.py (freeze helpers, leg resume rules, the
cross-leg host digest, receipt matching over the old package's wheels); that graph is not run (the command line runs
tools/release_capi.py) and its cases are recoverable at this lane's parent of the change."""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS / "ops"))
import capi_wheel  # noqa: E402
import release_capi as RC  # noqa: E402
import release_core_columns as CC  # noqa: E402
import core_verify_admit as A  # noqa: E402

COMMIT = "c" * 40
VERSION = "0.9.2"
LANES = ("estimator:KMeans", "function:wilcoxon")


def put(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc, indent=1, sort_keys=True))
    return path


def evidence(column, outcome="MATCHED", exit_code=0, version=VERSION, vendor=None, **selection):
    cells = [dict(kind=1, lane=lane, outcome=outcome, digest="%064x" % i, reference="" if outcome == "OWED"
                  else "%064x" % i, ns=10 + i) for i, lane in enumerate(LANES)]
    return {"format": CC.EVIDENCE_FORMAT,
            "provenance": dict(version=version, numeric_mode="identical", device_code=1 if column == "cpu" else 3,
                               vendor=vendor or CC.COLUMNS[column][3], schema_hash=7),
            "selection": selection, "cells": cells, "counts": {outcome.lower(): len(cells)}, "verdict": "x",
            "exit": exit_code}


# ---------------------------------------------------------------- the CPU column's must-pass rule
@pytest.mark.parametrize("rc,passes", [(0, True), (5, True), (1, False), (2, False), (3, False), (4, False),
                                       (-11, False), (139, False), (None, False)])
def test_the_release_builds_full_verify_passes_on_verified_or_owed_only(rc, passes):
    # 5 NO REFERENCE: lanes with no recorded reference yet, recorded from this run; 1 a DIFFERS against a recorded
    # reference or an UNSTABLE lane; 4 a REFUSED lane; 3 a refused (fast) run; a signal or no exit at all: a crash
    assert capi_wheel.verify_passed(rc) is passes


# ---------------------------------------------------------------- the ledger's row of one column
def test_a_verified_column_passes(tmp_path):
    row = CC.evidence_row("cuda", put(tmp_path / "c.json", evidence("cuda")), VERSION)
    assert row["status"] == "passed" and row["lanes"] == 2 and row["column"] == "cuda"


def test_owed_lanes_are_not_a_failure_but_hold_the_release_until_recorded(tmp_path):
    row = CC.evidence_row("cpu", put(tmp_path / "c.json", evidence("cpu", "OWED", 5)), VERSION)
    assert row["status"] == "missing-execution" and row["action"] == "run"
    assert "2 lane(s) OWED" in row["reasons"][0] and "gen_verify_table.py --record" in row["reasons"][0]
    assert CC.held_lanes(json.loads((tmp_path / "c.json").read_text())) == sorted(LANES)


@pytest.mark.parametrize("outcome,code", [("DIFFERS", 1), ("UNSTABLE", 1), ("REFUSED", 4)])
def test_a_differs_unstable_or_refused_column_fails(tmp_path, outcome, code):
    row = CC.evidence_row("hip", put(tmp_path / "c.json", evidence("hip", outcome, code)), VERSION)
    assert row["status"] == "failed" and row["action"] == "repair"


@pytest.mark.parametrize("doc,why", [
    (evidence("ptx", version="0.9.1"), "version 0.9.1, not 0.9.2"),
    (evidence("ptx", vendor="hip"), "vendor 'hip', not 'cuda'"),
    (evidence("ptx", tamper=True), "a tampered run"),
    (evidence("ptx", quick=True), "a partial run"),
    ({"format": "something else"}, "is not the core verify's evidence document"),
])
def test_a_document_that_is_not_this_columns_full_run_is_blocked(tmp_path, doc, why):
    row = CC.evidence_row("ptx", put(tmp_path / "c.json", doc), VERSION)
    assert row["status"] == "blocked-provenance" and why in row["reasons"][0]


def test_a_missing_column_is_owed_execution(tmp_path):
    assert CC.evidence_row("metal", tmp_path / "none.json", VERSION)["status"] == "missing-execution"


# ---------------------------------------------------------------- the ledger over every column and the admission
def admitted(tmp_path, docs):
    reports = {c: put(tmp_path / ("%s.json" % c), d) for c, d in docs.items()}
    admit = put(tmp_path / "admit.json", A.admit(VERSION, {c: str(p) for c, p in reports.items()}))
    return reports, admit


def test_the_ledger_passes_when_every_column_and_the_admission_pass(tmp_path):
    reports, admit = admitted(tmp_path, {c: evidence(c) for c in CC.COLUMNS})
    rows = CC.ledger(VERSION, reports, admit, required=tuple(CC.COLUMNS))
    assert sorted(rows) == ["core-verify/admit"] + ["core-verify/" + c for c in sorted(CC.COLUMNS)]
    assert CC.ready(rows) == (True, [])


def test_release_py_column_names_map_to_the_admit_words(tmp_path):
    names = {"cpu": "cpu", "apple": "metal", "nvidia": "cuda", "ptx": "ptx", "amd": "hip"}
    reports, admit = admitted(tmp_path, {w: evidence(w) for w in names.values()})
    rows = CC.ledger(VERSION, {n: reports[w] for n, w in names.items()}, admit, required=tuple(names))
    assert CC.ready(rows)[0]


def test_the_ledger_fails_on_a_document_changed_after_the_admission(tmp_path):
    reports, admit = admitted(tmp_path, {c: evidence(c) for c in ("cpu", "cuda")})
    doc = json.loads(reports["cuda"].read_text())
    doc["cells"][0]["ns"] += 1
    put(reports["cuda"], doc)
    ok, reasons = CC.ready(CC.ledger(VERSION, reports, admit, required=("cpu", "cuda")))
    assert not ok and any("not the bytes it admitted" in r for r in reasons)


def test_the_ledger_fails_when_columns_disagree(tmp_path):
    docs = {c: evidence(c) for c in ("cpu", "hip")}
    docs["hip"]["cells"][1]["digest"] = "f" * 64
    reports, admit = admitted(tmp_path, docs)
    ok, reasons = CC.ready(CC.ledger(VERSION, reports, admit, required=("cpu", "hip")))
    assert not ok and any("NOT ADMITTED" in r and "function:wilcoxon" in r for r in reasons)


# ---------------------------------------------------------------- release_capi build-linux reads the CPU column back
def fake_build(tmp_path, monkeypatch, verify_doc):
    """A Release of VERSION frozen at COMMIT whose build-linux job is green on the CPU box, its results (one wheel, its
    SHA256SUMS and, when VERIFY_DOC is given, the CPU column's core-verify/cpu/core-verify.json) fetched by a fake run."""
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    wheel_src = tmp_path / "box" / "mojolearn_core-%s-py3-none-manylinux_2_28_x86_64.whl" % VERSION
    wheel_src.parent.mkdir(parents=True)
    with zipfile.ZipFile(wheel_src, "w") as z:
        z.writestr("mojolearn/__init__.py", "")

    def run(cmd, log, env=None, check=True, cwd=None):
        cmd = [str(c) for c in cmd]
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("result: green\n")
        if "fetch" in cmd:
            dest = Path(cmd[cmd.index("--dest") + 1])
            dist = dest / "res" / "dist"
            dist.mkdir(parents=True, exist_ok=True)
            (dist / wheel_src.name).write_bytes(wheel_src.read_bytes())
            (dist / "SHA256SUMS").write_text("%s  %s\n" % (RC.sha256(wheel_src), wheel_src.name))
            if verify_doc is not None:
                # lane changed-only: the CPU column is tools/ops/core_verify_column.sh's merged document
                put(dest / "res" / "core-verify" / "cpu" / "core-verify.json", verify_doc)
        return 0
    monkeypatch.setattr(RC, "run", run)
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo="",
                                      plan=False, refreeze=False))
    r.state["commit"] = COMMIT
    r.state["steps"]["build-linux"] = dict(status="owed", line="submitted", job="cpc1-1", tag="cpuchk-1")
    return r


def test_build_linux_takes_a_verified_cpu_column(tmp_path, monkeypatch):
    r = fake_build(tmp_path, monkeypatch, evidence("cpu"))
    line = r.step_build_linux()
    assert "green" in line and (r.rel / "reports" / "cpu.json").is_file()


def test_build_linux_stops_owed_until_the_cpu_columns_owed_lanes_are_recorded(tmp_path, monkeypatch):
    r = fake_build(tmp_path, monkeypatch, evidence("cpu", "OWED", 5))
    with pytest.raises(RC.Owed, match=r"2 lane\(s\) that have no recorded reference .*gen_verify_table.py --record"):
        r.step_build_linux()
    # the report the references are recorded from is kept
    assert json.loads((r.rel / "reports" / "cpu.json").read_text())["exit"] == 5


def test_build_linux_without_the_cpu_column_fails(tmp_path, monkeypatch):
    r = fake_build(tmp_path, monkeypatch, None)
    with pytest.raises(RC.Failed, match="left no CPU column evidence"):
        r.step_build_linux()


# ---------------------------------------------------------------- publication waits for both gates and the admission
# (converted from tools/test_candidate_gate.py by lane leftovers-tools, 2026-12-09: the same two rules, asked of the
# release that runs, tools/release_capi.py, instead of the old Release class's step graph)
def test_no_publication_step_comes_before_both_gates_and_the_admission():
    publish = RC.STEPS.index("publish")
    for step in ("native-checks", "candidate", "gate-nvidia", "gate-amd", "admit"):
        assert RC.STEPS.index(step) < publish, step
    assert len(set(RC.STEPS)) == len(RC.STEPS)


@pytest.mark.parametrize("missing", ["native-checks", "gate-nvidia", "gate-amd", "admit"])
def test_publish_refuses_before_any_external_action_without_both_gates(tmp_path, monkeypatch, missing):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    calls = []
    monkeypatch.setattr(RC, "run", lambda cmd, *a, **kw: calls.append(cmd) or 0)
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish="pypi", only="", redo="",
                                      plan=False, refreeze=False))
    r.state["commit"] = COMMIT
    for step in ("native-checks", "audit", "smoke-macos", "candidate", "gate-nvidia", "gate-amd", "admit"):
        if step != missing:
            r.state["steps"][step] = dict(status="done", line="fixture")
    r.ledger = lambda: calls.append("ledger") or (True, [])
    r.gh_run = lambda *a, **kw: calls.append("gh_run")
    with pytest.raises(RC.Owed, match="%s has not passed" % missing):
        r.step_publish()
    assert calls == []


def _publish_ready(tmp_path, monkeypatch, publish):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=publish, only="", redo="",
                                      plan=False, refreeze=False))
    r.state["commit"] = COMMIT
    r.state["manifest_sha256"] = "m" * 64
    for step in ("native-checks", "audit", "smoke-macos", "candidate", "gate-nvidia", "gate-amd", "admit"):
        r.state["steps"][step] = dict(status="done", line="fixture")
    r.ledger = lambda: (True, [])
    return r


def test_pypi_publishes_the_same_manifest_to_testpypi_first_and_only_once(tmp_path, monkeypatch):
    # audit cicd-eval (2026-12-10): v0.9.0's testpypi-rehearsal ran inside --publish pypi; restored
    r = _publish_ready(tmp_path, monkeypatch, "pypi")
    targets = []
    r.gh_run = lambda workflow, inputs, log: targets.append((workflow, inputs["publish"], inputs["manifest_sha256"])) or "1"
    r.step_publish()
    assert targets == [("release-provenance.yml", "testpypi", "m" * 64), ("release-provenance.yml", "pypi", "m" * 64)]
    targets.clear()
    r.step_publish()   # the TestPyPI publish of this manifest is recorded: not repeated
    assert targets == [("release-provenance.yml", "pypi", "m" * 64)]


def test_a_testpypi_run_does_not_mark_the_pypi_steps_done(tmp_path, monkeypatch):
    # audit cicd-eval: `--publish testpypi` marked publish / published / record done, and `--publish pypi` skipped them
    r = _publish_ready(tmp_path, monkeypatch, "testpypi")
    ran = []
    for s in ("publish", "published", "record"):
        setattr(r, "step_" + s, lambda s=s: ran.append((s, r.args.publish)) or "ok")
    r.args.only = "publish,published,record"
    r.go()
    r.args.publish = "pypi"
    r.go()
    assert ran == [(s, t) for t in ("testpypi", "pypi") for s in ("publish", "published", "record")]
    r.args.publish = None
    r.go()   # done for PyPI stays done for a later run without --publish
    assert len(ran) == 6


# ---------------------------------------------------------------- the native checks (AGENTS.md "Correctness nets")
# (audit of lane leftovers-tools, 2026-12-09: the old graph's native-checks step went with it; restored over
# tools/release_native_checks.py poll, non-blocking)
def _release(tmp_path, monkeypatch, redo=""):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    r = RC.Release(argparse.Namespace(version=VERSION, modes="", macos_libs="", publish=None, only="", redo=redo,
                                      plan=False, refreeze=False))
    r.state["commit"] = COMMIT
    return r


SUMMARY_OK = "checks: 2  passed: 2  failed: 0  missing: 0\n\n| check | rc |\n|---|---|\n| a_check | 0 |\n| b_check | 0 |\n"
SUMMARY_RED = "checks: 2  passed: 1  failed: 1  missing: 0\n\n| check | rc |\n|---|---|\n| a_check | 0 |\n| b_check | 1 |\n"


class FakeGh:
    """gh for tools/release_native_checks.py: one run of COMMIT, its status, its SUMMARY.md artifact."""

    def __init__(self, status="completed", conclusion="success", summary=SUMMARY_OK, listed=True):
        self.status, self.conclusion, self.summary, self.listed = status, conclusion, summary, listed
        self.calls = []

    def __call__(self, args):
        import release_native_checks as NC
        self.calls.append(list(args))
        if args[:2] == ["run", "list"]:
            rows = [dict(databaseId=7, displayTitle=NC.title(COMMIT), status=self.status, conclusion=self.conclusion,
                         createdAt="2999-01-01T00:00:00Z", url="u")] if self.listed else []
            self.listed = True          # a dispatch makes it appear
            return 0, json.dumps(rows), ""
        if args[:2] == ["workflow", "run"]:
            return 0, "", ""
        if args[:2] == ["run", "view"]:
            return 0, json.dumps(dict(status=self.status, conclusion=self.conclusion, url="u")), ""
        if args[:2] == ["run", "download"]:
            out = Path(args[args.index("-D") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "SUMMARY.md").write_text(self.summary)
            return 0, "", ""
        return 1, "", "unexpected gh call %s" % args


def test_native_checks_owed_while_running_then_green(tmp_path, monkeypatch):
    import release_native_checks as NC
    gh = FakeGh(status="in_progress", conclusion=None, listed=False)
    monkeypatch.setattr(NC, "default_gh", gh)
    monkeypatch.setattr(NC.time, "sleep", lambda s: None)
    r = _release(tmp_path, monkeypatch)
    real_poll = NC.poll
    monkeypatch.setattr(NC, "poll", lambda *a, **kw: real_poll(*a, gh=gh, sleep=lambda s: None, **kw))
    with pytest.raises(RC.Owed, match="run 7 is in_progress"):
        r.step_native_checks()
    assert any(c[:2] == ["workflow", "run"] for c in gh.calls)            # no run of this commit: dispatched once
    assert r.state["steps"]["native-checks"]["native_checks"]["run_id"] == "7"
    gh.status, gh.conclusion, gh.calls = "completed", "success", []
    assert r.step_native_checks().startswith("native checks 2/2")
    assert not any(c[:2] in (["workflow", "run"], ["run", "list"]) for c in gh.calls)   # the recorded run is read
    gh.summary, gh.conclusion = SUMMARY_RED, "failure"
    with pytest.raises(RC.Failed, match="b_check"):
        r.step_native_checks()


def test_native_checks_keep_their_run_across_reruns_of_the_driver(tmp_path, monkeypatch):
    assert "native_checks" in RC.KEPT
    r = _release(tmp_path, monkeypatch)
    calls = []

    def step():
        calls.append(1)
        r.state["steps"]["native-checks"] = dict(native_checks=dict(commit=COMMIT, run_id="7", url="u"))
        raise RC.Owed("running")
    r.step_native_checks = step
    r.args.only = "native-checks"
    r.go()
    assert r.state["steps"]["native-checks"]["status"] == "owed"
    assert r.state["steps"]["native-checks"]["native_checks"]["run_id"] == "7"


def test_a_measurement_build_runs_the_native_checks_too():
    assert RC.STEPS.index("native-checks") < RC.STEPS.index("build-linux")
    src = (TOOLS / "release_capi.py").read_text()
    assert '"native-checks,build-linux"' in src
